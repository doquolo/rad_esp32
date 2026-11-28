#include <Arduino.h>
#include <ESP32Servo.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// USB serial at 115200 baud accepts newline-terminated J1-J5/MOVE commands.
// J1-J4 use logical degrees centered at zero; J5 uses standard 0-180 degrees.
// ARM is required before motion.
// ESTOP is software-only and is not safety-rated.
#define JOINT_COUNT 5
#define SERVO_FRAME_US 20000UL
#define SERVO_MAX_SPEED_DEG_PER_SEC 120.0f
#define SERVO_MAX_ACCEL_DEG_PER_SEC_SQUARED 360.0f
#define SERVO_POSITION_GAIN 64.0f
#define SERVO_VELOCITY_DAMPING 16.0f
#define MAX_MOTION_STEP_SECONDS 0.05f
#define SERIAL_BAUD_RATE 115200
#define LOOP_DELAY_MS 10
#define STARTUP_POSE_ANGLE_DEG 0
#define MAX_LINE_LENGTH 120

#define JOINT1_SERVO_PIN 13
#define JOINT1_MIN_ANGLE_DEG -90
#define JOINT1_MAX_ANGLE_DEG 90
#define JOINT2_SERVO_PIN 12
#define JOINT2_MIN_ANGLE_DEG -90
#define JOINT2_MAX_ANGLE_DEG 90
#define JOINT3_SERVO_PIN 14
#define JOINT3_MIN_ANGLE_DEG -90
#define JOINT3_MAX_ANGLE_DEG 90
#define JOINT4_SERVO_PIN 27
#define JOINT4_MIN_ANGLE_DEG -80
#define JOINT4_MAX_ANGLE_DEG 80
#define JOINT5_SERVO_PIN 26
#define JOINT5_MIN_ANGLE_DEG 0
#define JOINT5_MAX_ANGLE_DEG 180
#define SERVO_MIN_PULSE_US 500
#define SERVO_MAX_PULSE_US 2400

#define GRIPPER_BUTTON_PIN 32
#define BUTTON_DEBOUNCE_MS 50

namespace {

struct Joint {
  uint8_t servoPin;
  int minAngleDeg;
  int maxAngleDeg;
  int servoAngleOffsetDeg;
  Servo *servo;
  bool attached;
  int targetAngleDeg;
  float positionDeg;
  float velocityDegPerSec;
  int commandedAngleDeg;
};

Servo servo1;
Servo servo2;
Servo servo3;
Servo servo4;
Servo gripperServo;
bool servosArmed = false;
bool estopLatched = false;
bool motionPending = false;
bool activeMotionHasRequest = false;
uint32_t activeMotionRequestId = 0;
int buttonReading = HIGH;
int buttonState = HIGH;
unsigned long lastButtonChangeMs = 0;
unsigned long lastMotionUpdateUs = 0;
char lineBuffer[MAX_LINE_LENGTH];
uint8_t lineLength = 0;

Joint joints[JOINT_COUNT] = {
    {JOINT1_SERVO_PIN, JOINT1_MIN_ANGLE_DEG, JOINT1_MAX_ANGLE_DEG, 90,
     &servo1, false, STARTUP_POSE_ANGLE_DEG, STARTUP_POSE_ANGLE_DEG, 0.0f,
     STARTUP_POSE_ANGLE_DEG},
    {JOINT2_SERVO_PIN, JOINT2_MIN_ANGLE_DEG, JOINT2_MAX_ANGLE_DEG, 90,
     &servo2, false, STARTUP_POSE_ANGLE_DEG, STARTUP_POSE_ANGLE_DEG, 0.0f,
     STARTUP_POSE_ANGLE_DEG},
    {JOINT3_SERVO_PIN, JOINT3_MIN_ANGLE_DEG, JOINT3_MAX_ANGLE_DEG, 90,
     &servo3, false, STARTUP_POSE_ANGLE_DEG, STARTUP_POSE_ANGLE_DEG, 0.0f,
     STARTUP_POSE_ANGLE_DEG},
    {JOINT4_SERVO_PIN, JOINT4_MIN_ANGLE_DEG, JOINT4_MAX_ANGLE_DEG, 90,
     &servo4, false, STARTUP_POSE_ANGLE_DEG, STARTUP_POSE_ANGLE_DEG, 0.0f,
     STARTUP_POSE_ANGLE_DEG},
    {JOINT5_SERVO_PIN, JOINT5_MIN_ANGLE_DEG, JOINT5_MAX_ANGLE_DEG, 0,
     &gripperServo, false, JOINT5_MIN_ANGLE_DEG, JOINT5_MIN_ANGLE_DEG, 0.0f,
     JOINT5_MIN_ANGLE_DEG},
};

int pulseWidthForAngle(const Joint &joint, int logicalAngle) {
  const int physicalAngle = logicalAngle + joint.servoAngleOffsetDeg;
  return map(physicalAngle, 0, 180, SERVO_MIN_PULSE_US, SERVO_MAX_PULSE_US);
}

void setGripperTarget(int angle) {
  Joint &gripper = joints[JOINT_COUNT - 1];
  gripper.targetAngleDeg = angle;
  gripper.positionDeg = angle;
  gripper.velocityDegPerSec = 0.0f;
  gripper.commandedAngleDeg = angle;
  if (gripper.attached) {
    gripper.servo->writeMicroseconds(pulseWidthForAngle(gripper, angle));
  }
}

void sendOk(uint32_t requestId, const char *detail = nullptr) {
  if (requestId > 0) {
    if (detail && detail[0] != '\0') {
      Serial.printf("OK @%lu %s\n", (unsigned long)requestId, detail);
    } else {
      Serial.printf("OK @%lu\n", (unsigned long)requestId);
    }
  } else if (detail && detail[0] != '\0') {
    Serial.printf("OK %s\n", detail);
  } else {
    Serial.println("OK");
  }
}

void sendError(uint32_t requestId, const char *reason) {
  if (requestId > 0) {
    Serial.printf("ERR @%lu %s\n", (unsigned long)requestId, reason);
  } else {
    Serial.printf("ERR %s\n", reason);
  }
}

void detachServoOutputs() {
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    if (joints[i].attached) {
      joints[i].servo->detach();
      joints[i].attached = false;
    }
  }
  servosArmed = false;
}

bool attachServoOutputs() {
  if (servosArmed) return true;

  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    Joint &joint = joints[i];
    joint.servo->setPeriodHertz(1000000UL / SERVO_FRAME_US);
    joint.servo->attach(joint.servoPin, SERVO_MIN_PULSE_US,
                        SERVO_MAX_PULSE_US);
    joint.attached = joint.servo->attached();
    if (!joint.attached) {
      detachServoOutputs();
      return false;
    }
    joint.servo->writeMicroseconds(
        pulseWidthForAngle(joint, joint.commandedAngleDeg));
  }

  servosArmed = true;
  return true;
}

void updateServoMotion(Joint &joint, float deltaSeconds) {
  const float error = joint.targetAngleDeg - joint.positionDeg;
  const float requestedAcceleration =
      SERVO_POSITION_GAIN * error -
      SERVO_VELOCITY_DAMPING * joint.velocityDegPerSec;
  const float acceleration =
      constrain(requestedAcceleration,
                -SERVO_MAX_ACCEL_DEG_PER_SEC_SQUARED,
                SERVO_MAX_ACCEL_DEG_PER_SEC_SQUARED);

  joint.velocityDegPerSec += acceleration * deltaSeconds;
  joint.velocityDegPerSec =
      constrain(joint.velocityDegPerSec, -SERVO_MAX_SPEED_DEG_PER_SEC,
                SERVO_MAX_SPEED_DEG_PER_SEC);

  const float nextPosition =
      joint.positionDeg + joint.velocityDegPerSec * deltaSeconds;
  if ((error > 0.0f && nextPosition >= joint.targetAngleDeg) ||
      (error < 0.0f && nextPosition <= joint.targetAngleDeg)) {
    joint.positionDeg = joint.targetAngleDeg;
    joint.velocityDegPerSec = 0.0f;
  } else {
    joint.positionDeg =
        constrain(nextPosition, static_cast<float>(joint.minAngleDeg),
                  static_cast<float>(joint.maxAngleDeg));
  }

  const int outputAngle = static_cast<int>(lroundf(joint.positionDeg));
  if (outputAngle != joint.commandedAngleDeg) {
    joint.commandedAngleDeg = outputAngle;
    joint.servo->writeMicroseconds(pulseWidthForAngle(joint, outputAngle));
  }
}

void controlledStop() {
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    joints[i].targetAngleDeg = static_cast<int>(lroundf(joints[i].positionDeg));
    joints[i].velocityDegPerSec = 0.0f;
  }
  motionPending = false;
  activeMotionRequestId = 0;
  activeMotionHasRequest = false;
}

void cancelPendingMotion(const char *reason) {
  if (motionPending) {
    sendError(activeMotionHasRequest ? activeMotionRequestId : 0, reason);
  }
  controlledStop();
}

bool parseJointToken(char *token, uint8_t &jointIndex, float &angle) {
  char *equals = strchr(token, '=');
  if (!equals) return false;
  *equals = '\0';

  if ((token[0] != 'J' && token[0] != 'j') || token[1] == '\0') return false;
  char *jointEnd = nullptr;
  const long jointNumber = strtol(token + 1, &jointEnd, 10);
  if (jointEnd == token + 1 || *jointEnd != '\0' || jointNumber < 1 ||
      jointNumber > JOINT_COUNT) {
    return false;
  }

  char *angleEnd = nullptr;
  const float parsedAngle = strtof(equals + 1, &angleEnd);
  if (angleEnd == equals + 1 || *angleEnd != '\0' || !isfinite(parsedAngle)) {
    return false;
  }

  jointIndex = static_cast<uint8_t>(jointNumber - 1);
  angle = parsedAngle;
  return true;
}

bool applyMotionCommand(const String &line, uint32_t requestId) {
  if (estopLatched) {
    sendError(requestId, "estop latched; send RESET first");
    return false;
  }
  if (!servosArmed) {
    sendError(requestId, "servos are disarmed; send ARM first");
    return false;
  }

  int proposed[JOINT_COUNT];
  bool changed[JOINT_COUNT] = {false, false, false, false, false};
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    proposed[i] = joints[i].targetAngleDeg;
  }

  String upper = line;
  upper.toUpperCase();
  if (upper.startsWith("MOVE ")) {
    char buffer[MAX_LINE_LENGTH];
    String payload = line.substring(5);
    payload.toCharArray(buffer, sizeof(buffer));
    char *token = strtok(buffer, " ,\t");
    uint8_t found = 0;
    while (token != nullptr) {
      uint8_t jointIndex = 0;
      float angle = 0.0f;
      if (!parseJointToken(token, jointIndex, angle)) {
        sendError(requestId, "invalid MOVE token; use MOVE J1=30 J5=135");
        return false;
      }
      if (changed[jointIndex]) {
        sendError(requestId, "duplicate joint");
        return false;
      }
      if (angle < joints[jointIndex].minAngleDeg ||
          angle > joints[jointIndex].maxAngleDeg) {
        sendError(requestId, "joint angle out of range");
        return false;
      }
      proposed[jointIndex] = static_cast<int>(lroundf(angle));
      changed[jointIndex] = true;
      ++found;
      token = strtok(nullptr, " ,\t");
    }
    if (found == 0) {
      sendError(requestId, "empty MOVE");
      return false;
    }
  } else {
    int jointNumber = 0;
    float angle = 0.0f;
    char extra = '\0';
    const int parsed =
        sscanf(line.c_str(), " J%d %f %c", &jointNumber, &angle, &extra);
    if (parsed != 2 || jointNumber < 1 || jointNumber > JOINT_COUNT ||
        !isfinite(angle)) {
      sendError(requestId, "invalid command; use J1 30 or MOVE J1=30 J5=135");
      return false;
    }
    const uint8_t index = static_cast<uint8_t>(jointNumber - 1);
    if (angle < joints[index].minAngleDeg || angle > joints[index].maxAngleDeg) {
      sendError(requestId, "joint angle out of range");
      return false;
    }
    proposed[index] = static_cast<int>(lroundf(angle));
    changed[index] = true;
  }

  if (motionPending) {
    sendError(activeMotionHasRequest ? activeMotionRequestId : 0,
              "superseded by newer target");
  }
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    if (!changed[i]) continue;
    if (i == JOINT_COUNT - 1) {
      setGripperTarget(proposed[i]);
    } else {
      joints[i].targetAngleDeg = proposed[i];
    }
  }
  motionPending = true;
  activeMotionRequestId = requestId;
  activeMotionHasRequest = requestId > 0;
  return true;
}

void handleLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  uint32_t requestId = 0;
  if (line.startsWith("@")) {
    const int separator = line.indexOf(' ');
    if (separator <= 1) {
      Serial.println("ERR malformed request envelope");
      return;
    }
    const String idText = line.substring(1, separator);
    char *idEnd = nullptr;
    const unsigned long parsedId = strtoul(idText.c_str(), &idEnd, 10);
    if (idEnd == idText.c_str() || *idEnd != '\0' || parsedId == 0 ||
        parsedId > 9999) {
      Serial.println("ERR invalid request ID");
      return;
    }
    requestId = static_cast<uint32_t>(parsedId);
    line = line.substring(separator + 1);
    line.trim();
  }

  String upper = line;
  upper.toUpperCase();

  if (upper == "STOP") {
    cancelPendingMotion("stopped by STOP");
    sendOk(requestId, "STOP");
    return;
  }
  if (upper == "ESTOP") {
    if (!estopLatched) {
      estopLatched = true;
      cancelPendingMotion("estop interrupted motion");
      detachServoOutputs();
      Serial.println("EVENT ESTOP SOFTWARE");
    }
    sendOk(requestId, "ESTOP");
    return;
  }
  if (upper == "ARM") {
    if (estopLatched) {
      sendError(requestId, "estop latched; send RESET first");
    } else if (!attachServoOutputs()) {
      sendError(requestId, "failed to attach servo outputs");
    } else {
      sendOk(requestId, "ARMED");
    }
    return;
  }
  if (upper == "DISARM") {
    cancelPendingMotion("disarmed");
    detachServoOutputs();
    sendOk(requestId, "DISARMED");
    return;
  }
  if (upper == "RESET") {
    estopLatched = false;
    sendOk(requestId, "RESET; send ARM before motion");
    return;
  }
  if (upper == "STATUS") {
    Serial.printf("STATUS @%lu ARMED=%u ESTOP=%u",
                  (unsigned long)requestId, servosArmed ? 1U : 0U,
                  estopLatched ? 1U : 0U);
    for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
      Serial.printf(" J%u=%d", (unsigned)(i + 1),
                    static_cast<int>(lroundf(joints[i].positionDeg)));
    }
    Serial.println();
    return;
  }
  if (estopLatched) {
    sendError(requestId, "estop latched; send RESET first");
    return;
  }

  applyMotionCommand(line, requestId);
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      if (lineLength > 0) {
        lineBuffer[lineLength] = '\0';
        handleLine(String(lineBuffer));
        lineLength = 0;
      }
    } else if (lineLength < MAX_LINE_LENGTH - 1) {
      lineBuffer[lineLength++] = c;
    } else {
      lineLength = 0;
      Serial.println("ERR line too long");
    }
  }
}

void updateMotion() {
  const unsigned long nowUs = micros();
  float deltaSeconds = (nowUs - lastMotionUpdateUs) / 1000000.0f;
  lastMotionUpdateUs = nowUs;
  deltaSeconds = constrain(deltaSeconds, 0.0f, MAX_MOTION_STEP_SECONDS);

  bool allAtTarget = servosArmed;
  if (servosArmed) {
    for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
      updateServoMotion(joints[i], deltaSeconds);
      if (fabsf(joints[i].targetAngleDeg - joints[i].positionDeg) > 0.5f ||
          fabsf(joints[i].velocityDegPerSec) > 1.0f) {
        allAtTarget = false;
      }
    }
  }

  if (motionPending && allAtTarget) {
    motionPending = false;
    sendOk(activeMotionHasRequest ? activeMotionRequestId : 0);
    activeMotionRequestId = 0;
    activeMotionHasRequest = false;
  }
}

} // namespace

void setup() {
  Serial.begin(SERIAL_BAUD_RATE);
  pinMode(GRIPPER_BUTTON_PIN, INPUT_PULLUP);
  lastMotionUpdateUs = micros();
  Serial.println("READY ESP32_SERVO_4 ASCII 115200 DISARMED");
}

void loop() {
  readSerialCommands();

  const int currentReading = digitalRead(GRIPPER_BUTTON_PIN);
  if (currentReading != buttonReading) {
    buttonReading = currentReading;
    lastButtonChangeMs = millis();
  }
  if (buttonReading != buttonState &&
      millis() - lastButtonChangeMs >= BUTTON_DEBOUNCE_MS) {
    buttonState = buttonReading;
    if (buttonState == LOW && joints[JOINT_COUNT - 1].attached) {
      Joint &gripper = joints[JOINT_COUNT - 1];
      if (motionPending) {
        sendError(activeMotionHasRequest ? activeMotionRequestId : 0,
                  "superseded by gripper button");
      }
      const int targetAngle = gripper.targetAngleDeg < 90
                                  ? JOINT5_MAX_ANGLE_DEG
                                  : JOINT5_MIN_ANGLE_DEG;
      setGripperTarget(targetAngle);
      motionPending = true;
      activeMotionRequestId = 0;
      activeMotionHasRequest = false;
    }
  }

  updateMotion();
  delay(LOOP_DELAY_MS);
}
