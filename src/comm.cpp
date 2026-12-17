#include "comm.hpp"

#include <Arduino.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.hpp"
#include "servoDrive.hpp"

namespace comm {
namespace {

bool estopLatched = false;
bool motionPending = false;
bool firstJointMotionAfterArm = false;
bool activeMotionHasRequest = false;
uint32_t activeMotionRequestId = 0;
char lineBuffer[MAX_LINE_LENGTH];
uint8_t lineLength = 0;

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

void controlledStop() {
  servo_drive::controlledStop();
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

bool isSpeedToken(const char *token) {
  const char key[] = "SPEED";
  for (uint8_t i = 0; i < sizeof(key) - 1; ++i) {
    char c = token[i];
    if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    if (c != key[i]) return false;
  }
  return token[sizeof(key) - 1] == '=';
}

bool parseSpeedToken(const char *token, uint8_t &speedPercent) {
  const char *equals = strchr(token, '=');
  if (!equals) return false;
  const char *speedText = equals + 1;
  if (*speedText == '\0') return false;
  for (const char *digit = speedText; *digit != '\0'; ++digit) {
    if (*digit < '0' || *digit > '9') return false;
  }
  char *speedEnd = nullptr;
  const long parsedSpeed = strtol(speedText, &speedEnd, 10);
  if (*speedEnd != '\0' ||
      parsedSpeed < MIN_MOTION_SPEED_PERCENT ||
      parsedSpeed > MAX_MOTION_SPEED_PERCENT) {
    return false;
  }
  speedPercent = static_cast<uint8_t>(parsedSpeed);
  return true;
}

bool applyMotionCommand(const String &line, uint32_t requestId) {
  if (estopLatched) {
    sendError(requestId, "estop latched; send RESET first");
    return false;
  }
  if (!servo_drive::isArmed()) {
    sendError(requestId, "servos are disarmed; send ARM first");
    return false;
  }

  int proposed[JOINT_COUNT];
  bool changed[JOINT_COUNT] = {false, false, false, false, false};
  uint8_t speedPercent = DEFAULT_MOTION_SPEED_PERCENT;
  bool speedSpecified = false;
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    proposed[i] = servo_drive::targetAngle(i);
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
      if (isSpeedToken(token)) {
        if (speedSpecified || !parseSpeedToken(token, speedPercent)) {
          sendError(requestId, "SPEED must be specified once and be 10..200");
          return false;
        }
        speedSpecified = true;
        token = strtok(nullptr, " ,\t");
        continue;
      }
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
      if (angle < servo_drive::minAngle(jointIndex) ||
          angle > servo_drive::maxAngle(jointIndex)) {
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
    if (angle < servo_drive::minAngle(index) ||
        angle > servo_drive::maxAngle(index)) {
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
  bool changesArmJoint = false;
  for (uint8_t i = 0; i < JOINT_COUNT - 1; ++i) {
    changesArmJoint = changesArmJoint || changed[i];
  }
  if (firstJointMotionAfterArm && changesArmJoint) {
    if (speedPercent > ARM_FIRST_JOINT_MOTION_SPEED_PERCENT) {
      speedPercent = ARM_FIRST_JOINT_MOTION_SPEED_PERCENT;
    }
    firstJointMotionAfterArm = false;
  }
  servo_drive::setSpeedPercent(speedPercent);
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    if (!changed[i]) continue;
    if (i == JOINT_COUNT - 1) {
      servo_drive::setGripperTarget(proposed[i]);
    } else {
      servo_drive::setTarget(i, proposed[i]);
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
      servo_drive::detachOutputs();
      Serial.println("EVENT ESTOP SOFTWARE");
    }
    sendOk(requestId, "ESTOP");
    return;
  }
  if (upper == "ARM") {
    if (estopLatched) {
      sendError(requestId, "estop latched; send RESET first");
    } else {
      const bool wasArmed = servo_drive::isArmed();
      if (!servo_drive::attachOutputs()) {
        sendError(requestId, "failed to attach servo outputs");
      } else {
        if (!wasArmed) firstJointMotionAfterArm = true;
        sendOk(requestId, "ARMED");
      }
    }
    return;
  }
  if (upper == "DISARM") {
    cancelPendingMotion("disarmed");
    servo_drive::detachOutputs();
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
                  (unsigned long)requestId, servo_drive::isArmed() ? 1U : 0U,
                  estopLatched ? 1U : 0U);
    for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
      Serial.printf(" J%u=%d", (unsigned)(i + 1),
                    static_cast<int>(lroundf(servo_drive::positionAngle(i))));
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

} // namespace

void begin() {
  Serial.begin(SERIAL_BAUD_RATE);
  Serial.println("READY ESP32_SERVO_4 ASCII 115200 DISARMED");
}

void update() {
  readSerialCommands();
  servo_drive::update();

  if (motionPending && servo_drive::allAtTarget()) {
    motionPending = false;
    sendOk(activeMotionHasRequest ? activeMotionRequestId : 0);
    activeMotionRequestId = 0;
    activeMotionHasRequest = false;
  }
}

void handleGripperButtonPress() {
  const uint8_t gripperIndex = JOINT_COUNT - 1;
  if (!servo_drive::isAttached(gripperIndex)) return;

  if (motionPending) {
    sendError(activeMotionHasRequest ? activeMotionRequestId : 0,
              "superseded by gripper button");
  }
  const int targetAngle = servo_drive::targetAngle(gripperIndex) < 90
                              ? servo_drive::maxAngle(gripperIndex)
                              : servo_drive::minAngle(gripperIndex);
  servo_drive::setGripperTarget(targetAngle);
  motionPending = true;
  activeMotionRequestId = 0;
  activeMotionHasRequest = false;
}

} // namespace comm
