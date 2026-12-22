#include "servoDrive.hpp"

#include <Arduino.h>
#include <ESP32Servo.h>
#include <math.h>

#include "config.hpp"

namespace servo_drive {
namespace {

struct JointConfig {
  uint8_t servoPin;
  int minAngleDeg;
  int maxAngleDeg;
  int centerAngleDeg;
  bool invertDirection;
};

struct JointState {
  Servo servo;
  bool attached;
  int targetAngleDeg;
  float positionDeg;
  float velocityDegPerSec;
  int commandedAngleDeg;
};

const JointConfig jointConfigs[JOINT_COUNT] = {
    {JOINT1_SERVO_PIN, JOINT1_MIN_ANGLE_DEG, JOINT1_MAX_ANGLE_DEG, 0,
     SERVO_DIRECTION_INVERTED[0]},
    {JOINT2_SERVO_PIN, JOINT2_MIN_ANGLE_DEG, JOINT2_MAX_ANGLE_DEG, 0,
     SERVO_DIRECTION_INVERTED[1]},
    {JOINT3_SERVO_PIN, JOINT3_MIN_ANGLE_DEG, JOINT3_MAX_ANGLE_DEG, 0,
     SERVO_DIRECTION_INVERTED[2]},
    {JOINT4_SERVO_PIN, JOINT4_MIN_ANGLE_DEG, JOINT4_MAX_ANGLE_DEG, 0,
     SERVO_DIRECTION_INVERTED[3]},
    {JOINT5_SERVO_PIN, JOINT5_MIN_ANGLE_DEG, JOINT5_MAX_ANGLE_DEG, 90,
     SERVO_DIRECTION_INVERTED[4]},
};

JointState joints[JOINT_COUNT] = {
    {{}, false, STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[0],
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[0], 0.0f,
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[0]},
    {{}, false, STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[1],
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[1], 0.0f,
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[1]},
    {{}, false, STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[2],
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[2], 0.0f,
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[2]},
    {{}, false, STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[3],
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[3], 0.0f,
     STARTUP_POSE_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[3]},
    {{}, false, JOINT5_MIN_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[4],
     JOINT5_MIN_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[4], 0.0f,
     JOINT5_MIN_ANGLE_DEG + SERVO_CENTER_ANGLE_OFFSET_DEG[4]},
};

bool servosArmed = false;
uint16_t motionSpeedPercent = DEFAULT_MOTION_SPEED_PERCENT;
unsigned long lastMotionUpdateUs = 0;

int minAngleForJoint(uint8_t jointIndex) {
  return jointConfigs[jointIndex].minAngleDeg +
         SERVO_CENTER_ANGLE_OFFSET_DEG[jointIndex];
}

int maxAngleForJoint(uint8_t jointIndex) {
  return jointConfigs[jointIndex].maxAngleDeg +
         SERVO_CENTER_ANGLE_OFFSET_DEG[jointIndex];
}

int pulseWidthForAngle(uint8_t jointIndex, int logicalAngle) {
  const JointConfig &config = jointConfigs[jointIndex];
  const int direction = config.invertDirection ? -1 : 1;
  const int logicalCenter =
      config.centerAngleDeg + SERVO_CENTER_ANGLE_OFFSET_DEG[jointIndex];
  const int physicalAngle =
      90 + direction * (logicalAngle - logicalCenter);
  return map(physicalAngle, 0, 180, SERVO_MIN_PULSE_US[jointIndex],
             SERVO_MAX_PULSE_US[jointIndex]);
}

void updateJointMotion(uint8_t jointIndex, float deltaSeconds) {
  JointState &joint = joints[jointIndex];
  const float error = joint.targetAngleDeg - joint.positionDeg;
  const float speedScale =
      MOTION_SPEED_OVERRIDE_BASE_MULTIPLIER * motionSpeedPercent / 100.0f;
  const float accelerationScale = speedScale * speedScale;
  const float requestedAcceleration =
      SERVO_POSITION_GAIN * accelerationScale * error -
      SERVO_VELOCITY_DAMPING * speedScale * joint.velocityDegPerSec;
  const float maxAcceleration =
      SERVO_MAX_ACCEL_DEG_PER_SEC_SQUARED * accelerationScale;
  const float acceleration =
      constrain(requestedAcceleration,
                -maxAcceleration, maxAcceleration);

  joint.velocityDegPerSec += acceleration * deltaSeconds;
  const float maxSpeed = SERVO_MAX_SPEED_DEG_PER_SEC * speedScale;
  joint.velocityDegPerSec =
      constrain(joint.velocityDegPerSec, -maxSpeed, maxSpeed);

  const float nextPosition =
      joint.positionDeg + joint.velocityDegPerSec * deltaSeconds;
  if ((error > 0.0f && nextPosition >= joint.targetAngleDeg) ||
      (error < 0.0f && nextPosition <= joint.targetAngleDeg)) {
    joint.positionDeg = joint.targetAngleDeg;
    joint.velocityDegPerSec = 0.0f;
  } else {
    joint.positionDeg =
        constrain(nextPosition, static_cast<float>(minAngleForJoint(jointIndex)),
                  static_cast<float>(maxAngleForJoint(jointIndex)));
  }

  const int outputAngle = static_cast<int>(lroundf(joint.positionDeg));
  if (outputAngle != joint.commandedAngleDeg) {
    joint.commandedAngleDeg = outputAngle;
    joint.servo.writeMicroseconds(pulseWidthForAngle(jointIndex, outputAngle));
  }
}

} // namespace

void begin() { lastMotionUpdateUs = micros(); }

bool attachOutputs() {
  if (servosArmed) return true;

  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    JointState &joint = joints[i];
    joint.servo.setPeriodHertz(1000000UL / SERVO_FRAME_US);
    joint.servo.attach(jointConfigs[i].servoPin, SERVO_MIN_PULSE_US[i],
                       SERVO_MAX_PULSE_US[i]);
    joint.attached = joint.servo.attached();
    if (!joint.attached) {
      detachOutputs();
      return false;
    }
    joint.servo.writeMicroseconds(
        pulseWidthForAngle(i, joint.commandedAngleDeg));
  }

  servosArmed = true;
  return true;
}

void detachOutputs() {
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    if (joints[i].attached) {
      joints[i].servo.detach();
      joints[i].attached = false;
    }
  }
  servosArmed = false;
}

bool isArmed() { return servosArmed; }

bool isAttached(uint8_t jointIndex) { return joints[jointIndex].attached; }

int minAngle(uint8_t jointIndex) {
  return minAngleForJoint(jointIndex);
}

int maxAngle(uint8_t jointIndex) {
  return maxAngleForJoint(jointIndex);
}

int targetAngle(uint8_t jointIndex) {
  return joints[jointIndex].targetAngleDeg;
}

float positionAngle(uint8_t jointIndex) {
  return joints[jointIndex].positionDeg;
}

void setTarget(uint8_t jointIndex, int angle) {
  joints[jointIndex].targetAngleDeg = angle;
}

void setGripperTarget(int angle) {
  const uint8_t gripperIndex = JOINT_COUNT - 1;
  JointState &gripper = joints[gripperIndex];
  gripper.targetAngleDeg = angle;
  gripper.positionDeg = angle;
  gripper.velocityDegPerSec = 0.0f;
  gripper.commandedAngleDeg = angle;
  if (gripper.attached) {
    gripper.servo.writeMicroseconds(
        pulseWidthForAngle(gripperIndex, angle));
  }
}

void setSpeedPercent(uint8_t percent) {
  if (percent >= MIN_MOTION_SPEED_PERCENT &&
      percent <= MAX_MOTION_SPEED_PERCENT) {
    motionSpeedPercent = percent;
  }
}

void controlledStop() {
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    joints[i].targetAngleDeg =
        static_cast<int>(lroundf(joints[i].positionDeg));
    joints[i].velocityDegPerSec = 0.0f;
  }
}

void update() {
  const unsigned long nowUs = micros();
  float deltaSeconds = (nowUs - lastMotionUpdateUs) / 1000000.0f;
  lastMotionUpdateUs = nowUs;
  deltaSeconds = constrain(deltaSeconds, 0.0f, MAX_MOTION_STEP_SECONDS);

  if (servosArmed) {
    for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
      updateJointMotion(i, deltaSeconds);
    }
  }
}

bool allAtTarget() {
  if (!servosArmed) return false;
  for (uint8_t i = 0; i < JOINT_COUNT; ++i) {
    if (fabsf(joints[i].targetAngleDeg - joints[i].positionDeg) > 0.5f ||
        fabsf(joints[i].velocityDegPerSec) > 1.0f) {
      return false;
    }
  }
  return true;
}

} // namespace servo_drive
