#pragma once

#include <stdint.h>

constexpr uint8_t JOINT_COUNT = 5;
constexpr uint32_t SERVO_FRAME_US = 20000UL;
constexpr float SERVO_MAX_SPEED_DEG_PER_SEC = 120.0f;
constexpr float SERVO_MAX_ACCEL_DEG_PER_SEC_SQUARED = 360.0f;
constexpr float SERVO_POSITION_GAIN = 64.0f;
constexpr float SERVO_VELOCITY_DAMPING = 16.0f;
constexpr float MAX_MOTION_STEP_SECONDS = 0.05f;
constexpr float MOTION_SPEED_OVERRIDE_BASE_MULTIPLIER = 5.0f;
constexpr uint8_t MIN_MOTION_SPEED_PERCENT = 10;
constexpr uint16_t DEFAULT_MOTION_SPEED_PERCENT = 20;
constexpr uint16_t MAX_MOTION_SPEED_PERCENT = 500;
constexpr uint8_t ARM_FIRST_JOINT_MOTION_SPEED_PERCENT = 20;
constexpr uint32_t SERIAL_BAUD_RATE = 115200;
constexpr uint32_t LOOP_DELAY_MS = 5;
constexpr int STARTUP_POSE_ANGLE_DEG = 0;
constexpr uint8_t MAX_LINE_LENGTH = 120;

constexpr int JOINT1_SERVO_PIN = 13;
constexpr int JOINT1_MIN_ANGLE_DEG = -90;
constexpr int JOINT1_MAX_ANGLE_DEG = 90;
constexpr int JOINT2_SERVO_PIN = 12;
constexpr int JOINT2_MIN_ANGLE_DEG = -90;
constexpr int JOINT2_MAX_ANGLE_DEG = 90;
constexpr int JOINT3_SERVO_PIN = 14;
constexpr int JOINT3_MIN_ANGLE_DEG = -90;
constexpr int JOINT3_MAX_ANGLE_DEG = 90;
constexpr int JOINT4_SERVO_PIN = 27;
constexpr int JOINT4_MIN_ANGLE_DEG = -90;
constexpr int JOINT4_MAX_ANGLE_DEG = 90;
constexpr int JOINT5_SERVO_PIN = 26;
constexpr int JOINT5_MIN_ANGLE_DEG = 0;
constexpr int JOINT5_MAX_ANGLE_DEG = 180;
// Angle offsets move the logical center and both motion limits by the same
// amount. For example, set J1 to -5 to center it at -5 degrees.
constexpr int SERVO_CENTER_ANGLE_OFFSET_DEG[JOINT_COUNT] = {0, 0, 0, 0, 0};
// Set these independently per joint to match each servo's pulse range.
constexpr int SERVO_MIN_PULSE_US[JOINT_COUNT] = {500, 500, 500, 500, 500};
constexpr int SERVO_MAX_PULSE_US[JOINT_COUNT] = {2500, 2500, 2500, 2500, 2500};

constexpr int GRIPPER_BUTTON_PIN = 32;
constexpr uint32_t BUTTON_DEBOUNCE_MS = 50;

// Set an entry to true to reverse that joint's physical servo direction.
constexpr bool SERVO_DIRECTION_INVERTED[JOINT_COUNT] = {
    false, false, false, true, false};
