#pragma once

#include <stdint.h>

namespace servo_drive {

void begin();
bool attachOutputs();
void detachOutputs();
bool isArmed();
bool isAttached(uint8_t jointIndex);

int minAngle(uint8_t jointIndex);
int maxAngle(uint8_t jointIndex);
int targetAngle(uint8_t jointIndex);
float positionAngle(uint8_t jointIndex);

void setTarget(uint8_t jointIndex, int angle);
void setGripperTarget(int angle);
void setSpeedPercent(uint8_t percent);
void controlledStop();
void update();
bool allAtTarget();

} // namespace servo_drive
