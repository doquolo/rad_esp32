#include <Arduino.h>

#include "comm.hpp"
#include "config.hpp"
#include "servoDrive.hpp"

namespace {

int buttonReading = HIGH;
int buttonState = HIGH;
unsigned long lastButtonChangeMs = 0;

} // namespace

void setup() {
  servo_drive::begin();
  pinMode(GRIPPER_BUTTON_PIN, INPUT_PULLUP);
  comm::begin();
}

void loop() {
  comm::update();

  const int currentReading = digitalRead(GRIPPER_BUTTON_PIN);
  if (currentReading != buttonReading) {
    buttonReading = currentReading;
    lastButtonChangeMs = millis();
  }
  if (buttonReading != buttonState &&
      millis() - lastButtonChangeMs >= BUTTON_DEBOUNCE_MS) {
    buttonState = buttonReading;
    if (buttonState == LOW) {
      comm::handleGripperButtonPress();
    }
  }

  delay(LOOP_DELAY_MS);
}
