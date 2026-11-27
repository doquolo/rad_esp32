#include <Arduino.h>
#include <ESP32Servo.h>

#define POT_COUNT 4
#define SERVO_FRAME_US 20000UL
#define FILTER_ALPHA 0.2f
#define SERIAL_BAUD_RATE 115200
#define LOOP_DELAY_MS 10

#define POT1_PIN 36
#define POT1_ADC_AT_ZERO_DEGREES 3250
#define POT1_ADC_AT_180_DEGREES 500
#define POT1_REVERSED 1
#define POT1_SERVO_PIN 13
#define POT1_SERVO_MIN_PULSE_US 500
#define POT1_SERVO_MAX_PULSE_US 2400
#define JOINT1_MIN_ANGLE_DEG 0
#define JOINT1_MAX_ANGLE_DEG 180

#define POT2_PIN 39
#define POT2_ADC_AT_ZERO_DEGREES 3100
#define POT2_ADC_AT_180_DEGREES 400
#define POT2_REVERSED 0
#define POT2_SERVO_PIN 12
#define POT2_SERVO_MIN_PULSE_US 500
#define POT2_SERVO_MAX_PULSE_US 2400
#define JOINT2_MIN_ANGLE_DEG 0
#define JOINT2_MAX_ANGLE_DEG 180

#define POT3_PIN 34
#define POT3_ADC_AT_ZERO_DEGREES 3160
#define POT3_ADC_AT_180_DEGREES 400
#define POT3_REVERSED 0
#define POT3_SERVO_PIN 14
#define POT3_SERVO_MIN_PULSE_US 500
#define POT3_SERVO_MAX_PULSE_US 2400
#define JOINT3_MIN_ANGLE_DEG 0
#define JOINT3_MAX_ANGLE_DEG 180

#define POT4_PIN 35
#define POT4_ADC_AT_ZERO_DEGREES 3180
#define POT4_ADC_AT_180_DEGREES 450
#define POT4_REVERSED 1
#define POT4_SERVO_PIN 27
#define POT4_SERVO_MIN_PULSE_US 500
#define POT4_SERVO_MAX_PULSE_US 2400
#define JOINT4_MIN_ANGLE_DEG 10
#define JOINT4_MAX_ANGLE_DEG 140  

#define GRIPPER_SERVO_PIN 26
#define GRIPPER_BUTTON_PIN 32
#define GRIPPER_SERVO_MIN_PULSE_US 500
#define GRIPPER_SERVO_MAX_PULSE_US 2400
#define BUTTON_DEBOUNCE_MS 50

namespace {

struct Joint {
  uint8_t potPin;
  uint8_t servoPin;
  int adcAtZeroDegrees;
  int adcAt180Degrees;
  bool reversed;
  int minAngleDeg;
  int maxAngleDeg;
  int minPulseUs;
  int maxPulseUs;
  Servo *servo;
  bool attached;
  float filteredAdc;
};

Servo servo1;
Servo servo2;
Servo servo3;
Servo servo4;
Servo gripperServo;
bool gripperAttached = false;
bool gripperIsOpen = false;
int buttonReading = HIGH;
int buttonState = HIGH;
unsigned long lastButtonChangeMs = 0;

Joint joints[POT_COUNT] = {
    {POT1_PIN, POT1_SERVO_PIN, POT1_ADC_AT_ZERO_DEGREES,
     POT1_ADC_AT_180_DEGREES, POT1_REVERSED, JOINT1_MIN_ANGLE_DEG,
     JOINT1_MAX_ANGLE_DEG, POT1_SERVO_MIN_PULSE_US,
     POT1_SERVO_MAX_PULSE_US, &servo1, false, 0.0f},
    {POT2_PIN, POT2_SERVO_PIN, POT2_ADC_AT_ZERO_DEGREES,
     POT2_ADC_AT_180_DEGREES, POT2_REVERSED, JOINT2_MIN_ANGLE_DEG,
     JOINT2_MAX_ANGLE_DEG, POT2_SERVO_MIN_PULSE_US,
     POT2_SERVO_MAX_PULSE_US, &servo2, false, 0.0f},
    {POT3_PIN, POT3_SERVO_PIN, POT3_ADC_AT_ZERO_DEGREES,
     POT3_ADC_AT_180_DEGREES, POT3_REVERSED, JOINT3_MIN_ANGLE_DEG,
     JOINT3_MAX_ANGLE_DEG, POT3_SERVO_MIN_PULSE_US,
     POT3_SERVO_MAX_PULSE_US, &servo3, false, 0.0f},
    {POT4_PIN, POT4_SERVO_PIN, POT4_ADC_AT_ZERO_DEGREES,
     POT4_ADC_AT_180_DEGREES, POT4_REVERSED, JOINT4_MIN_ANGLE_DEG,
     JOINT4_MAX_ANGLE_DEG, POT4_SERVO_MIN_PULSE_US,
     POT4_SERVO_MAX_PULSE_US, &servo4, false, 0.0f},
};

int angleFromAdc(const Joint &joint, int adcValue) {
  const int adcLow = min(joint.adcAtZeroDegrees, joint.adcAt180Degrees);
  const int adcHigh = max(joint.adcAtZeroDegrees, joint.adcAt180Degrees);
  const int boundedAdc = constrain(adcValue, adcLow, adcHigh);
  const int angle = map(boundedAdc, joint.adcAtZeroDegrees,
                        joint.adcAt180Degrees, 0, 180);
  const int directedAngle = joint.reversed ? 180 - angle : angle;
  return constrain(directedAngle, joint.minAngleDeg, joint.maxAngleDeg);
}

int pulseWidthForAngle(const Joint &joint, int angle) {
  return map(angle, 0, 180, joint.minPulseUs, joint.maxPulseUs);
}

} // namespace

void setup() {
  Serial.begin(SERIAL_BAUD_RATE);

  pinMode(GRIPPER_BUTTON_PIN, INPUT_PULLUP);
  gripperServo.setPeriodHertz(1000000UL / SERVO_FRAME_US);
  gripperAttached = gripperServo.attach(
                        GRIPPER_SERVO_PIN, GRIPPER_SERVO_MIN_PULSE_US,
                        GRIPPER_SERVO_MAX_PULSE_US) >= 0;
  if (gripperAttached) {
    gripperServo.write(0);
  } else {
    Serial.printf("Failed to attach gripper servo on GPIO %u\n",
                  GRIPPER_SERVO_PIN);
  }

  for (Joint &joint : joints) {
    joint.filteredAdc = analogRead(joint.potPin);
    joint.servo->setPeriodHertz(1000000UL / SERVO_FRAME_US);
    joint.attached =
        joint.servo->attach(joint.servoPin, joint.minPulseUs, joint.maxPulseUs) >= 0;
    if (!joint.attached) {
      Serial.printf("Failed to attach servo on GPIO %u\n", joint.servoPin);
      continue;
    }

    const int angle = angleFromAdc(joint, static_cast<int>(joint.filteredAdc));
    joint.servo->writeMicroseconds(pulseWidthForAngle(joint, angle));
  }
}

void loop() {
  const int currentReading = digitalRead(GRIPPER_BUTTON_PIN);
  if (currentReading != buttonReading) {
    buttonReading = currentReading;
    lastButtonChangeMs = millis();
  }

  if (buttonReading != buttonState &&
      millis() - lastButtonChangeMs >= BUTTON_DEBOUNCE_MS) {
    buttonState = buttonReading;
    if (buttonState == LOW && gripperAttached) {
      gripperIsOpen = !gripperIsOpen;
      gripperServo.write(gripperIsOpen ? 180 : 0);
    }
  }

  for (uint8_t i = 0; i < POT_COUNT; ++i) {
    Joint &joint = joints[i];
    if (!joint.attached) {
      continue;
    }

    const int rawAdc = analogRead(joint.potPin);
    joint.filteredAdc += FILTER_ALPHA * (rawAdc - joint.filteredAdc);

    const int angle =
        angleFromAdc(joint, static_cast<int>(joint.filteredAdc + 0.5f));
    const int highTimeUs = pulseWidthForAngle(joint, angle);
    const int lowTimeUs = SERVO_FRAME_US - highTimeUs;
    joint.servo->writeMicroseconds(highTimeUs);

    Serial.printf("joint%u: adc=%d filtered=%.1f angle=%d high=%dus low=%dus\n",
                  i + 1, rawAdc, joint.filteredAdc, angle, highTimeUs,
                  lowTimeUs);
  }

  delay(LOOP_DELAY_MS);
}
