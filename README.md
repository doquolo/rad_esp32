# ESP32 Servo Controller

The ESP32 accepts newline-terminated commands over its USB serial connection at
115200 baud. The firmware starts disarmed; send `ARM` before commanding motion.

Joint commands use logical degrees centered at zero:

```text
J1 30
J5 135
MOVE J1=30 J2=-20 J3=0 J4=45 J5=135
MOVE J1=30 J2=-20 SPEED=150
```

J1–J4 accept -90 to +90 degrees, and gripper
J5 uses the standard 0–180 degree range (0 closed, 180 open). `MOVE` may
specify any subset of joints. Optional `SPEED=n` applies a feedrate override to
the J1–J4 motion ramp (10–200%); 100% is five times the original default speed
and acceleration. Omitting it preserves the original default ramp. J5 changes
directly to its commanded position and is unaffected by the override. An
optional request ID (`@42 MOVE J1=30 J5=135`) is included in the reply; motion
commands are acknowledged after the target is reached. Increase the override
gradually and verify that the servos can follow the commanded motion under the
actual load.

After a fresh `ARM`, the first J1–J4 motion command is capped at 20% override.
Attaching PWM itself immediately applies the last firmware setpoint; because
there is no physical position feedback, make sure the arm is clear and near
that stored pose before arming.

Other commands:

```text
ARM
DISARM
STOP
STATUS
ESTOP
RESET
```

The gripper button on GPIO 32 still toggles J5 between open and closed.

`ESTOP` is a software latch that stops motion and detaches servo PWM; it does
not cut servo power and is not safety-rated. Use an independent, properly rated
hardware emergency-stop circuit to remove servo power.

Servo direction can be inverted independently for each joint by setting the
corresponding entry in `SERVO_DIRECTION_INVERTED` in `src/config.hpp` to
`true`. This changes the physical output direction without changing command
angles or reported positions.

Servo angle and pulse calibration are configured per joint in `src/config.hpp`;
array order is J1 through J5. Set an entry in `SERVO_CENTER_ANGLE_OFFSET_DEG`
to shift that joint's logical center and its motion limits together. For
example, setting J1 to `-5` makes `-5` degrees its center and shifts its
default motion range from -90..90 to -95..85 degrees.

`SERVO_MIN_PULSE_US` and `SERVO_MAX_PULSE_US` tune the pulse range
independently. Defaults preserve the original 500–2400 µs range; the pulse at
the configured angle center is automatically the range midpoint (1450 µs by
default). For a servo that uses 500–2500 µs, set its minimum and maximum
entries to `500` and `2500`; the center pulse will be 1500 µs. Verify the
servo's safe pulse limits before powering it. Changes take effect after
rebuilding and uploading the firmware.
