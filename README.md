# ESP32 Servo Controller

The ESP32 accepts newline-terminated commands over its USB serial connection at
115200 baud. The firmware starts disarmed; send `ARM` before commanding motion.

Joint commands use logical degrees centered at zero:

```text
J1 30
J5 135
MOVE J1=30 J2=-20 J3=0 J4=45 J5=135
```

J1–J3 accept -90 to +90 degrees, J4 accepts -80 to +80 degrees, and gripper
J5 uses the standard 0–180 degree range (0 closed, 180 open). `MOVE` may
specify any subset of joints. An optional request ID (`@42 MOVE J1=30 J5=135`)
is included in the reply; motion commands are acknowledged after the target
is reached. J5 changes directly to its commanded position without the gradual
acceleration used for J1–J4.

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
