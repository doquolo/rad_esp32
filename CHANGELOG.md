# Changelog

## 0.5 – Corrected five-axis numbering

- J1 is now the rotating base / robot heading axis.
- J2, J3 and J4 are the first, second and third articulated arm joints.
- J5 remains the gripper servo.
- `BASE` is accepted only as an alias for J1; it is no longer an alias for J3.
- Dashboard now shows four rotary sliders (J1–J4), a J1 heading compass and a three-link J2–J4 side-view schematic, plus J5 gripper controls.
- Checkpoint captures all five axes as `MOVE J1=... J2=... J3=... J4=... J5=...`.
- ESP32 firmware now drives five servos on GPIO 13, 14, 25, 26 and 32; GPIO27 remains the optional E-stop loop input.
- STATUS reports J1 through J5.
- Example cycle, config, parser tests and README updated to the corrected mapping.
