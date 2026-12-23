# RAD Arm Web Joystick

Flask web app that turns a smartphone's accelerometer into an IK joystick for
the ESP32 robot arm. It reuses the project's `invkin.py`, `common.py`,
`comm.py` and `config.json`, so URDF geometry, servo signs/offsets, J1
calibration and tool offset all match the desktop dashboard.

## Run

```bash
# from the project root, using the venv
./venv/bin/python webapp/app.py            # http://0.0.0.0:80 (needs root / CAP_NET_BIND_SERVICE)
PORT=8080 ./venv/bin/python webapp/app.py  # non-privileged port
```

Then open `http://<robot-ip>/` on the phone (same Wi-Fi) and on a desktop.

### Passive / simulated run (no hardware)

`config.json` has `"dry_run": true` to exercise the whole pipeline without a
serial link. With dry-run on, the "Connect"/"Arm" buttons simulate the robot and
the telemetry updates from the IK solver.

### Motion sensors need a secure context

Many mobile browsers (iOS Safari, recent Chrome) only deliver motion/orientation
events on **HTTPS** or `localhost`. If you see "Motion permission denied" or
"HTTPS required for motion", you are almost certainly on plain `http://`.

Serve TLS with a self-signed certificate:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout webapp/key.pem -out webapp/cert.pem \
  -subj "/CN=rad-arm.local"
SSL_CERT=webapp/cert.pem SSL_KEY=webapp/key.pem ./venv/bin/python webapp/app.py
```

Open the `https://` URL on the phone, accept the certificate warning, tap
**Enable motion sensor** (the iOS prompt appears), then hold the phone flat and
tap **Center / calibrate**. The joystick also works by dragging the on-screen
pad (desktop fallback).

iOS troubleshooting:
- The permission request must be triggered by a tap — the button is shown for
  that reason. Do not call the API from page load.
- If access was denied once, enable **Settings › Safari › Motion & Orientation
  Access** (or reset the site's permissions), reload, and tap the button again.
- The permission prompt only appears on `https://` (or `localhost`). Over LAN
  `http://192.168.x.x` iOS silently denies motion sensors.

### Sensor mapping

**Teaching mode (default).** The phone's orientation drives the arm's pose
(gyro-fused `deviceorientation`, drift-free):

- Tilt **forward / back** → tool forward / back (robot X)
- Tilt **left / right** → tool left / right (robot Y)
- **Twist** the phone → tool up / down (robot Z)

**Velocity mode.** The same three axes are interpreted as speeds instead of
positions.

Each axis has an invert checkbox — use them if a direction feels reversed.

## Teaching hand mode (default)

This is position control: the arm's tool point mirrors the phone's tilt.

1. Hold the phone in a comfortable neutral pose and tap **Home**. That captures
   the phone's current orientation and the robot's current TCP as the neutral
   reference.
2. Tilt forward/back → forward/back, tilt left/right → left/right, twist →
   up/down. The tool moves to `home + offset` (offset scaled by **Sensitivity**).
   Return the phone to neutral and the arm returns home.
3. Arm the servos and press **Enable control**.

While teaching mode is active, the **Teaching hand** panel is highlighted at the
top of the controls with the two tuning knobs:

- **Sensitivity** (10–250 mm, default 80) — how far the tool moves at full tilt.
- **Moving speed** (20–600 mm/s) — caps how fast the arm chases the target so it
  moves smoothly instead of snapping.

Because the mapping is orientation-based it is drift-free: hold a tilt and the
tool holds its pose. Targets beyond the arm's workspace are clamped to its
reachable sphere.

The **Mode** selector switches to **Joystick (velocity)** where the same axes
command a speed instead of a position.

## How it works

- `POST /api/joystick` stores the latest `{x, y, z}` (normalized `-1..1`,
  forward / left / up). The phone uploads at ~40 Hz.
- A background thread (`CONTROL_HZ = 50`) turns that vector into a Cartesian
  target, solves IK, and streams `MOVE J1=.. SPEED=..` to the ESP32. In pose
  mode the target is `home + vector * pose_range_mm` (clamped to reach, rate
  limited by **Moving speed**); in velocity mode the target advances by
  `speed_mm_s * dt`.
- HTTP requests never block on IK or serial I/O.
- `GET /api/status` returns servo angles, TCP mm, link/arm state and loop rate.

## Controls mapping

- **Teach (pose):** tilt forward/back → X, tilt left/right → Y, twist → Z, as
  absolute offsets from the homed pose.
- **Joystick (velocity):** the same axes command speed instead of position.
- On-screen **Up / Down** buttons nudge Z in both modes.
- Directions can be flipped with the invert checkboxes; tap **Home** after
  changing hold orientation.

## Safety

- Control starts **disabled**; enable it explicitly. Deadzone + joint-step
  limit prevent jumps and IK is always solved against the previous pose.
- The **EMERGENCY STOP** button sends `ESTOP` over UART and unlatches host-side
  motion. It is **not** a replacement for the physical E-stop circuit.
- Arm firmware must be `ARM`ed before motions are sent; `RESET` clears the
  logged E-stop latch, then arm again.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| POST | `/api/joystick` | `{x, y, z}` joystick sample |
| GET | `/api/status` | Robot state + serial ports |
| POST | `/api/enable` | `{enabled}` run/pause the control loop |
| POST | `/api/mode` | `{mode}` `"pose"` (teach) or `"velocity"` (joystick) |
| POST | `/api/home` | capture current TCP as the teaching-mode neutral |
| POST | `/api/tuning` | `{speed_mm_s, deadzone, pose_range_mm, follow_speed_mm_s}` |
| POST | `/api/connect` | `{port, baud}` open UART |
| POST | `/api/disconnect` | close UART |
| POST | `/api/arm` | send `ARM` |
| POST | `/api/estop` | send `ESTOP` and latch |
| POST | `/api/reset` | send `RESET` and clear latch |
