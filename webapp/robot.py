"""Robot controller for the web joystick.

Bridges the smartphone accelerometer joystick to the ESP32 arm:

* Loads the IK geometry + calibration from the shared ``config.json``.
* Runs a fast control loop (``CONTROL_HZ``) that turns the latest joystick
  vector into small Cartesian end-effector steps, solves IK and streams
  ``MOVE`` commands to the ESP32 over UART.

The loop lives in its own thread so HTTP requests only stash the newest
joystick sample and never block on IK or serial I/O.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
import sys

# The shared modules (common.py, invkin.py, comm.py) live one level up.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402
    CONFIG_PATH,
    DEFAULT_MAX_DEG,
    DEFAULT_MIN_DEG,
    MAX_MOTION_SPEED_PERCENT,
    MIN_MOTION_SPEED_PERCENT,
    parse_status_angles,
)
from invkin import (  # noqa: E402
    ArmIK,
    default_geometry,
    j1_ik_to_servo_degrees,
    j1_servo_to_ik_degrees,
    parse_urdf_geometry,
    validate_j1_calibration,
)

try:  # pyserial / SerialLink are optional so the UI still runs in simulation.
    from comm import SerialLink, list_ports  # noqa: E402
except Exception:  # pragma: no cover - only when pyserial is missing
    SerialLink = None
    list_ports = None


# Control-loop tuning -------------------------------------------------------
CONTROL_HZ = 50.0            # IK/serial update rate
SPEED_MM_PER_S = 120.0       # default end-effector speed at full deflection
SPEED_MIN_MM_PER_S = 20.0
SPEED_MAX_MM_PER_S = 400.0
DEADZONE = 0.12              # fraction of full deflection ignored near center
JOYSTICK_TIMEOUT_S = 0.6     # drop to zero if phone stops sending
POSE_RANGE_MM = 80.0         # teaching mode: full-deflection Cartesian offset
POSE_RANGE_MIN_MM = 10.0
POSE_RANGE_MAX_MM = 250.0
POSE_DEADZONE = 0.03         # ignore tiny normalized offsets
FOLLOW_SPEED_MM_S = 150.0    # teaching mode: how fast the TCP chases the target
FOLLOW_SPEED_MIN_MM_S = 20.0
FOLLOW_SPEED_MAX_MM_S = 600.0
MAX_JOINT_STEP_DEG = 20.0    # refuse a single tick that would swing a joint more
DEFAULT_SPEED_PERCENT = 200  # firmware feedrate override
DEFAULT_BAUD = 115200
BUNDLED_URDF = ROOT / "urdf_radv1" / "rad_v1" / "urdf" / "rad_v1.urdf"


def _shape(magnitude: float, deadzone: float) -> float:
    """Remap deflection past the deadzone to a smooth 0..1 speed factor."""
    if magnitude <= deadzone:
        return 0.0
    return min(1.0, (magnitude - deadzone) / max(1e-6, 1.0 - deadzone))


class RobotController:
    """Owns the IK state, the serial link and the background control loop."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.events: deque[str] = deque(maxlen=200)

        # --- loaded configuration
        self.min_deg = DEFAULT_MIN_DEG
        self.max_deg = DEFAULT_MAX_DEG
        self.ik_signs = [1.0, 1.0, 1.0, 1.0]
        self.ik_offs = [0.0, 0.0, 0.0, 0.0]
        self.j1_calibration = None
        self.tool = [0.0, 0.0, 0.0]
        self.level_deg = 0.0
        self.trim_deg = 0.0
        self.speed_percent = DEFAULT_SPEED_PERCENT
        self.baud = DEFAULT_BAUD
        self.dry_run = False
        self.urdf_path = ""
        self._load_config()

        # --- kinematic state
        self.geom = self._load_geometry()
        self.ik = ArmIK(self.geom)
        self.ik.set_tool(*self.tool)
        self.ik.level = math.radians(self.level_deg)
        self.ik.trim = math.radians(self.trim_deg)
        self._update_limits()
        self.servo = [0.0, 0.0, 0.0, 0.0]
        self.q = self._servo_to_q(self.servo)
        # Start from a comfortable interior pose so teaching mode has room to move
        # around home in every direction (real hardware syncs from STATUS instead).
        q0, _ = self.ik.solve((0.120, 0.0, 0.120), list(self.q))
        if q0 is not None:
            self.q = q0
            self.servo = self._q_to_servo(q0)

        # --- runtime state
        self.joystick = [0.0, 0.0, 0.0]      # forward, left, up  in -1..1
        self.joystick_time = 0.0
        self.enabled = False
        self.armed = False
        self.estop_latched = False
        self.speed_mm_s = SPEED_MM_PER_S
        self.deadzone = DEADZONE
        self.mode = "pose"                    # "pose" (teaching hand) or "velocity"
        self.pose_range_mm = POSE_RANGE_MM
        self.follow_speed_mm_s = FOLLOW_SPEED_MM_S
        self.pose_home_tcp = list(self.ik.tool_point(self.q))
        self.pose_target_mm = [round(v * 1000.0, 1) for v in self.pose_home_tcp]
        self.last_error = ""
        self.last_command = ""
        self.command_count = 0
        self.loop_hz = 0.0

        # --- serial
        self.serial = SerialLink(self._on_serial_event) if SerialLink else None
        self.port = ""

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="web-joystick-loop")
        self._thread.start()

    # ------------------------------------------------------------------ config
    def _load_config(self) -> None:
        if not CONFIG_PATH.exists():
            return
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return
        self.min_deg = float(cfg.get("min_deg", DEFAULT_MIN_DEG))
        self.max_deg = float(cfg.get("max_deg", DEFAULT_MAX_DEG))
        if self.min_deg >= self.max_deg:
            self.min_deg, self.max_deg = DEFAULT_MIN_DEG, DEFAULT_MAX_DEG
        self.baud = int(cfg.get("baud", DEFAULT_BAUD) or DEFAULT_BAUD)
        self.dry_run = bool(cfg.get("dry_run", False))
        ik = cfg.get("ik", {}) or {}
        if len(ik.get("sign", [])) == 4:
            self.ik_signs = [-1.0 if float(v) < 0 else 1.0 for v in ik["sign"]]
        if len(ik.get("offset_deg", [])) == 4:
            self.ik_offs = [float(v) for v in ik["offset_deg"]]
        if len(ik.get("tool_mm", [])) == 3:
            self.tool = [float(v) / 1000.0 for v in ik["tool_mm"]]
        self.level_deg = float(ik.get("level_deg", 0.0) or 0.0)
        self.trim_deg = float(ik.get("hand_trim_deg", 0.0) or 0.0)
        speed = ik.get("speed_percent", DEFAULT_SPEED_PERCENT)
        try:
            speed = int(speed)
        except (TypeError, ValueError):
            speed = DEFAULT_SPEED_PERCENT
        self.speed_percent = max(MIN_MOTION_SPEED_PERCENT, min(MAX_MOTION_SPEED_PERCENT, speed))
        if ik.get("j1_calibration") is not None:
            try:
                self.j1_calibration = validate_j1_calibration(ik["j1_calibration"])
            except (TypeError, ValueError):
                self.j1_calibration = None
        self.urdf_path = str(ik.get("urdf", "") or "")

    def _load_geometry(self):
        try:
            if self.urdf_path and Path(self.urdf_path).is_file():
                return parse_urdf_geometry(self.urdf_path)
            if BUNDLED_URDF.is_file():
                return parse_urdf_geometry(str(BUNDLED_URDF))
        except Exception:
            pass
        return default_geometry()

    def _update_limits(self) -> None:
        """IK joint limits = URDF limits intersected with the servo range."""
        for i in range(4):
            if i == 0 and self.j1_calibration is not None:
                a = math.radians(self.j1_calibration[0][1])
                b = math.radians(self.j1_calibration[-1][1])
            else:
                a = math.radians(self.ik_signs[i] * self.min_deg + self.ik_offs[i])
                b = math.radians(self.ik_signs[i] * self.max_deg + self.ik_offs[i])
            lo, hi = self.geom.limits[i]
            self.ik.limits[i] = (max(lo, min(a, b)), min(hi, max(a, b)))

    # ----------------------------------------------------------- conversions
    def _servo_to_q(self, servo) -> list[float]:
        q = [math.radians(self.ik_signs[i] * servo[i] + self.ik_offs[i]) for i in range(4)]
        if self.j1_calibration is not None:
            q[0] = math.radians(j1_servo_to_ik_degrees(servo[0], self.j1_calibration))
        return q

    def _q_to_servo(self, q) -> list[float]:
        out = []
        for i in range(4):
            if i == 0 and self.j1_calibration is not None:
                v = j1_ik_to_servo_degrees(math.degrees(q[i]), self.j1_calibration)
            else:
                v = self.ik_signs[i] * (math.degrees(q[i]) - self.ik_offs[i])
            out.append(max(self.min_deg, min(self.max_deg, v)))
        return out

    def _move_command(self, servo) -> str:
        joints = " ".join(f"J{i + 1}={round(v, 1) + 0.0:.1f}" for i, v in enumerate(servo))
        return f"MOVE {joints} SPEED={self.speed_percent}"

    # ------------------------------------------------------------- serial I/O
    def _on_serial_event(self, event) -> None:
        kind, payload = event
        self.events.append(f"{kind}: {payload}")
        if kind != "rx":
            return
        text = str(payload)
        if text.upper().startswith("EVENT ESTOP"):
            with self.lock:
                self.estop_latched = True
                self.enabled = False
            return
        # Sync the internal pose from a STATUS reply while idle so teaching-mode
        # home/offsets line up with where the arm actually is.
        if "J1=" in text.upper():
            angles = parse_status_angles(text)
            if all(i in angles for i in (1, 2, 3, 4)):
                with self.lock:
                    if not self.enabled:
                        self.servo = [float(angles[i]) for i in (1, 2, 3, 4)]
                        self.q = self._servo_to_q(self.servo)
                        self.pose_home_tcp = list(self.ik.tool_point(self.q))
                        self.pose_target_mm = [
                            round(v * 1000.0, 1) for v in self.pose_home_tcp
                        ]

    def _send_command(self, command: str) -> None:
        with self.lock:
            self.last_command = command
            self.command_count += 1
            ser = self.serial
            # Simulate unless we have a live, armed link.
            if self.dry_run or ser is None or not ser.connected or not self.armed:
                return
        try:
            ser.send(command)
        except Exception as exc:  # keep the loop alive on a transient UART error
            with self.lock:
                self.last_error = f"serial: {exc}"

    # ------------------------------------------------------------ public API
    def set_joystick(self, x: float, y: float, z: float = 0.0) -> None:
        # Stored verbatim: pose mode treats the values as robot-space mm offsets,
        # velocity mode interprets them as -1..1 (clamped there).
        with self.lock:
            self.joystick = [_finite(x), _finite(y), _finite(z)]
            self.joystick_time = time.monotonic()

    def set_enabled(self, enabled: bool) -> bool:
        with self.lock:
            if enabled and self.estop_latched:
                self.last_error = "E-stop latched; reset before enabling."
                return self.enabled
            self.enabled = bool(enabled)
            if not self.enabled:
                self.joystick = [0.0, 0.0, 0.0]
            return self.enabled

    def set_tuning(self, speed_mm_s=None, deadzone=None, pose_range_mm=None,
                   follow_speed_mm_s=None) -> None:
        with self.lock:
            if speed_mm_s is not None:
                self.speed_mm_s = max(SPEED_MIN_MM_PER_S, min(SPEED_MAX_MM_PER_S, float(speed_mm_s)))
            if deadzone is not None:
                self.deadzone = max(0.0, min(0.6, float(deadzone)))
            if pose_range_mm is not None:
                self.pose_range_mm = max(
                    POSE_RANGE_MIN_MM, min(POSE_RANGE_MAX_MM, float(pose_range_mm))
                )
            if follow_speed_mm_s is not None:
                self.follow_speed_mm_s = max(
                    FOLLOW_SPEED_MIN_MM_S,
                    min(FOLLOW_SPEED_MAX_MM_S, float(follow_speed_mm_s)),
                )

    def set_mode(self, mode: str) -> str:
        with self.lock:
            if mode in ("pose", "velocity"):
                self.mode = mode
                self.last_error = ""
            return self.mode

    def home(self) -> list[float]:
        """Capture the current TCP as the neutral pose for teaching mode."""
        with self.lock:
            self.pose_home_tcp = list(self.ik.tool_point(self.q))
            self.pose_target_mm = [round(v * 1000.0, 1) for v in self.pose_home_tcp]
            self.joystick = [0.0, 0.0, 0.0]
            self.joystick_time = time.monotonic()
            self.last_error = ""
            return list(self.pose_home_tcp)

    def connect(self, port: str, baud: int | None = None) -> tuple[bool, str]:
        if self.serial is None:
            return False, "pyserial is not installed"
        port = (port or "").strip()
        if not port:
            return False, "No serial port selected"
        baud = int(baud or self.baud)
        try:
            self.serial.connect(port, baud)
        except Exception as exc:
            return False, str(exc)
        with self.lock:
            self.port = port
            self.baud = baud
            self.armed = False
        try:
            self.serial.send("STATUS")
        except Exception:
            pass
        return True, f"Connected to {port} @ {baud}"

    def disconnect(self) -> None:
        with self.lock:
            self.armed = False
        if self.serial is not None:
            self.serial.disconnect()

    def arm(self) -> tuple[bool, str]:
        with self.lock:
            if self.estop_latched:
                return False, "E-stop latched; send RESET first"
            ser = self.serial
            simulated = self.dry_run or ser is None or not ser.connected
        if simulated:
            with self.lock:
                self.armed = True
            return True, "Armed (simulation)"
        try:
            reply = ser.send_and_wait_ack("ARM", 2.0, threading.Event())
        except Exception as exc:
            return False, str(exc)
        with self.lock:
            self.armed = True
        return True, reply

    def estop(self) -> None:
        with self.lock:
            self.estop_latched = True
            self.enabled = False
            self.armed = False
            ser = self.serial
            live = ser is not None and ser.connected and not self.dry_run
        if live:
            try:
                ser.send("ESTOP")
            except Exception:
                pass

    def reset_estop(self) -> tuple[bool, str]:
        with self.lock:
            ser = self.serial
            live = ser is not None and ser.connected and not self.dry_run
        self.estop_latched = False
        self.armed = False
        if live:
            try:
                self.serial.send("RESET")
            except Exception as exc:
                return False, str(exc)
        return True, "E-stop latch cleared; arm again"

    def list_ports(self) -> list[str]:
        if list_ports is None:
            return []
        try:
            return [p.device for p in list_ports.comports()]
        except Exception:
            return []

    def sync_from_servo(self, servo) -> None:
        """Treat the given servo angles as the current pose (e.g. after manual jog)."""
        with self.lock:
            self.servo = [float(v) for v in servo]
            self.q = self._servo_to_q(self.servo)

    def status(self) -> dict:
        with self.lock:
            tcp = self.ik.tool_point(self.q)
            ser = self.serial
            connected = bool(ser and ser.connected)
            return {
                "connected": connected,
                "simulated": self.dry_run or not connected,
                "port": self.port,
                "baud": self.baud,
                "armed": self.armed,
                "enabled": self.enabled,
                "estop": self.estop_latched,
                "dry_run": self.dry_run,
                "speed_percent": self.speed_percent,
                "servo_deg": [round(v, 2) for v in self.servo],
                "q_deg": [round(math.degrees(v), 1) for v in self.q],
                "tcp_mm": [round(v * 1000.0, 1) for v in tcp],
                "joystick": [round(v, 3) for v in self.joystick],
                "speed_mm_s": round(self.speed_mm_s, 1),
                "deadzone": round(self.deadzone, 3),
                "mode": self.mode,
                "pose_range_mm": round(self.pose_range_mm, 1),
                "follow_speed_mm_s": round(self.follow_speed_mm_s, 1),
                "pose_home_mm": [round(v * 1000.0, 1) for v in self.pose_home_tcp],
                "pose_target_mm": list(self.pose_target_mm),
                "last_error": self.last_error,
                "last_command": self.last_command,
                "command_count": self.command_count,
                "loop_hz": round(self.loop_hz, 1),
                "reach": round(self.ik.reach() * 1000.0, 1),
            }

    # ------------------------------------------------------------ control loop
    def _loop(self) -> None:
        period = 1.0 / CONTROL_HZ
        last = time.monotonic()
        while not self._stop.is_set():
            t0 = time.monotonic()
            dt = min(0.1, max(1e-4, t0 - last))
            last = t0
            try:
                self._tick(dt)
            except Exception as exc:  # never let the thread die
                with self.lock:
                    self.last_error = f"loop: {exc}"
            self.loop_hz = 1.0 / dt
            elapsed = time.monotonic() - t0
            sleep = period - elapsed
            if sleep > 0:
                self._stop.wait(sleep)

    def _tick(self, dt: float) -> None:
        command = None
        with self.lock:
            if not self.enabled or self.estop_latched:
                return
            jx, jy, jz = self.joystick

            if self.mode == "pose":
                # Teaching hand: absolute pose driven by phone tilt/twist.
                # Inputs are normalized -1..1 and scaled by pose_range_mm.
                # (No timeout zeroing — if the phone drops out we simply hold.)
                jx, jy, jz = _clamp(jx), _clamp(jy), _clamp(jz)
                home = self.pose_home_tcp
                ox = 0.0 if abs(jx) < POSE_DEADZONE else jx
                oy = 0.0 if abs(jy) < POSE_DEADZONE else jy
                oz = 0.0 if abs(jz) < POSE_DEADZONE else jz
                r = self.pose_range_mm / 1000.0
                target = (
                    home[0] + ox * r,
                    home[1] + oy * r,
                    home[2] + oz * r,
                )
                # Keep the commanded point inside the robot's reachable sphere.
                origin = self.ik.origin
                rx, ry, rz = (target[i] - origin[i] for i in range(3))
                radius = math.sqrt(rx * rx + ry * ry + rz * rz)
                max_reach = self.ik.reach() * 0.98
                if radius > max_reach > 0.0:
                    k = max_reach / radius
                    target = (origin[0] + rx * k, origin[1] + ry * k, origin[2] + rz * k)
                # Moving speed: cap how far the TCP can travel this tick.
                cur = self.ik.tool_point(self.q)
                dx, dy, dz = (target[i] - cur[i] for i in range(3))
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                max_step = self.follow_speed_mm_s * dt / 1000.0
                if dist > max_step > 0.0:
                    k = max_step / dist
                    target = (cur[0] + dx * k, cur[1] + dy * k, cur[2] + dz * k)
            else:
                if time.monotonic() - self.joystick_time > JOYSTICK_TIMEOUT_S:
                    return  # phone stopped sending: hold still
                jx, jy, jz = _clamp(jx), _clamp(jy), _clamp(jz)
                mag = math.hypot(jx, jy)
                s_xy = _shape(mag, self.deadzone)
                if s_xy > 0.0 and mag > 1e-9:
                    vx = (jx / mag) * s_xy
                    vy = (jy / mag) * s_xy
                else:
                    vx = vy = 0.0
                vz = _shape(abs(jz), self.deadzone) * (1.0 if jz >= 0 else -1.0)
                if abs(vx) < 1e-9 and abs(vy) < 1e-9 and abs(vz) < 1e-9:
                    return
                tcp = self.ik.tool_point(self.q)
                step = self.speed_mm_s * dt / 1000.0
                target = (
                    tcp[0] + vx * step,
                    tcp[1] + vy * step,
                    tcp[2] + vz * step,
                )

            q, message = self.ik.solve(target, self.q)
            if q is None:
                self.last_error = message
                return
            servo = self._q_to_servo(q)
            moved = max(abs(a - b) for a, b in zip(servo, self.servo))
            if moved > MAX_JOINT_STEP_DEG:
                if self.mode != "pose":
                    self.last_error = "step too large"
                    return
                # Teaching mode: ramp toward the absolute target instead of jumping.
                scale = MAX_JOINT_STEP_DEG / moved
                servo = [a + (b - a) * scale for a, b in zip(self.servo, servo)]
                q = self._servo_to_q(servo)
                moved = MAX_JOINT_STEP_DEG
            self.q = q
            self.servo = servo
            self.last_error = ""
            self.pose_target_mm = [round(v * 1000.0, 1) for v in target]
            if self.mode == "pose" and moved < 0.05:
                return  # at target: don't flood the UART
            command = self._move_command(servo)
        if command:
            self._send_command(command)

    def shutdown(self) -> None:
        self._stop.set()
        if self.serial is not None:
            try:
                self.serial.disconnect()
            except Exception:
                pass


def _clamp(value: float) -> float:
    value = _finite(value)
    return max(-1.0, min(1.0, value))


def _finite(value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return value

