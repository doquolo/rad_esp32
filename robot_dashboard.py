#!/usr/bin/env python3
"""Robot UART Dashboard for ESP32: J1 base, J2-J4 arm, J5 gripper.

ASCII UART protocol, newline terminated, 115200 baud by default:
  @0001 J1 30                 (base rotation; BASE is an alias for J1)
  @0002 MOVE J1=30 J2=-20 J3=45 J4=10 J5=30
  @0003 STOP | ESTOP | RESET | ARM | DISARM | STATUS

A motion ACK is sent by firmware after its commanded PWM setpoints reach the
requested targets. Hobby servos do not provide actual-position feedback here.
"""
from __future__ import annotations

import json
import math
import queue
import re
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

APP_TITLE = "EasyBot - RC 0.1"
DEFAULT_JOINTS = 4  # J1 base + J2/J3/J4 arm joints; J5 gripper is separate
MAX_JOINTS = 4
DEFAULT_BAUD = 115200
DEFAULT_MIN_DEG = -90.0
DEFAULT_MAX_DEG = 90.0
DEFAULT_GRIPPER_MIN_DEG = 0.0
DEFAULT_GRIPPER_MAX_DEG = 180.0
DEFAULT_GRIPPER_OPEN_DEG = 90.0
DEFAULT_GRIPPER_CLOSE_DEG = 45.0
ACK_TIMEOUT_S = 8.0
CONFIG_PATH = Path(__file__).with_name("config.json")

try:
    import serial  # type: ignore
    from serial.tools import list_ports  # type: ignore
except Exception:
    serial = None
    list_ports = None


@dataclass
class Instruction:
    kind: str
    raw: str
    joints: dict[int, float] | None = None
    seconds: float | None = None


class CommandError(ValueError):
    pass


def _axis_index(axis_token: str, joint_count: int) -> int:
    """Map J1..J4 to the four rotary axes; BASE is an alias for J1; J5 is gripper."""
    token = axis_token.upper()
    if token == "BASE":
        idx = 1
        label = "BASE (J1)"
    elif re.fullmatch(r"J[1-5]", token):
        idx = int(token[1:])
        label = token
    else:
        raise CommandError(f"Trục không hợp lệ: {axis_token}. Dùng J1/BASE, J2, J3, J4 hoặc J5.")
    valid = (1 <= idx <= 4 and idx <= joint_count) or idx == 5
    if not valid:
        raise CommandError(f"Trục {label} không tồn tại (các trục: J1/BASE, J2, J3, J4, J5).")
    return idx


def _axis_limits(idx: int, min_deg: float, max_deg: float,
                 gripper_min_deg: float, gripper_max_deg: float) -> tuple[float, float]:
    return (gripper_min_deg, gripper_max_deg) if idx == 5 else (min_deg, max_deg)


def parse_instruction(line: str, joint_count: int, min_deg: float, max_deg: float,
                      gripper_min_deg: float = DEFAULT_GRIPPER_MIN_DEG,
                      gripper_max_deg: float = DEFAULT_GRIPPER_MAX_DEG,
                      gripper_open_deg: float = DEFAULT_GRIPPER_OPEN_DEG,
                      gripper_close_deg: float = DEFAULT_GRIPPER_CLOSE_DEG) -> Optional[Instruction]:
    """Parse J1 base, J2-J4 arm joints, and J5 gripper commands."""
    raw = line.strip()
    if not raw or raw.startswith("#") or raw.startswith(";"):
        return None

    if re.fullmatch(r"(?i)STOP", raw):
        return Instruction("stop", "STOP")

    grip = re.fullmatch(r"(?i)GRIP\s+(OPEN|CLOSE)", raw)
    if grip:
        angle = gripper_open_deg if grip.group(1).upper() == "OPEN" else gripper_close_deg
        if not gripper_min_deg <= angle <= gripper_max_deg:
            raise CommandError("Góc OPEN/CLOSE của gripper nằm ngoài giới hạn J5.")
        return Instruction("move", f"J5 {angle:g}", {5: angle})

    m = re.fullmatch(r"(?i)(J\d+|BASE)\s+(-?\d+(?:\.\d+)?)", raw)
    if m:
        idx, angle = _axis_index(m.group(1), joint_count), float(m.group(2))
        low, high = _axis_limits(idx, min_deg, max_deg, gripper_min_deg, gripper_max_deg)
        if not low <= angle <= high:
            raise CommandError(f"Góc {angle:g}° nằm ngoài giới hạn {low:g}°..{high:g}° cho {m.group(1).upper()}.")
        return Instruction("move", raw, {idx: angle})

    m = re.fullmatch(r"(?i)MOVE\s+(.+)", raw)
    if m:
        payload = m.group(1)
        pairs = re.findall(r"(?i)(J\d+|BASE)\s*=\s*(-?\d+(?:\.\d+)?)", payload)
        residue = re.sub(r"(?i)(?:J\d+|BASE)\s*=\s*-?\d+(?:\.\d+)?", "", payload)
        if not pairs or residue.replace(",", " ").strip():
            raise CommandError("Cú pháp MOVE: MOVE J1=30 J2=-20 J3=45 J4=10 J5=35")
        joints: dict[int, float] = {}
        for axis_s, angle_s in pairs:
            idx, angle = _axis_index(axis_s, joint_count), float(angle_s)
            label = "BASE/J1" if idx == 1 else f"J{idx}"
            if idx in joints:
                raise CommandError(f"{label} bị khai báo lặp trong cùng lệnh MOVE.")
            low, high = _axis_limits(idx, min_deg, max_deg, gripper_min_deg, gripper_max_deg)
            if not low <= angle <= high:
                raise CommandError(f"Góc {label}={angle:g}° nằm ngoài giới hạn {low:g}°..{high:g}°.")
            joints[idx] = angle
        return Instruction("move", raw, joints)

    m = re.fullmatch(r"(?i)WAIT\s+(\d+(?:\.\d+)?)", raw)
    if m:
        seconds = float(m.group(1))
        if seconds > 3600:
            raise CommandError("WAIT tối đa 3600 giây cho mỗi lệnh.")
        return Instruction("wait", raw, seconds=seconds)

    raise CommandError("Lệnh không hợp lệ. Dùng J1/BASE, J2, J3, J4, J5, MOVE ..., GRIP OPEN/CLOSE, WAIT hoặc STOP.")


def heading_cardinal(angle_deg: float) -> str:
    """Compass direction: 0°=front/N, positive angle rotates clockwise."""
    directions = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return directions[int((angle_deg % 360.0) / 45.0 + 0.5) % 8]


def parse_status_angles(line: str) -> dict[int, float]:
    """Extract setpoints for J1 base, J2-J4 arm, and J5 gripper from STATUS."""
    found: dict[int, float] = {}
    for label, value in re.findall(r"\b(J[1-5]|BASE)=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE):
        token = label.upper()
        idx = 1 if token == "BASE" else int(token[1:])
        found[idx] = float(value)
    return found


class SerialLink:
    """Serial reader thread; Tkinter is only touched through the event queue."""
    def __init__(self, on_event):
        self.on_event = on_event
        self.ser = None
        self.reader: threading.Thread | None = None
        self.stop_reader = threading.Event()
        self.rx_ack: queue.Queue[str] = queue.Queue()
        self.write_lock = threading.Lock()
        self.id_lock = threading.Lock()
        self.request_id = 0

    @property
    def connected(self) -> bool:
        return bool(self.ser and self.ser.is_open)

    def connect(self, port: str, baud: int) -> None:
        if serial is None:
            raise RuntimeError("Chưa cài pyserial. Chạy: pip install -r requirements.txt")
        self.disconnect()
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=0.1, write_timeout=1.0)
        self.stop_reader.clear()
        self.reader = threading.Thread(target=self._read_loop, daemon=True, name="uart-reader")
        self.reader.start()
        self.on_event(("status", f"Đã kết nối {port} @ {baud}; chờ ESP32 READY…"))

    def disconnect(self) -> None:
        self.stop_reader.set()
        s = self.ser
        self.ser = None
        if s:
            try:
                if s.is_open:
                    s.close()
            except Exception:
                pass

    def _read_loop(self) -> None:
        while not self.stop_reader.is_set():
            s = self.ser
            if not s or not s.is_open:
                break
            try:
                raw = s.readline()
                if raw:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        self.rx_ack.put(line)
                        self.on_event(("rx", line))
            except Exception as exc:
                if not self.stop_reader.is_set():
                    self.on_event(("error", f"Lỗi UART khi đọc: {exc}"))
                break

    def send(self, command: str) -> int:
        """Send a command with a request ID so delayed ACKs cannot match a later command."""
        s = self.ser
        if not s or not s.is_open:
            raise RuntimeError("Chưa kết nối UART.")
        with self.id_lock:
            self.request_id = (self.request_id % 9999) + 1
            request_id = self.request_id
        framed = f"@{request_id} {command.strip()}"
        data = (framed + "\n").encode("ascii", errors="strict")
        with self.write_lock:
            s.write(data)
            s.flush()
        self.on_event(("tx", framed))
        return request_id

    def send_and_wait_ack(self, command: str, timeout: float, cancel: threading.Event) -> str:
        request_id = self.send(command)
        expected = re.compile(rf"^OK\s+@{request_id}(?:\s|$)", re.IGNORECASE)
        rejected = re.compile(rf"^ERR\s+@{request_id}(?:\s|$)", re.IGNORECASE)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel.is_set():
                raise InterruptedError("Đã dừng chu trình.")
            try:
                reply = self.rx_ack.get(timeout=min(0.1, max(0.01, deadline - time.monotonic())))
            except queue.Empty:
                continue
            if expected.match(reply):
                return reply
            if rejected.match(reply):
                raise RuntimeError(f"ESP32 trả về: {reply}")
            if reply.upper().startswith("EVENT ESTOP"):
                raise RuntimeError(f"ESP32 báo dừng khẩn cấp: {reply}")
            # Delayed ACKs for jog/STOP/older requests are ignored by request ID.
        raise TimeoutError(f"Không nhận được ACK trong {timeout:g}s cho lệnh: {command}")


class PyBulletViewer:
    """Optional URDF viewer. Not needed for the built-in 2D schematic arm."""
    def __init__(self):
        self.p = None
        self.client = None
        self.robot_id = None
        self.joint_ids: list[int] = []
        self.urdf_path: str | None = None

    @property
    def loaded(self) -> bool:
        return self.robot_id is not None

    def load(self, path: str, joint_count: int) -> list[str]:
        try:
            import pybullet as p  # type: ignore
        except Exception as exc:
            raise RuntimeError("Mô phỏng URDF là tùy chọn. Cài thêm: pip install pybullet") from exc
        self.close()
        self.p = p
        self.client = p.connect(p.GUI)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self.client)
        self.robot_id = p.loadURDF(path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE,
                                   physicsClientId=self.client)
        self.urdf_path = path
        self.joint_ids = []
        names = []
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self.client)
            if info[2] == p.JOINT_REVOLUTE:
                self.joint_ids.append(i)
                names.append(info[1].decode("utf-8", errors="replace"))
        if len(self.joint_ids) < joint_count:
            self.close()
            raise RuntimeError(f"URDF chỉ có {len(names)} khớp quay; cần ít nhất {joint_count} (J1 base + J2/J3/J4 arm).")
        return names[:max(joint_count, min(5, len(names)))]

    def set_angles(self, angles: dict[int, float]) -> None:
        if not self.loaded or not self.p:
            return
        for idx, degrees in angles.items():
            if 1 <= idx <= len(self.joint_ids):
                self.p.resetJointState(self.robot_id, self.joint_ids[idx - 1], math.radians(degrees),
                                       physicsClientId=self.client)
        self.p.stepSimulation(physicsClientId=self.client)

    def close(self) -> None:
        if self.p and self.client is not None:
            try:
                self.p.disconnect(physicsClientId=self.client)
            except Exception:
                pass
        self.p = None
        self.client = None
        self.robot_id = None
        self.joint_ids = []
        self.urdf_path = None


class RobotDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1440x1080")
        self.root.minsize(1080, 760)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.serial_link = SerialLink(self.events.put)
        self.viewer = PyBulletViewer()
        self.joint_count = DEFAULT_JOINTS
        self.min_deg, self.max_deg = DEFAULT_MIN_DEG, DEFAULT_MAX_DEG
        self.joint_vars: list[tk.DoubleVar] = []
        self.joint_scales: list[tk.Scale] = []
        self.gripper_min_deg = DEFAULT_GRIPPER_MIN_DEG
        self.gripper_max_deg = DEFAULT_GRIPPER_MAX_DEG
        self.gripper_open_deg = DEFAULT_GRIPPER_OPEN_DEG
        self.gripper_close_deg = DEFAULT_GRIPPER_CLOSE_DEG
        self.gripper_level_var = tk.DoubleVar(value=0.0)  # 0 = open/release, 100 = close command
        self.gripper_open_var = tk.DoubleVar(value=self.gripper_open_deg)
        self.gripper_close_var = tk.DoubleVar(value=self.gripper_close_deg)
        self.gripper_angle_var = tk.StringVar(value=f"{self.gripper_open_deg:.1f}°")
        self.gripper_toggle_open = True
        self.joint_values = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: self.gripper_open_deg}
        self.cycle_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.emergency_latched = False
        self.hardware_armed = False
        self.current_file: str | None = None
        self.dry_run_var = tk.BooleanVar(value=False)  # safe default: no hardware writes
        self.repeat_var = tk.BooleanVar(value=False)
        self.port_var = tk.StringVar()
        self.baud_var = tk.StringVar(value=str(DEFAULT_BAUD))
        self.status_var = tk.StringVar(value="Mô phỏng local – chưa kết nối ESP32")
        self.urdf_var = tk.StringVar(value="Mô phỏng 2D: BASE/J1 + 3 khớp tay J2–J4; J5 đổi màu đầu kẹp (chưa cần URDF)")
        self.heading_var = tk.StringVar(value="0.0°  |  N")

        self._load_config()
        self._build_ui()
        self.refresh_ports()
        self._draw_arm()
        self._draw_heading()
        self.root.after(80, self._poll_events)

    def _load_config(self) -> None:
        if not CONFIG_PATH.exists():
            return
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            # J1 is base; J2, J3 and J4 are the three articulated arm joints.
            self.joint_count = 4
            self.min_deg = float(cfg.get("min_deg", DEFAULT_MIN_DEG))
            self.max_deg = float(cfg.get("max_deg", DEFAULT_MAX_DEG))
            self.gripper_min_deg = float(cfg.get("gripper_min_deg", DEFAULT_GRIPPER_MIN_DEG))
            self.gripper_max_deg = float(cfg.get("gripper_max_deg", DEFAULT_GRIPPER_MAX_DEG))
            self.gripper_open_deg = float(cfg.get("gripper_open_deg", DEFAULT_GRIPPER_OPEN_DEG))
            self.gripper_close_deg = float(cfg.get("gripper_close_deg", DEFAULT_GRIPPER_CLOSE_DEG))
            self.baud_var.set(str(int(cfg.get("baud", DEFAULT_BAUD))))
            if self.min_deg >= self.max_deg or self.gripper_min_deg >= self.gripper_max_deg:
                raise ValueError("Giới hạn góc không hợp lệ")
            for angle in (self.gripper_open_deg, self.gripper_close_deg):
                if not self.gripper_min_deg <= angle <= self.gripper_max_deg:
                    raise ValueError("Góc OPEN/CLOSE của gripper ngoài giới hạn")
            self.joint_values = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: self.gripper_open_deg}
            self.gripper_level_var.set(0.0)
            self.gripper_open_var.set(self.gripper_open_deg)
            self.gripper_close_var.set(self.gripper_close_deg)
            self.gripper_angle_var.set(f"{self.gripper_open_deg:.1f}°")
        except Exception:
            self.joint_count = DEFAULT_JOINTS
            self.min_deg, self.max_deg = DEFAULT_MIN_DEG, DEFAULT_MAX_DEG
            self.gripper_min_deg, self.gripper_max_deg = DEFAULT_GRIPPER_MIN_DEG, DEFAULT_GRIPPER_MAX_DEG
            self.gripper_open_deg, self.gripper_close_deg = DEFAULT_GRIPPER_OPEN_DEG, DEFAULT_GRIPPER_CLOSE_DEG
            self.gripper_open_var.set(self.gripper_open_deg)
            self.gripper_close_var.set(self.gripper_close_deg)
            self.gripper_level_var.set(0.0)
            self.joint_values = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: self.gripper_open_deg}

    def _save_config(self) -> None:
        cfg = {
            "controller": "ESP32",
            "servo_type": "hobby_servo_pwm",
            "servo_count": 5,
            "rotary_axis_count": 4,
            "arm_joint_count": 3,
            "base_axis": 1,
            "gripper_axis": 5,
            "axis_labels": ["J1_BASE", "J2_ARM_1", "J3_ARM_2", "J4_ARM_3", "J5_GRIPPER"],
            "servo_gpio": {"J1_BASE": 13, "J2": 14, "J3": 25, "J4": 26, "J5_GRIPPER": 32},
            "estop_monitor_gpio": 27,
            "heading_zero": "robot_forward",
            "heading_positive": "clockwise",
            "min_deg": self.min_deg,
            "max_deg": self.max_deg,
            "gripper_min_deg": self.gripper_min_deg,
            "gripper_max_deg": self.gripper_max_deg,
            "gripper_open_deg": self.gripper_open_deg,
            "gripper_close_deg": self.gripper_close_deg,
            "baud": int(self.baud_var.get() or DEFAULT_BAUD),
            "protocol": "ASCII_UART_LF",
        }
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="ESP32 UART", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 8))
        self.port_combo = ttk.Combobox(top, textvariable=self.port_var, width=16, state="readonly")
        self.port_combo.pack(side="left")
        ttk.Button(top, text="Làm mới", command=self.refresh_ports).pack(side="left", padx=4)
        ttk.Label(top, text="Baud").pack(side="left", padx=(8, 4))
        ttk.Entry(top, textvariable=self.baud_var, width=9).pack(side="left")
        self.connect_btn = ttk.Button(top, text="Kết nối", command=self.toggle_connection)
        self.connect_btn.pack(side="left", padx=6)
        self.arm_btn = ttk.Button(top, text="ARM SERVO", command=self.arm_servos)
        self.arm_btn.pack(side="left", padx=2)
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        # ttk.Label(top, text="BASE J1 + 3 khớp tay J2–J4 + gripper J5", font=("Segoe UI", 9, "bold")).pack(side="left", padx=4)
        ttk.Label(top, textvariable=self.status_var, foreground="#176b3a").pack(side="right", padx=8)

        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        jog_panel = ttk.Frame(body, padding=8)
        code_panel = ttk.Frame(body, padding=8)
        body.add(jog_panel, weight=1)
        body.add(code_panel, weight=2)

        ttk.Label(jog_panel, text="ĐIỀU KHIỂN TỪNG TRỤC", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Label(jog_panel, text="J1: quay đế / heading  |  J2–J4: ba khớp tay  |  J5: gripper", foreground="#555").pack(anchor="w")
        self.slider_container = ttk.Frame(jog_panel)
        self.slider_container.pack(fill="x", expand=False, pady=(4, 2))
        self._build_sliders()
        self._build_gripper_controls(jog_panel)

        heading_frame = ttk.LabelFrame(jog_panel, text="HƯỚNG ROBOT / J1 BASE YAW", padding=7)
        heading_frame.pack(fill="x", pady=(7, 3))
        heading_info = ttk.Frame(heading_frame)
        heading_info.pack(side="left", fill="both", expand=True, padx=(3, 8))
        ttk.Label(heading_info, text="HEADING", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(heading_info, textvariable=self.heading_var, font=("Segoe UI", 21, "bold")).pack(anchor="w", pady=(5, 0))
        ttk.Label(heading_info, text="Góc đặt của đế xoay (J1 / BASE)\n0° = hướng trước; góc dương quay theo chiều kim đồng hồ.\nSetpoint từ ESP32, không phải encoder feedback.",
                  foreground="#555", justify="left", wraplength=230).pack(anchor="w", pady=(3, 0))
        self.heading_canvas = tk.Canvas(heading_frame, width=100, height=100, background="#f7f8fa",
                                        highlightthickness=1, highlightbackground="#d0d5dd")
        self.heading_canvas.pack(side="right")
        self.heading_canvas.bind("<Configure>", lambda _event: self._draw_heading())

        ttk.Label(jog_panel, text="MÔ PHỎNG 2D – BA KHỚP TAY J2–J4 (NHÌN NGHIÊNG)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 4))
        self.arm_canvas = tk.Canvas(jog_panel, height=180, background="#f7f8fa", highlightthickness=1,
                                    highlightbackground="#d0d5dd")
        self.arm_canvas.pack(fill="both", expand=True)
        self.arm_canvas.bind("<Configure>", lambda _event: self._draw_arm())
        ttk.Button(jog_panel, text="Tải URDF (tùy chọn)…", command=self.load_urdf).pack(fill="x", pady=(7, 3))
        ttk.Label(jog_panel, textvariable=self.urdf_var, wraplength=390, foreground="#555").pack(anchor="w")

        file_bar = ttk.Frame(code_panel)
        file_bar.pack(fill="x")
        ttk.Label(file_bar, text="CHƯƠNG TRÌNH CHU TRÌNH", font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Button(file_bar, text="Mở", command=self.open_file).pack(side="right", padx=2)
        ttk.Button(file_bar, text="Lưu", command=self.save_file).pack(side="right", padx=2)
        ttk.Button(file_bar, text="Lưu thành…", command=self.save_file_as).pack(side="right", padx=2)

        quick_bar = ttk.LabelFrame(code_panel, text="Chèn lệnh nhanh", padding=5)
        quick_bar.pack(fill="x", pady=(6, 0))
        ttk.Button(quick_bar, text="＋ Add checkpoint to program", command=self.add_checkpoint_to_program).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="WAIT 1.0", command=lambda: self.insert_program_command("WAIT 1.0")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="STOP", command=lambda: self.insert_program_command("STOP")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="GRIP OPEN", command=lambda: self.insert_program_command("GRIP OPEN")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="GRIP CLOSE", command=lambda: self.insert_program_command("GRIP CLOSE")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="MOVE template", command=lambda: self.insert_program_command("MOVE J1=0 J2=0 J3=0 J4=0 J5=90")).pack(side="left", padx=2)

        editor_frame = ttk.Frame(code_panel)
        editor_frame.pack(fill="both", expand=True, pady=(8, 6))
        self.editor = tk.Text(editor_frame, wrap="none", undo=True, font=("Consolas", 11), height=22)
        yscroll = ttk.Scrollbar(editor_frame, orient="vertical", command=self.editor.yview)
        xscroll = ttk.Scrollbar(editor_frame, orient="horizontal", command=self.editor.xview)
        self.editor.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.editor.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        editor_frame.rowconfigure(0, weight=1)
        editor_frame.columnconfigure(0, weight=1)
        self.editor.insert("1.0", self._default_program())

        controls = ttk.Frame(code_panel)
        controls.pack(fill="x", pady=(2, 6))
        self.start_btn = ttk.Button(controls, text="▶ START CYCLE", command=self.start_cycle)
        self.start_btn.pack(side="left", padx=(0, 5))
        ttk.Button(controls, text="■ STOP", command=self.stop_cycle).pack(side="left", padx=5)
        self.estop_btn = tk.Button(controls, text="⚠ EMERGENCY", bg="#b42318", fg="white",
                                   activebackground="#8f1d14", activeforeground="white",
                                   command=self.emergency_stop, relief="raised", padx=10)
        self.estop_btn.pack(side="left", padx=5)
        ttk.Button(controls, text="Reset E-stop", command=self.reset_emergency).pack(side="left", padx=5)
        ttk.Checkbutton(controls, text="Lặp chu trình", variable=self.repeat_var).pack(side="left", padx=8)
        ttk.Checkbutton(controls, text="Chỉ mô phỏng – không gửi UART", variable=self.dry_run_var).pack(side="left", padx=8)

        syntax = ttk.LabelFrame(code_panel, text="Cú pháp nhanh", padding=6)
        syntax.pack(fill="x", pady=(0, 6))
        ttk.Label(syntax, text="J1 45 (BASE) | J2 -20 | J3 30 | J4 10 | J5 30 | MOVE J1=45 J2=-20 J3=30 J4=10 J5=30 | GRIP OPEN/CLOSE | WAIT 1.0 | STOP",
                  font=("Consolas", 9), wraplength=770).pack(anchor="w")

        log_frame = ttk.LabelFrame(self.root, text="Nhật ký UART / trạng thái", padding=6)
        log_frame.pack(fill="both", padx=10, pady=(0, 10))
        self.log = tk.Text(log_frame, height=4, state="disabled", font=("Consolas", 9), wrap="word")
        self.log.pack(fill="both", expand=True)

    @staticmethod
    def _default_program() -> str:
        return (
            "# J1 la de xoay; J2/J3/J4 la ba khop tay; J5 la gripper.\n"
            "# J1=0 huong truoc; goc duong quay theo chieu kim dong ho.\n"
            "# BASE la alias de de doc cho J1. GRIP OPEN/CLOSE dung endpoint J5 da hieu chuan.\n"
            "MOVE J1=0 J2=0 J3=0 J4=0 J5=90\n"
            "WAIT 0.3\n"
            "MOVE J1=45 J2=30 J3=20 J4=-10\n"
            "GRIP CLOSE\n"
            "WAIT 0.5\n"
            "MOVE J1=-45 J2=-30 J3=35 J4=15\n"
            "GRIP OPEN\n"
            "WAIT 0.5\n"
            "MOVE J1=0 J2=0 J3=0 J4=0\n"
        )

    def _build_sliders(self) -> None:
        for child in self.slider_container.winfo_children():
            child.destroy()
        self.joint_vars.clear()
        self.joint_scales.clear()
        for idx in range(1, self.joint_count + 1):
            row = ttk.Frame(self.slider_container)
            row.pack(fill="x", pady=3)
            axis_label = "BASE/J1" if idx == 1 else f"J{idx}"
            ttk.Label(row, text=axis_label, width=9, font=("Segoe UI", 10, "bold"),
                      foreground="#175cd3" if idx == 1 else None).pack(side="left")
            var = tk.DoubleVar(value=self.joint_values.get(idx, 0.0))
            scale = tk.Scale(row, from_=self.min_deg, to=self.max_deg, orient="horizontal", resolution=1,
                             variable=var, showvalue=False, length=230,
                             command=lambda val, j=idx: self._slider_preview(j, float(val)))
            scale.pack(side="left", fill="x", expand=True, padx=4)
            scale.bind("<ButtonRelease-1>", lambda _event, j=idx: self._send_jog(j))
            value_label = ttk.Label(row, textvariable=_FloatLabel(var), width=9, anchor="e")
            value_label.pack(side="left")
            self.joint_vars.append(var)
            self.joint_scales.append(scale)

    def _build_gripper_controls(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text="GRIPPER J5 – ĐIỀU KHIỂN KẸP", padding=7)
        panel.pack(fill="x", pady=(5, 3))
        top = ttk.Frame(panel)
        top.pack(fill="x")
        ttk.Label(top, text="Grip strength (position command)", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Label(top, text="0% = mở / nhả    100% = đóng tối đa", foreground="#667085").pack(side="left", padx=8)
        self.gripper_level_label = ttk.Label(top, text="0%", width=6, anchor="e")
        self.gripper_level_label.pack(side="right")

        self.gripper_scale = tk.Scale(panel, from_=0, to=100, orient="horizontal", resolution=1,
                                      variable=self.gripper_level_var, showvalue=False,
                                      command=self._gripper_preview, length=260)
        self.gripper_scale.pack(fill="x", padx=3)
        self.gripper_scale.bind("<ButtonRelease-1>", lambda _event: self._send_axis_jog(5))

        limits = ttk.Frame(panel)
        limits.pack(fill="x", pady=(2, 0))
        ttk.Label(limits, text="OPEN angle J5:").pack(side="left")
        self.gripper_open_spin = ttk.Spinbox(limits, from_=self.gripper_min_deg, to=self.gripper_max_deg,
                                             increment=1, width=7, textvariable=self.gripper_open_var)
        self.gripper_open_spin.pack(side="left", padx=(3, 8))
        ttk.Label(limits, text="CLOSE angle J5:").pack(side="left")
        self.gripper_close_spin = ttk.Spinbox(limits, from_=self.gripper_min_deg, to=self.gripper_max_deg,
                                              increment=1, width=7, textvariable=self.gripper_close_var)
        self.gripper_close_spin.pack(side="left", padx=3)
        ttk.Button(limits, text="Apply", command=self.apply_gripper_angles).pack(side="left", padx=5)
        self.gripper_toggle_btn = ttk.Button(limits, text="GRIPPER: OPEN", command=self.toggle_gripper)
        self.gripper_toggle_btn.pack(side="right", padx=3)
        ttk.Label(panel, text="Slider đặt vị trí đóng tương đối, không đo lực kẹp thực tế. Hãy hiệu chuẩn OPEN/CLOSE khi không tải.",
                  foreground="#667085", wraplength=380).pack(anchor="w", pady=(3, 0))

    def _gripper_angle_for_level(self, level: float) -> float:
        level = max(0.0, min(100.0, float(level)))
        return self.gripper_open_deg + (self.gripper_close_deg - self.gripper_open_deg) * (level / 100.0)

    def _gripper_level_for_angle(self, angle: float) -> float:
        delta = self.gripper_close_deg - self.gripper_open_deg
        if abs(delta) < 1e-9:
            return 0.0
        return max(0.0, min(100.0, 100.0 * (angle - self.gripper_open_deg) / delta))

    def _set_gripper_level(self, level: float, send: bool = False) -> None:
        level = max(0.0, min(100.0, float(level)))
        self.gripper_level_var.set(level)
        angle = self._gripper_angle_for_level(level)
        self.joint_values[5] = angle
        self.gripper_angle_var.set(f"{angle:.1f}°")
        if hasattr(self, "gripper_level_label"):
            self.gripper_level_label.configure(text=f"{level:.0f}%  ({angle:.1f}°)")
        self.gripper_toggle_open = level <= 0.5
        if hasattr(self, "gripper_toggle_btn"):
            self.gripper_toggle_btn.configure(text="GRIPPER: OPEN" if self.gripper_toggle_open else
                                              ("GRIPPER: CLOSED" if level >= 99.5 else "GRIPPER: PARTIAL"))
        self._draw_arm()
        if send:
            self._send_axis_jog(5)

    def _gripper_preview(self, value: str) -> None:
        try:
            self._set_gripper_level(float(value), send=False)
        except (ValueError, tk.TclError):
            return

    def apply_gripper_angles(self) -> None:
        try:
            open_angle = float(self.gripper_open_var.get())
            close_angle = float(self.gripper_close_var.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Gripper", "OPEN/CLOSE angle phải là số.")
            return
        if not (self.gripper_min_deg <= open_angle <= self.gripper_max_deg and
                self.gripper_min_deg <= close_angle <= self.gripper_max_deg):
            messagebox.showerror("Gripper", f"J5 phải nằm trong {self.gripper_min_deg:g}°..{self.gripper_max_deg:g}°.")
            return
        if abs(open_angle - close_angle) < 0.1:
            messagebox.showerror("Gripper", "OPEN và CLOSE angle phải khác nhau.")
            return
        self.gripper_open_deg = open_angle
        self.gripper_close_deg = close_angle
        self._set_gripper_level(float(self.gripper_level_var.get()), send=False)
        self._save_config()
        self._log(f"Đã áp dụng gripper: OPEN={open_angle:g}°, CLOSE={close_angle:g}°.")

    def toggle_gripper(self) -> None:
        # Toggle to the opposite endpoint, then jog J5 just like a manual slider release.
        target_level = 100.0 if self.gripper_toggle_open else 0.0
        self._set_gripper_level(target_level, send=True)

    def _send_axis_jog(self, idx: int) -> None:
        if idx not in (1, 2, 3, 4, 5):
            return
        if self.emergency_latched:
            self._log("Không thể jog: đang khóa E-stop. Hãy kiểm tra an toàn trước khi reset.")
            return
        if self.cycle_thread and self.cycle_thread.is_alive():
            self._log("Không thể jog thủ công khi chu trình đang chạy; nhấn STOP trước.")
            return
        value = float(self.joint_values.get(idx, 0.0))
        command = f"J{idx} {value:g}"
        if self.dry_run_var.get():
            self._log(f"[SIM] {command}")
            return
        if not self.serial_link.connected:
            self._log("Chưa kết nối UART; bật 'Chỉ mô phỏng' để thử không có phần cứng.")
            return
        if not self.hardware_armed:
            self._log("Servo đang DISARMED. Nhấn ARM SERVO sau khi kiểm tra vùng làm việc.")
            return
        try:
            self.serial_link.send(command)
        except Exception as exc:
            self._log(f"Lỗi gửi lệnh: {exc}")

    def insert_program_command(self, command: str) -> None:
        """Append a shortcut command on its own line at the end of the editor."""
        current = self.editor.get("1.0", "end-1c")
        prefix = "" if not current or current.endswith("\n") else "\n"
        self.editor.insert("end-1c", prefix + command + "\n")
        self.editor.see("end")
        self.editor.mark_set("insert", "end-1c")
        self.editor.focus_set()
        self._log(f"Đã chèn lệnh: {command}")

    def add_checkpoint_to_program(self) -> None:
        """Append all current manual setpoints as a single coordinated MOVE checkpoint."""
        values = {axis: float(self.joint_values.get(axis, 0.0)) for axis in (1, 2, 3, 4, 5)}
        checkpoint = ("# CHECKPOINT – captured from manual controls\n"
                      f"MOVE J1={values[1]:.1f} J2={values[2]:.1f} J3={values[3]:.1f} "
                      f"J4={values[4]:.1f} J5={values[5]:.1f}")
        self.insert_program_command(checkpoint)
        self._log("Checkpoint đã ghi J1 (BASE), J2, J3, J4 và J5 vào chương trình.")

    def _slider_preview(self, idx: int, value: float) -> None:
        self.joint_values[idx] = value
        # URDF revolute order: J1 base, then J2/J3/J4 arm, optional J5 gripper.
        self.viewer.set_angles({idx: value})
        self._draw_arm()
        self._draw_heading()

    def _draw_heading(self) -> None:
        """Draw a top-down compass for the J1 base-yaw setpoint."""
        if not hasattr(self, "heading_canvas"):
            return
        angle = float(self.joint_values.get(1, 0.0))
        self.heading_var.set(f"{angle:+.1f}°  |  {heading_cardinal(angle)}")
        c = self.heading_canvas
        c.delete("all")
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 100)
        cx, cy = w / 2, h / 2
        radius = min(w, h) * 0.34
        c.create_oval(cx-radius, cy-radius, cx+radius, cy+radius, outline="#98a2b3", width=2)
        c.create_line(cx, cy-radius-12, cx, cy+radius+12, fill="#d0d5dd", dash=(2, 3))
        c.create_line(cx-radius-12, cy, cx+radius+12, cy, fill="#d0d5dd", dash=(2, 3))
        c.create_text(cx, 8, text="N / FRONT", fill="#344054", font=("Segoe UI", 8, "bold"))
        c.create_text(cx, h-8, text="S", fill="#667085", font=("Segoe UI", 8))
        c.create_text(10, cy, text="W", fill="#667085", font=("Segoe UI", 8))
        c.create_text(w-10, cy, text="E", fill="#667085", font=("Segoe UI", 8))
        rad = math.radians(angle)
        tip_x = cx + radius * math.sin(rad)
        tip_y = cy - radius * math.cos(rad)
        c.create_line(cx, cy, tip_x, tip_y, fill="#175cd3", width=4, arrow=tk.LAST, arrowshape=(10, 12, 5))
        c.create_oval(cx-4, cy-4, cx+4, cy+4, fill="#101828", outline="")

    def _draw_arm(self) -> None:
        """Draw a conceptual 3-link arm side view; J1 base yaw is shown in its compass."""
        if not hasattr(self, "arm_canvas"):
            return
        c = self.arm_canvas
        c.delete("all")
        w = max(c.winfo_width(), 360)
        h = max(c.winfo_height(), 250)
        c.create_text(12, 12, anchor="nw", text="Nhìn nghiêng: J2–J4; J1 quay đế; màu đầu kẹp biểu thị J5", fill="#475467",
                      font=("Segoe UI", 9))
        lengths = [76, 64, 52]
        x, y = w * 0.50, h - 28
        c.create_rectangle(x - 28, y, x + 28, y + 12, fill="#344054", outline="")
        c.create_oval(x - 9, y - 9, x + 9, y + 9, fill="#344054", outline="")
        total_angle = -90.0
        vals = [self.joint_values.get(i, 0.0) for i in (2, 3, 4)]
        for i, length in enumerate(lengths):
            total_angle += vals[i]
            rad = math.radians(total_angle)
            nx = x + length * math.cos(rad)
            ny = y + length * math.sin(rad)
            c.create_line(x, y, nx, ny, fill="#1570ef" if i == 0 else "#12b76a", width=8,
                          capstyle=tk.ROUND)
            node_color = "#fdb022" if i == 0 else self._gripper_color()
            c.create_oval(nx - 9, ny - 9, nx + 9, ny + 9, fill=node_color, outline="#344054", width=1)
            c.create_text(nx + 10, ny - 12, text=f"J{i+2}: {vals[i]:.0f}°", anchor="sw",
                          fill="#344054", font=("Segoe UI", 8, "bold"))
            x, y = nx, ny
        head_color = self._gripper_color()
        c.create_oval(x - 11, y - 11, x + 11, y + 11, fill=head_color, outline="#101828", width=2)
        grip_level = float(self.gripper_level_var.get())
        grip_label = "OPEN" if grip_level <= 0.5 else ("CLOSED" if grip_level >= 99.5 else f"{grip_level:.0f}%")
        c.create_text(x + 14, y + 14, text=f"J5 {grip_label}", anchor="nw", fill=head_color,
                      font=("Segoe UI", 8, "bold"))

    def _gripper_color(self) -> str:
        level = float(self.gripper_level_var.get())
        if level <= 0.5:
            return "#12b76a"  # open / released
        if level >= 99.5:
            return "#f04438"  # close command
        return "#f79009"      # intermediate commanded position


    def _send_jog(self, idx: int) -> None:
        self._send_axis_jog(idx)

    def refresh_ports(self) -> None:
        ports = []
        if list_ports is not None:
            try:
                ports = [p.device for p in list_ports.comports()]
            except Exception:
                pass
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set(ports[0])
        elif not ports:
            self.port_var.set("")

    def toggle_connection(self) -> None:
        if self.serial_link.connected:
            if self.cycle_thread and self.cycle_thread.is_alive():
                messagebox.showwarning("UART", "Hãy nhấn STOP và chờ chu trình dừng trước khi ngắt UART.")
                return
            self.serial_link.disconnect()
            self.hardware_armed = False
            self.connect_btn.configure(text="Kết nối")
            self.status_var.set("Đã ngắt kết nối")
            self._log("UART disconnected")
            return
        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("UART", "Không tìm thấy cổng serial. Kiểm tra USB và nhấn Làm mới.")
            return
        try:
            baud = int(self.baud_var.get())
            if baud <= 0:
                raise ValueError("Baudrate phải lớn hơn 0")
            self.serial_link.connect(port, baud)
            self.hardware_armed = False
            self.connect_btn.configure(text="Ngắt kết nối")
            self.serial_link.send("STATUS")
            self._save_config()
        except Exception as exc:
            messagebox.showerror("Không thể kết nối", str(exc))

    def load_urdf(self) -> None:
        path = filedialog.askopenfilename(title="Chọn file URDF", filetypes=[("URDF", "*.urdf"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            names = self.viewer.load(path, self.joint_count)
            self.urdf_var.set(f"Đã tải: {Path(path).name}\nMap URDF J1 base + J2/J3/J4 arm: " + ", ".join(names[:4]) + " (J5 gripper mapped if a 5th revolute joint exists)")
            self.viewer.set_angles(self.joint_values)
            self._log(f"Đã mở mô hình URDF: {path}")
        except Exception as exc:
            self.viewer.close()
            messagebox.showerror("Không tải được URDF", str(exc))

    def _get_program(self) -> list[Instruction]:
        source = self.editor.get("1.0", "end-1c")
        instructions: list[Instruction] = []
        for line_no, line in enumerate(source.splitlines(), start=1):
            try:
                instruction = parse_instruction(line, self.joint_count, self.min_deg, self.max_deg,
                                                 self.gripper_min_deg, self.gripper_max_deg,
                                                 self.gripper_open_deg, self.gripper_close_deg)
            except CommandError as exc:
                raise CommandError(f"Dòng {line_no}: {exc}") from exc
            if instruction:
                instructions.append(instruction)
        if not instructions:
            raise CommandError("Chương trình không có lệnh để chạy.")
        return instructions

    def start_cycle(self) -> None:
        if self.emergency_latched:
            messagebox.showwarning("E-stop đang khóa", "Hãy kiểm tra robot và nhấn Reset E-stop trước khi chạy.")
            return
        if self.cycle_thread and self.cycle_thread.is_alive():
            return
        dry = self.dry_run_var.get()
        if not dry and not self.serial_link.connected:
            messagebox.showwarning("Chưa kết nối", "Kết nối ESP32 hoặc bật 'Chỉ mô phỏng – không gửi UART'.")
            return
        if not dry and not self.hardware_armed:
            messagebox.showwarning("Servo chưa ARM", "Nhấn ARM SERVO sau khi kiểm tra nguồn, E-stop và vùng làm việc.")
            return
        try:
            instructions = self._get_program()
        except CommandError as exc:
            messagebox.showerror("Lỗi chương trình", str(exc))
            return
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        repeat = self.repeat_var.get()
        self.cycle_thread = threading.Thread(target=self._cycle_worker, args=(instructions, dry, repeat), daemon=True,
                                             name="cycle-runner")
        self.cycle_thread.start()
        self._log(f"Bắt đầu chu trình ({len(instructions)} lệnh).")

    def _cycle_worker(self, instructions: list[Instruction], dry: bool, repeat: bool) -> None:
        completed = 0
        halted_by_stop = False
        try:
            while not self.stop_event.is_set() and not halted_by_stop:
                for ins in instructions:
                    if self.stop_event.is_set():
                        break
                    if ins.kind == "wait":
                        self.events.put(("log", f"WAIT {ins.seconds:g}s"))
                        if self.stop_event.wait(ins.seconds or 0):
                            break
                    elif ins.kind == "stop":
                        if not dry:
                            self.serial_link.send_and_wait_ack("STOP", 2.0, self.stop_event)
                        self.events.put(("log", "STOP trong chương trình: kết thúc chu trình tại checkpoint này."))
                        halted_by_stop = True
                        break
                    else:
                        assert ins.joints is not None
                        if not dry:
                            self.serial_link.send_and_wait_ack(ins.raw, ACK_TIMEOUT_S, self.stop_event)
                        self.events.put(("sim", json.dumps(ins.joints)))
                        completed += 1
                        self.events.put(("log", f"Hoàn tất: {ins.raw}" + (" [SIM]" if dry else " [ESP32 ACK]")))
                if not repeat or self.stop_event.is_set() or halted_by_stop:
                    break
            detail = "Đã gặp lệnh STOP trong chương trình." if halted_by_stop else ""
            self.events.put(("cycle_done", f"Chu trình kết thúc. Số lệnh chuyển động đã chạy: {completed}. {detail}".strip()))
        except InterruptedError:
            self.events.put(("cycle_done", "Chu trình đã dừng theo yêu cầu."))
        except Exception as exc:
            self.events.put(("cycle_error", str(exc)))

    def stop_cycle(self) -> None:
        self.stop_event.set()
        if self.serial_link.connected:
            try:
                self.serial_link.send("STOP")
            except Exception as exc:
                self._log(f"Không gửi được STOP: {exc}")
        self._log("Đã yêu cầu STOP. ESP32 sẽ giữ góc đặt hiện tại.")

    def emergency_stop(self) -> None:
        self.emergency_latched = True
        self.hardware_armed = False
        self.stop_event.set()
        if self.serial_link.connected:
            try:
                self.serial_link.send("ESTOP")
            except Exception as exc:
                self._log(f"Lỗi gửi ESTOP: {exc}")
        self.status_var.set("EMERGENCY LATCHED – kiểm tra E-stop vật lý")
        self._log("!!! Đã gửi ESTOP phần mềm qua UART. Không thay thế nút/ngắt nguồn E-stop phần cứng.")
        messagebox.showwarning("EMERGENCY STOP",
                               "Đã gửi ESTOP qua UART (nếu đang kết nối). Đây KHÔNG phải mạch dừng khẩn cấp an toàn.\n\n"
                               "Nếu có nguy hiểm, dùng nút E-stop phần cứng để ngắt nguồn servo.")

    def arm_servos(self) -> None:
        if self.dry_run_var.get():
            self._log("Đang ở chế độ mô phỏng; ARM phần cứng không được gửi.")
            return
        if not self.serial_link.connected:
            messagebox.showwarning("ARM servo", "Hãy kết nối ESP32 trước.")
            return
        if self.emergency_latched:
            messagebox.showwarning("ARM servo", "E-stop đang khóa. Hãy kiểm tra an toàn và RESET trước.")
            return
        threading.Thread(target=self._arm_worker, daemon=True, name="arm-servos").start()

    def _arm_worker(self) -> None:
        try:
            reply = self.serial_link.send_and_wait_ack("ARM", 2.0, threading.Event())
            self.events.put(("arm_done", reply))
        except Exception as exc:
            self.events.put(("arm_error", str(exc)))

    def reset_emergency(self) -> None:
        if not self.emergency_latched:
            self._log("Khóa E-stop trên dashboard hiện không được kích hoạt.")
            return
        if self.serial_link.connected:
            # Reset the physical controller even when the dashboard is in dry-run mode.
            threading.Thread(target=self._reset_worker, daemon=True, name="reset-estop").start()
            return
        if self.dry_run_var.get():
            self.emergency_latched = False
            self.status_var.set("Mô phỏng – đã reset khóa local")
            self._log("Đã reset khóa E-stop trong mô phỏng local (không gửi UART).")
            return
        messagebox.showwarning("Reset E-stop", "Cần kết nối ESP32; xác nhận E-stop vật lý đã nhả.")

    def _reset_worker(self) -> None:
        try:
            reply = self.serial_link.send_and_wait_ack("RESET", 2.0, threading.Event())
            self.events.put(("reset_done", reply))
        except Exception as exc:
            self.events.put(("reset_error", str(exc)))

    def open_file(self) -> None:
        path = filedialog.askopenfilename(title="Mở chu trình",
                                          filetypes=[("Robot cycle", "*.rbt *.gcode *.txt"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            data = Path(path).read_text(encoding="utf-8")
            self.editor.delete("1.0", "end")
            self.editor.insert("1.0", data)
            self.current_file = path
            self._log(f"Đã mở file: {path}")
        except Exception as exc:
            messagebox.showerror("Mở file", str(exc))

    def save_file(self) -> None:
        if not self.current_file:
            self.save_file_as()
        else:
            self._write_file(self.current_file)

    def save_file_as(self) -> None:
        path = filedialog.asksaveasfilename(title="Lưu chu trình", defaultextension=".rbt",
                                            filetypes=[("Robot cycle", "*.rbt"), ("G-code text", "*.gcode"), ("Text", "*.txt")])
        if path:
            self._write_file(path)

    def _write_file(self, path: str) -> None:
        try:
            Path(path).write_text(self.editor.get("1.0", "end-1c"), encoding="utf-8")
            self.current_file = path
            self._log(f"Đã lưu: {path}")
        except Exception as exc:
            messagebox.showerror("Lưu file", str(exc))

    def _log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{stamp}] {message}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _apply_angle_update(self, angles: dict[int, float]) -> None:
        self.joint_values.update(angles)
        for idx, value in angles.items():
            if 1 <= idx <= 4 and idx <= len(self.joint_vars):
                self.joint_vars[idx - 1].set(value)
        if 5 in angles:
            self._set_gripper_level(self._gripper_level_for_angle(angles[5]), send=False)
        self.viewer.set_angles(angles)
        self._draw_arm()
        self._draw_heading()

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "rx":
                    self._log(f"RX ← {payload}")
                    upper_payload = payload.upper()
                    if upper_payload.startswith("READY"):
                        self.status_var.set("ESP32 sẵn sàng – DISARMED")
                        self.hardware_armed = False
                    elif upper_payload.startswith("EVENT ESTOP"):
                        self.emergency_latched = True
                        self.hardware_armed = False
                        self.status_var.set("ESP32 E-STOP LATCHED")
                    elif upper_payload.startswith("STATUS "):
                        self.hardware_armed = "ARMED=1" in upper_payload
                        if "ESTOP=1" in upper_payload:
                            self.emergency_latched = True
                        status_angles = parse_status_angles(payload)
                        if status_angles:
                            self._apply_angle_update(status_angles)
                elif kind == "tx":
                    self._log(f"TX → {payload}")
                elif kind == "status":
                    self.status_var.set(payload)
                    self._log(payload)
                elif kind == "error":
                    self._log(payload)
                elif kind == "log":
                    self._log(payload)
                elif kind == "sim":
                    angles = {int(k): float(v) for k, v in json.loads(payload).items()}
                    self._apply_angle_update(angles)
                    self.viewer.set_angles(angles)
                elif kind == "cycle_done":
                    self._log(payload)
                    self.start_btn.configure(state="normal")
                elif kind == "cycle_error":
                    self._log(f"LỖI CHU TRÌNH: {payload}")
                    self.start_btn.configure(state="normal")
                    if self.serial_link.connected:
                        try:
                            self.serial_link.send("STOP")
                        except Exception:
                            pass
                elif kind == "reset_done":
                    self.emergency_latched = False
                    self.hardware_armed = False
                    self.status_var.set("ESP32 đã RESET – cần ARM lại")
                    self._log(f"Reset E-stop thành công: {payload}")
                elif kind == "reset_error":
                    self._log(f"Không reset được E-stop: {payload}")
                    messagebox.showwarning("Reset E-stop thất bại", payload)
                elif kind == "arm_done":
                    self.hardware_armed = True
                    self.status_var.set("ESP32 ARMED – kiểm soát chuyển động")
                    self._log(f"Servo đã ARM: {payload}")
                elif kind == "arm_error":
                    self.hardware_armed = False
                    self._log(f"Không ARM được servo: {payload}")
                    messagebox.showwarning("ARM servo thất bại", payload)
        except queue.Empty:
            pass
        if self.cycle_thread and not self.cycle_thread.is_alive():
            self.start_btn.configure(state="normal")
        self.root.after(80, self._poll_events)

    def on_close(self) -> None:
        self.stop_event.set()
        if self.serial_link.connected:
            try:
                self.serial_link.send("STOP")
            except Exception:
                pass
        self.serial_link.disconnect()
        self.viewer.close()
        try:
            self._save_config()
        except Exception:
            pass
        self.root.destroy()


class _FloatLabel:
    def __new__(cls, double_var: tk.DoubleVar):
        var = tk.StringVar(value=f"{double_var.get():g}°")
        def update(*_args):
            try:
                var.set(f"{double_var.get():g}°")
            except tk.TclError:
                pass
        double_var.trace_add("write", update)
        return var


def main() -> None:
    root = tk.Tk()
    RobotDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
