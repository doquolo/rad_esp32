from __future__ import annotations

import copy
import json
import math
import queue
import re
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2 as cv
import numpy as np

from camera import (
    RECTIFIED_WIDTH,
    ROBOT_VIEWPORT_WIDTH_MM,
    RobotCameraPicker,
    RectifiedCameraFeed,
    detect_black_gripper_center,
    detect_robot_body_seam_angle,
    detect_apriltag_objects,
    draw_object_detections,
    encode_rgb_ppm,
    validate_camera_origin_px,
)
from comm import SerialLink, list_ports
from common import (
    ACK_TIMEOUT_S,
    APP_TITLE,
    CONFIG_PATH,
    CommandError,
    DEFAULT_BAUD,
    DEFAULT_GRIPPER_CLOSE_DEG,
    DEFAULT_GRIPPER_MAX_DEG,
    DEFAULT_GRIPPER_MIN_DEG,
    DEFAULT_GRIPPER_OPEN_DEG,
    DEFAULT_JOINTS,
    DEFAULT_MAX_DEG,
    DEFAULT_MIN_DEG,
    MAX_MOTION_SPEED_PERCENT,
    MIN_MOTION_SPEED_PERCENT,
    MAX_JOINTS,
    Instruction,
    heading_cardinal,
    parse_instruction,
    parse_status_angles,
)
from invkin import (
    IK_PATH_JUMP_WARN_DEG,
    IK_PATH_APPROACH_MAX_JOINT_STEP_DEG,
    IK_PATH_APPROACH_SPEED_PERCENT,
    IK_PATH_MAX_JOINT_STEP_DEG,
    IK_JOINT_LABELS,
    IK_JUMP_CONFIRM_DEG,
    J1_CALIBRATION_SERVO_ANGLES,
    TCP_CALIBRATION_SIDE_QUOTA,
    TCP_SIDE_CENTER,
    TCP_SIDE_LEFT,
    TCP_SIDE_RIGHT,
    ArmIK,
    TcpCalibrationSample,
    fit_tcp_calibration,
    j1_ik_to_servo_degrees,
    j1_servo_to_ik_degrees,
    parse_urdf_geometry,
    sample_path,
    solve_adaptive_path,
    sine_wave_instructions,
    tcp_calibration_missing_sides,
    tcp_calibration_quota_complete,
    tcp_calibration_side_counts,
    tcp_side_from_xy,
    tool_xy_offset_correction,
    default_geometry,
    validate_tcp_calibration_samples,
    validate_j1_calibration,
)
from viewer import PyBulletViewer

IK_2D_BOUNDARY_STEP_M = 0.006
IK_2D_BOUNDARY_REFINE_M = 0.0005
IK_2D_BOUNDARY_MAX_CELLS = 100
J1_CALIBRATION_SPEED_PERCENT = 10
J1_CALIBRATION_SETTLE_SECONDS = 3.0
J1_CALIBRATION_SAMPLE_COUNT = 5
J1_CALIBRATION_SAMPLE_INTERVAL_S = 0.15
J1_CALIBRATION_SAMPLE_TIMEOUT_S = 15.0
J1_CALIBRATION_STABILITY_DEG = 2.0
J1_CALIBRATION_REACH_STEP_M = 0.001
TCP_CALIBRATION_MIN_SAMPLES = sum(TCP_CALIBRATION_SIDE_QUOTA.values())
TCP_CALIBRATION_MAX_SAMPLES = TCP_CALIBRATION_MIN_SAMPLES
TCP_CALIBRATION_MIN_POSE_CHANGE_DEG = 8.0
ROBOT_EXCLUSION_ARM_RADIUS_MM = 60.0
ROBOT_EXCLUSION_BASE_RADIUS_MM = 75.0
GRIP_SETTLE_WAIT_S = 0.4
# Auto-detect mode parks at this joint pose before and after each move.
CAMERA_HOME_SERVO_DEG = (0.0, -90.0, 90.0, -80.0)
# Autopilot: a detected tag held still this long triggers an automatic pick & place.
AUTOPILOT_DEFAULT_DWELL_S = 5.0
AUTOPILOT_STABLE_MOVE_PX = 12.0
# Experimental visual-servo alignment for autopilot picks (black gripper).
VISION_ALIGN_MIN_HOVER_MM = 20.0
VISION_ALIGN_DESCEND_STEP_MM = 10.0
VISION_ALIGN_TOLERANCE_MM = 3.5
VISION_ALIGN_MAX_CORRECTION_MM = 10.0
VISION_ALIGN_MAX_TOTAL_CORRECTIONS = 3
VISION_ALIGN_MAX_CYCLES = 10
VISION_ALIGN_SPEED_PERCENT = 50
VISION_ALIGN_SETTLE_S = 0.35
VISION_ALIGN_SEARCH_RADIUS_MM = 35.0
VISION_ALIGN_DARK_THRESHOLD = 85
VISION_ALIGN_TAG_MARGIN_PX = 8


class RobotDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x720")
        self.root.minsize(960, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.camera_feed = RectifiedCameraFeed()
        self.camera_picker = RobotCameraPicker()
        self._camera_origin_load_error: str | None = None
        self._camera_grip_clearance_load_error: str | None = None
        self._camera_grip_sequence_active = False
        self._camera_calibrating = False
        self._camera_calibrating_tcp = False
        self._camera_tcp_calibration_samples: list[TcpCalibrationSample] = []
        self._camera_j1_calibration_active = False
        self._camera_j1_cancel_event: threading.Event | None = None
        self._camera_j1_original_frame_angle = 0.0
        self._camera_j1_original_calibration: list[tuple[float, float]] | None = None
        self._camera_image_region: tuple[float, float, int, int, int, int] | None = None
        self._camera_progress_active = False
        self.camera_feed_status_var = tk.StringVar(value="Camera stopped.")
        self.camera_action_status_var = tk.StringVar(
            value="Mark the J1 origin, then run the automatic seam-based J1 calibration."
        )
        self.serial_link = SerialLink(self.events.put)
        self.viewer = PyBulletViewer(self._ik_add_3d_point)
        self.joint_count = DEFAULT_JOINTS
        self.min_deg, self.max_deg = DEFAULT_MIN_DEG, DEFAULT_MAX_DEG
        self.joint_vars: list[tk.DoubleVar] = []
        self.joint_scales: list[tk.Scale] = []
        self.gripper_min_deg = DEFAULT_GRIPPER_MIN_DEG
        self.gripper_max_deg = DEFAULT_GRIPPER_MAX_DEG
        self.gripper_open_deg = DEFAULT_GRIPPER_OPEN_DEG
        self.gripper_close_deg = DEFAULT_GRIPPER_CLOSE_DEG
        self.gripper_level_var = tk.DoubleVar(value=0.0)  # 0 = open/release, 100 = close command
        self.camera_grip_mode_var = tk.BooleanVar(value=False)
        self.camera_pick_mode_var = tk.StringVar(value="manual")
        self.camera_autopilot_var = tk.BooleanVar(value=False)
        self.autopilot_dwell_var = tk.StringVar(value=f"{AUTOPILOT_DEFAULT_DWELL_S:g}")
        self.autopilot_dwell_seconds = AUTOPILOT_DEFAULT_DWELL_S
        self._autopilot_track: dict[int, tuple[float, float, float]] = {}
        self.camera_vision_align_var = tk.BooleanVar(value=False)
        self._camera_vision_align_active = False
        self._camera_vision_align_cancel: threading.Event | None = None
        self._detected_objects: list = []
        self._detected_objects_at = 0.0
        self._picked_object = None
        self._deposit_box_px: tuple[int, int, int, int] | None = None
        self._deposit_drag_start: tuple[int, int] | None = None
        self._deposit_drag_current: tuple[int, int] | None = None
        self._deposit_drag_canvas: tuple[int, int] | None = None
        self._camera_pick_place_active = False
        self._camera_home_sequence_active = False
        self.grip_clearance_mm = 10.0
        self.grip_clearance_var = tk.StringVar(value="10")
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
        self.dry_run_var.trace_add("write", self._camera_dry_run_changed)
        self.repeat_var = tk.BooleanVar(value=False)
        self.dark_mode_var = tk.BooleanVar(value=False)
        self.port_var = tk.StringVar()
        self.baud_var = tk.StringVar(value=str(DEFAULT_BAUD))
        self.viewer_mode_var = tk.StringVar(value="embedded")
        self.ik_urdf_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Mô phỏng local – chưa kết nối ESP32")
        self.urdf_var = tk.StringVar(value="Đang tải mô hình URDF…")
        self.heading_var = tk.StringVar(value="0.0°  |  N")

        self._ik_init_state()
        self._load_config()
        self._load_ik_config()
        self._build_ui()
        self.refresh_ports()
        self._load_default_viewer()
        self._apply_theme()
        self._render_viewer_loop()
        self._render_camera_loop()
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
            self.dark_mode_var.set(bool(cfg.get("dark_mode", False)))
            camera_cfg = cfg.get("camera", {})
            if isinstance(camera_cfg, dict):
                try:
                    angle_deg = float(camera_cfg.get("frame_angle_deg", 0.0))
                except (TypeError, ValueError):
                    angle_deg = 0.0
                self.camera_picker.frame_angle_rad = math.radians(
                    angle_deg if math.isfinite(angle_deg) else 0.0
                )
                try:
                    offset_mm = tuple(
                        float(value) for value in camera_cfg.get("xy_offset_mm", (0.0, 0.0))
                    )
                except (TypeError, ValueError):
                    offset_mm = ()
                if len(offset_mm) == 2 and all(math.isfinite(value) for value in offset_mm):
                    self.camera_picker.xy_offset_mm = (offset_mm[0], offset_mm[1])
                else:
                    self._camera_origin_load_error = "Saved camera XY offset is invalid; using 0, 0."
                    self.camera_picker.xy_offset_mm = (0.0, 0.0)
                saved_origin = camera_cfg.get("origin_px")
                if saved_origin is not None:
                    try:
                        self.camera_picker.origin = validate_camera_origin_px(saved_origin)
                    except ValueError as exc:
                        self._camera_origin_load_error = (
                            f"Saved J1 camera origin is invalid: {exc}"
                        )
                try:
                    clearance = float(camera_cfg.get("grip_clearance_mm", 10.0))
                    if not math.isfinite(clearance) or not 1.0 <= clearance <= 100.0:
                        raise ValueError
                    self.grip_clearance_mm = clearance
                    self.grip_clearance_var.set(f"{clearance:g}")
                except (TypeError, ValueError):
                    self._camera_grip_clearance_load_error = (
                        "Saved grip clearance is invalid; using 10 mm."
                    )
                    self.grip_clearance_var.set("10")
                try:
                    dwell = float(
                        camera_cfg.get("autopilot_dwell_s", AUTOPILOT_DEFAULT_DWELL_S)
                    )
                    if not math.isfinite(dwell) or dwell <= 0:
                        raise ValueError
                    self.autopilot_dwell_seconds = dwell
                except (TypeError, ValueError):
                    self.autopilot_dwell_seconds = AUTOPILOT_DEFAULT_DWELL_S
                self.autopilot_dwell_var.set(f"{self.autopilot_dwell_seconds:g}")
                try:
                    deposit_z = camera_cfg.get("deposit_z_mm")
                    if deposit_z is None:
                        self.ik_deposit_z_var.set("")
                    else:
                        deposit_z = float(deposit_z)
                        if not math.isfinite(deposit_z):
                            raise ValueError
                        self.ik_deposit_z_var.set(f"{deposit_z:g}")
                except (TypeError, ValueError):
                    self.ik_deposit_z_var.set("")
            viewer_mode = cfg.get("viewer_mode", "embedded")
            self.viewer_mode_var.set(viewer_mode if viewer_mode in ("embedded", "external") else "embedded")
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
            self.dry_run_var.set(bool(cfg.get("dry_run", False)))
            self.repeat_var.set(bool(cfg.get("repeat", False)))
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
            "dark_mode": bool(self.dark_mode_var.get()),
            "viewer_mode": self.viewer_mode_var.get(),
            "dry_run": bool(self.dry_run_var.get()),
            "repeat": bool(self.repeat_var.get()),
            "protocol": "ASCII_UART_LF",
            "ik": self._ik_config_dict(),
            "camera": {
                "frame_angle_deg": math.degrees(self.camera_picker.frame_angle_rad),
                "origin_px": self.camera_picker.origin,
                "xy_offset_mm": list(self.camera_picker.xy_offset_mm),
                "grip_clearance_mm": self.grip_clearance_mm,
                "autopilot_dwell_s": self.autopilot_dwell_seconds,
                "deposit_z_mm": self._camera_deposit_z_setting(),
            },
        }
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open program…", command=self.open_file)
        file_menu.add_command(label="Save program", command=self.save_file)
        file_menu.add_command(label="Save program as…", command=self.save_file_as)
        menu.add_cascade(label="File", menu=file_menu)
        robot_menu = tk.Menu(menu, tearoff=False)
        robot_menu.add_command(label="Refresh ports", command=self.refresh_ports)
        robot_menu.add_command(label="Connect / Disconnect", command=self.toggle_connection)
        robot_menu.add_command(label="Arm servos", command=self.arm_servos)
        robot_menu.add_command(label="Reset E-stop", command=self.reset_emergency)
        menu.add_cascade(label="Robot", menu=robot_menu)
        preferences_menu = tk.Menu(menu, tearoff=False)
        preferences_menu.add_command(label="Settings…", command=self.open_settings)
        preferences_menu.add_checkbutton(
            label="Dark mode", variable=self.dark_mode_var, command=self._toggle_theme
        )
        menu.add_cascade(label="Preferences", menu=preferences_menu)
        self.menubar = menu
        self.root.configure(menu=menu)

        top = ttk.Frame(self.root, padding=(8, 5))
        top.pack(fill="x")
        ttk.Label(top, text="PORT").pack(side="left", padx=(0, 4))
        self.port_combo = ttk.Combobox(top, textvariable=self.port_var, width=16, state="readonly")
        self.port_combo.pack(side="left")
        ttk.Button(top, text="↻", width=3, command=self.refresh_ports).pack(side="left", padx=3)
        self.connect_btn = ttk.Button(top, text="Kết nối", command=self.toggle_connection)
        self.connect_btn.pack(side="left", padx=3)
        self.arm_btn = ttk.Button(top, text="ARM", command=self.arm_servos)
        self.arm_btn.pack(side="left", padx=3)
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=5)
        self.start_btn = ttk.Button(top, text="▶ Start", command=self.start_cycle)
        self.start_btn.pack(side="left", padx=3)
        ttk.Button(top, text="■ Stop", command=self.stop_cycle).pack(side="left", padx=3)
        self.estop_btn = tk.Button(top, text="⚠ E-STOP", command=self.emergency_stop, padx=8)
        self.estop_btn.pack(side="left", padx=3)
        ttk.Label(top, textvariable=self.status_var).pack(side="right", padx=(8, 2))
        ttk.Button(top, text="⚙ Settings", command=self.open_settings).pack(side="right", padx=3)

        self.mode_nb = ttk.Notebook(self.root)
        self.mode_nb.pack(fill="both", expand=True, padx=7, pady=(0, 4))
        self.robot_tab = ttk.Frame(self.mode_nb, padding=5)
        self.prog_tab = ttk.Frame(self.mode_nb, padding=5)
        self.camera_tab = ttk.Frame(self.mode_nb, padding=5)
        self.mode_nb.add(self.robot_tab, text="Robot")
        self.mode_nb.add(self.prog_tab, text="Program")
        self.mode_nb.add(self.camera_tab, text="Camera")
        self._build_robot_tab(self.robot_tab)
        self._build_program_tab(self.prog_tab)
        self._build_camera_tab(self.camera_tab)
        self.mode_nb.bind("<<NotebookTabChanged>>", self._on_mode_changed)
        self.root.bind("<Return>", self._ik_2d_return)

        log_frame = ttk.LabelFrame(self.root, text="UART / Activity", padding=4)
        log_frame.pack(fill="x", padx=7, pady=(0, 5))
        self.log = tk.Text(log_frame, height=3, state="disabled", font=("Consolas", 9), wrap="word")
        self.log.pack(fill="both", expand=True)

    def _build_robot_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        body = ttk.Panedwindow(tab, orient="horizontal")
        body.grid(row=0, column=0, sticky="nsew")
        jog_panel = ttk.Frame(body, padding=(3, 0, 6, 0), width=275)
        self.ik_tab = ttk.Frame(body, padding=4)
        body.add(jog_panel, weight=1)
        body.add(self.ik_tab, weight=3)
        ttk.Label(jog_panel, text="JOINTS", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 3))
        self.slider_container = ttk.Frame(jog_panel)
        self.slider_container.pack(fill="x", expand=False, pady=(1, 2))
        self._build_sliders()
        self._build_gripper_controls(jog_panel)
        ttk.Label(jog_panel, text="Heading / J1", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(7, 0))
        ttk.Label(jog_panel, textvariable=self.heading_var).pack(anchor="w")
        ttk.Label(jog_panel, text="The 3D view shows the approximate outer reach. "
                  "Targets also respect all joint limits.", wraplength=255,
                  justify="left").pack(anchor="w", pady=(4, 0))
        self._build_ik_tab(self.ik_tab)

    def _build_program_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)
        file_bar = ttk.Frame(self.prog_tab)
        file_bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(file_bar, text="Robot program", font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(file_bar, text="Mở", command=self.open_file).pack(side="right", padx=2)
        ttk.Button(file_bar, text="Lưu", command=self.save_file).pack(side="right", padx=2)
        ttk.Button(file_bar, text="Lưu thành…", command=self.save_file_as).pack(side="right", padx=2)

        quick_bar = ttk.LabelFrame(self.prog_tab, text="Chèn lệnh nhanh", padding=5)
        quick_bar.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        ttk.Button(quick_bar, text="＋ Add checkpoint", command=self.add_checkpoint_to_program).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="WAIT 1.0", command=lambda: self.insert_program_command("WAIT 1.0")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="STOP", command=lambda: self.insert_program_command("STOP")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="GRIP OPEN", command=lambda: self.insert_program_command("GRIP OPEN")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="GRIP CLOSE", command=lambda: self.insert_program_command("GRIP CLOSE")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="MOVE template", command=lambda: self.insert_program_command("MOVE J1=0 J2=0 J3=0 J4=0 J5=90")).pack(side="left", padx=2)

        editor_frame = ttk.Frame(self.prog_tab)
        editor_frame.grid(row=2, column=0, sticky="nsew", pady=(5, 4))
        self.editor = tk.Text(editor_frame, wrap="none", undo=True, font=("Consolas", 10), height=12)
        yscroll = ttk.Scrollbar(editor_frame, orient="vertical", command=self.editor.yview)
        xscroll = ttk.Scrollbar(editor_frame, orient="horizontal", command=self.editor.xview)
        self.editor.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.editor.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        editor_frame.rowconfigure(0, weight=1)
        editor_frame.columnconfigure(0, weight=1)
        self.editor.insert("1.0", self._default_program())

        options = ttk.Frame(self.prog_tab)
        options.grid(row=3, column=0, sticky="ew")
        ttk.Checkbutton(options, text="Repeat program", variable=self.repeat_var).pack(side="left")
        ttk.Checkbutton(options, text="Dry run — do not send UART",
                        variable=self.dry_run_var).pack(side="left", padx=12)

        syntax = ttk.LabelFrame(self.prog_tab, text="Quick syntax", padding=5)
        syntax.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(syntax, text="J1 45 | J2 -20 | J3 30 | J4 10 | J5 30 | MOVE J1=45 J2=-20 | GRIP OPEN/CLOSE | WAIT 1.0 | STOP",
                  font=("Consolas", 9), wraplength=1050).pack(anchor="w")

    def _build_camera_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(3, weight=1)
        controls = ttk.Frame(tab)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        self.camera_start_btn = ttk.Button(controls, text="Start camera", command=self._camera_start)
        self.camera_start_btn.pack(side="left", padx=(0, 4))
        self.camera_stop_btn = ttk.Button(
            controls, text="Stop camera", command=self._camera_stop, state="disabled"
        )
        self.camera_stop_btn.pack(side="left", padx=4)
        self.camera_calibrate_btn = ttk.Button(
            controls, text="Calibrate J1 origin", command=self._camera_calibrate_origin
        )
        self.camera_calibrate_btn.pack(side="left", padx=4)
        self.camera_calibrate_j1_btn = ttk.Button(
            controls, text="Auto-calibrate J1", command=self._camera_calibrate_j1_range
        )
        self.camera_calibrate_j1_btn.pack(side="left", padx=4)
        self.camera_calibrate_tcp_btn = ttk.Button(
            controls, text="TCP align", command=self._camera_calibrate_tcp
        )
        self.camera_calibrate_tcp_btn.pack(side="left", padx=4)
        ttk.Button(
            controls, text="Clear J1 calibration", command=self._camera_clear_j1_calibration
        ).pack(side="left", padx=4)
        ttk.Button(controls, text="Clear target", command=self._camera_clear_target).pack(
            side="left", padx=4
        )
        self.camera_move_btn = ttk.Button(
            controls, text="Move to target · Enter", command=self._camera_move_target
        )
        self.camera_move_btn.pack(side="left", padx=4)
        ttk.Label(controls, text="Z plane (mm)").pack(side="left", padx=(14, 3))
        ttk.Entry(controls, textvariable=self.ik_pick_z_var, width=7).pack(side="left")
        ttk.Label(controls, text="Deposit Z (mm)").pack(side="left", padx=(10, 3))
        ttk.Entry(controls, textvariable=self.ik_deposit_z_var, width=7).pack(side="left")
        ttk.Label(controls, text="Move speed %").pack(side="left", padx=(12, 3))
        ttk.Spinbox(
            controls, from_=MIN_MOTION_SPEED_PERCENT, to=MAX_MOTION_SPEED_PERCENT,
            increment=10, width=6, textvariable=self.ik_speed_var
        ).pack(side="left")

        detect_controls = ttk.LabelFrame(tab, text="Object pick mode", padding=(5, 3))
        detect_controls.grid(row=1, column=0, sticky="ew", pady=(0, 5))
        ttk.Radiobutton(
            detect_controls,
            text="Manual pick",
            variable=self.camera_pick_mode_var,
            value="manual",
            command=self._camera_pick_mode_changed,
        ).pack(side="left", padx=3)
        ttk.Radiobutton(
            detect_controls,
            text="Auto-detect AprilTag",
            variable=self.camera_pick_mode_var,
            value="auto",
            command=self._camera_pick_mode_changed,
        ).pack(side="left", padx=3)
        self.autopilot_check = ttk.Checkbutton(
            detect_controls,
            text="Autopilot",
            variable=self.camera_autopilot_var,
            command=self._camera_autopilot_toggled,
            state="normal" if self._camera_auto_detect_enabled() else "disabled",
        )
        self.autopilot_check.pack(side="left", padx=(10, 2))
        ttk.Label(detect_controls, text="Hold (s)").pack(side="left", padx=(4, 2))
        self.autopilot_dwell_spinbox = ttk.Spinbox(
            detect_controls,
            from_=1,
            to=120,
            increment=1,
            width=4,
            textvariable=self.autopilot_dwell_var,
        )
        self.autopilot_dwell_spinbox.pack(side="left")
        self.autopilot_dwell_spinbox.bind(
            "<FocusOut>", self._camera_autopilot_commit_dwell
        )
        self.autopilot_dwell_spinbox.bind(
            "<Return>", self._camera_autopilot_commit_dwell_enter
        )
        self.vision_align_check = ttk.Checkbutton(
            detect_controls,
            text="Vision align (exp)",
            variable=self.camera_vision_align_var,
        )
        self.vision_align_check.pack(side="left", padx=(10, 2))
        ttk.Label(
            detect_controls,
            text="Only AprilTags (tagStandard41h12) are marked; other items are ignored. "
                 "Click a tag to pick it (✓). Drag a rectangle to define the deposit zone, "
                 "then press Enter to pick & place.",
            foreground="#667085",
        ).pack(side="left", padx=8)

        grip_controls = ttk.LabelFrame(tab, text="J5 Grip", padding=(5, 3))
        grip_controls.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        self.camera_grip_open_btn = ttk.Button(
            grip_controls,
            text="OPEN",
            command=lambda: self._set_gripper_level(0, send=True),
        )
        self.camera_grip_open_btn.pack(side="left", padx=3)
        self.camera_grip_close_btn = ttk.Button(
            grip_controls,
            text="CLOSE",
            command=lambda: self._set_gripper_level(100, send=True),
        )
        self.camera_grip_close_btn.pack(side="left", padx=3)
        ttk.Checkbutton(
            grip_controls,
            text="Grip mode",
            variable=self.camera_grip_mode_var,
        ).pack(side="left", padx=8)
        ttk.Label(grip_controls, text="Clearance +mm").pack(side="left", padx=(8, 3))
        self.grip_clearance_spinbox = ttk.Spinbox(
            grip_controls,
            from_=1,
            to=100,
            increment=1,
            width=5,
            textvariable=self.grip_clearance_var,
        )
        self.grip_clearance_spinbox.pack(side="left")
        self.grip_clearance_spinbox.bind(
            "<FocusOut>", self._camera_commit_grip_clearance
        )
        self.grip_clearance_spinbox.bind(
            "<Return>", self._camera_commit_grip_clearance_enter
        )
        ttk.Button(
            grip_controls, text="⚙ Grip settings", command=self.open_gripper_settings
        ).pack(side="left", padx=(8, 3))
        ttk.Label(
            grip_controls,
            text="Close angle sets the grip position; force is not measured.",
            foreground="#667085",
        ).pack(side="left", padx=8)

        status = ttk.Frame(tab)
        status.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(status, textvariable=self.camera_feed_status_var).pack(anchor="w")
        self.camera_progress = ttk.Progressbar(
            status, mode="indeterminate", length=110, maximum=100
        )
        self.camera_progress.pack(side="right", padx=4)
        self.camera_progress.pack_forget()
        self.camera_tcp_finish_btn = ttk.Button(
            status,
            text=f"Finish TCP (0/{TCP_CALIBRATION_MAX_SAMPLES})",
            command=self._camera_finish_tcp_calibration,
            state="disabled",
        )
        self.camera_tcp_finish_btn.pack(side="right", padx=4)
        ttk.Label(status, textvariable=self.camera_action_status_var, foreground="#175cd3").pack(anchor="w")

        self.camera_canvas = tk.Canvas(
            tab, highlightthickness=0, background="#101828", cursor="crosshair"
        )
        self.camera_canvas.grid(row=3, column=0, sticky="nsew")
        self.camera_canvas.bind("<Configure>", self._camera_canvas_configured)
        self.camera_canvas.bind("<Button-1>", self._camera_canvas_pick)
        self.camera_canvas.bind("<Button-3>", self._camera_canvas_pick)
        self.camera_canvas.bind("<B1-Motion>", self._camera_canvas_drag)
        self.camera_canvas.bind("<ButtonRelease-1>", self._camera_canvas_release)
        self.camera_canvas.bind("<Return>", self._ik_2d_return)
        self._camera_update_gripper_buttons()

    def open_settings(self) -> None:
        win = getattr(self, "settings_win", None)
        if win is not None and win.winfo_exists():
            win.lift()
            return

        win = self.settings_win = tk.Toplevel(self.root)
        win.title("Dashboard Settings")
        win.geometry("620x500")
        win.minsize(540, 420)
        win.transient(self.root)
        tabs = ttk.Notebook(win)
        tabs.pack(fill="both", expand=True, padx=8, pady=8)

        general = ttk.Frame(tabs, padding=12)
        limits = ttk.Frame(tabs, padding=12)
        ik_settings = ttk.Frame(tabs, padding=12)
        appearance = ttk.Frame(tabs, padding=12)
        tabs.add(general, text="General")
        tabs.add(limits, text="Robot limits")
        tabs.add(ik_settings, text="IK")
        tabs.add(appearance, text="Appearance")
        self.settings_notebook = tabs
        self.settings_limits_tab = limits

        ttk.Label(general, text="Serial baud rate").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Entry(general, textvariable=self.baud_var, width=12).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Checkbutton(general, text="Dry run (do not send UART)",
                        variable=self.dry_run_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(general, text="Repeat program", variable=self.repeat_var).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=5
        )
        ttk.Label(general, text="Autopilot hold time (s)").grid(row=3, column=0, sticky="w", pady=5)
        ttk.Spinbox(general, from_=1, to=120, increment=1, width=10,
                    textvariable=self.autopilot_dwell_var).grid(row=3, column=1, sticky="w", padx=8)
        ttk.Label(general, text="Use dry run to validate a program without moving the robot.",
                  wraplength=500, justify="left").grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))

        values = {
            "min_deg": self.min_deg, "max_deg": self.max_deg,
            "gripper_min_deg": self.gripper_min_deg, "gripper_max_deg": self.gripper_max_deg,
            "gripper_open_deg": self.gripper_open_deg, "gripper_close_deg": self.gripper_close_deg,
        }
        self.settings_limit_vars = {key: tk.StringVar(value=f"{value:g}") for key, value in values.items()}
        labels = (
            ("min_deg", "J1–J4 minimum (°)"), ("max_deg", "J1–J4 maximum (°)"),
            ("gripper_min_deg", "J5 minimum (°)"), ("gripper_max_deg", "J5 maximum (°)"),
            ("gripper_open_deg", "J5 open angle (°)"), ("gripper_close_deg", "J5 close angle (°)"),
        )
        for row, (key, label) in enumerate(labels):
            ttk.Label(limits, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(limits, textvariable=self.settings_limit_vars[key], width=12).grid(
                row=row, column=1, sticky="w", padx=8
            )
        ttk.Label(
            limits,
            text="Configure conservative values appropriate for the physical arm. "
            "J5 close angle sets grip position; hobby servos do not measure gripping force.",
                  wraplength=500).grid(row=len(labels), column=0, columnspan=2, sticky="w", pady=(8, 0))

        ttk.Label(ik_settings, text="Path sample spacing (mm)").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Spinbox(ik_settings, from_=0.5, to=50, increment=0.5, width=10,
                    textvariable=self.ik_path_step_var).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(ik_settings, text="Feedrate override (%)").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Spinbox(ik_settings, from_=MIN_MOTION_SPEED_PERCENT, to=MAX_MOTION_SPEED_PERCENT,
                    increment=10, width=10, textvariable=self.ik_speed_var).grid(
                        row=1, column=1, sticky="w", padx=8
                    )
        ttk.Combobox(ik_settings, textvariable=self.ik_method_var,
                     values=("Thẳng (Linear)", "Spline (Catmull-Rom)"),
                     state="readonly", width=22).grid(row=2, column=1, sticky="w", padx=8, pady=5)
        ttk.Label(ik_settings, text="Interpolation").grid(row=2, column=0, sticky="w", pady=5)
        ttk.Checkbutton(ik_settings, text="Close path", variable=self.ik_closed_var).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=5
        )
        ttk.Button(ik_settings, text="Geometry & joint calibration…",
                   command=self.ik_open_config).grid(row=4, column=0, columnspan=2, sticky="w", pady=(12, 4))

        appearance.columnconfigure(1, weight=1)
        ttk.Label(appearance, text="URDF model file").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Entry(appearance, textvariable=self.ik_urdf_var).grid(
            row=0, column=1, sticky="ew", padx=8
        )
        ttk.Button(appearance, text="Browse…", command=self._browse_urdf).grid(
            row=0, column=2, sticky="w"
        )
        ttk.Label(appearance, text="3D viewer mode").grid(row=1, column=0, sticky="w", pady=5)
        self.viewer_mode_combo = ttk.Combobox(
            appearance, textvariable=self.viewer_mode_var,
            values=("embedded", "external"), state="readonly", width=14
        )
        self.viewer_mode_combo.grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(appearance, text="Embedded uses the dashboard view; external opens PyBullet in its own window.",
                  wraplength=480, justify="left").grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Checkbutton(appearance, text="Dark mode", variable=self.dark_mode_var).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=5
        )

        actions = ttk.Frame(win, padding=(8, 0, 8, 8))
        actions.pack(fill="x")
        ttk.Button(actions, text="Apply", command=self._apply_settings).pack(side="right", padx=(4, 0))
        ttk.Button(actions, text="Close", command=win.destroy).pack(side="right")

    def open_gripper_settings(self) -> None:
        self.open_settings()
        self.settings_notebook.select(self.settings_limits_tab)

    def _apply_settings(self) -> None:
        if self._camera_j1_calibration_active or self._camera_calibrating_tcp:
            messagebox.showwarning(
                "Settings", "Finish camera calibration before changing settings."
            )
            return
        if self.cycle_thread and self.cycle_thread.is_alive():
            messagebox.showwarning("Settings", "Stop the active cycle before changing robot limits or viewer mode.")
            return
        try:
            baud = int(self.baud_var.get())
            limits = {key: float(var.get()) for key, var in self.settings_limit_vars.items()}
            urdf_path = self.ik_urdf_var.get().strip()
            autopilot_dwell = float(self.autopilot_dwell_var.get())
            if baud <= 0:
                raise ValueError("Baud rate must be positive.")
            if not math.isfinite(autopilot_dwell) or autopilot_dwell <= 0:
                raise ValueError("Autopilot hold time must be a positive number of seconds.")
            if not urdf_path or not Path(urdf_path).is_file():
                raise ValueError("Choose an existing URDF model file.")
            if limits["min_deg"] >= limits["max_deg"]:
                raise ValueError("J1–J4 minimum must be below maximum.")
            if limits["gripper_min_deg"] >= limits["gripper_max_deg"]:
                raise ValueError("J5 minimum must be below maximum.")
            if any(not limits["gripper_min_deg"] <= limits[key] <= limits["gripper_max_deg"]
                   for key in ("gripper_open_deg", "gripper_close_deg")):
                raise ValueError("J5 open/close angles must be inside the J5 limits.")
            if not self._is_num(self.ik_path_step_var.get()) or float(self.ik_path_step_var.get()) <= 0:
                raise ValueError("IK path sample spacing must be positive.")
            if self._ik_speed_percent() is None:
                raise ValueError(
                    f"Feedrate override must be an integer from {MIN_MOTION_SPEED_PERCENT} to "
                    f"{MAX_MOTION_SPEED_PERCENT}%."
                )
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Settings", str(exc))
            return

        resolved_urdf = str(Path(urdf_path).resolve())
        if resolved_urdf != self.ik_urdf_path:
            try:
                if not self._activate_urdf(resolved_urdf, save=False):
                    return
            except Exception as exc:
                messagebox.showerror("URDF model", str(exc))
                return

        old_viewer_mode = self.viewer.mode
        for key, value in limits.items():
            setattr(self, key, value)
        self.autopilot_dwell_seconds = autopilot_dwell
        self.autopilot_dwell_var.set(f"{autopilot_dwell:g}")
        active_serial = getattr(self.serial_link, "ser", None)
        if active_serial is not None and active_serial.is_open and active_serial.baudrate != baud:
            self.serial_link.disconnect()
            self.hardware_armed = False
            self.connect_btn.configure(text="Kết nối")
            self.status_var.set("Baud rate changed – reconnect to ESP32")
        self.gripper_open_var.set(self.gripper_open_deg)
        self.gripper_close_var.set(self.gripper_close_deg)
        self._build_sliders()
        self._ik_update_limits()
        self._ik_params_changed()
        if hasattr(self, "viewer_canvas"):
            self.viewer.set_workspace(self.ik.reach(), self.ik.origin)
        try:
            if self.viewer_mode_var.get() != old_viewer_mode or not self.viewer.loaded:
                self._set_viewer_mode(self.viewer_mode_var.get())
        except Exception as exc:
            self.viewer_mode_var.set(self.viewer.mode)
            messagebox.showerror("3D viewer", str(exc))
        self._apply_theme()
        self._save_config()

    def _browse_urdf(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose robot URDF",
            filetypes=[("URDF", "*.urdf"), ("All files", "*.*")]
        )
        if path:
            self.ik_urdf_var.set(path)

    def _set_viewer_mode(self, mode: str) -> None:
        if mode not in ("embedded", "external"):
            raise ValueError("Choose embedded or external viewer mode.")
        if not self.ik_urdf_path:
            raise RuntimeError("Load a URDF before changing viewer mode.")
        names = self._replace_viewer(self.ik_urdf_path, mode)
        self._save_config()

    def _replace_viewer(self, path: str, mode: str) -> list[str]:
        replacement = PyBulletViewer(self._ik_add_3d_point)
        try:
            names = replacement.load(path, self.joint_count, mode=mode)
            replacement.set_angles(self.joint_values)
            replacement.set_workspace(self.ik.reach(), self.ik.origin)
            replacement.set_trajectory([sample["p"] for sample in self.ik_path if sample["ok"]])
        except Exception:
            replacement.close()
            raise
        previous = self.viewer
        self.viewer = replacement
        previous.close()
        self.urdf_var.set(f"{Path(path).name} · {mode} · " + ", ".join(names[:4]))
        return names

    def _expand_viewer(self) -> None:
        try:
            self.viewer_mode_var.set("external")
            self._set_viewer_mode("external")
        except Exception as exc:
            self.viewer_mode_var.set(self.viewer.mode)
            messagebox.showerror("3D viewer", str(exc))

    def _load_default_viewer(self) -> None:
        if not self.ik_urdf_path or not Path(self.ik_urdf_path).is_file():
            self.urdf_var.set("URDF unavailable · load a robot model in Settings")
            return
        try:
            self._set_viewer_mode(self.viewer_mode_var.get())
        except Exception as exc:
            self.urdf_var.set(f"3D unavailable: {exc}")
            self._log(f"3D viewer unavailable: {exc}")

    def _render_viewer_frame(self) -> None:
        if not hasattr(self, "viewer_canvas"):
            return
        if self.ik_2d_view_var.get():
            if self._ik_2d_needs_redraw:
                self._draw_ik_2d_view()
            return
        width, height = self.viewer_canvas.winfo_width(), self.viewer_canvas.winfo_height()
        if width < 2 or height < 2:
            return
        if self.viewer.mode == "external":
            self.viewer_canvas.delete("frame")
            self.viewer_canvas.create_text(
                width / 2, height / 2,
                text="3D viewer is open in a separate PyBullet window.\n"
                     "Switch to Embedded in Settings to return.",
                tags="frame", fill="#d4d4d4" if self.dark_mode_var.get() else "#344054",
                justify="center"
            )
            return
        try:
            scale = min(1.0, 960 / width, 640 / height)
            image_width, image_height = max(1, int(width * scale)), max(1, int(height * scale))
            data = self.viewer.render_frame(image_width, image_height)
            self.viewer_canvas.delete("frame")
            if data is None:
                self.viewer_canvas.create_text(
                    width / 2, height / 2, text=self.urdf_var.get(), tags="frame",
                    fill="#d4d4d4" if self.dark_mode_var.get() else "#344054"
                )
                return
            self.viewer_photo = tk.PhotoImage(data=data, format="PPM")
            image_x = (width - image_width) / 2
            image_y = (height - image_height) / 2
            self.viewer_canvas.create_image(
                image_x, image_y, image=self.viewer_photo, anchor="nw", tags="frame"
            )
            for polyline in self.viewer.project_workspace(image_width, image_height):
                coordinates = []
                for x, y in polyline:
                    coordinates.extend((x + image_x, y + image_y))
                self.viewer_canvas.create_line(
                    *coordinates, fill="#38bdf8", width=1, dash=(3, 4), tags="frame"
                )
        except Exception as exc:
            self.urdf_var.set(f"3D render failed: {exc}")

    def _render_viewer_loop(self) -> None:
        self._render_viewer_frame()
        self.root.after(120, self._render_viewer_loop)

    def _render_camera_loop(self) -> None:
        self._render_camera_frame()
        self.root.after(50, self._render_camera_loop)

    def _render_camera_frame(self) -> None:
        if not hasattr(self, "camera_canvas"):
            return
        canvas = self.camera_canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        frame, status, active = self.camera_feed.snapshot()
        self.camera_feed_status_var.set(status)
        state = self.camera_feed.state
        in_transition = state in ("starting", "stopping")
        if in_transition and not self._camera_progress_active:
            self.camera_progress.pack(side="right", padx=4)
            self.camera_progress.start(12)
            self._camera_progress_active = True
        elif not in_transition and self._camera_progress_active:
            self.camera_progress.stop()
            self.camera_progress.pack_forget()
            self._camera_progress_active = False
        start_text = "Retry camera" if state == "error" else (
            "Restart camera" if state == "stopping" else "Start camera"
        )
        self.camera_start_btn.configure(
            text=start_text,
            state="disabled" if state in ("starting", "running") else "normal",
        )
        self.camera_stop_btn.configure(
            state="normal" if state in ("starting", "running") else "disabled"
        )
        camera_live = frame is not None and active
        self.camera_calibrate_btn.configure(
            state="normal" if camera_live else "disabled"
        )
        self.camera_calibrate_j1_btn.configure(
            text="Abort calibration" if self._camera_j1_calibration_active else "Auto-calibrate J1",
            state="normal" if camera_live or self._camera_j1_calibration_active else "disabled",
        )
        self.camera_move_btn.configure(
            state=(
                "normal"
                if camera_live and self.camera_picker.selected is not None
                and not self._camera_calibrating_tcp
                else "disabled"
            )
        )
        self.camera_calibrate_tcp_btn.configure(
            text="Cancel TCP" if self._camera_calibrating_tcp else "TCP align",
            state=(
                "normal"
                if self._camera_calibrating_tcp
                or camera_live and not self._camera_j1_calibration_active
                else "disabled"
            ),
        )
        sample_count = len(self._camera_tcp_calibration_samples)
        self.camera_tcp_finish_btn.configure(
            text=f"Finish TCP ({sample_count}/{TCP_CALIBRATION_MAX_SAMPLES})",
            state=(
                "normal"
                if self._camera_calibrating_tcp and self._tcp_calibration_quota_complete()
                else "disabled"
            ),
        )
        if width < 2 or height < 2:
            return

        canvas.delete("all")
        self._camera_image_region = None
        if frame is None:
            canvas.create_text(
                width / 2, height / 2, fill="#d0d5dd", text=status, justify="center",
                width=max(100, width - 40)
            )
            return

        self.camera_picker.active = active
        if active:
            plane_z_mm = self._ik_2d_height_mm()
            plane_z_mm = plane_z_mm if plane_z_mm is not None else 0.0
            boundary_key = self._ik_2d_boundary_signature(plane_z_mm)
            if self._ik_2d_boundary_key != boundary_key:
                self._ik_2d_schedule_boundary_update(boundary_key)
            self.camera_picker.update_boundary(
                self._ik_2d_boundary_segments,
                plane_z_mm,
                self._ik_2d_geometric_boundary_segments,
            )
            if self._camera_auto_detect_enabled():
                self._camera_update_detections(frame)
                if self._detected_objects:
                    frame = draw_object_detections(
                        frame.copy(),
                        self._detected_objects,
                        self._picked_detection_index(),
                        self._picked_center(),
                    )
            if self.camera_picker.origin is not None:
                tcp = self._ik_tcp()
                frame = self.camera_picker.draw(frame, (tcp[0] * 1000, tcp[1] * 1000))
            if self._camera_auto_detect_enabled() and (
                self._deposit_box_px is not None or self._deposit_drag_start is not None
            ):
                frame = self._draw_deposit_overlay(frame)

        source_height, source_width = frame.shape[:2]
        scale = min(width / source_width, height / source_height)
        image_width = max(1, round(source_width * scale))
        image_height = max(1, round(source_height * scale))
        resized = cv.resize(frame, (image_width, image_height), interpolation=cv.INTER_AREA)
        rgb = cv.cvtColor(resized, cv.COLOR_BGR2RGB)
        image_data = encode_rgb_ppm(rgb)
        if image_data is None:
            self.camera_feed_status_var.set("Could not encode the camera frame for display.")
            return

        self.camera_photo = tk.PhotoImage(data=image_data, format="PPM")
        image_x = (width - image_width) / 2
        image_y = (height - image_height) / 2
        canvas.create_image(image_x, image_y, image=self.camera_photo, anchor="nw")
        self._camera_image_region = (
            image_x, image_y, image_width, image_height, source_width, source_height
        )

    def _camera_canvas_configured(self, _event=None) -> None:
        self._render_camera_frame()

    def _camera_start(self) -> None:
        try:
            self.camera_feed.start()
        except RuntimeError as exc:
            self.camera_feed_status_var.set(f"Camera could not start: {exc}")

    def _camera_stop(self) -> None:
        if self._camera_calibrating_tcp:
            self._camera_cancel_tcp_calibration("TCP calibration cancelled because the camera stopped.")
        if self._camera_j1_cancel_event is not None:
            self._camera_j1_cancel_event.set()
        self.camera_feed.stop()
        self.camera_feed_status_var.set("Stopping camera…")

    def _camera_calibrate_origin(self) -> None:
        if self._camera_j1_calibration_active:
            self.camera_action_status_var.set(
                "Cannot change the J1 origin while automatic calibration is running."
            )
            return
        if self._camera_calibrating_tcp:
            self._camera_cancel_tcp_calibration(
                "TCP calibration cancelled because the J1 origin is being changed."
            )
        self._camera_calibrating = True
        self.camera_calibrate_btn.configure(text="Click J1 origin in feed…")
        self.camera_action_status_var.set(
            "Click the J1 rotation axis before starting automatic calibration."
        )

    def _camera_calibrate_tcp(self) -> None:
        if self._camera_calibrating_tcp:
            self._camera_cancel_tcp_calibration("TCP calibration cancelled; previous calibration kept.")
            return
        if self._camera_j1_calibration_active:
            self.camera_action_status_var.set(
                "Wait for automatic J1 calibration to finish before calibrating the TCP."
            )
            return
        if not self.camera_feed.connected or self.camera_picker.origin is None:
            self.camera_action_status_var.set(
                "Start the camera and mark the J1 origin before calibrating the TCP."
            )
            return
        if self.dry_run_var.get() or not self.serial_link.connected:
            self.camera_action_status_var.set(
                "Disable dry run and connect the ESP32 to collect TCP calibration samples."
            )
            return
        if not self.hardware_armed or self.emergency_latched:
            self.camera_action_status_var.set(
                "Arm the servos and clear E-stop before collecting TCP calibration samples."
            )
            return
        if self.cycle_thread is not None and self.cycle_thread.is_alive():
            self.camera_action_status_var.set(
                "Stop the program cycle before calibrating the TCP."
            )
            return
        self._camera_tcp_calibration_samples.clear()
        self._camera_calibrating_tcp = True
        self.camera_action_status_var.set(
            "Capture 5 samples: 2 with the arm pointing left, 2 pointing right and 1 centred. "
            "Move to a different safe pose, let the robot stop, then click the physical TCP."
        )
        self.camera_canvas.focus_set()
        self._render_camera_frame()

    def _camera_cancel_tcp_calibration(self, status: str) -> None:
        self._camera_calibrating_tcp = False
        self._camera_tcp_calibration_samples.clear()
        self.camera_action_status_var.set(status)
        self._render_camera_frame()

    def _tcp_calibration_missing_sides(self) -> dict[str, int]:
        return tcp_calibration_missing_sides(self._camera_tcp_calibration_samples)

    def _tcp_calibration_quota_complete(self) -> bool:
        return tcp_calibration_quota_complete(self._camera_tcp_calibration_samples)

    def _tcp_side_hint(self) -> str:
        """Describe the sample slots that are still empty."""
        missing = self._tcp_calibration_missing_sides()
        parts = [
            f"{missing[side]} {side}"
            for side in (TCP_SIDE_LEFT, TCP_SIDE_RIGHT, TCP_SIDE_CENTER)
            if missing[side]
        ]
        return ", ".join(parts)

    def _camera_capture_tcp_point(self, x: int, y: int) -> None:
        if (
            not self.camera_feed.connected
            or not self.serial_link.connected
            or self.dry_run_var.get()
            or not self.hardware_armed
            or self.emergency_latched
            or (
                self.cycle_thread is not None
                and self.cycle_thread.is_alive()
            )
        ):
            self._camera_cancel_tcp_calibration(
                "TCP calibration cancelled because the camera or robot is no longer in a valid state."
            )
            return
        if len(self._camera_tcp_calibration_samples) >= TCP_CALIBRATION_MAX_SAMPLES:
            self.camera_action_status_var.set(
                "All samples captured. Finish TCP calibration or cancel it."
            )
            return
        origin = self.camera_picker.origin
        if origin is None:
            self.camera_action_status_var.set("Mark the J1 origin before calibrating the TCP.")
            return

        q = self._ik_current_q()
        servo_angles = self._ik_current_servo()
        for sample in self._camera_tcp_calibration_samples:
            pose_difference = max(
                abs(current - previous)
                for current, previous in zip(servo_angles, sample["servo_angles_deg"])
            )
            if pose_difference < TCP_CALIBRATION_MIN_POSE_CHANGE_DEG:
                self.camera_action_status_var.set(
                    f"Move at least {TCP_CALIBRATION_MIN_POSE_CHANGE_DEG:g}° from every captured pose before the next sample."
                )
                return

        predicted = self.ik.tool_point(q)
        side = tcp_side_from_xy(predicted[0] * 1000, predicted[1] * 1000)
        counts = tcp_calibration_side_counts(self._camera_tcp_calibration_samples)
        if counts[side] >= TCP_CALIBRATION_SIDE_QUOTA[side]:
            self.camera_action_status_var.set(
                f"Already have {TCP_CALIBRATION_SIDE_QUOTA[side]} {side} sample(s). "
                f"Still needed: {self._tcp_side_hint()}."
            )
            return
        measured_xy_mm = self.camera_picker.pixel_to_robot_mm(x, y)
        try:
            forward_delta, left_delta = tool_xy_offset_correction(
                q[0],
                self.ik.hand_pitch(q),
                self.ik_geom.s1,
                (predicted[0], predicted[1]),
                (measured_xy_mm[0] / 1000, measured_xy_mm[1] / 1000),
            )
        except ValueError as exc:
            self.camera_action_status_var.set(f"TCP calibration rejected: {exc}")
            return

        if max(abs(forward_delta), abs(left_delta)) > 0.1:
            self.camera_action_status_var.set(
                "TCP correction is too large; verify the J1 origin, camera frame, and clicked point."
            )
            return

        self._camera_tcp_calibration_samples.append({
            "servo_angles_deg": servo_angles,
            "q1_deg": math.degrees(q[0]),
            "hand_pitch_deg": math.degrees(self.ik.hand_pitch(q)),
            "predicted_x_mm": predicted[0] * 1000,
            "predicted_y_mm": predicted[1] * 1000,
            "measured_x_mm": measured_xy_mm[0],
            "measured_y_mm": measured_xy_mm[1],
            "correction_forward_mm": forward_delta * 1000,
            "correction_left_mm": left_delta * 1000,
            "side": side,
        })
        sample_count = len(self._camera_tcp_calibration_samples)
        remaining = self._tcp_side_hint()
        self.camera_action_status_var.set(
            f"Captured TCP sample {sample_count}/{TCP_CALIBRATION_MAX_SAMPLES} ({side}). "
            + (
                f"Still needed: {remaining}."
                if remaining
                else "All sides captured; finish TCP calibration."
            )
        )
        self._render_camera_frame()

    def _camera_finish_tcp_calibration(self) -> None:
        if not self._camera_calibrating_tcp:
            return
        missing = self._tcp_calibration_missing_sides()
        if any(missing.values()):
            self.camera_action_status_var.set(
                f"Capture the remaining samples before finishing: {self._tcp_side_hint()}."
            )
            return
        try:
            samples = validate_tcp_calibration_samples(
                self._camera_tcp_calibration_samples
            )
        except ValueError as exc:
            self.camera_action_status_var.set(f"TCP calibration data rejected: {exc}")
            return
        try:
            tool_values = [float(var.get()) for var in self.ik_tool_vars]
        except ValueError:
            self.camera_action_status_var.set("IK tool offsets must be valid numbers.")
            return
        try:
            fit = fit_tcp_calibration(samples, self.ik_geom.s1)
        except ValueError as exc:
            self.camera_action_status_var.set(f"TCP calibration rejected: {exc}")
            return

        new_tool_values = [
            tool_values[0] + fit.tool_forward_mm,
            tool_values[1],
            tool_values[2] + fit.tool_left_mm,
        ]
        old_offset = self.camera_picker.xy_offset_mm
        new_offset = (
            old_offset[0] + fit.world_x_mm,
            old_offset[1] + fit.world_y_mm,
        )
        if any(not -300 <= value <= 300 for value in new_tool_values):
            self.camera_action_status_var.set(
                "Fitted TCP tool offset exceeds the IK tool limits; capture fresh samples."
            )
            return
        if any(not -120 <= value <= 120 for value in new_offset):
            self.camera_action_status_var.set(
                "Fitted workspace offset is implausibly large; verify the J1 origin and clicked points."
            )
            return
        if not messagebox.askyesno(
            "Apply TCP calibration",
            f"Fit {len(samples)} TCP samples (2 left, 2 right, 1 centre) and apply:\n"
            f"  tool offset: {fit.tool_forward_mm:+.1f} mm forward, {fit.tool_left_mm:+.1f} mm left\n"
            f"  workspace offset: {fit.world_x_mm:+.1f} mm X, {fit.world_y_mm:+.1f} mm Y\n"
            f"  residual RMS {fit.rms_spread_mm:.1f} mm\n"
            "The workspace offset corrects the left/right difference in the camera XY "
            "mapping; the tool offset updates the TCP marker and IK movement model.",
            parent=self.camera_tab,
        ):
            return

        old_values = [var.get() for var in self.ik_tool_vars]
        old_samples = self.tcp_calibration_samples
        self.tcp_calibration_samples = samples
        for var, value in zip(self.ik_tool_vars, new_tool_values):
            var.set(f"{value:g}")
        self.camera_picker.xy_offset_mm = new_offset
        if not self._ik_apply_settings(save=False, quiet=True):
            self.tcp_calibration_samples = old_samples
            self.camera_picker.xy_offset_mm = old_offset
            for var, value in zip(self.ik_tool_vars, old_values):
                var.set(value)
            self._ik_apply_settings(save=False, quiet=True)
            self.camera_action_status_var.set("Could not apply the TCP tool-point correction.")
            return
        try:
            self._save_config()
        except OSError as exc:
            self.tcp_calibration_samples = old_samples
            self.camera_picker.xy_offset_mm = old_offset
            for var, value in zip(self.ik_tool_vars, old_values):
                var.set(value)
            self._ik_apply_settings(save=False, quiet=True)
            self.camera_action_status_var.set(f"Could not save TCP calibration: {exc}")
            return
        self._camera_calibrating_tcp = False
        self._camera_tcp_calibration_samples.clear()
        self.camera_action_status_var.set(
            f"TCP aligned from {len(samples)} samples: tool {fit.tool_forward_mm:+.1f} mm forward, "
            f"{fit.tool_left_mm:+.1f} mm left; workspace {fit.world_x_mm:+.1f} mm X, "
            f"{fit.world_y_mm:+.1f} mm Y (RMS {fit.rms_spread_mm:.1f} mm); saved."
        )
        self._render_camera_frame()

    def _camera_calibrate_j1_range(self) -> None:
        if self._camera_j1_calibration_active:
            if self._camera_j1_cancel_event is not None:
                self._camera_j1_cancel_event.set()
            self.camera_action_status_var.set(
                "Aborting calibration and stopping the active move…"
            )
            return
        if self._camera_calibrating_tcp:
            self.camera_action_status_var.set(
                "Finish or cancel TCP calibration before starting J1 calibration."
            )
            return
        if self.camera_picker.origin is None:
            self.camera_action_status_var.set("Mark the J1 origin before calibrating its range.")
            return
        if (
            self.min_deg > J1_CALIBRATION_SERVO_ANGLES[0]
            or self.max_deg < J1_CALIBRATION_SERVO_ANGLES[-1]
        ):
            self.camera_action_status_var.set(
                "J1 servo limits must include -90° and +90° for this calibration."
            )
            return
        if not self.camera_feed.connected:
            self.camera_action_status_var.set("Start the camera and wait for a live workspace feed.")
            return
        if self.dry_run_var.get():
            self.camera_action_status_var.set("Disable dry run before moving the robot to calibrate.")
            return
        if not self.serial_link.connected:
            self.camera_action_status_var.set("Connect the ESP32 before calibrating J1.")
            return
        if not self.hardware_armed or self.emergency_latched:
            self.camera_action_status_var.set("Arm the servos and clear E-stop before calibrating.")
            return
        if self.cycle_thread is not None and self.cycle_thread.is_alive():
            self.camera_action_status_var.set("Stop the active program cycle before calibrating.")
            return

        current_servo = self._ik_current_servo()
        target_servo, radial_distance = self._camera_furthest_calibration_pose(
            current_servo
        )
        if target_servo is None:
            self.camera_action_status_var.set(
                "Could not find an IK-valid Z=100 mm pose inside the configured servo limits."
            )
            return

        confirmed = messagebox.askyesno(
            "Automatic J1 calibration",
            f"This sequence will move the arm to Z=100 mm, extending to about "
            f"{radial_distance * 1000:.0f} mm from the J1 axis (the furthest IK-valid "
            "pose found), "
            "then sweep J1 through -90°, -45°, 0°, 45°, and 90° at 10% speed. "
            "Keep the workspace clear and be ready to use the physical E-stop. "
            "After each controller ACK, the app waits 3 seconds and checks seam stability; "
            "servo hardware position is not independently measured. Continue?",
            parent=self.camera_tab,
        )
        if not confirmed:
            self.camera_action_status_var.set("Automatic J1 calibration cancelled.")
            return

        self._camera_calibrating = False
        self._camera_j1_calibration_active = True
        self._camera_j1_cancel_event = threading.Event()
        self._camera_j1_original_frame_angle = self.camera_picker.frame_angle_rad
        self._camera_j1_original_calibration = copy.deepcopy(self.j1_calibration)
        self.camera_calibrate_btn.configure(state="disabled", text="Calibrating…")
        self.camera_calibrate_j1_btn.configure(text="Abort calibration", state="normal")
        self.camera_action_status_var.set(
            "Moving to Z=100 mm, then detecting the body seam through the J1 sweep…"
        )
        worker = threading.Thread(
            target=self._camera_j1_calibration_worker,
            args=(target_servo, self.camera_picker.origin, self._camera_j1_cancel_event),
            daemon=True,
            name="camera-j1-calibration",
        )
        worker.start()

    def _camera_furthest_calibration_pose(
        self, current_servo: list[float]
    ) -> tuple[list[float] | None, float]:
        origin_x, origin_y, _origin_z = self.ik.origin
        q_ref = self._ik_servo_to_q(current_servo)
        max_radius = self.ik.reach()
        steps = math.ceil(max_radius / J1_CALIBRATION_REACH_STEP_M)
        for step in range(steps + 1):
            radius = max_radius - step * J1_CALIBRATION_REACH_STEP_M
            if radius <= 0:
                break
            target = (origin_x + radius, origin_y, 0.1)
            q, _message = self.ik.solve(target, q_ref)
            if q is None:
                continue
            servo = self._ik_q_to_servo(q)
            if all(self.min_deg <= angle <= self.max_deg for angle in servo):
                return servo, radius
        return None, 0.0

    def _camera_dry_run_changed(self, *_args) -> None:
        if self.dry_run_var.get() and self._camera_j1_cancel_event is not None:
            self._camera_j1_cancel_event.set()
        if self.dry_run_var.get() and self._camera_vision_align_cancel is not None:
            self._camera_vision_align_cancel.set()
        if self._camera_calibrating_tcp:
            self._camera_cancel_tcp_calibration(
                "TCP calibration cancelled because dry-run mode changed."
            )

    def _camera_j1_check_safety(self, cancel_event: threading.Event) -> None:
        if cancel_event.is_set():
            raise InterruptedError("Automatic J1 calibration was cancelled.")
        if self.emergency_latched:
            raise InterruptedError("E-stop was triggered during J1 calibration.")
        if not self.hardware_armed:
            raise InterruptedError("Servos were disarmed during J1 calibration.")
        if not self.serial_link.connected:
            raise RuntimeError("UART disconnected during J1 calibration.")
        if not self.camera_feed.connected:
            raise RuntimeError("Camera feed stopped during J1 calibration.")
        if self.cycle_thread is not None and self.cycle_thread.is_alive():
            raise InterruptedError("A program cycle started during J1 calibration.")

    def _camera_j1_wait(self, seconds: float, cancel_event: threading.Event) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._camera_j1_check_safety(cancel_event)
            cancel_event.wait(min(0.1, deadline - time.monotonic()))

    def _camera_j1_move(
        self, servo: list[float], cancel_event: threading.Event
    ) -> None:
        self._camera_j1_check_safety(cancel_event)
        command = self._ik_move_command(servo, J1_CALIBRATION_SPEED_PERCENT)
        timeout = max(ACK_TIMEOUT_S, 3.0 * 100 / J1_CALIBRATION_SPEED_PERCENT)
        self.serial_link.send_and_wait_ack(command, timeout, cancel_event)
        angles = {index + 1: value for index, value in enumerate(servo)}
        self.events.put(("sim", json.dumps(angles)))
        self._camera_j1_wait(J1_CALIBRATION_SETTLE_SECONDS, cancel_event)

    def _camera_j1_wait_for_seam(
        self,
        origin: tuple[float, float],
        cancel_event: threading.Event,
        previous_angle: float | None = None,
        minimum_change_deg: float = 0.0,
    ) -> float:
        deadline = time.monotonic() + J1_CALIBRATION_SAMPLE_TIMEOUT_S
        samples: list[float] = []
        last_sample_at = 0.0
        while time.monotonic() < deadline:
            self._camera_j1_check_safety(cancel_event)
            frame, _status, active = self.camera_feed.snapshot()
            angle = (
                detect_robot_body_seam_angle(frame, origin)
                if frame is not None and active
                else None
            )
            now = time.monotonic()
            if angle is None or (
                previous_angle is not None
                and abs(math.degrees(math.atan2(
                    math.sin(angle - previous_angle), math.cos(angle - previous_angle)
                ))) < minimum_change_deg
            ):
                samples.clear()
            elif now - last_sample_at >= J1_CALIBRATION_SAMPLE_INTERVAL_S:
                samples.append(angle)
                last_sample_at = now
                if len(samples) > J1_CALIBRATION_SAMPLE_COUNT:
                    samples.pop(0)
                if len(samples) == J1_CALIBRATION_SAMPLE_COUNT:
                    offsets = [
                        math.degrees(math.atan2(
                            math.sin(sample - samples[0]), math.cos(sample - samples[0])
                        ))
                        for sample in samples
                    ]
                    if max(offsets) - min(offsets) <= J1_CALIBRATION_STABILITY_DEG:
                        mean_sin = sum(math.sin(sample) for sample in samples)
                        mean_cos = sum(math.cos(sample) for sample in samples)
                        return math.atan2(mean_sin, mean_cos)
            cancel_event.wait(0.05)
        raise TimeoutError("Could not detect a stable robot body seam within 15 seconds.")

    def _camera_j1_calibration_worker(
        self,
        target_servo: list[float],
        origin: tuple[float, float],
        cancel_event: threading.Event,
    ) -> None:
        try:
            self._camera_j1_move(target_servo, cancel_event)
            zero_start_angle = self._camera_j1_wait_for_seam(origin, cancel_event)
            previous_servo_angle = 0.0
            raw_samples: list[tuple[float, float]] = []
            zero_angle = zero_start_angle
            for servo_angle in J1_CALIBRATION_SERVO_ANGLES:
                self._camera_j1_check_safety(cancel_event)
                target = list(target_servo)
                target[0] = servo_angle
                self._camera_j1_move(target, cancel_event)
                expected_change = abs(servo_angle - previous_servo_angle)
                raw_angle = self._camera_j1_wait_for_seam(
                    origin,
                    cancel_event,
                    previous_angle=zero_start_angle if previous_servo_angle == 0 else previous_raw_angle,
                    minimum_change_deg=min(20.0, expected_change * 0.2),
                )
                if servo_angle == 0:
                    zero_angle = raw_angle
                raw_samples.append((servo_angle, raw_angle))
                previous_servo_angle = servo_angle
                previous_raw_angle = raw_angle

            samples = []
            for servo_angle, raw_angle in raw_samples:
                delta = math.atan2(
                    math.sin(raw_angle - zero_angle), math.cos(raw_angle - zero_angle)
                )
                samples.append((servo_angle, self.ik_geom.s1 * math.degrees(delta)))
            calibration = validate_j1_calibration(samples)
            self.events.put((
                "camera_calibration_done",
                json.dumps({"calibration": calibration, "zero_heading": zero_angle}),
            ))
        except InterruptedError as exc:
            if self.serial_link.connected and not self.emergency_latched:
                try:
                    self.serial_link.send("STOP")
                except Exception as stop_error:
                    self.events.put(("log", f"Could not stop calibration motion: {stop_error}"))
            self.events.put(("camera_calibration_error", str(exc)))
        except Exception as exc:
            if self.serial_link.connected:
                try:
                    self.serial_link.send("STOP")
                except Exception as stop_error:
                    self.events.put(("log", f"Could not stop calibration motion: {stop_error}"))
            self.events.put(("camera_calibration_error", str(exc)))

    def _camera_j1_calibration_finished(self, status: str) -> None:
        self._camera_j1_calibration_active = False
        self._camera_j1_cancel_event = None
        self._camera_j1_original_calibration = None
        self.camera_calibrate_btn.configure(
            text="Calibrate J1 origin",
            state="normal" if self.camera_feed.connected else "disabled",
        )
        self.camera_calibrate_j1_btn.configure(
            text="Auto-calibrate J1",
            state="normal" if self.camera_feed.connected else "disabled",
        )
        self.camera_action_status_var.set(status)
        self._render_camera_frame()

    def _camera_j1_calibration_succeeded(self, payload: str) -> None:
        try:
            result = json.loads(payload)
            calibration = validate_j1_calibration(result["calibration"])
            zero_heading = float(result["zero_heading"])
            if not math.isfinite(zero_heading):
                raise ValueError("Detected camera frame angle is not finite.")
        except (KeyError, TypeError, ValueError) as exc:
            self._camera_j1_calibration_finished(f"J1 calibration rejected: {exc}")
            return

        previous_calibration = self._camera_j1_original_calibration
        previous_frame_angle = self._camera_j1_original_frame_angle
        self.j1_calibration = calibration
        self.camera_picker.calibrate_frame_heading(zero_heading)
        # A new frame heading invalidates any workspace XY offset fitted earlier.
        self.camera_picker.xy_offset_mm = (0.0, 0.0)
        if not self._ik_apply_settings(save=False, quiet=True):
            self.j1_calibration = previous_calibration
            self.camera_picker.frame_angle_rad = previous_frame_angle
            self._ik_apply_settings(save=False, quiet=True)
            self._camera_j1_calibration_finished("Could not apply the J1 calibration.")
            return
        try:
            self._save_config()
        except OSError as exc:
            self.j1_calibration = previous_calibration
            self.camera_picker.frame_angle_rad = previous_frame_angle
            self._ik_apply_settings(save=False, quiet=True)
            self._camera_j1_calibration_finished(f"Could not save J1 calibration: {exc}")
            return
        self._camera_j1_calibration_finished(
            "Automatic J1 calibration complete and saved. IK now uses the measured seam mapping."
        )

    def _camera_clear_j1_calibration(self) -> None:
        if self._camera_j1_calibration_active:
            self.camera_action_status_var.set(
                "Wait for automatic J1 calibration to finish or abort it before clearing."
            )
            return
        previous_calibration = self.j1_calibration
        self.j1_calibration = None
        if not self._ik_apply_settings(save=False, quiet=True):
            self.j1_calibration = previous_calibration
            self._ik_update_limits()
            self.camera_action_status_var.set("Could not clear J1 calibration.")
            return
        try:
            self._save_config()
        except OSError as exc:
            self.j1_calibration = previous_calibration
            self._ik_apply_settings(save=False, quiet=True)
            self.camera_action_status_var.set(f"Could not clear J1 calibration: {exc}")
            return
        self.camera_action_status_var.set(
            "J1 calibration cleared; using the configured sign and offset."
        )

    def _camera_canvas_pick(self, event) -> None:
        region = self._camera_image_region
        if region is None or not self.camera_picker.active:
            return
        image_x, image_y, image_width, image_height, source_width, source_height = region
        if not (
            image_x <= event.x < image_x + image_width
            and image_y <= event.y < image_y + image_height
        ):
            return
        x = min(source_width - 1, round((event.x - image_x) * source_width / image_width))
        y = min(source_height - 1, round((event.y - image_y) * source_height / image_height))

        if self._camera_calibrating_tcp:
            if event.num == 3:
                self.camera_action_status_var.set(
                    "Left-click the physical TCP/tool point to apply calibration."
                )
            else:
                self._camera_capture_tcp_point(x, y)
        elif event.num == 3 or self._camera_calibrating:
            self.camera_picker.on_mouse(cv.EVENT_RBUTTONDOWN, x, y, 0, None)
            self._camera_calibrating = False
            self.camera_calibrate_btn.configure(text="Calibrate J1 origin")
            try:
                self._save_config()
            except OSError as exc:
                self.camera_action_status_var.set(
                    f"J1 origin calibrated for this session, but could not save it: {exc}"
                )
            else:
                self.camera_action_status_var.set(
                    "J1 origin calibrated and saved. Click a target, then press Enter or Move to target."
                )
        elif self.camera_picker.origin is None:
            self.camera_action_status_var.set("Calibrate the J1 origin before selecting a target.")
        elif self._camera_auto_detect_enabled():
            # Start a drag: a small movement counts as a pick click, a drag draws
            # the deposit rectangle. Resolved on ButtonRelease.
            self._deposit_drag_start = (x, y)
            self._deposit_drag_current = (x, y)
            self._deposit_drag_canvas = (event.x, event.y)
        else:
            self.camera_picker.on_mouse(cv.EVENT_LBUTTONDOWN, x, y, 0, None)
            if self.camera_picker.selected is not None:
                _px, _py, target_x, target_y = self.camera_picker.selected
                plane_z_mm = self._ik_2d_height_mm()
                if plane_z_mm is None:
                    self.camera_action_status_var.set("Z plane must be a finite value in millimetres.")
                    self.camera_picker.selected = None
                    return
                self.ik_2d_target_selected = True
                for var, value in zip(self.ik_goto_vars, (target_x, target_y, plane_z_mm)):
                    var.set(f"{value:.1f}")
                self.camera_action_status_var.set(
                    f"Selected X={target_x:.1f}, Y={target_y:.1f}, Z={plane_z_mm:.1f} mm."
                )
                if self.camera_grip_mode_var.get():
                    self._camera_grip_pick((target_x, target_y, plane_z_mm))
        self.camera_canvas.focus_set()
        self._render_camera_frame()

    def _camera_canvas_drag(self, event) -> None:
        if not self._camera_auto_detect_enabled() or self._deposit_drag_start is None:
            return
        point = self._camera_canvas_to_source(event)
        if point is None:
            return
        self._deposit_drag_current = point
        self._render_camera_frame()

    def _camera_canvas_release(self, event) -> None:
        start = self._deposit_drag_start
        start_canvas = self._deposit_drag_canvas
        if not self._camera_auto_detect_enabled() or start is None:
            self._deposit_drag_start = None
            self._deposit_drag_current = None
            self._deposit_drag_canvas = None
            return
        point = self._camera_canvas_to_source(event)
        moved = start_canvas is not None and (
            abs(event.x - start_canvas[0]) >= 8 or abs(event.y - start_canvas[1]) >= 8
        )
        if moved and point is not None:
            x1, y1 = start
            x2, y2 = point
            box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            if box[2] - box[0] < 6 or box[3] - box[1] < 6:
                self._deposit_box_px = None
                self.camera_action_status_var.set(
                    "Deposit box is too small; drag a larger rectangle."
                )
            else:
                self._deposit_box_px = box
                self.camera_action_status_var.set(
                    "Deposit zone set. Pick an object (click it), then press Enter to pick & place."
                )
        else:
            self._camera_auto_detect_pick(start[0], start[1])
        self._deposit_drag_start = None
        self._deposit_drag_current = None
        self._deposit_drag_canvas = None
        self.camera_canvas.focus_set()
        self._render_camera_frame()

    # ---------------------------------------------------- object auto-detection
    def _camera_auto_detect_enabled(self) -> bool:
        var = getattr(self, "camera_pick_mode_var", None)
        return var is not None and var.get() == "auto"

    def _camera_pick_mode_changed(self) -> None:
        self._picked_object = None
        self._detected_objects = []
        self._detected_objects_at = 0.0
        self._deposit_box_px = None
        self._deposit_drag_start = None
        self._deposit_drag_current = None
        self._deposit_drag_canvas = None
        self.camera_picker.selected = None
        self.ik_2d_target_selected = False
        self._autopilot_track.clear()
        if not self._camera_auto_detect_enabled():
            if self.camera_autopilot_var.get():
                self.camera_autopilot_var.set(False)
            if self._camera_vision_align_cancel is not None:
                self._camera_vision_align_cancel.set()
        if hasattr(self, "autopilot_check"):
            self.autopilot_check.configure(
                state="normal" if self._camera_auto_detect_enabled() else "disabled"
            )
        if self._camera_auto_detect_enabled():
            self.camera_action_status_var.set(
                "Auto-detect on: only AprilTags (tagStandard41h12) are marked. Click a tag "
                "to pick it, drag to draw a deposit zone, then press Enter to pick & place."
            )
            self._camera_go_home()
        else:
            self.camera_action_status_var.set("Manual pick: left-click a target, Enter moves.")
        self._render_camera_frame()

    def _camera_update_detections(self, frame) -> None:
        now = time.monotonic()
        if now - self._detected_objects_at < 0.2:
            return
        self._detected_objects_at = now
        exclude_mask = self._camera_robot_exclusion_mask(frame.shape)
        try:
            objects = detect_apriltag_objects(
                frame, exclude_mask=exclude_mask
            )
        except RuntimeError as exc:
            objects = []
            self.camera_action_status_var.set(str(exc))
        plane_z_mm = self._ik_2d_height_mm()
        if self.camera_picker.origin is not None and plane_z_mm is not None:
            objects = [
                obj for obj in objects
                if self._camera_object_reachable(obj, plane_z_mm)
            ]
        self._detected_objects = objects
        autopilot_var = getattr(self, "camera_autopilot_var", None)
        if (
            autopilot_var is not None
            and autopilot_var.get()
            and self._camera_auto_detect_enabled()
        ):
            self._camera_autopilot_update(self._detected_objects, now)
        else:
            self._autopilot_track.clear()

    def _camera_autopilot_dwell_seconds(self) -> float:
        try:
            value = float(self.autopilot_dwell_var.get())
        except (TypeError, ValueError):
            return self.autopilot_dwell_seconds
        if not math.isfinite(value) or value <= 0:
            return self.autopilot_dwell_seconds
        return value

    def _camera_autopilot_commit_dwell(self, _event=None) -> None:
        value = min(600.0, max(0.5, self._camera_autopilot_dwell_seconds()))
        self.autopilot_dwell_seconds = value
        self.autopilot_dwell_var.set(f"{value:g}")
        self._save_config()

    def _camera_autopilot_commit_dwell_enter(self, event=None) -> str:
        self._camera_autopilot_commit_dwell(event)
        return "break"

    def _camera_autopilot_toggled(self) -> None:
        self._autopilot_track.clear()
        if self.camera_autopilot_var.get():
            if not self._camera_auto_detect_enabled():
                self.camera_autopilot_var.set(False)
                self.camera_action_status_var.set(
                    "Autopilot needs the Auto-detect AprilTag pick mode."
                )
                return
            dwell = self._camera_autopilot_dwell_seconds()
            if self._deposit_box_px is None:
                self.camera_action_status_var.set(
                    "Autopilot on: drag a deposit zone on the feed. Any AprilTag held "
                    f"still for {dwell:g} s is picked and placed automatically."
                )
            else:
                self.camera_action_status_var.set(
                    f"Autopilot on: any AprilTag held still for {dwell:g} s is picked "
                    "and placed automatically."
                )
        else:
            self.camera_action_status_var.set("Autopilot off.")
        self._render_camera_frame()

    @staticmethod
    def _pixel_in_box(x: float, y: float, box: tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = box
        return x1 <= x <= x2 and y1 <= y <= y2

    def _camera_object_reachable(self, obj, plane_z_mm: float) -> bool:
        """Return whether the tag's XY/Z is solvable by IK (reachable)."""
        origin = self.camera_picker.origin
        if origin is None:
            return True
        try:
            x_mm, y_mm = self.camera_picker.pixel_to_robot_mm(
                obj.center_x, obj.center_y
            )
            q_reference = self._ik_current_q()
            q, _message = self.ik.solve(
                (x_mm / 1000.0, y_mm / 1000.0, plane_z_mm / 1000.0),
                q_reference,
            )
        except Exception:
            return True
        return q is not None

    def _camera_autopilot_update(self, objects: list, now: float) -> None:
        deposit_box = self._deposit_box_px
        dwell = self._camera_autopilot_dwell_seconds()
        busy = (
            self._camera_pick_place_active
            or getattr(self, "_camera_vision_align_active", False)
            or (self.cycle_thread is not None and self.cycle_thread.is_alive())
        )

        present: dict[int, object] = {}
        for obj in objects:
            tag_id = getattr(obj, "tag_id", None)
            if tag_id is None:
                continue
            if deposit_box is not None and self._pixel_in_box(
                obj.center_x, obj.center_y, deposit_box
            ):
                continue  # tag already inside the deposit zone
            present[tag_id] = obj

        for key in list(self._autopilot_track):
            if key not in present:
                del self._autopilot_track[key]

        if busy:
            for key, obj in present.items():
                self._autopilot_track[key] = (now, obj.center_x, obj.center_y)
            return

        deposit_center = None
        if deposit_box is not None:
            deposit_center = (
                (deposit_box[0] + deposit_box[2]) / 2.0,
                (deposit_box[1] + deposit_box[3]) / 2.0,
            )
        ready: list[tuple[float, object]] = []
        for key, obj in present.items():
            entry = self._autopilot_track.get(key)
            if entry is None:
                self._autopilot_track[key] = (now, obj.center_x, obj.center_y)
                continue
            first_seen, previous_x, previous_y = entry
            if math.hypot(obj.center_x - previous_x, obj.center_y - previous_y) > AUTOPILOT_STABLE_MOVE_PX:
                self._autopilot_track[key] = (now, obj.center_x, obj.center_y)
                continue
            self._autopilot_track[key] = (first_seen, obj.center_x, obj.center_y)
            if now - first_seen >= dwell:
                # Restart the timer so a tag that cannot be picked yet (no deposit
                # zone, not armed, ...) waits another dwell before retrying.
                self._autopilot_track[key] = (now, obj.center_x, obj.center_y)
                distance = 0.0
                if deposit_center is not None:
                    distance = math.hypot(
                        obj.center_x - deposit_center[0],
                        obj.center_y - deposit_center[1],
                    )
                ready.append((distance, obj))
        if ready:
            # Prefer the ready tag closest to the deposit zone.
            ready.sort(key=lambda item: item[0])
            self._camera_autopilot_pick(ready[0][1])

    def _camera_autopilot_pick(self, obj) -> None:
        deposit_box = self._deposit_box_px
        if deposit_box is None:
            self.camera_action_status_var.set(
                "Autopilot: drag a deposit zone on the feed to enable automatic pick & place."
            )
            return
        if self.camera_picker.origin is None:
            self.camera_action_status_var.set(
                "Autopilot: calibrate the J1 origin before picking a tag."
            )
            return
        plane_z_mm = self._ik_2d_height_mm()
        if plane_z_mm is None:
            self.camera_action_status_var.set(
                "Autopilot: Z plane must be a finite value in millimetres."
            )
            return
        deposit_mm = self._camera_deposit_center_mm(plane_z_mm)
        if deposit_mm is None:
            return
        target_x, target_y = self.camera_picker.pixel_to_robot_mm(
            obj.center_x, obj.center_y
        )
        self._picked_object = obj
        self.camera_picker.selected = (
            round(obj.center_x), round(obj.center_y), target_x, target_y
        )
        self.ik_2d_target_selected = True
        for var, value in zip(self.ik_goto_vars, (target_x, target_y, plane_z_mm)):
            var.set(f"{value:.1f}")
        tag_label = obj.tag_id if getattr(obj, "tag_id", None) is not None else "?"
        target_mm = (target_x, target_y, plane_z_mm)
        vision_var = getattr(self, "camera_vision_align_var", None)
        vision_requested = vision_var is not None and vision_var.get()
        if (
            vision_requested
            and not self.dry_run_var.get()
            and self.serial_link.connected
            and self.hardware_armed
        ):
            self.camera_action_status_var.set(
                f"Autopilot: tag {tag_label} held still -> vision align over "
                f"X={target_x:.1f}, Y={target_y:.1f}, Z={plane_z_mm:.1f} mm."
            )
            self._camera_start_vision_align(obj, target_mm, deposit_mm)
            return
        self.camera_action_status_var.set(
            f"Autopilot: tag {tag_label} held still -> picking at X={target_x:.1f}, "
            f"Y={target_y:.1f}, Z={plane_z_mm:.1f} mm."
        )
        self._camera_pick_and_place_pick(target_mm, deposit_mm, home_cycle=True)
        # Restart tracking so the same tag cannot re-trigger while the cycle runs.
        self._autopilot_track.clear()

    # ---------------------------------------------- vision align (experimental)
    def _camera_start_vision_align(
        self,
        obj,
        target_mm: tuple[float, float, float],
        deposit_mm: tuple[float, float, float],
    ) -> None:
        if self._camera_vision_align_active:
            return
        if self.cycle_thread is not None and self.cycle_thread.is_alive():
            return
        speed_percent = self._camera_prepare_sequence()
        if speed_percent is None:
            return
        cancel_event = threading.Event()
        self._camera_vision_align_cancel = cancel_event
        self._camera_vision_align_active = True
        self._autopilot_track.clear()
        tag_box = (
            float(obj.x) - VISION_ALIGN_TAG_MARGIN_PX,
            float(obj.y) - VISION_ALIGN_TAG_MARGIN_PX,
            float(obj.x + obj.width) + VISION_ALIGN_TAG_MARGIN_PX,
            float(obj.y + obj.height) + VISION_ALIGN_TAG_MARGIN_PX,
        )
        self.camera_action_status_var.set(
            "Vision align: hovering over the tag to centre the black gripper…"
        )
        worker = threading.Thread(
            target=self._camera_vision_align_worker,
            args=(
                (obj.center_x, obj.center_y),
                tag_box,
                target_mm,
                deposit_mm,
                speed_percent,
                cancel_event,
            ),
            daemon=True,
            name="camera-vision-align",
        )
        worker.start()

    def _camera_vision_align_check_safety(self, cancel_event: threading.Event) -> None:
        if cancel_event.is_set():
            raise InterruptedError("Vision alignment was cancelled.")
        if self.emergency_latched:
            raise InterruptedError("E-stop triggered during vision alignment.")
        if not self.hardware_armed:
            raise InterruptedError("Servos were disarmed during vision alignment.")
        if self.dry_run_var.get():
            raise InterruptedError("Dry-run mode enabled during vision alignment.")
        if not self.serial_link.connected:
            raise RuntimeError("UART disconnected during vision alignment.")
        if not self.camera_feed.connected:
            raise RuntimeError("Camera feed stopped during vision alignment.")

    def _camera_vision_send(
        self, instruction: Instruction, cancel_event: threading.Event
    ) -> None:
        self._camera_vision_align_check_safety(cancel_event)
        if instruction.kind == "wait":
            cancel_event.wait(instruction.seconds or 0)
            return
        speed_percent = instruction.speed_percent or 100
        timeout = max(ACK_TIMEOUT_S, 3.0 * 100 / max(1, speed_percent))
        self.serial_link.send_and_wait_ack(instruction.raw, timeout, cancel_event)
        if instruction.joints:
            self.events.put(("sim", json.dumps(instruction.joints)))
        deadline = time.monotonic() + VISION_ALIGN_SETTLE_S
        while time.monotonic() < deadline:
            self._camera_vision_align_check_safety(cancel_event)
            cancel_event.wait(min(0.05, deadline - time.monotonic()))

    def _camera_vision_move_to(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        reference_servo: list[float],
        speed_percent: int,
        cancel_event: threading.Event,
    ) -> list[float] | None:
        q, _message = self.ik.solve(
            (x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0),
            self._ik_servo_to_q(reference_servo),
        )
        if q is None:
            return None
        servo = [round(value, 1) + 0.0 for value in self._ik_q_to_servo(q)]
        instruction = Instruction(
            "move",
            self._ik_move_command(servo, speed_percent),
            {index + 1: value for index, value in enumerate(servo)},
            speed_percent=speed_percent,
        )
        self._camera_vision_send(instruction, cancel_event)
        return servo

    def _camera_vision_align_worker(
        self,
        goal_px: tuple[float, float],
        tag_box: tuple[float, float, float, float],
        target_mm: tuple[float, float, float],
        deposit_mm: tuple[float, float, float],
        speed_percent: int,
        cancel_event: threading.Event,
    ) -> None:
        try:
            self._camera_vision_align_check_safety(cancel_event)
            align_speed = min(speed_percent, VISION_ALIGN_SPEED_PERCENT)
            current_servo = self._ik_current_servo()
            current_q = self._ik_servo_to_q(current_servo)
            current_tcp = self.ik.tool_point(current_q)
            pick_x, pick_y, pick_z = target_mm

            # Approach height above the pick plane.  Keep it modest and try a
            # lower hover if the high one is outside the arm's reach.
            hover_min = max(self.grip_clearance_mm, VISION_ALIGN_MIN_HOVER_MM)
            hover_candidates = [pick_z + hover_min]
            fallback_hover = pick_z + max(
                self.grip_clearance_mm, VISION_ALIGN_MIN_HOVER_MM / 2.0
            )
            if fallback_hover < hover_candidates[0] - 1e-6:
                hover_candidates.append(fallback_hover)

            approach = None
            for hover_z in hover_candidates:
                hover_m = hover_z / 1000.0
                phases: list[tuple[str, tuple[float, float, float]]] = []
                # Only lift first when starting below the hover height; when
                # already high (home) travel straight to the hover point so we
                # never request an unreachable height above the home pose.
                if current_tcp[2] < hover_m - 1e-4:
                    phases.append(("Align lift", (current_tcp[0], current_tcp[1], hover_m)))
                phases.append(("Align travel", (pick_x / 1000.0, pick_y / 1000.0, hover_m)))
                try:
                    instructions, servo, _q, _max_jump = self._camera_ik_route(
                        phases, align_speed, current_servo, current_q
                    )
                except ValueError:
                    continue
                approach = (hover_z, instructions, servo)
                break
            if approach is None:
                raise RuntimeError("No reachable hover pose above the tag.")
            hover_z, instructions, servo = approach
            for instruction in instructions:
                self._camera_vision_send(instruction, cancel_event)

            goal_robot = self.camera_picker.pixel_to_robot_mm(goal_px[0], goal_px[1])
            search_radius_px = max(
                12,
                int(
                    round(
                        VISION_ALIGN_SEARCH_RADIUS_MM
                        * (RECTIFIED_WIDTH - 1)
                        / ROBOT_VIEWPORT_WIDTH_MM
                    )
                ),
            )
            aligned_x, aligned_y = pick_x, pick_y
            align_z = hover_z
            corrections_left = VISION_ALIGN_MAX_TOTAL_CORRECTIONS
            previous_error: float | None = None
            error_mm: float | None = None
            for _cycle in range(VISION_ALIGN_MAX_CYCLES):
                self._camera_vision_align_check_safety(cancel_event)
                frame, _status, active = self.camera_feed.snapshot()
                if frame is None or not active:
                    raise RuntimeError("No camera frame during vision alignment.")
                fk_points = self.ik.fk(self._ik_servo_to_q(servo))
                predicted_tcp = fk_points[-1]
                expected_px = self.camera_picker.robot_mm_to_pixel(
                    predicted_tcp[0] * 1000.0, predicted_tcp[1] * 1000.0
                )
                reference_px = None
                if len(fk_points) >= 3:
                    elbow = fk_points[-3]
                    reference_px = self.camera_picker.robot_mm_to_pixel(
                        elbow[0] * 1000.0, elbow[1] * 1000.0
                    )
                gripper_px = detect_black_gripper_center(
                    frame,
                    expected_px,
                    (tag_box,),
                    search_radius_px=search_radius_px,
                    dark_threshold=VISION_ALIGN_DARK_THRESHOLD,
                    reference_px=reference_px,
                )
                if gripper_px is None:
                    break
                gripper_robot = self.camera_picker.pixel_to_robot_mm(
                    gripper_px[0], gripper_px[1]
                )
                error_x = goal_robot[0] - gripper_robot[0]
                error_y = goal_robot[1] - gripper_robot[1]
                error_mm = math.hypot(error_x, error_y)

                # Only correct when the error is clearly improving, so the
                # servo cannot bounce back and forth on measurement noise.
                improving = previous_error is None or error_mm < previous_error - 0.5
                if (
                    error_mm > VISION_ALIGN_TOLERANCE_MM
                    and corrections_left > 0
                    and improving
                ):
                    scale = min(1.0, VISION_ALIGN_MAX_CORRECTION_MM / error_mm)
                    candidate_x = aligned_x + error_x * scale
                    candidate_y = aligned_y + error_y * scale
                    previous_error = error_mm
                    moved = self._camera_vision_move_to(
                        candidate_x,
                        candidate_y,
                        align_z,
                        servo,
                        align_speed,
                        cancel_event,
                    )
                    if moved is None:
                        break
                    aligned_x, aligned_y, servo = candidate_x, candidate_y, moved
                    corrections_left -= 1
                    continue

                # Centred, out of correction budget, or no longer improving:
                # stop tuning XY and descend one slow step.
                previous_error = error_mm
                if align_z <= pick_z + 1e-6:
                    break
                next_z = max(pick_z, align_z - VISION_ALIGN_DESCEND_STEP_MM)
                moved = self._camera_vision_move_to(
                    aligned_x,
                    aligned_y,
                    next_z,
                    servo,
                    align_speed,
                    cancel_event,
                )
                if moved is None:
                    break
                align_z = next_z
                servo = moved
                if align_z <= pick_z + 1e-6:
                    break

            at_pick = align_z <= pick_z + 1e-6
            if error_mm is not None and error_mm <= VISION_ALIGN_TOLERANCE_MM:
                note = f"Vision align: gripper centred (residual {error_mm:.1f} mm)."
            elif error_mm is not None:
                note = (
                    f"Vision align: residual {error_mm:.1f} mm, lowering from "
                    f"Z={align_z:.1f} mm."
                )
            else:
                note = "Vision align: gripper not detected; using mapped target."
            self.events.put((
                "vision_align_done",
                json.dumps({
                    "pick": [aligned_x, aligned_y, pick_z],
                    "deposit": [deposit_mm[0], deposit_mm[1], deposit_mm[2]],
                    "error_mm": error_mm,
                    "at_pick": at_pick,
                    "note": note,
                }),
            ))
        except InterruptedError as exc:
            self.events.put(("vision_align_error", str(exc)))
        except Exception as exc:
            self.events.put(("vision_align_error", str(exc)))

    def _camera_vision_align_finished(self, payload: str) -> None:
        try:
            data = json.loads(payload)
            pick = tuple(float(value) for value in data.get("pick", ()))
            deposit = tuple(float(value) for value in data.get("deposit", ()))
            if len(pick) != 3 or len(deposit) != 3:
                raise ValueError
        except (ValueError, TypeError):
            self.camera_action_status_var.set("Vision align produced an invalid result.")
            return
        note = data.get("note")
        if note:
            self.camera_action_status_var.set(str(note))
        self._camera_pick_and_place_pick(
            pick,
            deposit,
            home_cycle=False,
            end_at_home=True,
            start_at_pick=bool(data.get("at_pick")),
        )

    def _camera_robot_exclusion_mask(self, frame_shape) -> np.ndarray | None:
        """Mask the robot base and arm so it is never detected as an object."""
        origin = self.camera_picker.origin
        if origin is None:
            return None
        try:
            points = self.ik.fk(self._ik_current_q())
        except Exception:
            return None
        if not points:
            return None
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        pixels: list[tuple[int, int]] = []
        for x_m, y_m, _z_m in points:
            px, py = self.camera_picker.robot_mm_to_pixel(x_m * 1000.0, y_m * 1000.0)
            pixels.append((int(round(px)), int(round(py))))
        px_per_mm = (RECTIFIED_WIDTH - 1) / ROBOT_VIEWPORT_WIDTH_MM
        arm_px = max(2, int(round(ROBOT_EXCLUSION_ARM_RADIUS_MM * px_per_mm)))
        base_px = max(2, int(round(ROBOT_EXCLUSION_BASE_RADIUS_MM * px_per_mm)))
        origin_px = (int(round(origin[0])), int(round(origin[1])))
        cv.circle(mask, origin_px, base_px, 255, -1)
        for start, end in zip(pixels[1:-1], pixels[2:]):
            cv.line(mask, start, end, 255, thickness=arm_px * 2, lineType=cv.LINE_AA)
        cv.circle(mask, pixels[-1], arm_px, 255, -1)
        return mask

    def _draw_deposit_overlay(self, frame):
        display = frame
        box = self._deposit_box_px
        if box is not None:
            x1, y1, x2, y2 = box
            cv.rectangle(display, (x1, y1), (x2, y2), (255, 0, 255), 2, cv.LINE_AA)
            cv.putText(
                display, "Deposit", (x1, max(14, y1 - 6)),
                cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv.LINE_AA,
            )
            cv.drawMarker(
                display, ((x1 + x2) // 2, (y1 + y2) // 2),
                (255, 0, 255), cv.MARKER_CROSS, 16, 2,
            )
        if self._deposit_drag_start is not None and self._deposit_drag_current is not None:
            x1, y1 = self._deposit_drag_start
            x2, y2 = self._deposit_drag_current
            cv.rectangle(
                display, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)),
                (255, 255, 0), 1, cv.LINE_AA,
            )
        return display

    def _camera_canvas_to_source(self, event) -> tuple[int, int] | None:
        region = self._camera_image_region
        if region is None or not self.camera_picker.active:
            return None
        image_x, image_y, image_width, image_height, source_width, source_height = region
        if not (
            image_x <= event.x < image_x + image_width
            and image_y <= event.y < image_y + image_height
        ):
            return None
        x = min(source_width - 1, max(0, round((event.x - image_x) * source_width / image_width)))
        y = min(source_height - 1, max(0, round((event.y - image_y) * source_height / image_height)))
        return x, y

    def _picked_detection_index(self) -> int | None:
        picked = self._picked_object
        if picked is None:
            return None
        best_index = None
        best_distance = None
        for index, obj in enumerate(self._detected_objects):
            distance = math.hypot(
                obj.center_x - picked.center_x, obj.center_y - picked.center_y
            )
            tolerance = max(obj.width, obj.height, 24) * 0.75
            if distance <= tolerance and (best_distance is None or distance < best_distance):
                best_index = index
                best_distance = distance
        return best_index

    def _picked_center(self) -> tuple[float, float] | None:
        picked = self._picked_object
        if picked is None or self._picked_detection_index() is not None:
            return None
        return (picked.center_x, picked.center_y)

    def _camera_auto_detect_pick(self, x: int, y: int) -> None:
        if self.camera_picker.origin is None:
            self.camera_action_status_var.set("Calibrate the J1 origin before picking an object.")
            return
        self._picked_object = None
        self.camera_picker.selected = None
        self.ik_2d_target_selected = False
        objects = self._detected_objects
        if not objects:
            self.camera_action_status_var.set("No AprilTags detected on the table yet.")
            return
        chosen_index = None
        chosen = None
        best_score = None
        for index, obj in enumerate(objects):
            distance = math.hypot(obj.center_x - x, obj.center_y - y)
            inside = obj.x <= x <= obj.x + obj.width and obj.y <= y <= obj.y + obj.height
            score = distance if inside else distance + 1e6
            if best_score is None or score < best_score:
                best_score = score
                chosen = obj
                chosen_index = index
        if chosen is None or chosen_index is None:
            return
        near = (
            chosen.x - 12 <= x <= chosen.x + chosen.width + 12
            and chosen.y - 12 <= y <= chosen.y + chosen.height + 12
        )
        if not near:
            self.camera_action_status_var.set("Click on a detected AprilTag to pick it.")
            return
        plane_z_mm = self._ik_2d_height_mm()
        if plane_z_mm is None:
            self.camera_action_status_var.set("Z plane must be a finite value in millimetres.")
            return
        target_x, target_y = self.camera_picker.pixel_to_robot_mm(
            chosen.center_x, chosen.center_y
        )
        self._picked_object = chosen
        self.camera_picker.selected = (
            round(chosen.center_x), round(chosen.center_y), target_x, target_y
        )
        self.ik_2d_target_selected = True
        for var, value in zip(self.ik_goto_vars, (target_x, target_y, plane_z_mm)):
            var.set(f"{value:.1f}")
        if self._deposit_box_px is not None:
            prompt = "press Enter to pick & place into the deposit zone"
        else:
            prompt = "press Enter to move (grip approach)"
        self.camera_action_status_var.set(
            f"Tag {chosen.tag_id if chosen.tag_id is not None else chosen_index + 1} picked at "
            f"X={target_x:.1f}, Y={target_y:.1f}, Z={plane_z_mm:.1f} mm · {prompt}."
        )

    def _camera_clear_target(self) -> None:
        self.camera_picker.selected = None
        self.ik_2d_target_selected = False
        self._picked_object = None
        self._deposit_box_px = None
        self._deposit_drag_start = None
        self._deposit_drag_current = None
        self._deposit_drag_canvas = None
        self.camera_action_status_var.set("Camera target and deposit zone cleared.")
        self._render_camera_frame()

    def _camera_move_target(self) -> None:
        selected = self.camera_picker.selected
        plane_z_mm = self._ik_2d_height_mm()
        if selected is None:
            self.camera_action_status_var.set("Select a camera target before moving.")
            return
        if plane_z_mm is None:
            self.camera_action_status_var.set("Z plane must be a finite value in millimetres.")
            return
        target_x, target_y = selected[2], selected[3]
        target_mm = (target_x, target_y, plane_z_mm)
        if self._camera_auto_detect_enabled():
            deposit_mm = self._camera_deposit_center_mm(plane_z_mm)
            if deposit_mm is not None:
                self._camera_pick_and_place_pick(
                    target_mm, deposit_mm, home_cycle=True
                )
            else:
                self._camera_grip_pick(target_mm, home_cycle=True)
            return
        if self.camera_grip_mode_var.get():
            self._camera_grip_pick(target_mm)
            return
        self.camera_action_status_var.set(
            f"Checking camera target X={target_x:.1f}, Y={target_y:.1f}, Z={plane_z_mm:.1f} mm."
        )
        self._ik_goto(
            [target_x / 1000, target_y / 1000, plane_z_mm / 1000],
            confirmation_parent=self.camera_tab,
        )
        self.camera_action_status_var.set(self.ik_status_var.get())

    def _camera_deposit_z_setting(self) -> float | None:
        var = getattr(self, "ik_deposit_z_var", None)
        if var is None:
            return None
        text = var.get()
        if not self._is_num(text):
            return None
        value = float(text)
        return value if math.isfinite(value) else None

    def _camera_deposit_height_mm(self, fallback_mm: float) -> float:
        value = self._camera_deposit_z_setting()
        return value if value is not None else fallback_mm

    def _camera_deposit_center_mm(
        self, plane_z_mm: float
    ) -> tuple[float, float, float] | None:
        box = self._deposit_box_px
        origin = self.camera_picker.origin
        if box is None or origin is None:
            return None
        center_x = (box[0] + box[2]) / 2.0
        center_y = (box[1] + box[3]) / 2.0
        deposit_x, deposit_y = self.camera_picker.pixel_to_robot_mm(center_x, center_y)
        deposit_z_mm = self._camera_deposit_height_mm(plane_z_mm)
        return deposit_x, deposit_y, deposit_z_mm

    def _camera_ik_route(
        self,
        phases: list[tuple[str, tuple[float, float, float]]],
        speed_percent: int,
        start_servo: list,
        start_q: list,
    ) -> tuple[list[Instruction], list, list, float]:
        """Solve a sequence of Cartesian points into direct MOVE instructions."""
        instructions: list[Instruction] = []
        previous_servo = list(start_servo)
        previous_q = list(start_q)
        final_q = list(start_q)
        max_jump = 0.0
        for phase, point in phases:
            q, message = self.ik.solve(point, previous_q)
            if q is None:
                raise ValueError(
                    f"{phase} point is not IK-reachable "
                    f"({point[0] * 1000:.1f}, {point[1] * 1000:.1f}, "
                    f"{point[2] * 1000:.1f}) mm: {message}."
                )
            servo = [round(value, 1) + 0.0 for value in self._ik_q_to_servo(q)]
            max_jump = max(
                max_jump,
                max(abs(value - previous) for value, previous in zip(servo, previous_servo)),
            )
            if servo != previous_servo:
                instructions.append(Instruction(
                    "move",
                    self._ik_move_command(servo, speed_percent),
                    {index + 1: value for index, value in enumerate(servo)},
                    speed_percent=speed_percent,
                ))
                previous_servo = servo
            previous_q = q
            final_q = q
        return instructions, previous_servo, final_q, max_jump

    @staticmethod
    def _camera_gripper_instruction(angle_deg: float) -> Instruction:
        angle = round(float(angle_deg), 1) + 0.0
        return Instruction("move", f"J5 {angle:g}", {5: angle})

    @staticmethod
    def _camera_home_servo() -> list[float]:
        return [float(value) for value in CAMERA_HOME_SERVO_DEG]

    def _camera_home_instruction(self, speed_percent: int) -> Instruction:
        servo = self._camera_home_servo()
        return Instruction(
            "move",
            self._ik_move_command(servo, speed_percent),
            {index + 1: value for index, value in enumerate(servo)},
            speed_percent=speed_percent,
        )

    def _camera_grip_instructions(
        self,
        target_mm: tuple[float, float, float],
        speed_percent: int,
        home_cycle: bool = False,
    ) -> tuple[list[Instruction], float]:
        if home_cycle:
            current_servo = self._camera_home_servo()
        else:
            current_servo = self._ik_current_servo()
        current_q = self._ik_servo_to_q(current_servo)
        current_tcp = self.ik.tool_point(current_q)
        target = tuple(value / 1000 for value in target_mm)
        clearance_m = self.grip_clearance_mm / 1000
        if home_cycle:
            # The home pose is a folded, high configuration: don't lift above it
            # (that point is outside the reachable workspace). Travel at the
            # target height + clearance instead.
            route_z = target[2] + clearance_m
            phases = [
                ("Travel", (target[0], target[1], route_z)),
                ("Lower", target),
            ]
        else:
            route_z = max(current_tcp[2], target[2]) + clearance_m
            phases = [
                ("Lift", (current_tcp[0], current_tcp[1], route_z)),
                ("Travel", (target[0], target[1], route_z)),
                ("Lower", target),
            ]
        instructions, _servo, final_q, max_jump = self._camera_ik_route(
            phases, speed_percent, current_servo, current_q
        )
        expected_pitch = self.ik.level + self.ik.trim
        if abs(self.ik.hand_pitch(final_q) - expected_pitch) > 1e-6:
            raise ValueError("IK did not preserve the configured tool pitch at the picked point.")
        if home_cycle:
            home = self._camera_home_instruction(speed_percent)
            instructions = [home, *instructions, home]
        return instructions, max_jump

    def _camera_pick_and_place_instructions(
        self,
        pick_mm: tuple[float, float, float],
        deposit_mm: tuple[float, float, float],
        speed_percent: int,
        home_cycle: bool = False,
        end_at_home: bool | None = None,
        start_at_pick: bool = False,
    ) -> tuple[list[Instruction], float]:
        if end_at_home is None:
            end_at_home = home_cycle
        if home_cycle:
            current_servo = self._camera_home_servo()
        else:
            current_servo = self._ik_current_servo()
        current_q = self._ik_servo_to_q(current_servo)
        current_tcp = self.ik.tool_point(current_q)
        pick = tuple(value / 1000 for value in pick_mm)
        deposit = tuple(value / 1000 for value in deposit_mm)
        clearance_m = self.grip_clearance_mm / 1000
        # Approach the pick at pick height + clearance (grip unchanged).
        pick_clearance_z = pick[2] + clearance_m
        # Carry/travel over the deposit must clear the raised drop-off height.
        carry_route_z = max(pick[2], deposit[2]) + clearance_m
        if start_at_pick:
            # Vision align already lowered the gripper onto the object.
            pick_phases = []
        elif home_cycle:
            # The home pose is folded and high; lifting above it leaves the
            # reachable workspace. Travel at pick height + clearance.
            pick_phases = [
                ("Pick travel", (pick[0], pick[1], pick_clearance_z)),
                ("Pick lower", pick),
            ]
        else:
            pick_route_z = max(current_tcp[2], pick[2]) + clearance_m
            pick_phases = [
                ("Pick lift", (current_tcp[0], current_tcp[1], pick_route_z)),
                ("Pick travel", (pick[0], pick[1], pick_route_z)),
                ("Pick lower", pick),
            ]

        instructions, servo, q, max_jump = self._camera_ik_route(
            pick_phases,
            speed_percent, current_servo, current_q,
        )
        instructions.append(self._camera_gripper_instruction(self.gripper_close_deg))
        instructions.append(Instruction(
            "wait", f"WAIT {GRIP_SETTLE_WAIT_S:g}", seconds=GRIP_SETTLE_WAIT_S
        ))

        more, servo, q, jump = self._camera_ik_route(
            [
                ("Carry lift", (pick[0], pick[1], carry_route_z)),
                ("Carry travel", (deposit[0], deposit[1], carry_route_z)),
                ("Deposit lower", deposit),
            ],
            speed_percent, servo, q,
        )
        instructions.extend(more)
        max_jump = max(max_jump, jump)
        instructions.append(self._camera_gripper_instruction(self.gripper_open_deg))
        instructions.append(Instruction(
            "wait", f"WAIT {GRIP_SETTLE_WAIT_S:g}", seconds=GRIP_SETTLE_WAIT_S
        ))

        more, servo, q, jump = self._camera_ik_route(
            [("Retreat lift", (deposit[0], deposit[1], carry_route_z))],
            speed_percent, servo, q,
        )
        instructions.extend(more)
        max_jump = max(max_jump, jump)

        expected_pitch = self.ik.level + self.ik.trim
        if abs(self.ik.hand_pitch(q) - expected_pitch) > 1e-6:
            raise ValueError(
                "IK did not preserve the configured tool pitch along the pick-and-place route."
            )
        if home_cycle:
            home = self._camera_home_instruction(speed_percent)
            instructions = [home, *instructions, home]
        elif end_at_home:
            instructions = [*instructions, self._camera_home_instruction(speed_percent)]
        return instructions, max_jump

    def _camera_go_home(self) -> None:
        """Move the arm to the auto-detect home pose (J1=0,J2=-90,J3=90,J4=-80)."""
        if self.emergency_latched:
            self.camera_action_status_var.set("Home move blocked by the active E-stop.")
            return
        if getattr(self, "_camera_vision_align_active", False):
            self.camera_action_status_var.set("Wait for vision alignment to finish.")
            return
        if self._camera_calibrating_tcp or self._camera_j1_calibration_active:
            self.camera_action_status_var.set("Finish camera calibration before moving home.")
            return
        if self.cycle_thread is not None and self.cycle_thread.is_alive():
            self.camera_action_status_var.set("Wait for the current robot sequence to finish.")
            return
        if not self.dry_run_var.get() and (
            not self.serial_link.connected or not self.hardware_armed
        ):
            self.camera_action_status_var.set(
                "Connect the ESP32 and ARM the servos, or enable dry-run, to move home."
            )
            return
        speed_percent = self._ik_speed_percent()
        if speed_percent is None:
            self.camera_action_status_var.set(
                "IK speed must be a valid integer before moving home."
            )
            return
        instruction = self._camera_home_instruction(speed_percent)
        self.camera_action_status_var.set(
            f"Auto-detect homing: J1=0, J2=-90, J3=90, J4=-80 at {speed_percent}% speed."
        )
        self._camera_home_sequence_active = True
        self.start_cycle([instruction], repeat=False)

    def _camera_prepare_sequence(self) -> int | None:
        if not self.camera_feed.connected:
            self.camera_action_status_var.set("Start the camera before using this mode.")
            return None
        if self._camera_calibrating_tcp or self._camera_j1_calibration_active:
            self.camera_action_status_var.set("Finish camera calibration before using this mode.")
            return None
        if self.emergency_latched:
            self.camera_action_status_var.set("Mode is blocked by the active E-stop.")
            return None
        if getattr(self, "_camera_vision_align_active", False):
            self.camera_action_status_var.set(
                "Wait for vision alignment to finish before starting a move."
            )
            return None
        if self.cycle_thread is not None and self.cycle_thread.is_alive():
            self.camera_action_status_var.set("Wait for the current robot sequence to finish.")
            return None
        if not self.dry_run_var.get() and (
            not self.serial_link.connected or not self.hardware_armed
        ):
            self.camera_action_status_var.set(
                "Connect the ESP32 and ARM the servos, or enable dry-run to test the route."
            )
            return None
        speed_percent = self._ik_speed_percent()
        if speed_percent is None:
            self.camera_action_status_var.set(
                "IK speed must be a valid integer before moving."
            )
            return None
        if not self._camera_commit_grip_clearance():
            return None
        return speed_percent

    def _camera_grip_pick(
        self, target_mm: tuple[float, float, float], home_cycle: bool = False
    ) -> None:
        speed_percent = self._camera_prepare_sequence()
        if speed_percent is None:
            return
        try:
            instructions, max_jump = self._camera_grip_instructions(
                target_mm, speed_percent, home_cycle=home_cycle
            )
        except ValueError as exc:
            self.camera_action_status_var.set(f"Grip route rejected: {exc}")
            return
        if not instructions:
            self.camera_action_status_var.set("Grip route contains no movement.")
            return

        auto = self._camera_auto_detect_enabled()
        if (
            not auto
            and max_jump > IK_PATH_JUMP_WARN_DEG
            and not messagebox.askokcancel(
                "Grip mode",
                f"A grip move changes a joint by up to {max_jump:.0f}°. Continue?",
                parent=self.camera_tab,
            )
        ):
            self.camera_action_status_var.set("Grip route cancelled.")
            return

        home_note = " (home → move → home)" if home_cycle else ""
        self.camera_action_status_var.set(
            f"Grip mode: three direct IK moves at {speed_percent}% speed "
            f"(lift, travel, lower to Z={target_mm[2]:.1f} mm){home_note}."
        )
        self._camera_grip_sequence_active = True
        self.start_cycle(instructions, repeat=False)

    def _camera_pick_and_place_pick(
        self,
        pick_mm: tuple[float, float, float],
        deposit_mm: tuple[float, float, float],
        home_cycle: bool = False,
        end_at_home: bool | None = None,
        start_at_pick: bool = False,
    ) -> None:
        speed_percent = self._camera_prepare_sequence()
        if speed_percent is None:
            return
        try:
            instructions, max_jump = self._camera_pick_and_place_instructions(
                pick_mm,
                deposit_mm,
                speed_percent,
                home_cycle=home_cycle,
                end_at_home=end_at_home,
                start_at_pick=start_at_pick,
            )
        except ValueError as exc:
            self.camera_action_status_var.set(f"Pick & place route rejected: {exc}")
            return
        if not instructions:
            self.camera_action_status_var.set("Pick & place route contains no movement.")
            return

        auto = self._camera_auto_detect_enabled()
        if (
            not auto
            and max_jump > IK_PATH_JUMP_WARN_DEG
            and not messagebox.askokcancel(
                "Pick & place",
                f"A pick & place move changes a joint by up to {max_jump:.0f}°. Continue?",
                parent=self.camera_tab,
            )
        ):
            self.camera_action_status_var.set("Pick & place route cancelled.")
            return

        if home_cycle:
            home_note = " (home → pick & place → home)"
        elif end_at_home:
            home_note = " (pick & place → home)"
        else:
            home_note = ""
        self.camera_action_status_var.set(
            f"Pick & place at {speed_percent}% speed: pick "
            f"({pick_mm[0]:.1f}, {pick_mm[1]:.1f}) → deposit "
            f"({deposit_mm[0]:.1f}, {deposit_mm[1]:.1f}) mm{home_note}."
        )
        self._camera_pick_place_active = True
        self.start_cycle(instructions, repeat=False)

    def _camera_tab_enter(self) -> None:
        plane_z_mm = self._ik_2d_height_mm()
        if plane_z_mm is not None:
            key = self._ik_2d_boundary_signature(plane_z_mm)
            if self._ik_2d_boundary_key != key:
                self._ik_2d_schedule_boundary_update(key)
        self._render_camera_frame()

    def _viewer_canvas_configured(self, _event=None) -> None:
        if self.ik_2d_view_var.get():
            self._draw_ik_2d_view()
        else:
            self._render_viewer_frame()

    def _ik_2d_view_changed(self) -> None:
        enabled = self.ik_2d_view_var.get()
        self.ik_view_frame.configure(
            text="2D overhead · XY slice" if enabled else "3D robot · maximum kinematic reach"
        )
        self.expand_viewer_btn.configure(state="disabled" if enabled else "normal")
        self._ik_2d_needs_redraw = True
        if enabled:
            self.viewer_controls.pack_forget()
            self.ik_2d_speed_controls.pack(side="left", padx=4)
            self.ik_status_var.set("Click the XY work plane, then press Enter to move to that target.")
            self._draw_ik_2d_view()
        else:
            self.ik_2d_speed_controls.pack_forget()
            self.viewer_controls.pack(side="left")
            self._render_viewer_frame()

    def _ik_2d_transform(self, width: int, height: int):
        reach = max(self.ik.reach(), 0.001)
        margin = 28
        span = max(1, min(width - 2 * margin, height - 2 * margin))
        scale = span / (2 * reach * 1.1)
        cx, cy = width / 2, height / 2
        ox, oy, _ = self.ik.origin

        def to_screen(x: float, y: float) -> tuple[float, float]:
            return cx - (y - oy) * scale, cy - (x - ox) * scale

        def to_world(px: float, py: float) -> tuple[float, float]:
            return ox - (py - cy) / scale, oy - (px - cx) / scale

        return cx, cy, scale, to_screen, to_world

    def _ik_2d_boundary_signature(self, plane_z_mm: float) -> tuple[float, ...]:
        geom = self.ik.geom
        values = [
            plane_z_mm, self.ik.reach(), *self.ik.origin,
            self.ik.level, self.ik.trim, *self.ik.tp, self.ik.tn, self.ik.d,
        ]
        for name in ("p2", "l1", "l2", "lat", "s1", "sp", "reach_sign", "base", "tcp"):
            value = getattr(geom, name)
            values.extend(value if isinstance(value, (tuple, list)) else (value,))
        values.extend(limit for pair in self.ik.limits for limit in pair)
        return tuple(round(float(value), 7) for value in values)

    def _ik_2d_cancel_boundary_update(self) -> None:
        if self._ik_2d_boundary_job is not None:
            self.root.after_cancel(self._ik_2d_boundary_job)
            self._ik_2d_boundary_job = None
        self._ik_2d_scheduled_key = None

    def _ik_2d_schedule_boundary_update(self, key: tuple[float, ...]) -> None:
        if self._ik_2d_scheduled_key == key and self._ik_2d_boundary_job is not None:
            return
        self._ik_2d_cancel_boundary_update()
        self._ik_2d_scheduled_key = key
        self._ik_2d_boundary_job = self.root.after(
            100, lambda scheduled_key=key: self._ik_2d_compute_boundary(scheduled_key)
        )

    def _ik_2d_compute_boundary(self, key: tuple[float, ...]) -> None:
        self._ik_2d_boundary_job = None
        self._ik_2d_scheduled_key = None
        plane_z_mm = self._ik_2d_height_mm()
        camera_selected = (
            self.mode_nb.select() == str(self.camera_tab) or self.camera_feed.running
        )
        if (not self.ik_2d_view_var.get() and not camera_selected) or plane_z_mm is None:
            return
        if self._ik_2d_boundary_signature(plane_z_mm) != key:
            self._ik_2d_needs_redraw = True
            self._draw_ik_2d_view()
            return
        self._ik_2d_boundary_segments = self._ik_2d_solve_boundary(plane_z_mm / 1000)
        self._ik_2d_geometric_boundary_segments = self._ik_2d_geometric_boundary(
            plane_z_mm / 1000
        )
        self._ik_2d_boundary_key = key
        self._ik_2d_needs_redraw = True
        if self.ik_2d_view_var.get():
            self._draw_ik_2d_view()
        if camera_selected:
            self._render_camera_frame()

    def _ik_2d_solve_boundary(
        self, plane_z: float
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        reach = self.ik.reach()
        if reach <= 0:
            return []
        cells = max(
            2,
            min(IK_2D_BOUNDARY_MAX_CELLS, math.ceil(2 * reach / IK_2D_BOUNDARY_STEP_M)),
        )
        step = 2 * reach / cells
        ox, oy, oz = self.ik.origin
        coordinates = [
            (ox - reach + index * step, oy - reach + index * step)
            for index in range(cells + 1)
        ]
        z_offset = plane_z - oz
        reach_squared = reach * reach
        q_reference = self._ik_current_q()
        reachable = [[False] * (cells + 1) for _ in range(cells + 1)]

        def is_reachable(x: float, y: float) -> bool:
            return self.ik.solve((x, y, plane_z), q_reference)[0] is not None

        for iy, (_, y) in enumerate(coordinates):
            for ix, (x, _) in enumerate(coordinates):
                dx, dy = x - ox, y - oy
                if dx * dx + dy * dy + z_offset * z_offset <= reach_squared:
                    reachable[iy][ix] = is_reachable(x, y)

        crossing_cache = {}

        def crossing(a: tuple[int, int], b: tuple[int, int]) -> tuple[float, float]:
            cache_key = (a, b) if a < b else (b, a)
            if cache_key in crossing_cache:
                return crossing_cache[cache_key]
            ax, ay = coordinates[a[0]][0], coordinates[a[1]][1]
            bx, by = coordinates[b[0]][0], coordinates[b[1]][1]
            if not reachable[a[1]][a[0]]:
                ax, ay, bx, by = bx, by, ax, ay
            inside, outside = (ax, ay), (bx, by)
            refine_steps = min(12, max(1, math.ceil(math.log2(step / IK_2D_BOUNDARY_REFINE_M))))
            for _ in range(refine_steps):
                mx, my = (inside[0] + outside[0]) / 2, (inside[1] + outside[1]) / 2
                if is_reachable(mx, my):
                    inside = (mx, my)
                else:
                    outside = (mx, my)
            result = ((inside[0] + outside[0]) / 2, (inside[1] + outside[1]) / 2)
            crossing_cache[cache_key] = result
            return result

        segments = []
        for iy in range(cells):
            for ix in range(cells):
                corners = ((ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1))
                states = tuple(reachable[y][x] for x, y in corners)
                mask = sum((1 << index) for index, state in enumerate(states) if state)
                if mask in (0, 15):
                    continue
                edge_corners = ((0, 1), (1, 2), (2, 3), (3, 0))
                intersections = {
                    edge: crossing(corners[first], corners[second])
                    for edge, (first, second) in enumerate(edge_corners)
                    if states[first] != states[second]
                }
                if len(intersections) == 2:
                    first, second = intersections.values()
                    segments.append((first, second))
                elif len(intersections) == 4:
                    center_x = (coordinates[ix][0] + coordinates[ix + 1][0]) / 2
                    center_y = (coordinates[iy][1] + coordinates[iy + 1][1]) / 2
                    center_reachable = is_reachable(center_x, center_y)
                    if (mask == 5 and center_reachable) or (mask == 10 and not center_reachable):
                        edge_pairs = ((0, 1), (2, 3))
                    else:
                        edge_pairs = ((3, 0), (1, 2))
                    segments.extend(
                        (intersections[first], intersections[second])
                        for first, second in edge_pairs
                    )
        return segments

    def _ik_2d_geometric_boundary(
        self, plane_z: float
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        radius_squared = self.ik.reach() ** 2 - (plane_z - self.ik.origin[2]) ** 2
        if radius_squared <= 0:
            return []
        radius = math.sqrt(radius_squared)
        yaw_low, yaw_high = self.ik.limits[0]
        start_angle, end_angle = sorted(
            (self.ik.geom.s1 * yaw_low, self.ik.geom.s1 * yaw_high)
        )
        steps = max(24, math.ceil((end_angle - start_angle) / math.radians(4)))
        ox, oy, _oz = self.ik.origin
        arc = [
            (
                ox + radius * math.cos(start_angle + (end_angle - start_angle) * index / steps),
                oy + radius * math.sin(start_angle + (end_angle - start_angle) * index / steps),
            )
            for index in range(steps + 1)
        ]
        points = [(ox, oy), *arc, (ox, oy)]
        return list(zip(points, points[1:]))

    def _draw_ik_2d_view(self) -> None:
        if not hasattr(self, "viewer_canvas"):
            return
        canvas = self.viewer_canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 2 or height < 2:
            self._ik_2d_needs_redraw = True
            return
        canvas.delete("all")
        cx, cy, scale, to_screen, _to_world = self._ik_2d_transform(width, height)
        reach = self.ik.reach()
        fg = "#d4d4d4" if self.dark_mode_var.get() else "#344054"
        muted = "#9da0a6" if self.dark_mode_var.get() else "#667085"
        grid = "#4a4a4a" if self.dark_mode_var.get() else "#e4e7ec"

        canvas.create_text(
            8, 8, anchor="nw", fill=fg,
            text="+X front ↑   +Y left ←   |   top-down XY work plane"
        )
        plane_z_mm = self._ik_2d_height_mm()
        if plane_z_mm is None:
            canvas.create_text(
                cx, cy, fill=fg, text="Enter a finite Z height (mm) to show this XY slice."
            )
            self._ik_2d_needs_redraw = False
            return

        plane_z = plane_z_mm / 1000
        dz = plane_z - self.ik.origin[2]
        slice_radius_sq = reach * reach - dz * dz
        extent = reach * 1.05
        grid_steps = math.ceil(extent / 0.05)
        for index in range(-grid_steps, grid_steps + 1):
            offset = index * 0.05
            color = muted if index == 0 else grid
            x = cx - offset * scale
            y = cy - offset * scale
            canvas.create_line(x, 0, x, height, fill=color)
            canvas.create_line(0, y, width, y, fill=color)

        boundary_key = self._ik_2d_boundary_signature(plane_z_mm)
        if slice_radius_sq < 0:
            self._ik_2d_cancel_boundary_update()
            self._ik_2d_boundary_key = boundary_key
            self._ik_2d_boundary_segments = []
            self._ik_2d_geometric_boundary_segments = []
            canvas.create_text(
                cx, cy - 14, fill=muted,
                text=f"Z={plane_z_mm:.1f} mm is outside the geometric reach envelope"
            )
        elif self._ik_2d_boundary_key != boundary_key:
            self._ik_2d_schedule_boundary_update(boundary_key)
            canvas.create_text(cx, cy - 14, fill=muted, text="Calculating IK-valid XY boundary…")
        else:
            for start, end in self._ik_2d_geometric_boundary_segments:
                canvas.create_line(
                    *to_screen(*start), *to_screen(*end), fill="#06b6d4", width=2, dash=(5, 4)
                )
            if self._ik_2d_boundary_segments:
                for start, end in self._ik_2d_boundary_segments:
                    canvas.create_line(
                        *to_screen(*start), *to_screen(*end), fill="#f79009", width=2
                    )
            else:
                canvas.create_text(
                    cx, cy - 14, fill=muted, text="No IK-valid XY targets at this Z height"
                )

        arm_points = [to_screen(point[0], point[1]) for point in self.ik.fk(self._ik_current_q())]
        for start, end in zip(arm_points, arm_points[1:]):
            canvas.create_line(*start, *end, fill="#38bdf8", width=4, capstyle=tk.ROUND)
        for x, y in arm_points[:-1]:
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=fg, outline="")
        canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill="#f79009", outline="")

        if self.ik_2d_target_selected and all(self._is_num(var.get()) for var in self.ik_goto_vars):
            target_x = float(self.ik_goto_vars[0].get()) / 1000
            target_y = float(self.ik_goto_vars[1].get()) / 1000
            px, py = to_screen(target_x, target_y)
            canvas.create_line(px - 8, py, px + 8, py, fill="#f04438", width=2)
            canvas.create_line(px, py - 8, px, py + 8, fill="#f04438", width=2)
            canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill="#f04438", outline=fg)
            canvas.create_text(
                px + 8, py - 8, anchor="sw", fill=fg,
                text=f"X {target_x * 1000:.1f}, Y {target_y * 1000:.1f} mm"
            )
        canvas.create_text(
            8, height - 8, anchor="sw", fill=muted,
            text=f"Z={plane_z_mm:.1f} mm · solid = IK-valid with joint limits · dashed = geometric reach · grid {IK_2D_BOUNDARY_STEP_M * 1000:g} mm"
        )
        self._ik_2d_needs_redraw = False

    def _ik_2d_height_changed(self) -> None:
        plane_z_mm = self._ik_2d_height_mm()
        if (
            self.ik_2d_view_var.get()
            and self.ik_2d_target_selected
            and plane_z_mm is not None
        ):
            self.ik_goto_vars[2].set(f"{plane_z_mm:.1f}")
        if self.ik_2d_view_var.get():
            self._ik_2d_needs_redraw = True
            self._draw_ik_2d_view()
        if hasattr(self, "camera_tab") and (
            self.mode_nb.select() == str(self.camera_tab) or self.camera_feed.running
        ):
            if plane_z_mm is not None:
                key = self._ik_2d_boundary_signature(plane_z_mm)
                if self._ik_2d_boundary_key != key:
                    self._ik_2d_schedule_boundary_update(key)
            self._render_camera_frame()

    def _ik_2d_height_mm(self) -> Optional[float]:
        if not self._is_num(self.ik_pick_z_var.get()):
            return None
        height = float(self.ik_pick_z_var.get())
        return height if math.isfinite(height) else None

    def _ik_2d_pick(self, event) -> None:
        plane_z_mm = self._ik_2d_height_mm()
        if plane_z_mm is None:
            self.ik_status_var.set("Z height must be a finite number (mm) before selecting an XY target.")
            return
        width, height = self.viewer_canvas.winfo_width(), self.viewer_canvas.winfo_height()
        _cx, _cy, _scale, _to_screen, to_world = self._ik_2d_transform(width, height)
        x, y = to_world(event.x, event.y)
        z = plane_z_mm
        self.ik_2d_target_selected = True
        for var, value in zip(self.ik_goto_vars, (x * 1000, y * 1000, z)):
            var.set(f"{value:.1f}")
        self.viewer_canvas.focus_set()
        self.ik_status_var.set(f"Selected X={x * 1000:.1f}, Y={y * 1000:.1f}, Z={z:.1f} mm · press Enter to move.")
        self._draw_ik_2d_view()

    def _ik_2d_return(self, _event=None):
        if self.mode_nb.select() == str(self.camera_tab):
            self._camera_move_target()
            return "break"
        if (
            not self.ik_2d_view_var.get()
            or not self.ik_2d_target_selected
            or self.mode_nb.select() != str(self.robot_tab)
        ):
            return None
        plane_z_mm = self._ik_2d_height_mm()
        if plane_z_mm is None:
            self.ik_status_var.set("Z height must be a finite number (mm) before moving.")
            return "break"
        self.ik_goto_vars[2].set(f"{plane_z_mm:.1f}")
        self.ik_goto_fields()
        return "break"

    def _viewer_pick(self, event) -> None:
        if self.ik_2d_view_var.get():
            self._ik_2d_pick(event)
            return
        if self.viewer.mode != "embedded":
            return
        plane_z = float(self.ik_pick_z_var.get()) / 1000 if self._is_num(self.ik_pick_z_var.get()) else 0.1
        self.viewer.pick_point(
            event.x, event.y, self.viewer_canvas.winfo_width(),
            self.viewer_canvas.winfo_height(), plane_z
        )

    def _viewer_orbit_start(self, event) -> None:
        if self.ik_2d_view_var.get():
            return
        self._viewer_last_mouse = (event.x, event.y)

    def _viewer_orbit_move(self, event) -> None:
        if self.ik_2d_view_var.get():
            return
        last_x, last_y = self._viewer_last_mouse
        self.viewer.orbit(event.x - last_x, event.y - last_y)
        self._viewer_last_mouse = (event.x, event.y)
        self._render_viewer_frame()

    def _viewer_wheel(self, event) -> None:
        if not self.ik_2d_view_var.get():
            self._viewer_zoom_delta(0.08 if event.delta > 0 else -0.08)

    def _viewer_zoom_delta(self, delta: float) -> None:
        if self.ik_2d_view_var.get():
            return
        self.viewer.zoom(delta)
        self._render_viewer_frame()

    def _toggle_theme(self) -> None:
        self._apply_theme()
        self._save_config()

    def _apply_theme(self) -> None:
        dark = self.dark_mode_var.get()
        colors = ({"bg": "#1e1e1e", "panel": "#252526", "fg": "#d4d4d4",
                   "muted": "#9da0a6", "field": "#3c3c3c", "select": "#264f78"}
                  if dark else
                  {"bg": "#f4f6f8", "panel": "#ffffff", "fg": "#1f2937",
                   "muted": "#667085", "field": "#ffffff", "select": "#cfe2ff"})
        style = ttk.Style(self.root)
        style.configure(".", background=colors["bg"], foreground=colors["fg"])
        style.configure("TFrame", background=colors["bg"])
        style.configure("TLabel", background=colors["bg"], foreground=colors["fg"])
        style.configure("TButton", background=colors["panel"], foreground=colors["fg"])
        style.configure("GripActive.TButton", background="#039855", foreground="white")
        style.map(
            "GripActive.TButton",
            background=[("active", "#027a48"), ("!disabled", "#039855")],
            foreground=[("!disabled", "white")],
        )
        style.configure("TCheckbutton", background=colors["bg"], foreground=colors["fg"])
        style.configure("TRadiobutton", background=colors["bg"], foreground=colors["fg"])
        style.configure("TNotebook", background=colors["bg"])
        style.configure("TNotebook.Tab", background=colors["panel"], foreground=colors["fg"])
        style.map(
            "TNotebook.Tab",
            background=[("selected", colors["bg"]), ("active", colors["select"])],
            foreground=[("selected", colors["fg"]), ("active", colors["fg"])],
        )
        style.configure("TEntry", fieldbackground=colors["field"], foreground=colors["fg"])
        style.configure("TCombobox", fieldbackground=colors["field"], foreground=colors["fg"])
        style.configure("TSpinbox", fieldbackground=colors["field"], foreground=colors["fg"])
        style.configure("TScale", background=colors["bg"], troughcolor=colors["field"])
        style.configure("TScrollbar", background=colors["panel"], troughcolor=colors["bg"])
        style.configure("TLabelframe", background=colors["bg"], foreground=colors["fg"])
        style.configure("TLabelframe.Label", background=colors["bg"], foreground=colors["fg"])
        style.configure("Treeview", background=colors["field"], fieldbackground=colors["field"],
                        foreground=colors["fg"])
        style.configure("Treeview.Heading", background=colors["panel"], foreground=colors["fg"])
        style.map(
            "Treeview",
            background=[("selected", colors["select"])],
            foreground=[("selected", colors["fg"])],
        )
        style.map(
            "TButton", background=[("active", colors["select"])],
            foreground=[("active", colors["fg"])],
        )
        self.root.configure(background=colors["bg"])
        for index in range(self.menubar.index("end") + 1):
            if self.menubar.type(index) == "cascade":
                submenu = self.menubar.nametowidget(self.menubar.entrycget(index, "menu"))
                for target in (self.menubar, submenu):
                    target.configure(
                        background=colors["panel"], foreground=colors["fg"],
                        activebackground=colors["select"], activeforeground=colors["fg"]
                    )
        for widget in self._walk_widgets(self.root):
            if isinstance(widget, tk.Text):
                widget.configure(
                    background=colors["field"], foreground=colors["fg"],
                    insertbackground=colors["fg"], selectbackground=colors["select"]
                )
            elif isinstance(widget, ttk.Label):
                if not hasattr(widget, "_theme_original_foreground"):
                    widget._theme_original_foreground = widget.cget("foreground")
                original = widget._theme_original_foreground
                if original in ("#667085", "#344054", "#475467", "#98a2b3"):
                    widget.configure(foreground=colors["muted"])
                elif original == "#175cd3":
                    widget.configure(foreground="#8cb4ff" if dark else original)
            elif isinstance(widget, tk.Canvas):
                widget.configure(background=colors["panel"])
            elif isinstance(widget, ttk.Scale):
                continue
            elif isinstance(widget, tk.Scale):
                widget.configure(
                    background=colors["bg"], foreground=colors["fg"],
                    troughcolor=colors["field"], highlightthickness=0
                )
        self.estop_btn.configure(
            bg="#b42318", fg="white", activebackground="#8f1d14", activeforeground="white"
        )
        if hasattr(self, "ik_2d_view_var") and self.ik_2d_view_var.get():
            self._ik_2d_needs_redraw = True
            self._draw_ik_2d_view()

    @staticmethod
    def _walk_widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from RobotDashboard._walk_widgets(child)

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
                             variable=var, showvalue=False, length=120,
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
                                      command=self._gripper_preview, length=220)
        self.gripper_scale.pack(fill="x", padx=3)
        self.gripper_scale.bind("<ButtonRelease-1>", lambda _event: self._send_axis_jog(5))

        actions = ttk.Frame(panel)
        actions.pack(fill="x", pady=(2, 0))
        ttk.Button(actions, text="Open", command=lambda: self._set_gripper_level(0, send=True)).pack(side="left")
        self.gripper_toggle_btn = ttk.Button(actions, text="Toggle", command=self.toggle_gripper)
        self.gripper_toggle_btn.pack(side="left", padx=4)
        ttk.Button(actions, text="Close", command=lambda: self._set_gripper_level(100, send=True)).pack(side="left")
        ttk.Label(panel, text="Set OPEN/CLOSE angles in Settings. Position command only; no force feedback.",
                  wraplength=255).pack(anchor="w", pady=(3, 0))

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
        self._camera_update_gripper_buttons()
        self.gripper_toggle_open = level <= 0.5
        if hasattr(self, "gripper_toggle_btn"):
            self.gripper_toggle_btn.configure(text="GRIPPER: OPEN" if self.gripper_toggle_open else
                                              ("GRIPPER: CLOSED" if level >= 99.5 else "GRIPPER: PARTIAL"))
        if send:
            self._send_axis_jog(5)

    def _camera_update_gripper_buttons(self) -> None:
        if not hasattr(self, "camera_grip_open_btn"):
            return
        level = float(self.gripper_level_var.get())
        self.camera_grip_open_btn.configure(
            style="GripActive.TButton" if level <= 0.5 else "TButton"
        )
        self.camera_grip_close_btn.configure(
            style="GripActive.TButton" if level >= 99.5 else "TButton"
        )

    def _camera_commit_grip_clearance(self, _event=None) -> bool:
        try:
            clearance = float(self.grip_clearance_var.get())
        except (ValueError, tk.TclError):
            clearance = math.nan
        if not math.isfinite(clearance) or not 1.0 <= clearance <= 100.0:
            self.grip_clearance_var.set(f"{self.grip_clearance_mm:g}")
            self.camera_action_status_var.set(
                "Safe-height clearance must be between 1 and 100 mm; previous value kept."
            )
            return False

        changed = clearance != self.grip_clearance_mm
        self.grip_clearance_mm = clearance
        self.grip_clearance_var.set(f"{clearance:g}")
        if changed:
            try:
                self._save_config()
            except OSError as exc:
                self.camera_action_status_var.set(
                    f"Safe-height clearance updated for this session, but could not save it: {exc}"
                )
            else:
                self.camera_action_status_var.set(
                    f"Grip-mode safe-height clearance set to +{clearance:g} mm and saved."
                )
        return True

    def _camera_commit_grip_clearance_enter(self, event=None) -> str:
        self._camera_commit_grip_clearance(event)
        return "break"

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
        if self._camera_j1_calibration_active:
            self._log("Manual jog is disabled during automatic J1 calibration.")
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
        if self._camera_j1_calibration_active:
            return
        self.joint_values[idx] = value
        # URDF revolute order: J1 base, then J2/J3/J4 arm, optional J5 gripper.
        self.viewer.set_angles({idx: value})
        self._draw_heading()
        self._ik_draw()

    def _draw_heading(self) -> None:
        angle = float(self.joint_values.get(1, 0.0))
        self.heading_var.set(f"{angle:+.1f}°  |  {heading_cardinal(angle)}")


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
        if self._camera_j1_calibration_active or self._camera_calibrating_tcp:
            self.camera_action_status_var.set(
                "Finish camera calibration before changing the UART connection."
            )
            return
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

    def start_cycle(self, instructions: Optional[list[Instruction]] = None,
                    initial_instructions: Optional[list[Instruction]] = None,
                    repeat: Optional[bool] = None) -> None:
        if self._camera_calibrating_tcp:
            self._log("Complete or cancel TCP calibration before starting a program cycle.")
            return
        if self._camera_j1_calibration_active:
            self._log("Stop or finish automatic J1 calibration before starting a program cycle.")
            return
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
        if instructions is None:
            try:
                instructions = self._get_program()
            except CommandError as exc:
                messagebox.showerror("Lỗi chương trình", str(exc))
                return
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        if repeat is None:
            repeat = self.repeat_var.get()
        self.cycle_thread = threading.Thread(
            target=self._cycle_worker,
            args=(instructions, dry, repeat, initial_instructions or []),
            daemon=True, name="cycle-runner"
        )
        self.cycle_thread.start()
        self._log(f"Bắt đầu chu trình ({len(instructions)} lệnh).")

    @staticmethod
    def _cycle_batches(instructions: list[Instruction], initial_instructions: list[Instruction],
                       repeat: bool):
        yield [*initial_instructions, *instructions]
        if repeat:
            while True:
                yield instructions

    def _cycle_worker(self, instructions: list[Instruction], dry: bool, repeat: bool,
                      initial_instructions: Optional[list[Instruction]] = None) -> None:
        completed = 0
        halted_by_stop = False
        try:
            for cycle_instructions in self._cycle_batches(
                    instructions, initial_instructions or [], repeat):
                if self.stop_event.is_set() or halted_by_stop:
                    break
                for ins in cycle_instructions:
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
                            timeout = ACK_TIMEOUT_S
                            if ins.speed_percent is not None:
                                timeout = max(timeout, 3.0 * 100 / ins.speed_percent)
                            self.serial_link.send_and_wait_ack(ins.raw, timeout, self.stop_event)
                        self.events.put(("sim", json.dumps(ins.joints)))
                        completed += 1
                        self.events.put(("log", f"Hoàn tất: {ins.raw}" + (" [SIM]" if dry else " [ESP32 ACK]")))
                        if dry and self.stop_event.wait(0.1):
                            break
                if self.stop_event.is_set() or halted_by_stop:
                    break
            detail = "Đã gặp lệnh STOP trong chương trình." if halted_by_stop else ""
            self.events.put(("cycle_done", f"Chu trình kết thúc. Số lệnh chuyển động đã chạy: {completed}. {detail}".strip()))
        except InterruptedError:
            self.events.put(("cycle_done", "Chu trình đã dừng theo yêu cầu."))
        except Exception as exc:
            self.events.put(("cycle_error", str(exc)))

    def stop_cycle(self) -> None:
        self.stop_event.set()
        if self._camera_vision_align_cancel is not None:
            self._camera_vision_align_cancel.set()
        if self.serial_link.connected:
            try:
                self.serial_link.send("STOP")
            except Exception as exc:
                self._log(f"Không gửi được STOP: {exc}")
        self._log("Đã yêu cầu STOP. ESP32 sẽ giữ góc đặt hiện tại.")

    def emergency_stop(self) -> None:
        self.emergency_latched = True
        self.hardware_armed = False
        if self._camera_calibrating_tcp:
            self._camera_cancel_tcp_calibration(
                "TCP calibration cancelled by emergency stop; previous calibration kept."
            )
        if self._camera_j1_cancel_event is not None:
            self._camera_j1_cancel_event.set()
        if self._camera_vision_align_cancel is not None:
            self._camera_vision_align_cancel.set()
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
        if self._camera_j1_calibration_active:
            self._log("Cannot change servo arming state during automatic J1 calibration.")
            return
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
        if self._camera_j1_calibration_active:
            self._log("Abort automatic J1 calibration before resetting E-stop.")
            return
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
        self._draw_heading()
        self._ik_draw()

    # ====================================================================
    # IK MODE: jog XYZ, waypoint path with interpolation
    # ====================================================================
    def _ik_init_state(self) -> None:
        self.ik_ui_ready = False
        self.ik_geom = default_geometry()
        self.ik = ArmIK(self.ik_geom)
        self.ik_urdf_path = ""
        self.j1_calibration: list[tuple[float, float]] | None = None
        self.tcp_calibration_samples: list[TcpCalibrationSample] = []
        # servo_deg = sign * (q_urdf_deg - offset)   (defaults: servo 0 = middle of each URDF joint range)
        self.ik_signs = [1.0, 1.0, 1.0, 1.0]
        self.ik_offs = [0.0, 0.0, 0.0, 0.0]
        self.ik_sign_vars = [tk.StringVar(value="+1") for _ in range(4)]
        self.ik_off_vars = [tk.StringVar(value=f"{v:g}") for v in self.ik_offs]
        self.ik_tool_vars = [tk.StringVar(value="0") for _ in range(3)]      # forward / up / left, mm
        self.ik_level_var = tk.StringVar(value="0")
        self.ik_step_var = tk.StringVar(value="5")
        self.ik_goto_vars = [tk.StringVar(value="0") for _ in range(3)]
        self.ik_method_var = tk.StringVar(value="Thẳng (Linear)")
        self.ik_path_step_var = tk.StringVar(value="20")
        self.ik_speed_var = tk.StringVar(value="200")
        self.ik_closed_var = tk.BooleanVar(value=False)
        self.ik_2d_view_var = tk.BooleanVar(value=False)
        self.ik_2d_target_selected = False
        self._ik_2d_needs_redraw = True
        self._ik_2d_boundary_key = None
        self._ik_2d_boundary_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self._ik_2d_geometric_boundary_segments: list[
            tuple[tuple[float, float], tuple[float, float]]
        ] = []
        self._ik_2d_boundary_job = None
        self._ik_2d_scheduled_key = None
        self.ik_tcp_var = tk.StringVar(value="")
        self.ik_status_var = tk.StringVar(value="")
        self.ik_target_info_var = tk.StringVar(value="")
        self.ik_path_info_var = tk.StringVar(value="")
        self.ik_geom_var = tk.StringVar(value="")
        self.ik_waypoints: list[list[float]] = []     # metres
        self.ik_path: list[dict] = []
        self.ik_path_max_jump = 0.0
        self.ik_sel: Optional[int] = None
        self.ik_pick_z_var = tk.StringVar(value="100")
        self.ik_deposit_z_var = tk.StringVar(value="")
        self.ik_j4_trim_var = tk.DoubleVar(value=0.0)   # slider value (pending)
        self.ik_trim_deg = 0.0                          # applied hand-pitch trim (Revolute_5 / J4)
        self.ik_3d_var = tk.StringVar(value="3D viewer: chưa tải URDF")
        self._ik_tree_lock = False

    def _load_ik_config(self) -> None:
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("ik", {}) if CONFIG_PATH.exists() else {}
            path = cfg.get("urdf", "")
            if path and Path(path).is_file():
                self.ik_geom = parse_urdf_geometry(path)
                self.ik = ArmIK(self.ik_geom)
                self.ik_urdf_path = str(Path(path).resolve())
            else:
                bundled_urdf = Path(__file__).parent / "urdf_radv1" / "rad_v1" / "urdf" / "rad_v1.urdf"
                if bundled_urdf.is_file():
                    self.ik_urdf_path = str(bundled_urdf.resolve())
            if len(cfg.get("sign", [])) == 4:
                for var, v in zip(self.ik_sign_vars, cfg["sign"]):
                    var.set("-1" if float(v) < 0 else "+1")
            if len(cfg.get("offset_deg", [])) == 4:
                for var, v in zip(self.ik_off_vars, cfg["offset_deg"]):
                    var.set(f"{float(v):g}")
            if "j1_calibration" in cfg:
                try:
                    self.j1_calibration = validate_j1_calibration(
                        cfg["j1_calibration"]
                    )
                except (TypeError, ValueError) as exc:
                    self.j1_calibration = None
                    self.camera_action_status_var.set(
                        f"Saved J1 calibration is invalid; please recalibrate it: {exc}"
                    )
            if "tcp_calibration_samples" in cfg:
                try:
                    self.tcp_calibration_samples = validate_tcp_calibration_samples(
                        cfg["tcp_calibration_samples"]
                    )
                except ValueError as exc:
                    self.tcp_calibration_samples = []
                    self.camera_action_status_var.set(
                        f"Saved TCP calibration samples are invalid: {exc}"
                    )
            if len(cfg.get("tool_mm", [])) == 3:
                for var, v in zip(self.ik_tool_vars, cfg["tool_mm"]):
                    var.set(f"{float(v):g}")
            self.ik_level_var.set(f"{float(cfg.get('level_deg', 0.0)):g}")
            self.ik_step_var.set(f"{float(cfg.get('jog_step_mm', 5.0)):g}")
            self.ik_path_step_var.set(f"{float(cfg.get('path_step_mm', 20.0)):g}")
            self.ik_speed_var.set(f"{float(cfg.get('speed_percent', 200)):g}")
            if cfg.get("method") in ("Thẳng (Linear)", "Spline (Catmull-Rom)"):
                self.ik_method_var.set(cfg["method"])
            self.ik_closed_var.set(bool(cfg.get("closed", False)))
            self.ik_pick_z_var.set(f"{float(cfg.get('pick_z_mm', 100.0)):g}")
            self.ik_trim_deg = float(cfg.get("hand_trim_deg", 0.0))
            self.ik_j4_trim_var.set(self.ik_trim_deg)
        except Exception:
            pass
        self.ik_urdf_var.set(self.ik_urdf_path)
        loaded_calibration = []
        if self.camera_picker.origin is not None:
            loaded_calibration.append("saved J1 camera origin")
        if self.tcp_calibration_samples:
            loaded_calibration.append(
                f"{len(self.tcp_calibration_samples)} TCP calibration samples"
            )
        status_parts = []
        if loaded_calibration:
            status_parts.append(f"Loaded {' and '.join(loaded_calibration)} from config.")
        if self._camera_origin_load_error:
            status_parts.append(self._camera_origin_load_error)
        if self._camera_grip_clearance_load_error:
            status_parts.append(self._camera_grip_clearance_load_error)
        if status_parts:
            self.camera_action_status_var.set(" ".join(status_parts))
        self._ik_apply_settings(save=False, quiet=True)

    def _ik_config_dict(self) -> dict:
        return {
            "sign": self.ik_signs, "offset_deg": self.ik_offs,
            "j1_calibration": self.j1_calibration,
            "tcp_calibration_samples": self.tcp_calibration_samples,
            "tool_mm": [float(v.get() or 0) if self._is_num(v.get()) else 0.0 for v in self.ik_tool_vars],
            "level_deg": float(self.ik_level_var.get()) if self._is_num(self.ik_level_var.get()) else 0.0,
            "jog_step_mm": float(self.ik_step_var.get()) if self._is_num(self.ik_step_var.get()) else 5.0,
            "path_step_mm": float(self.ik_path_step_var.get()) if self._is_num(self.ik_path_step_var.get()) else 20.0,
            "speed_percent": self._ik_speed_percent() or 200,
            "method": self.ik_method_var.get(), "closed": bool(self.ik_closed_var.get()),
            "urdf": self.ik_urdf_path,
            "pick_z_mm": float(self.ik_pick_z_var.get()) if self._is_num(self.ik_pick_z_var.get()) else 100.0,
            "hand_trim_deg": float(self.ik_trim_deg),
        }

    @staticmethod
    def _is_num(text: str) -> bool:
        try:
            float(text)
            return True
        except (TypeError, ValueError):
            return False

    # ---------------------------------------------------------------- UI
    def _on_mode_changed(self, _event=None) -> None:
        selected = self.mode_nb.select()
        if selected == str(self.robot_tab):
            self._ik_enter()
        elif selected == str(self.camera_tab):
            self._camera_tab_enter()

    def _ik_enter(self) -> None:
        self._ik_draw()
        self._render_viewer_frame()

    def _build_ik_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(1, weight=1)
        grey = "#667085"

        # ---- jog XYZ (top-left)
        jog = ttk.LabelFrame(tab, text="JOG XYZ – tay kẹp song song mặt đất", padding=6)
        jog.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ttk.Label(jog, textvariable=self.ik_tcp_var, font=("Consolas", 9, "bold")).pack(anchor="w")
        step_row = ttk.Frame(jog)
        step_row.pack(fill="x", pady=4)
        ttk.Label(step_row, text="Bước jog (mm):").pack(side="left")
        ttk.Combobox(step_row, textvariable=self.ik_step_var, values=("0.5", "1", "2", "5", "10", "20"),
                     width=5).pack(side="left", padx=4)
        for axis, name, hint in ((0, "X", "tiến + / lùi −"), (1, "Y", "trái + / phải −"), (2, "Z", "lên + / xuống −")):
            row = ttk.Frame(jog)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=name, width=2, font=("Segoe UI", 10, "bold")).pack(side="left")
            ttk.Button(row, text="−", width=4, command=lambda a=axis: self.ik_jog(a, -1)).pack(side="left", padx=2)
            ttk.Button(row, text="+", width=4, command=lambda a=axis: self.ik_jog(a, +1)).pack(side="left", padx=2)
            ttk.Label(row, text=hint, foreground=grey).pack(side="left", padx=4)
        goto = ttk.Frame(jog)
        goto.pack(fill="x", pady=(6, 0))
        for i, name in enumerate("XYZ"):
            ttk.Label(goto, text=name).pack(side="left")
            ttk.Entry(goto, textvariable=self.ik_goto_vars[i], width=7).pack(side="left", padx=(1, 4))
            self.ik_goto_vars[i].trace_add("write", lambda *_: self._ik_update_target_preview())
        ttk.Button(goto, text="Đi tới", width=6, command=self.ik_goto_fields).pack(side="left")
        ttk.Label(jog, text="XYZ in mm · targets are checked against reach and joint limits",
                  foreground=grey, wraplength=250).pack(anchor="w")
        ttk.Label(jog, textvariable=self.ik_status_var, wraplength=220, foreground="#175cd3").pack(anchor="w", pady=(4, 0))
        trim = ttk.LabelFrame(jog, text="Revolute_5 (J4) – nghiêng tay kẹp, TCP giữ nguyên", padding=4)
        trim.pack(fill="x", pady=(6, 0))
        ttk.Scale(trim, from_=self.min_deg, to=self.max_deg, variable=self.ik_j4_trim_var,
                  orient="horizontal").pack(fill="x")
        ttk.Label(trim, textvariable=_FloatLabel(self.ik_j4_trim_var)).pack(anchor="e")
        ttk.Button(trim, text="Áp dụng J4", command=self.ik_apply_j4_trim).pack(fill="x")
        pick = ttk.Frame(jog)
        pick.pack(fill="x", pady=(6, 0))
        ttk.Label(pick, text="XY slice / pick Z (mm):").pack(side="left")
        ttk.Entry(pick, textvariable=self.ik_pick_z_var, width=7).pack(side="left", padx=4)
        self.ik_pick_z_var.trace_add("write", lambda *_: self._ik_2d_height_changed())

        # ---- embedded URDF viewer and reach preview
        views = ttk.LabelFrame(tab, text="3D robot · maximum kinematic reach", padding=3)
        views.grid(row=0, column=1, sticky="nsew")
        views.columnconfigure(0, weight=1)
        views.rowconfigure(0, weight=1)
        self.viewer_canvas = tk.Canvas(views, height=300, highlightthickness=0, background="#edf2f7")
        self.viewer_canvas.grid(row=0, column=0, sticky="nsew")
        self.ik_view_frame = views
        self.viewer_canvas.bind("<Configure>", self._viewer_canvas_configured)
        self.viewer_canvas.bind("<ButtonRelease-1>", self._viewer_pick)
        self.viewer_canvas.bind("<Return>", self._ik_2d_return)
        self.viewer_canvas.bind("<ButtonPress-3>", self._viewer_orbit_start)
        self.viewer_canvas.bind("<B3-Motion>", self._viewer_orbit_move)
        self.viewer_canvas.bind("<MouseWheel>", self._viewer_wheel)
        self.viewer_canvas.bind("<Button-4>", lambda _event: self._viewer_zoom_delta(0.08))
        self.viewer_canvas.bind("<Button-5>", lambda _event: self._viewer_zoom_delta(-0.08))
        view_bar = ttk.Frame(views)
        view_bar.grid(row=1, column=0, sticky="ew")
        self.viewer_controls = ttk.Frame(view_bar)
        self.viewer_controls.pack(side="left")
        ttk.Button(self.viewer_controls, text="Load URDF…", command=self.ik_load_3d).pack(side="left")
        self.expand_viewer_btn = ttk.Button(
            self.viewer_controls, text="Expand 3D", command=self._expand_viewer
        )
        self.expand_viewer_btn.pack(side="left", padx=4)
        ttk.Label(self.viewer_controls, textvariable=self.urdf_var, wraplength=280).pack(side="left", padx=5)
        self.ik_2d_toggle = ttk.Checkbutton(
            view_bar, text="2D top-down", variable=self.ik_2d_view_var,
            command=self._ik_2d_view_changed
        )
        self.ik_2d_toggle.pack(side="left", padx=4)
        self.ik_2d_speed_controls = ttk.Frame(view_bar)
        ttk.Label(self.ik_2d_speed_controls, text="Move speed %").pack(side="left")
        ttk.Spinbox(
            self.ik_2d_speed_controls, from_=MIN_MOTION_SPEED_PERCENT,
            to=MAX_MOTION_SPEED_PERCENT, increment=10, width=5,
            textvariable=self.ik_speed_var
        ).pack(side="left", padx=(4, 0))
        ttk.Label(views, textvariable=self.ik_target_info_var, wraplength=700,
                  justify="left").grid(row=2, column=0, sticky="w", padx=3, pady=(2, 0))

        # ---- waypoint table + path controls (bottom, full width)
        bottom = ttk.Frame(tab)
        bottom.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(6, 0))
        table = ttk.Frame(bottom)
        table.pack(fill="both", expand=True)
        self.ik_tree = ttk.Treeview(table, columns=("n", "x", "y", "z", "st"), show="headings", height=5,
                                    selectmode="browse")
        for col, text, width in (("n", "#", 36), ("x", "X (mm)", 80), ("y", "Y (mm)", 80), ("z", "Z (mm)", 80),
                                 ("st", "IK", 260)):
            self.ik_tree.heading(col, text=text)
            self.ik_tree.column(col, width=width, anchor="w" if col == "st" else "center")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.ik_tree.yview)
        self.ik_tree.configure(yscrollcommand=scroll.set)
        self.ik_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.ik_tree.bind("<<TreeviewSelect>>", self._ik_on_tree_select)
        self.ik_tree.bind("<Double-1>", lambda _e: self.ik_goto_selected())

        bar = ttk.Frame(bottom)
        bar.pack(fill="x", pady=(4, 0))
        for text, cmd in (("＋ Hiện tại", self.ik_add_current), ("＋ Từ ô XYZ", self.ik_add_from_fields),
                          ("✎ Cập nhật", self.ik_update_selected), ("→ Đi tới", self.ik_goto_selected)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=1)
        for text, cmd in (("Xóa hết", self.ik_clear), ("✖ Xóa", self.ik_delete_selected)):
            ttk.Button(bar, text=text, command=cmd).pack(side="right", padx=1)
        bar2 = ttk.Frame(bottom)
        bar2.pack(fill="x", pady=(4, 0))
        ttk.Label(bar2, text="Nội suy:").pack(side="left")
        ttk.Combobox(bar2, textvariable=self.ik_method_var, values=("Thẳng (Linear)", "Spline (Catmull-Rom)"),
                     width=19, state="readonly").pack(side="left", padx=4)
        ttk.Label(bar2, text="Bước (mm):").pack(side="left")
        ttk.Spinbox(bar2, from_=0.5, to=50, increment=0.5, width=5, textvariable=self.ik_path_step_var).pack(side="left", padx=4)
        ttk.Label(bar2, text="Override IK (%; 100=5×):").pack(side="left")
        ttk.Spinbox(bar2, from_=MIN_MOTION_SPEED_PERCENT, to=MAX_MOTION_SPEED_PERCENT,
                    increment=10, width=5,
                    textvariable=self.ik_speed_var).pack(side="left", padx=4)
        ttk.Checkbutton(bar2, text="Khép kín", variable=self.ik_closed_var).pack(side="left", padx=4)
        ttk.Button(bar2, text="Lưu path…", command=self.ik_save_path).pack(side="right", padx=1)
        ttk.Button(bar2, text="Mở path…", command=self.ik_load_path).pack(side="right", padx=1)
        bar3 = ttk.Frame(bottom)
        bar3.pack(fill="x", pady=(4, 0))
        ttk.Button(bar3, text="▶ CHẠY PATH", command=self.ik_run_path).pack(side="left", padx=(0, 4))
        ttk.Button(bar3, text="∿ TEST SINE J2–J4", command=self.ik_run_sine_test).pack(side="left", padx=2)
        ttk.Button(bar3, text="→ Xuất ra chương trình (MOVE)", command=self.ik_export_program).pack(side="left", padx=2)
        ttk.Button(bar3, text="▼ Xuống", command=lambda: self.ik_move_selected(+1)).pack(side="right", padx=1)
        ttk.Button(bar3, text="▲ Lên", command=lambda: self.ik_move_selected(-1)).pack(side="right", padx=1)
        ttk.Label(bottom, textvariable=self.ik_path_info_var, wraplength=1000, foreground=grey).pack(anchor="w", pady=(3, 0))

        for var in (self.ik_method_var, self.ik_path_step_var, self.ik_closed_var):
            var.trace_add("write", lambda *_: self._ik_params_changed())
        self.ik_ui_ready = True
        self._ik_update_geom_label()
        self._ik_update_target_preview()

    def ik_open_config(self) -> None:
        win = getattr(self, "ik_cfg_win", None)
        if win is not None and win.winfo_exists():
            win.lift()
            return
        win = self.ik_cfg_win = tk.Toplevel(self.root)
        win.title("Hình học & hiệu chuẩn IK")
        win.transient(self.root)
        win.resizable(False, False)
        cfg = ttk.Frame(win, padding=12)
        cfg.pack()
        bold, grey = ("Segoe UI", 9, "bold"), "#667085"
        row = ttk.Frame(cfg)
        row.pack(fill="x")
        ttk.Label(row, text="Điểm công cụ (mm) – trước / lên / trái so với tâm tay kẹp:").pack(side="left")
        row = ttk.Frame(cfg)
        row.pack(fill="x", pady=(2, 4))
        for var in self.ik_tool_vars:
            ttk.Spinbox(row, from_=-300, to=300, increment=1, width=7, textvariable=var).pack(side="left", padx=(0, 4))
        row = ttk.Frame(cfg)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Hand pitch offset (°) – góc tay kẹp được coi là song song mặt đất:").pack(side="left")
        ttk.Spinbox(row, from_=-90, to=90, increment=1, width=6, textvariable=self.ik_level_var).pack(side="left", padx=4)
        grid = ttk.Frame(cfg)
        grid.pack(fill="x", pady=(8, 0))
        for col, text in enumerate(("Servo", "Dấu", "Offset (°)")):
            ttk.Label(grid, text=text, font=bold).grid(row=0, column=col, padx=6, sticky="w")
        for i, label in enumerate(IK_JOINT_LABELS):
            ttk.Label(grid, text=label).grid(row=i + 1, column=0, padx=6, sticky="w")
            ttk.Combobox(grid, textvariable=self.ik_sign_vars[i], values=("+1", "-1"), width=4,
                         state="readonly").grid(row=i + 1, column=1, padx=6, pady=1)
            ttk.Spinbox(grid, from_=-360, to=360, increment=1, width=8,
                        textvariable=self.ik_off_vars[i]).grid(row=i + 1, column=2, padx=6, pady=1)
        ttk.Label(cfg, wraplength=420, foreground=grey, justify="left",
                  text="servo = dấu × (góc URDF − offset).\nMặc định: servo 0 = 0° URDF (bảng trên áp cho bản "
                       "rad_v1.urdf mới). Hãy kiểm tra dấu/offset ở chế độ mô phỏng, rồi với robot thật "
                       "(bước nhỏ, vùng làm việc trống) trước khi chạy path.").pack(anchor="w", pady=(8, 0))
        ttk.Label(cfg, textvariable=self.ik_geom_var, wraplength=420, foreground=grey).pack(anchor="w", pady=(4, 0))
        btns = ttk.Frame(cfg)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Áp dụng", command=self._ik_apply_settings).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Tải URDF…", command=self.ik_load_urdf).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Đóng", command=win.destroy).pack(side="right")

    # ------------------------------------------------------- settings / mapping
    def _ik_update_geom_label(self) -> None:
        g = self.ik_geom
        src = Path(self.ik_urdf_path).name if self.ik_urdf_path else "rad_v1 (có sẵn)"
        self.ik_geom_var.set(f"Hình học: {src} | tay trên {math.hypot(*g.l1) * 1000:.1f} mm, "
                             f"tay dưới {math.hypot(*g.l2) * 1000:.1f} mm | "
                             f"tầm với hình học tối đa ≈ {self.ik.reach() * 1000:.0f} mm")
        if self.viewer.loaded:
            self.viewer.set_workspace(self.ik.reach(), self.ik.origin)
        if hasattr(self, "ik_target_info_var"):
            self._ik_update_target_preview()

    def _ik_update_target_preview(self) -> None:
        if not hasattr(self, "ik_target_info_var"):
            return
        max_reach_mm = self.ik.reach() * 1000
        summary = (f"Geometric reach upper bound: ≈{max_reach_mm:.0f} mm from base; "
                   "joint limits can make parts of this envelope unreachable.")
        if not all(self._is_num(var.get()) for var in self.ik_goto_vars):
            self.ik_target_info_var.set(summary + " Enter numeric X/Y/Z coordinates in mm.")
        else:
            target = [float(var.get()) / 1000 for var in self.ik_goto_vars]
            _solution, message = self.ik.solve(target, self._ik_current_q())
            if message == "ok":
                self.ik_target_info_var.set(summary + " Target is reachable by the current IK solver.")
            else:
                self.ik_target_info_var.set(summary + f" Target cannot be reached: {message}.")
        if self.ik_2d_view_var.get():
            self._ik_2d_needs_redraw = True
            self._draw_ik_2d_view()

    def _ik_apply_settings(self, save: bool = True, quiet: bool = False) -> bool:
        if self._camera_calibrating_tcp and not quiet:
            self.ik_status_var.set(
                "Complete or cancel TCP calibration before changing IK settings."
            )
            return False
        if self._camera_j1_calibration_active and not quiet:
            self.ik_status_var.set(
                "IK settings cannot be changed during automatic J1 calibration."
            )
            return False
        try:
            signs = [-1.0 if v.get().strip().startswith("-") else 1.0 for v in self.ik_sign_vars]
            offs = [float(v.get()) for v in self.ik_off_vars]
            tool = [float(v.get()) / 1000.0 for v in self.ik_tool_vars]
            level = float(self.ik_level_var.get())
        except ValueError:
            if not quiet:
                messagebox.showerror("IK", "Offset, tool và hand pitch phải là số.")
            return False
        self.ik_signs, self.ik_offs = signs, offs
        self.ik.set_tool(*tool)
        self.ik.level = math.radians(level)
        self.ik.trim = math.radians(self.ik_trim_deg)
        self._ik_update_limits()
        if save:
            try:
                self._save_config()
            except Exception:
                pass
        if self.ik_ui_ready:
            self._ik_update_geom_label()
            if self.viewer.loaded:
                self.viewer.set_workspace(self.ik.reach(), self.ik.origin)
            self._ik_recompute_path()
            self._ik_tree_refresh()
            self._ik_draw()
            self._log("Đã áp dụng cấu hình IK.")
        return True

    def _ik_update_limits(self) -> None:
        """IK joint limits = URDF limits intersected with the servo range mapped into URDF angles."""
        for i in range(4):
            if i == 0 and self.j1_calibration is not None:
                a = math.radians(self.j1_calibration[0][1])
                b = math.radians(self.j1_calibration[-1][1])
            else:
                a = math.radians(self.ik_signs[i] * self.min_deg + self.ik_offs[i])
                b = math.radians(self.ik_signs[i] * self.max_deg + self.ik_offs[i])
            lo, hi = self.ik_geom.limits[i]
            self.ik.limits[i] = (max(lo, min(a, b)), min(hi, max(a, b)))

    def _ik_servo_to_q(self, servo) -> list:
        q = [
            math.radians(self.ik_signs[i] * servo[i] + self.ik_offs[i])
            for i in range(4)
        ]
        if self.j1_calibration is not None:
            q[0] = math.radians(
                j1_servo_to_ik_degrees(servo[0], self.j1_calibration)
            )
        return q

    def _ik_q_to_servo(self, q) -> list:
        out = []
        for i in range(4):
            if i == 0 and self.j1_calibration is not None:
                v = j1_ik_to_servo_degrees(
                    math.degrees(q[i]), self.j1_calibration
                )
            else:
                v = self.ik_signs[i] * (math.degrees(q[i]) - self.ik_offs[i])
            out.append(max(self.min_deg, min(self.max_deg, v)))
        return out

    def _ik_current_servo(self) -> list:
        return [float(self.joint_values.get(i, 0.0)) for i in (1, 2, 3, 4)]

    def _ik_current_q(self) -> list:
        return self._ik_servo_to_q(self._ik_current_servo())

    def _ik_tcp(self) -> tuple:
        return self.ik.tool_point(self._ik_current_q())

    def _activate_urdf(self, path: str, save: bool = True) -> bool:
        if self._camera_j1_calibration_active or self._camera_calibrating_tcp:
            self.ik_status_var.set(
                "URDF changes are disabled during camera calibration."
            )
            return False
        resolved_path = str(Path(path).resolve())
        geom = parse_urdf_geometry(resolved_path)
        previous = (self.ik_geom, self.ik, self.ik_urdf_path)
        self.ik_geom, self.ik_urdf_path = geom, resolved_path
        tool = [float(v.get()) / 1000.0 if self._is_num(v.get()) else 0.0 for v in self.ik_tool_vars]
        self.ik = ArmIK(geom)
        self.ik.set_tool(*tool)
        if not self._ik_apply_settings(save=False):
            self.ik_geom, self.ik, self.ik_urdf_path = previous
            return False
        try:
            self._replace_viewer(resolved_path, self.viewer_mode_var.get())
        except Exception:
            self.ik_geom, self.ik, self.ik_urdf_path = previous
            self._ik_update_geom_label()
            self._ik_recompute_path()
            self._ik_tree_refresh()
            self._ik_draw()
            raise
        self.ik_urdf_var.set(resolved_path)
        self.viewer.set_trajectory([sample["p"] for sample in self.ik_path if sample["ok"]])
        if save:
            self._save_config()
        self._log(f"Loaded URDF model: {resolved_path}")
        return True

    def ik_load_urdf(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose robot URDF",
            filetypes=[("URDF", "*.urdf"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self._activate_urdf(path)
        except Exception as exc:
            messagebox.showerror("3D URDF/STL", str(exc))

    def ik_load_3d(self) -> None:
        self.ik_load_urdf()

    def _ik_add_3d_point(self, point) -> None:
        self.ik_waypoints.append(list(point))
        self.ik_sel = len(self.ik_waypoints) - 1
        self._ik_waypoints_changed()
        self._ik_fill_goto(point)
        self.ik_status_var.set(f"Đã thêm điểm 3D: {point[0] * 1000:.1f}, {point[1] * 1000:.1f}, {point[2] * 1000:.1f} mm")

    def ik_apply_j4_trim(self) -> None:
        if self._camera_calibrating_tcp:
            self.ik_status_var.set("Keep the robot stationary until TCP calibration is complete.")
            return
        if self._camera_j1_calibration_active:
            self.ik_status_var.set(
                "IK settings cannot be changed during automatic J1 calibration."
            )
            return
        new_trim = float(self.ik_j4_trim_var.get())
        tcp = self._ik_tcp()                      # TCP before the change: it must stay where it is
        old_trim = self.ik_trim_deg
        self.ik_trim_deg = new_trim
        self.ik.trim = math.radians(new_trim)
        q, msg = self.ik.solve(tcp, self._ik_current_q())
        if q is None:
            self.ik_trim_deg = old_trim
            self.ik.trim = math.radians(old_trim)
            self.ik_status_var.set(f"✗ Hand pitch {new_trim:+.1f}°: {msg}.")
            return
        self._ik_send(self._ik_q_to_servo(q))
        self.ik_status_var.set(f"✓ Revolute_5 (J4): hand pitch {new_trim:+.1f}° so với mặt đất; TCP giữ nguyên.")

        self._ik_fill_goto(self._ik_tcp())
        self._ik_recompute_path()
        self._ik_tree_refresh()
        self._ik_draw()

    def _ik_fill_goto(self, p) -> None:
        for var, v in zip(self.ik_goto_vars, p):
            var.set(f"{v * 1000:.1f}")

    def ik_jog(self, axis: int, direction: int) -> None:
        if not self._is_num(self.ik_step_var.get()) or float(self.ik_step_var.get()) <= 0:
            self.ik_status_var.set("Bước jog phải là số dương (mm).")
            return
        target = list(self._ik_tcp())
        target[axis] += direction * float(self.ik_step_var.get()) / 1000.0
        self._ik_goto(target)

    def ik_goto_fields(self) -> None:
        if not all(self._is_num(v.get()) for v in self.ik_goto_vars):
            self.ik_status_var.set("X, Y, Z phải là số (mm).")
            return
        self._ik_goto([float(v.get()) / 1000.0 for v in self.ik_goto_vars])

    def _ik_goto(self, target, confirmation_parent: tk.Misc | None = None) -> bool:
        current = self._ik_current_servo()
        q, msg = self.ik.solve(target, self._ik_servo_to_q(current))
        if q is None:
            self.ik_status_var.set(f"✗ {msg}  →  giữ nguyên vị trí.")
            self.ik_target_info_var.set(f"Target rejected by IK: {msg}.")
            self._log(f"IK: không tới được ({target[0] * 1000:.1f}, {target[1] * 1000:.1f}, "
                      f"{target[2] * 1000:.1f}) mm – {msg}")
            return False
        servo = self._ik_q_to_servo(q)
        jump = max(abs(a - b) for a, b in zip(servo, current))
        if jump > IK_JUMP_CONFIRM_DEG and not messagebox.askokcancel(
                "IK", f"Lệnh này làm một khớp xoay tới {jump:.0f}° (ví dụ khi đưa tay kẹp về song song mặt đất).\n"
                      "Tiếp tục?", parent=confirmation_parent or self.root):
            self.ik_status_var.set("Đã hủy.")
            return False
        self.ik_status_var.set("✓ OK")
        self._ik_fill_goto(target)
        return self._ik_send(servo)

    def _ik_speed_percent(self) -> Optional[int]:
        if not self._is_num(self.ik_speed_var.get()):
            return None
        speed = float(self.ik_speed_var.get())
        if not speed.is_integer() or not MIN_MOTION_SPEED_PERCENT <= speed <= MAX_MOTION_SPEED_PERCENT:
            return None
        return int(speed)

    @staticmethod
    def _ik_move_command(servo, speed_percent: int) -> str:
        joints = " ".join(f"J{i + 1}={round(v, 1) + 0.0:.1f}" for i, v in enumerate(servo))
        return f"MOVE {joints} SPEED={speed_percent}"

    @staticmethod
    def _ik_approach_instructions(current, target, speed_percent: int) -> list[Instruction]:
        max_delta = max(abs(a - b) for a, b in zip(current, target))
        if max_delta <= 0.05:
            return []
        steps = math.ceil(max_delta / IK_PATH_APPROACH_MAX_JOINT_STEP_DEG)
        approach_speed = min(speed_percent, IK_PATH_APPROACH_SPEED_PERCENT)
        instructions = []
        for step in range(1, steps + 1):
            fraction = step / steps
            servo = [start + (end - start) * fraction for start, end in zip(current, target)]
            joints = {index + 1: angle for index, angle in enumerate(servo)}
            instructions.append(Instruction(
                "move", RobotDashboard._ik_move_command(servo, approach_speed),
                joints, speed_percent=approach_speed
            ))
        return instructions

    def _ik_send(self, servo) -> bool:
        if self._camera_j1_calibration_active:
            self.ik_status_var.set("IK moves are disabled during automatic J1 calibration.")
            return False
        if getattr(self, "_camera_vision_align_active", False):
            self.ik_status_var.set("Wait for vision alignment to finish.")
            return False
        if self.emergency_latched:
            self._log("Không thể jog IK: đang khóa E-stop.")
            return False
        if self.cycle_thread and self.cycle_thread.is_alive():
            self._log("Không thể jog IK khi chu trình đang chạy; nhấn STOP trước.")
            return False
        speed_percent = self._ik_speed_percent()
        if speed_percent is None:
            self.ik_status_var.set(
                f"Tốc độ IK phải là số nguyên từ {MIN_MOTION_SPEED_PERCENT} đến {MAX_MOTION_SPEED_PERCENT}%."
            )
            return False
        command = self._ik_move_command(servo, speed_percent)
        self._apply_angle_update({i + 1: round(v, 1) + 0.0 for i, v in enumerate(servo)})
        if self.dry_run_var.get():
            self._log(f"[SIM] {command}")
        elif not self.serial_link.connected:
            self._log("Chưa kết nối UART; bật 'Chỉ mô phỏng' để thử không có phần cứng.")
        elif not self.hardware_armed:
            self._log("Servo đang DISARMED. Nhấn ARM SERVO sau khi kiểm tra vùng làm việc.")
        else:
            try:
                self.serial_link.send(command)
            except Exception as exc:
                self._log(f"Lỗi gửi lệnh: {exc}")
        return True

    # --------------------------------------------------------------- waypoints
    def _ik_fields_point(self) -> Optional[list]:
        if not all(self._is_num(v.get()) for v in self.ik_goto_vars):
            self.ik_status_var.set("X, Y, Z phải là số (mm).")
            return None
        return [float(v.get()) / 1000.0 for v in self.ik_goto_vars]

    def ik_add_current(self) -> None:
        self.ik_waypoints.append(list(self._ik_tcp()))
        self.ik_sel = len(self.ik_waypoints) - 1
        self._ik_waypoints_changed()

    def ik_add_from_fields(self) -> None:
        p = self._ik_fields_point()
        if p is not None:
            self.ik_waypoints.append(p)
            self.ik_sel = len(self.ik_waypoints) - 1
            self._ik_waypoints_changed()

    def ik_update_selected(self) -> None:
        p = self._ik_fields_point()
        if p is None or self.ik_sel is None:
            return
        self.ik_waypoints[self.ik_sel] = p
        self._ik_waypoints_changed()

    def ik_goto_selected(self) -> None:
        if self.ik_sel is not None and 0 <= self.ik_sel < len(self.ik_waypoints):
            self._ik_goto(list(self.ik_waypoints[self.ik_sel]))

    def ik_move_selected(self, delta: int) -> None:
        i = self.ik_sel
        if i is None or not 0 <= i + delta < len(self.ik_waypoints):
            return
        self.ik_waypoints[i], self.ik_waypoints[i + delta] = self.ik_waypoints[i + delta], self.ik_waypoints[i]
        self.ik_sel = i + delta
        self._ik_waypoints_changed()

    def ik_delete_selected(self) -> None:
        if self.ik_sel is None or not 0 <= self.ik_sel < len(self.ik_waypoints):
            return
        del self.ik_waypoints[self.ik_sel]
        self.ik_sel = min(self.ik_sel, len(self.ik_waypoints) - 1) if self.ik_waypoints else None
        self._ik_waypoints_changed()

    def ik_clear(self) -> None:
        if self.ik_waypoints and messagebox.askokcancel("Path", "Xóa toàn bộ điểm của path?"):
            self.ik_waypoints.clear()
            self.ik_sel = None
            self._ik_waypoints_changed()

    def _ik_waypoints_changed(self) -> None:
        self._ik_recompute_path()
        self._ik_tree_refresh()
        self._ik_draw()
        self.viewer.set_trajectory([s["p"] for s in self.ik_path if s["ok"]])

    def _ik_on_tree_select(self, _event=None) -> None:
        if self._ik_tree_lock:
            return
        sel = self.ik_tree.selection()
        if sel:
            self.ik_sel = int(sel[0])
            self._ik_fill_goto(self.ik_waypoints[self.ik_sel])
            self._ik_draw()

    def _ik_wp_status(self) -> dict:
        status: dict[int, str] = {}
        for s in self.ik_path:
            wp = s["wp"]
            if wp is None:
                continue
            if not s["ok"]:
                status[wp] = "✗ " + s["msg"]
            else:
                status.setdefault(wp, "✓")
        return status

    def _ik_tree_refresh(self) -> None:
        if not self.ik_ui_ready:
            return
        self._ik_tree_lock = True
        try:
            tree = self.ik_tree
            tree.delete(*tree.get_children())
            status = self._ik_wp_status()
            for i, p in enumerate(self.ik_waypoints):
                tree.insert("", "end", iid=str(i), values=(i + 1, f"{p[0] * 1000:.1f}", f"{p[1] * 1000:.1f}",
                                                            f"{p[2] * 1000:.1f}", status.get(i, "–")))
            if self.ik_sel is not None and 0 <= self.ik_sel < len(self.ik_waypoints):
                tree.selection_set(str(self.ik_sel))
                tree.see(str(self.ik_sel))
        finally:
            self._ik_tree_lock = False

    # ---------------------------------------------------------- path building
    def _ik_params_changed(self) -> None:
        if self.ik_ui_ready:
            self._ik_recompute_path()
            self._ik_tree_refresh()
            self._ik_draw()
            self.viewer.set_trajectory([s["p"] for s in self.ik_path if s["ok"]])

    def _ik_recompute_path(self) -> None:
        self.ik_path, self.ik_path_max_jump = [], 0.0
        if len(self.ik_waypoints) < 2:
            self.ik_path_info_var.set("Cần ít nhất 2 điểm để tạo path." if self.ik_ui_ready else "")
            return
        step = float(self.ik_path_step_var.get()) / 1000.0 if self._is_num(self.ik_path_step_var.get()) else 0.02
        step = max(step, 0.0005)
        try:
            samples = sample_path(self.ik_waypoints, self.ik_method_var.get().startswith("Spline"), step,
                                  bool(self.ik_closed_var.get()) and len(self.ik_waypoints) > 2)
        except ValueError as exc:
            self.ik_path_info_var.set(str(exc))
            return
        self.ik_path, self.ik_path_max_jump, refinement_limited = solve_adaptive_path(
            samples, self.ik.solve, self._ik_q_to_servo, self._ik_current_q(),
            max_joint_step_deg=IK_PATH_MAX_JOINT_STEP_DEG
        )
        length = sum(math.dist(a["p"], b["p"]) for a, b in zip(self.ik_path, self.ik_path[1:])) * 1000
        bad = [i for i, s in enumerate(self.ik_path) if not s["ok"]]
        text = f"{len(self.ik_path)} mẫu | dài ≈ {length:.0f} mm"
        if bad:
            first = self.ik_path[bad[0]]
            text += (f" | ✗ {len(bad)} mẫu không giải được (đầu tiên #{bad[0] + 1}: {first['msg']}) "
                     "– không thể chạy path")
        else:
            text += " | ✓ toàn bộ path giải được"
            if self.ik_path_max_jump > IK_PATH_JUMP_WARN_DEG:
                text += f" | ⚠ khớp nhảy tới {self.ik_path_max_jump:.0f}°/mẫu (có thể đổi nhánh IK)"
            if refinement_limited:
                text += " | ⚠ đạt giới hạn tăng mẫu thích nghi"
        self.ik_path_info_var.set(text)

    def _ik_path_instructions(self, speed_percent: int) -> list[Instruction]:
        out: list[Instruction] = []
        last = None
        for s in self.ik_path:
            vals = [round(v, 1) + 0.0 for v in self._ik_q_to_servo(s["q"])]
            if vals == last:
                continue
            last = vals
            out.append(Instruction(
                "move", self._ik_move_command(vals, speed_percent),
                {i + 1: v for i, v in enumerate(vals)}, speed_percent=speed_percent
            ))
        return out

    def _ik_check_path(self) -> Optional[list[Instruction]]:
        speed_percent = self._ik_speed_percent()
        if speed_percent is None:
            messagebox.showerror(
                "Path",
                f"Tốc độ IK phải là số nguyên từ {MIN_MOTION_SPEED_PERCENT} đến {MAX_MOTION_SPEED_PERCENT}%."
            )
            return None
        if len(self.ik_waypoints) < 2:
            messagebox.showinfo("Path", "Cần ít nhất 2 điểm.")
            return None
        self._ik_recompute_path()
        bad = [s for s in self.ik_path if not s["ok"]]
        if bad:
            p = bad[0]["p"]
            messagebox.showerror("Path", f"Path có {len(bad)} mẫu không giải được.\nĐầu tiên tại "
                                         f"({p[0] * 1000:.1f}, {p[1] * 1000:.1f}, {p[2] * 1000:.1f}) mm: {bad[0]['msg']}.\n"
                                         "Hãy chỉnh lại các điểm (vùng đỏ trên hình).")
            return None
        return self._ik_path_instructions(speed_percent)

    def ik_run_path(self) -> None:
        instructions = self._ik_check_path()
        if not instructions:
            return
        current = self._ik_current_servo()
        first = instructions[0].joints or {}
        jump = max(abs(first[i + 1] - current[i]) for i in range(4))
        if jump > IK_JUMP_CONFIRM_DEG and not messagebox.askokcancel(
                "Path", f"Điểm đầu của path cách vị trí hiện tại tới {jump:.0f}° ở một khớp.\nTiếp tục?"):
            return
        if self.ik_path_max_jump > IK_PATH_JUMP_WARN_DEG and not messagebox.askokcancel(
                "Path", f"Có bước khớp nhảy {self.ik_path_max_jump:.0f}° giữa hai mẫu (có thể đổi nhánh IK).\nTiếp tục?"):
            return
        target = [first.get(index + 1, current[index]) for index in range(4)]
        approach = self._ik_approach_instructions(current, target, instructions[0].speed_percent or 100)
        if approach:
            self._log(
                f"Tiếp cận điểm đầu với tốc độ tối đa {IK_PATH_APPROACH_SPEED_PERCENT}% "
                f"theo bước khớp tối đa {IK_PATH_APPROACH_MAX_JOINT_STEP_DEG:g}°."
            )
        self.start_cycle(instructions, initial_instructions=approach)

    def ik_run_sine_test(self) -> None:
        if self.emergency_latched:
            messagebox.showwarning("Sine test", "Hãy reset E-stop trước khi chạy.")
            return
        speed_percent = self._ik_speed_percent()
        if speed_percent is None:
            messagebox.showerror(
                "Sine test",
                f"Tốc độ IK phải là số nguyên từ {MIN_MOTION_SPEED_PERCENT} đến {MAX_MOTION_SPEED_PERCENT}%."
            )
            return
        centers = [float(self.joint_values.get(axis, 0.0)) for axis in (2, 3, 4)]
        try:
            instructions = sine_wave_instructions(centers, (20.0, 20.0, 20.0))
        except ValueError as exc:
            messagebox.showerror("Sine test", str(exc))
            return
        for instruction in instructions:
            instruction.raw += f" SPEED={speed_percent}"
            instruction.speed_percent = speed_percent
        if messagebox.askokcancel(
                "Sine test J2–J4",
                "Robot sẽ chạy 2 chu kỳ sine đồng thời trên J2, J3 và J4 với biên độ ±20° "
                "(48 mẫu). Kiểm tra vùng làm việc trước khi tiếp tục."):
            self.start_cycle(instructions)

    def ik_export_program(self) -> None:
        instructions = self._ik_check_path()
        if not instructions:
            return
        method = self.ik_method_var.get()
        header = (f"# IK PATH – {len(self.ik_waypoints)} điểm, {method}, bước {self.ik_path_step_var.get()} mm, "
                  f"{len(instructions)} lệnh")
        self.insert_program_command(header + "\n" + "\n".join(i.raw for i in instructions))
        self.mode_nb.select(self.prog_tab)

    def ik_save_path(self) -> None:
        path = filedialog.asksaveasfilename(title="Lưu path", defaultextension=".json",
                                            filetypes=[("Path JSON", "*.json")])
        if not path:
            return
        data = {"waypoints_mm": [[round(v * 1000, 2) for v in p] for p in self.ik_waypoints],
                "method": self.ik_method_var.get(), "step_mm": self.ik_path_step_var.get(),
                "closed": bool(self.ik_closed_var.get())}
        try:
            Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            self._log(f"Đã lưu path: {path}")
        except Exception as exc:
            messagebox.showerror("Lưu path", str(exc))

    def ik_load_path(self) -> None:
        path = filedialog.askopenfilename(title="Mở path", filetypes=[("Path JSON", "*.json"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            pts = [[float(v) / 1000.0 for v in p[:3]] for p in data["waypoints_mm"]]
            if any(len(p) != 3 for p in pts):
                raise ValueError("Mỗi điểm cần 3 giá trị X, Y, Z (mm).")
        except Exception as exc:
            messagebox.showerror("Mở path", str(exc))
            return
        self.ik_ui_ready = False
        if data.get("method") in ("Thẳng (Linear)", "Spline (Catmull-Rom)"):
            self.ik_method_var.set(data["method"])
        if self._is_num(str(data.get("step_mm", ""))):
            self.ik_path_step_var.set(str(data["step_mm"]))
        self.ik_closed_var.set(bool(data.get("closed", False)))
        self.ik_ui_ready = True
        self.ik_waypoints, self.ik_sel = pts, (0 if pts else None)
        self._ik_waypoints_changed()
        self._log(f"Đã mở path: {path} ({len(pts)} điểm)")

    # ---------------------------------------------------------- IK readouts
    def _ik_draw(self) -> None:
        if not self.ik_ui_ready:
            return
        q = self._ik_current_q()
        arm = self.ik.fk(q)
        tcp = arm[-1]
        self.ik_tcp_var.set(f"TCP  X {tcp[0] * 1000:+7.1f}  Y {tcp[1] * 1000:+7.1f}  Z {tcp[2] * 1000:+7.1f} mm\n"
                            f"Hand pitch {math.degrees(self.ik.hand_pitch(q) - self.ik.level):+6.1f}° (0 = song song mặt đất)")
        self._ik_update_target_preview()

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
                        if self._camera_calibrating_tcp:
                            self._camera_cancel_tcp_calibration(
                                "TCP calibration cancelled because the servos were disarmed."
                            )
                    elif upper_payload.startswith("EVENT ESTOP"):
                        self.emergency_latched = True
                        self.hardware_armed = False
                        if self._camera_j1_cancel_event is not None:
                            self._camera_j1_cancel_event.set()
                        if self._camera_calibrating_tcp:
                            self._camera_cancel_tcp_calibration(
                                "TCP calibration cancelled by E-stop; previous calibration kept."
                            )
                        self.status_var.set("ESP32 E-STOP LATCHED")
                    elif upper_payload.startswith("STATUS "):
                        self.hardware_armed = "ARMED=1" in upper_payload
                        if not self.hardware_armed and self._camera_j1_cancel_event is not None:
                            self._camera_j1_cancel_event.set()
                        if not self.hardware_armed and self._camera_calibrating_tcp:
                            self._camera_cancel_tcp_calibration(
                                "TCP calibration cancelled because the servos were disarmed."
                            )
                        if "ESTOP=1" in upper_payload:
                            self.emergency_latched = True
                            if self._camera_j1_cancel_event is not None:
                                self._camera_j1_cancel_event.set()
                            if self._camera_calibrating_tcp:
                                self._camera_cancel_tcp_calibration(
                                    "TCP calibration cancelled by E-stop; previous calibration kept."
                                )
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
                elif kind == "vision_align_done":
                    self._camera_vision_align_active = False
                    self._camera_vision_align_cancel = None
                    self._camera_vision_align_finished(payload)
                elif kind == "vision_align_error":
                    self._camera_vision_align_active = False
                    self._camera_vision_align_cancel = None
                    self.camera_action_status_var.set(f"Vision align stopped: {payload}")
                elif kind == "camera_calibration_done":
                    self._camera_j1_calibration_succeeded(payload)
                elif kind == "camera_calibration_error":
                    self._camera_j1_calibration_finished(
                        f"Automatic J1 calibration failed: {payload}"
                    )
                elif kind == "cycle_done":
                    self._log(payload)
                    self.start_btn.configure(state="normal")
                    if self._camera_home_sequence_active:
                        self._camera_home_sequence_active = False
                        self.camera_action_status_var.set(
                            "Robot at home position (J1=0, J2=-90, J3=90, J4=-80)."
                        )
                    if self._camera_grip_sequence_active:
                        self._camera_grip_sequence_active = False
                        self.camera_action_status_var.set("Grip mode sequence finished.")
                    if self._camera_pick_place_active:
                        self._camera_pick_place_active = False
                        self.camera_action_status_var.set(
                            "Pick & place sequence finished."
                        )
                elif kind == "cycle_error":
                    self._log(f"LỖI CHU TRÌNH: {payload}")
                    self.start_btn.configure(state="normal")
                    if self._camera_home_sequence_active:
                        self._camera_home_sequence_active = False
                        self.camera_action_status_var.set(
                            f"Home move failed: {payload}"
                        )
                    if self._camera_grip_sequence_active:
                        self._camera_grip_sequence_active = False
                        self.camera_action_status_var.set(
                            f"Grip mode sequence failed: {payload}"
                        )
                    if self._camera_pick_place_active:
                        self._camera_pick_place_active = False
                        self.camera_action_status_var.set(
                            f"Pick & place sequence failed: {payload}"
                        )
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
        self.viewer.set_trajectory([s["p"] for s in self.ik_path if s["ok"]])
        self.viewer.poll_pick(float(self.ik_pick_z_var.get()) / 1000.0 if self._is_num(self.ik_pick_z_var.get()) else 0.1)
        if self.cycle_thread and not self.cycle_thread.is_alive():
            self.start_btn.configure(state="normal")
        self.root.after(80, self._poll_events)

    def on_close(self) -> None:
        self.stop_event.set()
        if self._camera_j1_cancel_event is not None:
            self._camera_j1_cancel_event.set()
        self.camera_feed.stop()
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
