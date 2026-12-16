#!/usr/bin/env python3
"""Robot UART Dashboard for ESP32: J1 base, J2-J4 arm, J5 gripper.

Modes: joint program editor (below) and IK mode (XYZ jog + waypoint paths, hand kept level).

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
import xml.etree.ElementTree as ET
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


# --------------------------------------------------------------------------
# Inverse kinematics (pure Python, no numpy): J1 yaw + three parallel pitch
# joints J2/J3/J4, with the hand kept parallel to the ground.
# Geometry is taken from rad_v1.urdf (built in below; another URDF can be
# loaded in the IK tab).
#
# World frame used by the IK mode (origin on the J1 axis, at the J1 height):
#   +Z = up, +X = the direction the arm reaches when J1 = 0 (robot front),
#   +Y = left.  J1 > 0 turns clockwise seen from above (same as the heading).
# --------------------------------------------------------------------------
IK_JOINT_LABELS = ("J1", "J2", "J3", "J4")
IK_JUMP_CONFIRM_DEG = 30.0     # ask before a single move swings a joint more than this
IK_PATH_JUMP_WARN_DEG = 25.0   # per-sample joint change that hints at an IK branch flip
IK_MAX_PATH_SAMPLES = 4000


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v):
    n = math.sqrt(_dot(v, v))
    return tuple(x / n for x in v)


def _rot2(v, a):
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class UrdfJoint:
    name: str
    xyz: tuple
    axis: tuple
    lower: float
    upper: float


# urdf_radv1/rad_v1/urdf/rad_v1.urdf: Revolute_1 = J1 yaw, Revolute_6 = J2, Revolute_7 = J3, Revolute_5 = J4 (wrist)
RAD_V1_JOINTS = [
    UrdfJoint("Revolute_1", (-6.24103e-08, -6.65354e-08, 0.0369999), (3.09269e-08, 8.53245e-07, -1.0), -1.5708, 1.5708),
    UrdfJoint("Revolute_6", (8.25583e-06, 0.0305012, 0.029499), (3.6001e-07, 1.0, 2.93353e-08), -1.5708, 1.5708),
    UrdfJoint("Revolute_7", (2.09108e-08, 6.19833e-09, 0.09), (3.6001e-07, 1.0, 2.93353e-08), -1.5708, 1.5708),
    UrdfJoint("Revolute_5", (0.0827028, -0.00749997, 0.0355), (-3.6001e-07, 1.0, -2.93353e-08), -1.5708, 1.5708),
]


@dataclass
class ArmGeometry:
    names: list
    limits: list          # [(lo, hi)] radians, URDF joint space, for the 4 joints
    p2: tuple             # J2 pivot from the yaw axis: (radial, up)
    l1: tuple             # J2 -> J3 (elbow), (radial, up)
    l2: tuple             # J3 -> J4 (wrist), (radial, up)
    lat: tuple            # sideways offsets of J2, J3, J4 along the pitch axis
    s1: float             # +-1: yaw joint sense relative to "up"
    sp: tuple             # +-1 for each pitch joint relative to the pitch axis
    reach_sign: float     # -1 if the arm reaches towards -radial when J1 = 0
    base: tuple = (0.0, 0.0, 0.0)   # J1 joint origin in the base_link frame as (radial, lateral, up)


def geometry_from_joints(js) -> ArmGeometry:
    if len(js) != 4:
        raise ValueError("Cần đúng 4 khớp quay (yaw + 3 khớp gập).")
    a1 = _unit(js[0].axis)
    u = a1 if _dot(js[1].xyz, a1) >= 0 else tuple(-v for v in a1)   # 'up' in the yaw frame
    n = _unit(js[1].axis)
    if abs(_dot(n, u)) > 1e-3:
        raise ValueError("Trục khớp gập J2 không vuông góc với trục đế J1.")
    for j in js[2:]:
        if abs(abs(_dot(_unit(j.axis), n)) - 1.0) > 1e-3:
            raise ValueError(f"Khớp {j.name} không song song với khớp {js[1].name}.")
    n = _unit(tuple(nv - _dot(n, u) * uv for nv, uv in zip(n, u)))
    r = _cross(u, n)

    def planar(v):
        return (_dot(v, r), _dot(v, u))

    s1 = 1.0 if _dot(a1, u) > 0 else -1.0
    sp = tuple(1.0 if _dot(_unit(j.axis), n) > 0 else -1.0 for j in js[1:])
    p2, l1, l2 = planar(js[1].xyz), planar(js[2].xyz), planar(js[3].xyz)
    base = (_dot(js[0].xyz, r), _dot(js[0].xyz, n), _dot(js[0].xyz, u))   # URDF origin -> J1 axis
    lat = tuple(_dot(j.xyz, n) for j in js[1:])
    # Which way does the arm reach at J1 = 0?  Look at the wrist in the middle of its range.
    th2 = sp[0] * 0.5 * (js[1].lower + js[1].upper)
    th3 = sp[1] * 0.5 * (js[2].lower + js[2].upper)
    pb = _rot2(l1, th2)
    pc = (p2[0] + pb[0] + _rot2(l2, th2 + th3)[0], 0.0)
    return ArmGeometry([j.name for j in js], [(j.lower, j.upper) for j in js], p2, l1, l2, lat, s1, sp,
                       -1.0 if pc[0] < 0 else 1.0, base)


def default_geometry() -> ArmGeometry:
    return geometry_from_joints(RAD_V1_JOINTS)


def parse_urdf_geometry(path: str) -> ArmGeometry:
    root = ET.parse(path).getroot()

    def floats(text, default):
        return tuple(float(v) for v in (text if text is not None else default).split())

    joints = []
    for el in root.findall("joint"):
        o, a, lim = el.find("origin"), el.find("axis"), el.find("limit")
        lo, hi = -math.pi, math.pi
        if lim is not None and el.get("type") == "revolute" and lim.get("lower") is not None:
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
        joints.append((el.get("type"), el.find("parent").get("link"), el.find("child").get("link"),
                       UrdfJoint(el.get("name"), floats(o.get("xyz") if o is not None else None, "0 0 0"),
                                 floats(a.get("xyz") if a is not None else None, "1 0 0"), lo, hi),
                       floats(o.get("rpy") if o is not None else None, "0 0 0")))
    children = {j[2] for j in joints}
    cur = next(l.get("name") for l in root.findall("link") if l.get("name") not in children)
    chain = []
    while True:
        nxt = [j for j in joints if j[1] == cur]
        if not nxt:
            break
        chain.append(nxt[0])
        cur = nxt[0][2]
    if any(j[0] == "fixed" for j in chain):
        raise ValueError("URDF có khớp fixed trong chuỗi – chưa được hỗ trợ.")
    active = [j for j in chain if j[0] in ("revolute", "continuous")]
    if len(active) != 4:
        raise ValueError(f"URDF có {len(active)} khớp quay; cần 4 (J1 yaw + J2/J3/J4 gập).")
    if any(abs(v) > 1e-6 for j in active for v in j[4]):
        raise ValueError("Origin của khớp có rpy khác 0 – chưa được hỗ trợ.")
    return geometry_from_joints([j[3] for j in active])


class ArmIK:
    """Closed-form IK: yaw + 3 parallel pitch joints with q2+q3+q4 = hand pitch (level)."""

    def __init__(self, geom: ArmGeometry):
        self.geom = geom
        self.limits = list(geom.limits)
        self.level = 0.0          # radians; hand pitch that counts as "parallel to the ground"
        self.trim = 0.0           # radians; Revolute_5 (J4) pitch added on top of `level`; never moves the TCP
        self.set_tool(0.0, 0.0, 0.0)

    def set_tool(self, forward: float, up: float, left: float) -> None:
        """Tool point relative to the wrist (J4 axis), metres, in the hand frame."""
        g = self.geom
        self.tp = (g.reach_sign * forward, up)
        self.tn = -g.reach_sign * left
        self.d = sum(g.lat) + self.tn
        self.origin = self._from_yaw(*g.base)   # J1 axis point in the URDF (base_link) frame

    def reach(self) -> float:
        g = self.geom
        return (math.hypot(*g.l1) + math.hypot(*g.l2) + math.hypot(*self.tp)
                + math.hypot(*g.p2) + abs(self.d))

    # world <-> yaw-joint frame (x radial, z lateral, h up)
    def _yaw_frame(self, p):
        rs = self.geom.reach_sign
        return rs * p[0], -rs * p[1], p[2]

    def _from_yaw(self, x, z, h):
        rs = self.geom.reach_sign
        return (rs * x, -rs * z, h)

    def _fit(self, q, ref):
        out = []
        for i, (qi, ri) in enumerate(zip(q, ref)):
            lo, hi = self.limits[i]
            cands = [c for c in (_wrap_pi(qi) + k * 2 * math.pi for k in (-1, 0, 1))
                     if lo - 1e-6 <= c <= hi + 1e-6]
            if not cands:
                return None, i
            out.append(min(cands, key=lambda c: abs(c - ri)))
        return out, None

    def solve(self, target, q_ref):
        """target: (x, y, z) metres. Returns (q radians [4], "ok") or (None, message)."""
        g = self.geom
        x, z, h = self._yaw_frame(tuple(t - o for t, o in zip(target, self.origin)))
        rho = math.hypot(x, z)
        if rho <= abs(self.d) + 1e-9:
            return None, "Quá gần trục đế J1"
        alpha, g0 = math.atan2(z, x), math.asin(self.d / rho)
        pitch = self.level + self.trim                  # hand pitch: level (parallel to ground) + J4 trim
        tpl = _rot2(self.tp, pitch)
        l1, l2 = math.hypot(*g.l1), math.hypot(*g.l2)
        b1, b2 = math.atan2(g.l1[1], g.l1[0]), math.atan2(g.l2[1], g.l2[0])
        sols, blocked, reachable = [], set(), False
        for gam in (g0, math.pi - g0):                  # arm in front / folded over the top
            q1 = -g.s1 * (alpha - gam)
            ax = rho * math.cos(gam) - g.p2[0] - tpl[0]
            ay = h - g.p2[1] - tpl[1]
            c = (ax * ax + ay * ay - l1 * l1 - l2 * l2) / (2 * l1 * l2)
            if abs(c) > 1 + 1e-9:
                continue
            reachable = True
            for sg in (1, -1):                          # elbow branches
                gg = sg * math.acos(max(-1.0, min(1.0, c)))
                th_a = math.atan2(ay, ax) - math.atan2(l2 * math.sin(gg), l1 + l2 * math.cos(gg))
                t2 = th_a - b1
                t3 = gg - b2 + b1
                wrist_pitch = t2 + t3
                t4 = pitch - wrist_pitch             # keep the tool parallel to the ground
                q, bad = self._fit([q1, t2 * g.sp[0], t3 * g.sp[1], t4 * g.sp[2]], q_ref)
                if q is None:
                    blocked.add(IK_JOINT_LABELS[bad])
                elif abs(sum(g.sp[i] * q[i + 1] for i in range(3)) - pitch) > 1e-7:
                    blocked.add("J4")
                else:
                    sols.append(q)
        if not sols:
            if reachable:
                return None, "Vượt giới hạn khớp " + ", ".join(sorted(blocked))
            return None, "Ngoài tầm với"
        return min(sols, key=lambda s: sum((a - b) ** 2 for a, b in zip(s, q_ref))), "ok"

    def fk(self, q):
        """Points in the world frame: [J1 axis, J2 pivot, elbow, wrist, tool]."""
        g = self.geom
        psi = -g.s1 * q[0]
        c, s = math.cos(psi), math.sin(psi)
        p, lat = g.p2, g.lat[0]
        pts = [(p, lat)]
        a = g.sp[0] * q[1]
        v = _rot2(g.l1, a)
        p, lat = (p[0] + v[0], p[1] + v[1]), lat + g.lat[1]
        pts.append((p, lat))
        a += g.sp[1] * q[2]
        v = _rot2(g.l2, a)
        p, lat = (p[0] + v[0], p[1] + v[1]), lat + g.lat[2]
        pts.append((p, lat))
        a += g.sp[2] * q[3]
        v = _rot2(self.tp, a)
        p, lat = (p[0] + v[0], p[1] + v[1]), lat + self.tn
        pts.append((p, lat))
        ox, oy, oz = self.origin
        out = [self.origin]
        for (rad, up), side in pts:
            px, py, pz = self._from_yaw(rad * c - side * s, rad * s + side * c, up)
            out.append((px + ox, py + oy, pz + oz))
        return out

    def tool_point(self, q):
        return self.fk(q)[-1]

    def hand_pitch(self, q):
        """Absolute hand pitch (rad) = signed sum of the three parallel pitch joints."""
        return sum(self.geom.sp[i] * q[i + 1] for i in range(3))


def sine_wave_instructions(centers, amplitudes, samples: int = 48, cycles: float = 2.0,
                           min_deg: float = DEFAULT_MIN_DEG,
                           max_deg: float = DEFAULT_MAX_DEG) -> list[Instruction]:
    """Create a finite three-axis J2/J3/J4 sine-wave test sequence."""
    if len(centers) != 3 or len(amplitudes) != 3:
        raise ValueError("Cần đúng 3 giá trị tâm và biên độ cho J2/J3/J4.")
    if samples < 2 or cycles <= 0:
        raise ValueError("Số mẫu phải từ 2 và số chu kỳ phải dương.")
    if any(amplitude < 0 for amplitude in amplitudes):
        raise ValueError("Biên độ không được âm.")
    if any(center - abs(amplitude) < min_deg or center + abs(amplitude) > max_deg
           for center, amplitude in zip(centers, amplitudes)):
        raise ValueError(f"Sine wave vượt giới hạn servo {min_deg:g}°..{max_deg:g}°.")
    out = []
    for sample in range(samples):
        phase = 2.0 * math.pi * cycles * sample / samples
        values = [center + amplitude * math.sin(phase)
                  for center, amplitude in zip(centers, amplitudes)]
        joints = {axis: round(value, 1) + 0.0 for axis, value in zip((2, 3, 4), values)}
        raw = "MOVE " + " ".join(f"J{axis}={value:.1f}" for axis, value in joints.items())
        out.append(Instruction("move", raw, joints))
    return out


# --------------------------------------------------------------------------
# Path interpolation between waypoints
# --------------------------------------------------------------------------
def _lerp3(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _catmull_rom(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return tuple(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3)
                 for a, b, c, d in zip(p0, p1, p2, p3))


def sample_path(points, spline: bool, step: float, closed: bool = False):
    """Interpolate between waypoints. Returns [(xyz, waypoint_index or None)], spaced ~step metres
    apart (equal arc length inside each segment) and always passing exactly through every waypoint."""
    pts = [tuple(p) for p in points]
    n = len(pts)
    if n == 0:
        return []
    if n == 1:
        return [(pts[0], 0)]
    step = max(step, 1e-4)

    def P(i):
        if closed:
            return pts[i % n]
        if i < 0:
            return tuple(2 * a - b for a, b in zip(pts[0], pts[1]))
        if i >= n:
            return tuple(2 * a - b for a, b in zip(pts[-1], pts[-2]))
        return pts[i]

    out = []
    for s in range(n if closed else n - 1):
        p0, p1, p2, p3 = P(s - 1), P(s), P(s + 1), P(s + 2)
        fine = 24 if spline else 1
        poly = [(_catmull_rom(p0, p1, p2, p3, k / fine) if spline else _lerp3(p1, p2, k / fine))
                for k in range(fine + 1)]
        cum = [0.0]
        for a, b in zip(poly, poly[1:]):
            cum.append(cum[-1] + math.dist(a, b))
        length = cum[-1]
        m = max(1, math.ceil(length / step)) if length > 1e-9 else 1
        if len(out) + m > IK_MAX_PATH_SAMPLES:
            raise ValueError(f"Quá nhiều mẫu (> {IK_MAX_PATH_SAMPLES}); hãy tăng bước nội suy.")
        j = 0
        for k in range(m):
            d = length * k / m
            while j < len(poly) - 2 and cum[j + 1] < d:
                j += 1
            seg = cum[j + 1] - cum[j]
            out.append((_lerp3(poly[j], poly[j + 1], (d - cum[j]) / seg if seg > 1e-12 else 0.0),
                        s if k == 0 else None))
    out.append((pts[0], 0) if closed else (pts[-1], n - 1))
    return out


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
    """Optional real-time URDF/STL viewer and 3D waypoint picker."""
    def __init__(self, on_pick=None):
        self.p = None
        self.client = None
        self.robot_id = None
        self.joint_ids: list[int] = []
        self.urdf_path: str | None = None
        self.on_pick = on_pick
        self._last_mouse_down = False
        self.trajectory_ids: list[int] = []
        self.point_ids: list[int] = []

    @property
    def loaded(self) -> bool:
        return self.robot_id is not None

    def load(self, path: str, joint_count: int) -> list[str]:
        try:
            import pybullet as p  # type: ignore
        except Exception as exc:
            raise RuntimeError("Mô phỏng URDF/STL cần pybullet. Cài thêm: pip install pybullet") from exc
        self.close()
        self.p = p
        self.client = p.connect(p.GUI)
        if self.client < 0:
            raise RuntimeError("Không mở được cửa sổ PyBullet 3D.")
        p.setAdditionalSearchPath(str(Path(path).resolve().parent), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self.client)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1, physicsClientId=self.client)
        self.robot_id = p.loadURDF(str(Path(path).resolve()), useFixedBase=True,
                                   flags=p.URDF_USE_INERTIA_FROM_FILE,
                                   physicsClientId=self.client)
        self.urdf_path = str(Path(path).resolve())
        self.joint_ids = []
        names = []
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self.client)
            if info[2] == p.JOINT_REVOLUTE:
                self.joint_ids.append(i)
                names.append(info[1].decode("utf-8", errors="replace"))
        if len(self.joint_ids) < joint_count:
            self.close()
            raise RuntimeError(f"URDF chỉ có {len(names)} khớp quay; cần ít nhất {joint_count}.")
        p.resetDebugVisualizerCamera(cameraDistance=0.45, cameraYaw=45, cameraPitch=-30,
                                     cameraTargetPosition=(0, 0, 0.1), physicsClientId=self.client)
        return names[:max(joint_count, min(5, len(names)))]

    def set_angles(self, angles: dict[int, float]) -> None:
        if not self.loaded or not self.p:
            return
        for idx, degrees in angles.items():
            if 1 <= idx <= len(self.joint_ids):
                self.p.resetJointState(self.robot_id, self.joint_ids[idx - 1], math.radians(degrees),
                                       physicsClientId=self.client)
        self.p.stepSimulation(physicsClientId=self.client)

    def set_trajectory(self, points) -> None:
        if not self.loaded or not self.p:
            return
        for debug_id in self.trajectory_ids + self.point_ids:
            self.p.removeUserDebugItem(debug_id, physicsClientId=self.client)
        self.trajectory_ids, self.point_ids = [], []
        pts = [tuple(p) for p in points]
        for a, b in zip(pts, pts[1:]):
            self.trajectory_ids.append(self.p.addUserDebugLine(a, b, lineColorRGB=[0.1, 0.8, 0.35],
                                                                lineWidth=3, lifeTime=0,
                                                                physicsClientId=self.client))
        for point in pts:
            self.point_ids.append(self.p.addUserDebugText("•", point, textColorRGB=[1, 0.5, 0],
                                                          textSize=1.5, lifeTime=0,
                                                          physicsClientId=self.client))

    def poll_pick(self, plane_z: float) -> None:
        if not self.loaded or not self.p or not self.on_pick:
            return
        try:
            events = self.p.getMouseEvents(physicsClientId=self.client)
            down = getattr(self.p, "MOUSE_BUTTON_IS_DOWN", 1)
            for event in events:
                if len(event) < 5 or event[0] != 2 or event[3] != 0 or not (event[4] & down):
                    continue
                if self._last_mouse_down:
                    continue
                point = self._screen_point_on_plane(event[1], event[2], plane_z)
                if point is not None:
                    self.on_pick(point)
                self._last_mouse_down = True
                return
            self._last_mouse_down = False
        except Exception:
            self._last_mouse_down = False

    def _screen_point_on_plane(self, mouse_x: int, mouse_y: int, plane_z: float):
        info = self.p.getDebugVisualizerCamera(physicsClientId=self.client)
        width, height, projection = info[0], info[1], info[3]
        target = tuple(info[11])
        forward = _unit(tuple(info[5]))
        distance = float(info[10])
        camera = tuple(target[i] - forward[i] * distance for i in range(3))
        world_up = (0.0, 0.0, 1.0)
        right = _unit(_cross(forward, world_up))
        up = _unit(_cross(right, forward))
        ndc_x = 2.0 * float(mouse_x) / max(width, 1) - 1.0
        ndc_y = 1.0 - 2.0 * float(mouse_y) / max(height, 1)
        fx, fy = float(projection[0]), float(projection[5])
        direction = _unit(tuple(forward[i] + right[i] * ndc_x / fx + up[i] * ndc_y / fy
                                for i in range(3)))
        if abs(direction[2]) < 1e-9:
            return None
        t = (plane_z - camera[2]) / direction[2]
        if t <= 0:
            return None
        return tuple(camera[i] + t * direction[i] for i in range(3))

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
        self.trajectory_ids, self.point_ids = [], []


class RobotDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1440x1080")
        self.root.minsize(1080, 760)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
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

        self._ik_init_state()
        self._load_config()
        self._load_ik_config()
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
            "ik": self._ik_config_dict(),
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

        self.mode_nb = ttk.Notebook(code_panel)
        self.mode_nb.pack(fill="both", expand=True)
        self.prog_tab = ttk.Frame(self.mode_nb, padding=(0, 6, 0, 0))
        self.ik_tab = ttk.Frame(self.mode_nb, padding=(0, 6, 0, 0))
        self.mode_nb.add(self.prog_tab, text="  CHƯƠNG TRÌNH (JOINT)  ")
        self.mode_nb.add(self.ik_tab, text="  IK – TỌA ĐỘ XYZ & PATH  ")
        self._build_ik_tab(self.ik_tab)
        self.mode_nb.bind("<<NotebookTabChanged>>", self._on_mode_changed)

        file_bar = ttk.Frame(self.prog_tab)
        file_bar.pack(fill="x")
        ttk.Label(file_bar, text="CHƯƠNG TRÌNH CHU TRÌNH", font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Button(file_bar, text="Mở", command=self.open_file).pack(side="right", padx=2)
        ttk.Button(file_bar, text="Lưu", command=self.save_file).pack(side="right", padx=2)
        ttk.Button(file_bar, text="Lưu thành…", command=self.save_file_as).pack(side="right", padx=2)

        quick_bar = ttk.LabelFrame(self.prog_tab, text="Chèn lệnh nhanh", padding=5)
        quick_bar.pack(fill="x", pady=(6, 0))
        ttk.Button(quick_bar, text="＋ Add checkpoint to program", command=self.add_checkpoint_to_program).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="WAIT 1.0", command=lambda: self.insert_program_command("WAIT 1.0")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="STOP", command=lambda: self.insert_program_command("STOP")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="GRIP OPEN", command=lambda: self.insert_program_command("GRIP OPEN")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="GRIP CLOSE", command=lambda: self.insert_program_command("GRIP CLOSE")).pack(side="left", padx=2)
        ttk.Button(quick_bar, text="MOVE template", command=lambda: self.insert_program_command("MOVE J1=0 J2=0 J3=0 J4=0 J5=90")).pack(side="left", padx=2)

        editor_frame = ttk.Frame(self.prog_tab)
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

        syntax = ttk.LabelFrame(self.prog_tab, text="Cú pháp nhanh", padding=6)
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
        self._ik_draw()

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

    def start_cycle(self, instructions: Optional[list[Instruction]] = None) -> None:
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
                        if dry and self.stop_event.wait(0.1):
                            break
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
        self._ik_draw()

    # ====================================================================
    # IK MODE: jog XYZ, waypoint path with interpolation
    # ====================================================================
    def _ik_init_state(self) -> None:
        self.ik_ui_ready = False
        self.ik_geom = default_geometry()
        self.ik = ArmIK(self.ik_geom)
        self.ik_urdf_path = ""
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
        self.ik_path_step_var = tk.StringVar(value="5")
        self.ik_closed_var = tk.BooleanVar(value=False)
        self.ik_tcp_var = tk.StringVar(value="")
        self.ik_status_var = tk.StringVar(value="")
        self.ik_path_info_var = tk.StringVar(value="")
        self.ik_geom_var = tk.StringVar(value="")
        self.ik_waypoints: list[list[float]] = []     # metres
        self.ik_path: list[dict] = []
        self.ik_path_max_jump = 0.0
        self.ik_sel: Optional[int] = None
        self.ik_drag: Optional[tuple[str, int]] = None
        self.ik_pick_z_var = tk.StringVar(value="100")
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
                self.ik_urdf_path = path
            if len(cfg.get("sign", [])) == 4:
                for var, v in zip(self.ik_sign_vars, cfg["sign"]):
                    var.set("-1" if float(v) < 0 else "+1")
            if len(cfg.get("offset_deg", [])) == 4:
                for var, v in zip(self.ik_off_vars, cfg["offset_deg"]):
                    var.set(f"{float(v):g}")
            if len(cfg.get("tool_mm", [])) == 3:
                for var, v in zip(self.ik_tool_vars, cfg["tool_mm"]):
                    var.set(f"{float(v):g}")
            self.ik_level_var.set(f"{float(cfg.get('level_deg', 0.0)):g}")
            self.ik_step_var.set(f"{float(cfg.get('jog_step_mm', 5.0)):g}")
            self.ik_path_step_var.set(f"{float(cfg.get('path_step_mm', 5.0)):g}")
            if cfg.get("method") in ("Thẳng (Linear)", "Spline (Catmull-Rom)"):
                self.ik_method_var.set(cfg["method"])
            self.ik_closed_var.set(bool(cfg.get("closed", False)))
            self.ik_pick_z_var.set(f"{float(cfg.get('pick_z_mm', 100.0)):g}")
            self.ik_trim_deg = float(cfg.get("hand_trim_deg", 0.0))
            self.ik_j4_trim_var.set(self.ik_trim_deg)
        except Exception:
            pass
        self._ik_apply_settings(save=False, quiet=True)

    def _ik_config_dict(self) -> dict:
        return {
            "sign": self.ik_signs, "offset_deg": self.ik_offs,
            "tool_mm": [float(v.get() or 0) if self._is_num(v.get()) else 0.0 for v in self.ik_tool_vars],
            "level_deg": float(self.ik_level_var.get()) if self._is_num(self.ik_level_var.get()) else 0.0,
            "jog_step_mm": float(self.ik_step_var.get()) if self._is_num(self.ik_step_var.get()) else 5.0,
            "path_step_mm": float(self.ik_path_step_var.get()) if self._is_num(self.ik_path_step_var.get()) else 5.0,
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
        if self.mode_nb.select() == str(self.ik_tab):
            self._ik_enter()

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
            ttk.Entry(goto, textvariable=self.ik_goto_vars[i], width=5).pack(side="left", padx=(1, 4))
        ttk.Button(goto, text="Đi tới", width=6, command=self.ik_goto_fields).pack(side="left")
        ttk.Label(jog, text="(X Y Z đơn vị mm)", foreground=grey).pack(anchor="w")
        ttk.Label(jog, textvariable=self.ik_status_var, wraplength=220, foreground="#175cd3").pack(anchor="w", pady=(4, 0))
        trim = ttk.LabelFrame(jog, text="Revolute_5 (J4) – nghiêng tay kẹp, TCP giữ nguyên", padding=4)
        trim.pack(fill="x", pady=(6, 0))
        ttk.Scale(trim, from_=self.min_deg, to=self.max_deg, variable=self.ik_j4_trim_var,
                  orient="horizontal").pack(fill="x")
        ttk.Label(trim, textvariable=_FloatLabel(self.ik_j4_trim_var)).pack(anchor="e")
        ttk.Button(trim, text="Áp dụng J4", command=self.ik_apply_j4_trim).pack(fill="x")
        pick = ttk.Frame(jog)
        pick.pack(fill="x", pady=(6, 0))
        ttk.Label(pick, text="Mặt phẳng pick Z (mm):").pack(side="left")
        ttk.Entry(pick, textvariable=self.ik_pick_z_var, width=7).pack(side="left", padx=4)
        ttk.Button(pick, text="Tải URDF + 3D", command=self.ik_load_3d).pack(side="left")
        ttk.Label(jog, textvariable=self.ik_3d_var, foreground=grey, wraplength=220).pack(anchor="w")
        ttk.Button(jog, text="⚙ Hiệu chuẩn IK…", command=self.ik_open_config).pack(fill="x", pady=(8, 0))

        # ---- views (top-right)
        views = ttk.Frame(tab)
        views.grid(row=0, column=1, sticky="nsew")
        for col, (title, attr, view) in enumerate((("TRÊN (X↑ Y←)", "ik_top", "top"),
                                                   ("BÊN (X→ Z↑)", "ik_side", "side"))):
            frame = ttk.LabelFrame(views, text=title, padding=2)
            frame.grid(row=0, column=col, sticky="nsew", padx=2)
            views.columnconfigure(col, weight=1)
            canvas = tk.Canvas(frame, width=180, height=230, background="#f7f8fa", highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            setattr(self, attr, canvas)
            canvas.bind("<Configure>", lambda _e: self._ik_draw())
            canvas.bind("<Button-1>", lambda e, v=view: self._ik_canvas_press(v, e))
            canvas.bind("<B1-Motion>", lambda e, v=view: self._ik_canvas_drag(v, e))
            canvas.bind("<ButtonRelease-1>", lambda e: self._ik_canvas_release())
            canvas.bind("<Button-3>", lambda e, v=view: self._ik_canvas_delete(v, e))
            canvas.bind("<Button-2>", lambda e, v=view: self._ik_canvas_delete(v, e))
        ttk.Label(views, foreground=grey, wraplength=330,
                  text="Click vùng trống = thêm điểm (độ cao / độ lệch lấy từ điểm trước) · kéo điểm = di chuyển · "
                       "click phải = xóa").grid(row=1, column=0, columnspan=2, sticky="w", padx=2)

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
        ttk.Label(bottom, textvariable=self.ik_path_info_var, wraplength=560, foreground=grey).pack(anchor="w", pady=(3, 0))

        for var in (self.ik_method_var, self.ik_path_step_var, self.ik_closed_var):
            var.trace_add("write", lambda *_: self._ik_params_changed())
        self.ik_ui_ready = True
        self._ik_update_geom_label()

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
        ttk.Label(row, text="Điểm công cụ (mm) – trước / lên / trái so với cổ tay J4:").pack(side="left")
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
                             f"tay dưới {math.hypot(*g.l2) * 1000:.1f} mm")

    def _ik_apply_settings(self, save: bool = True, quiet: bool = False) -> bool:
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
            self._ik_recompute_path()
            self._ik_tree_refresh()
            self._ik_draw()
            self._log("Đã áp dụng cấu hình IK.")
        return True

    def _ik_update_limits(self) -> None:
        """IK joint limits = URDF limits intersected with the servo range mapped into URDF angles."""
        for i in range(4):
            a = math.radians(self.ik_signs[i] * self.min_deg + self.ik_offs[i])
            b = math.radians(self.ik_signs[i] * self.max_deg + self.ik_offs[i])
            lo, hi = self.ik_geom.limits[i]
            self.ik.limits[i] = (max(lo, min(a, b)), min(hi, max(a, b)))

    def _ik_servo_to_q(self, servo) -> list:
        return [math.radians(self.ik_signs[i] * servo[i] + self.ik_offs[i]) for i in range(4)]

    def _ik_q_to_servo(self, q) -> list:
        out = []
        for i in range(4):
            v = self.ik_signs[i] * (math.degrees(q[i]) - self.ik_offs[i])
            out.append(max(self.min_deg, min(self.max_deg, v)))
        return out

    def _ik_current_servo(self) -> list:
        return [float(self.joint_values.get(i, 0.0)) for i in (1, 2, 3, 4)]

    def _ik_current_q(self) -> list:
        return self._ik_servo_to_q(self._ik_current_servo())

    def _ik_tcp(self) -> tuple:
        return self.ik.tool_point(self._ik_current_q())

    def ik_load_urdf(self) -> None:
        path = filedialog.askopenfilename(title="Chọn URDF để lấy hình học IK",
                                          filetypes=[("URDF", "*.urdf"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            geom = parse_urdf_geometry(path)
        except Exception as exc:
            messagebox.showerror("URDF", str(exc))
            return
        self.ik_geom, self.ik_urdf_path = geom, path
        tool = [float(v.get()) / 1000.0 if self._is_num(v.get()) else 0.0 for v in self.ik_tool_vars]
        self.ik = ArmIK(geom)
        self.ik.set_tool(*tool)
        self._ik_apply_settings()
        self._log(f"Đã lấy hình học IK từ URDF: {path}")

    def ik_load_3d(self) -> None:
        path = filedialog.askopenfilename(title="Chọn URDF (STL được nạp theo đường dẫn trong URDF)",
                                          filetypes=[("URDF", "*.urdf"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            geom = parse_urdf_geometry(path)
            names = self.viewer.load(path, self.joint_count)
        except Exception as exc:
            self.viewer.close()
            messagebox.showerror("3D URDF/STL", str(exc))
            return
        self.ik_geom, self.ik_urdf_path = geom, str(Path(path).resolve())
        self.ik = ArmIK(geom)
        tool = [float(v.get()) / 1000.0 if self._is_num(v.get()) else 0.0 for v in self.ik_tool_vars]
        self.ik.set_tool(*tool)
        self._ik_apply_settings(save=True)
        self.viewer.set_angles(self.joint_values)
        self.viewer.set_trajectory([s["p"] for s in self.ik_path if s["ok"]])
        self.ik_3d_var.set("3D: " + Path(path).name + " | " + ", ".join(names[:4]) +
                           " | click trong cửa sổ 3D để thêm điểm")
        self._log(f"Đã mở mô hình 3D URDF/STL: {path}")

    def _ik_add_3d_point(self, point) -> None:
        self.ik_waypoints.append(list(point))
        self.ik_sel = len(self.ik_waypoints) - 1
        self._ik_waypoints_changed()
        self._ik_fill_goto(point)
        self.ik_status_var.set(f"Đã thêm điểm 3D: {point[0] * 1000:.1f}, {point[1] * 1000:.1f}, {point[2] * 1000:.1f} mm")

    def ik_apply_j4_trim(self) -> None:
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

    def _ik_goto(self, target) -> bool:
        current = self._ik_current_servo()
        q, msg = self.ik.solve(target, self._ik_servo_to_q(current))
        if q is None:
            self.ik_status_var.set(f"✗ {msg}  →  giữ nguyên vị trí.")
            self._log(f"IK: không tới được ({target[0] * 1000:.1f}, {target[1] * 1000:.1f}, "
                      f"{target[2] * 1000:.1f}) mm – {msg}")
            return False
        servo = self._ik_q_to_servo(q)
        jump = max(abs(a - b) for a, b in zip(servo, current))
        if jump > IK_JUMP_CONFIRM_DEG and not messagebox.askokcancel(
                "IK", f"Lệnh này làm một khớp xoay tới {jump:.0f}° (ví dụ khi đưa tay kẹp về song song mặt đất).\n"
                      "Tiếp tục?"):
            self.ik_status_var.set("Đã hủy.")
            return False
        self.ik_status_var.set("✓ OK")
        self._ik_fill_goto(target)
        return self._ik_send(servo)

    @staticmethod
    def _ik_move_command(servo) -> str:
        return "MOVE " + " ".join(f"J{i + 1}={round(v, 1) + 0.0:.1f}" for i, v in enumerate(servo))

    def _ik_send(self, servo) -> bool:
        if self.emergency_latched:
            self._log("Không thể jog IK: đang khóa E-stop.")
            return False
        if self.cycle_thread and self.cycle_thread.is_alive():
            self._log("Không thể jog IK khi chu trình đang chạy; nhấn STOP trước.")
            return False
        command = self._ik_move_command(servo)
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
        step = float(self.ik_path_step_var.get()) / 1000.0 if self._is_num(self.ik_path_step_var.get()) else 0.005
        step = max(step, 0.0005)
        try:
            samples = sample_path(self.ik_waypoints, self.ik_method_var.get().startswith("Spline"), step,
                                  bool(self.ik_closed_var.get()) and len(self.ik_waypoints) > 2)
        except ValueError as exc:
            self.ik_path_info_var.set(str(exc))
            return
        q_ref = self._ik_current_q()
        last_servo = None
        for p, wp in samples:
            q, msg = self.ik.solve(p, q_ref)
            if q is None:
                self.ik_path.append({"p": p, "wp": wp, "ok": False, "q": None, "msg": msg})
                continue
            q_ref = q
            servo = self._ik_q_to_servo(q)
            if last_servo is not None:
                self.ik_path_max_jump = max(self.ik_path_max_jump, max(abs(a - b) for a, b in zip(servo, last_servo)))
            last_servo = servo
            self.ik_path.append({"p": p, "wp": wp, "ok": True, "q": q, "msg": "ok"})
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
        self.ik_path_info_var.set(text)

    def _ik_path_instructions(self) -> list[Instruction]:
        out: list[Instruction] = []
        last = None
        for s in self.ik_path:
            vals = [round(v, 1) + 0.0 for v in self._ik_q_to_servo(s["q"])]
            if vals == last:
                continue
            last = vals
            out.append(Instruction("move", self._ik_move_command(vals), {i + 1: v for i, v in enumerate(vals)}))
        return out

    def _ik_check_path(self) -> Optional[list[Instruction]]:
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
        return self._ik_path_instructions()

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
        self.start_cycle(instructions)

    def ik_run_sine_test(self) -> None:
        if self.emergency_latched:
            messagebox.showwarning("Sine test", "Hãy reset E-stop trước khi chạy.")
            return
        centers = [float(self.joint_values.get(axis, 0.0)) for axis in (2, 3, 4)]
        try:
            instructions = sine_wave_instructions(centers, (20.0, 20.0, 20.0))
        except ValueError as exc:
            messagebox.showerror("Sine test", str(exc))
            return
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

    # ----------------------------------------------------------------- canvas
    def _ik_xform(self, view: str, canvas: tk.Canvas):
        w, h = max(canvas.winfo_width(), 120), max(canvas.winfo_height(), 120)
        s = min(w, h) / (2.0 * self.ik.reach() * 1.15)
        if view == "top":
            return (lambda p: (w / 2 - p[1] * s, h / 2 - p[0] * s),
                    lambda px, py: ((h / 2 - py) / s, (w / 2 - px) / s), s, w, h)
        return (lambda p: (w / 2 + p[0] * s, h / 2 - p[2] * s),
                lambda px, py: ((px - w / 2) / s, (h / 2 - py) / s), s, w, h)

    def _ik_canvas(self, view: str) -> tk.Canvas:
        return self.ik_top if view == "top" else self.ik_side

    def _ik_hit(self, view: str, ex: float, ey: float) -> Optional[int]:
        to = self._ik_xform(view, self._ik_canvas(view))[0]
        best, best_d = None, 10.0
        for i, p in enumerate(self.ik_waypoints):
            px, py = to(p)
            d = math.hypot(px - ex, py - ey)
            if d <= best_d:
                best, best_d = i, d
        return best

    def _ik_set_from_view(self, view: str, p: list, event) -> None:
        a, b = self._ik_xform(view, self._ik_canvas(view))[1](event.x, event.y)
        if view == "top":
            p[0], p[1] = a, b
        else:
            p[0], p[2] = a, b

    def _ik_canvas_press(self, view: str, event) -> None:
        idx = self._ik_hit(view, event.x, event.y)
        if idx is None:
            base = list(self.ik_waypoints[-1]) if self.ik_waypoints else list(self._ik_tcp())
            self._ik_set_from_view(view, base, event)
            self.ik_waypoints.append(base)
            idx = len(self.ik_waypoints) - 1
            self.ik_sel = idx
            self.ik_drag = (view, idx)
            self._ik_waypoints_changed()
            return
        self.ik_sel = idx
        self.ik_drag = (view, idx)
        self._ik_tree_refresh()
        self._ik_fill_goto(self.ik_waypoints[idx])
        self._ik_draw()

    def _ik_canvas_drag(self, view: str, event) -> None:
        if not self.ik_drag or self.ik_drag[0] != view:
            return
        idx = self.ik_drag[1]
        if not 0 <= idx < len(self.ik_waypoints):
            return
        self._ik_set_from_view(view, self.ik_waypoints[idx], event)
        self._ik_recompute_path()
        self._ik_fill_goto(self.ik_waypoints[idx])
        self._ik_draw()

    def _ik_canvas_release(self) -> None:
        if self.ik_drag:
            self.ik_drag = None
            self._ik_tree_refresh()

    def _ik_canvas_delete(self, view: str, event) -> None:
        idx = self._ik_hit(view, event.x, event.y)
        if idx is not None:
            self.ik_sel = idx
            self.ik_delete_selected()

    def _ik_draw(self) -> None:
        if not self.ik_ui_ready:
            return
        q = self._ik_current_q()
        arm = self.ik.fk(q)
        tcp = arm[-1]
        self.ik_tcp_var.set(f"TCP  X {tcp[0] * 1000:+7.1f}  Y {tcp[1] * 1000:+7.1f}  Z {tcp[2] * 1000:+7.1f} mm\n"
                            f"Hand pitch {math.degrees(self.ik.hand_pitch(q) - self.ik.level):+6.1f}° (0 = song song mặt đất)")
        for view in ("top", "side"):
            canvas = self._ik_canvas(view)
            if canvas.winfo_ismapped():
                self._ik_draw_view(view, canvas, arm)

    def _ik_draw_view(self, view: str, c: tk.Canvas, arm) -> None:
        to, _inv, s, w, h = self._ik_xform(view, c)
        c.delete("all")
        # grid every 50 mm, axes through the J1 axis
        reach = self.ik.reach() * 1.15
        k = int(reach / 0.05) + 1
        for i in range(-k, k + 1):
            v = i * 0.05
            col = "#98a2b3" if i == 0 else "#e4e7ec"
            if view == "top":
                x, y = to((0, v, 0))[0], to((v, 0, 0))[1]       # line at Y = v, line at X = v
            else:
                x, y = to((v, 0, 0))[0], to((0, 0, v))[1]       # line at X = v, line at Z = v
            c.create_line(x, 0, x, h, fill=col)
            c.create_line(0, y, w, y, fill=col)
        c.create_text(6, 4, anchor="nw", fill="#667085", font=("Segoe UI", 8),
                      text="lưới 50 mm  |  chấm đỏ = TCP" + ("" if view == "top" else "  |  gốc = origin URDF (base_link)"))
        # path: green = solvable, red = not reachable / joint limit
        for a, b in zip(self.ik_path, self.ik_path[1:]):
            ok = a["ok"] and b["ok"]
            (x1, y1), (x2, y2) = to(a["p"]), to(b["p"])
            c.create_line(x1, y1, x2, y2, fill="#12b76a" if ok else "#f04438", width=2)
        # arm
        pts = [to(p) for p in arm]
        for a, b in zip(pts, pts[1:]):
            c.create_line(a[0], a[1], b[0], b[1], fill="#1570ef", width=4, capstyle=tk.ROUND)
        for p in pts[:-1]:
            c.create_oval(p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4, fill="#344054", outline="")
        tx, ty = pts[-1]
        c.create_oval(tx - 5, ty - 5, tx + 5, ty + 5, fill="#f04438", outline="#101828")
        # waypoints
        for i, p in enumerate(self.ik_waypoints):
            x, y = to(p)
            sel = i == self.ik_sel
            c.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#f79009" if sel else "#ffffff",
                          outline="#175cd3", width=2)
            c.create_text(x, y, text=str(i + 1), font=("Segoe UI", 8, "bold"), fill="#101828")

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
        self.viewer.set_trajectory([s["p"] for s in self.ik_path if s["ok"]])
        self.viewer.poll_pick(float(self.ik_pick_z_var.get()) / 1000.0 if self._is_num(self.ik_pick_z_var.get()) else 0.1)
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