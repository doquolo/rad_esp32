from __future__ import annotations

import bisect
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import TypedDict

from common import DEFAULT_MAX_DEG, DEFAULT_MIN_DEG, Instruction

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
IK_PATH_MAX_JOINT_STEP_DEG = 20.0
IK_PATH_APPROACH_SPEED_PERCENT = 80
IK_PATH_APPROACH_MAX_JOINT_STEP_DEG = 15.0
IK_MAX_PATH_SAMPLES = 4000
J1_CALIBRATION_SERVO_ANGLES = (-90.0, -45.0, 0.0, 45.0, 90.0)


TCP_SIDE_LEFT = "left"
TCP_SIDE_RIGHT = "right"
TCP_SIDE_CENTER = "center"
TCP_SIDES = (TCP_SIDE_LEFT, TCP_SIDE_RIGHT, TCP_SIDE_CENTER)
TCP_SIDE_CENTER_MAX_DEG = 20.0
# A sweep needs both halves plus the centre so the fit can separate the tool
# offset (rotates with the hand) from the workspace offset (fixed in the world).
TCP_CALIBRATION_SIDE_QUOTA = {TCP_SIDE_LEFT: 2, TCP_SIDE_RIGHT: 2, TCP_SIDE_CENTER: 1}


class TcpCalibrationSample(TypedDict):
    servo_angles_deg: list[float]
    q1_deg: float
    hand_pitch_deg: float
    predicted_x_mm: float
    predicted_y_mm: float
    measured_x_mm: float
    measured_y_mm: float
    correction_forward_mm: float
    correction_left_mm: float
    side: str


@dataclass(frozen=True)
class TcpCalibrationFit:
    """Result of fitting the TCP samples."""

    tool_forward_mm: float   # constant offset in the hand frame
    tool_left_mm: float
    world_x_mm: float        # constant offset in the robot XY frame
    world_y_mm: float
    rms_spread_mm: float


def tcp_side_from_xy(x_mm: float, y_mm: float) -> str:
    """Classify a TCP position into the left, right or centre of the sweep."""
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)) or math.hypot(x_mm, y_mm) < 1e-6:
        return TCP_SIDE_CENTER
    heading_deg = math.degrees(math.atan2(y_mm, x_mm))
    if heading_deg > TCP_SIDE_CENTER_MAX_DEG:
        return TCP_SIDE_LEFT
    if heading_deg < -TCP_SIDE_CENTER_MAX_DEG:
        return TCP_SIDE_RIGHT
    return TCP_SIDE_CENTER


def tcp_calibration_side_counts(samples) -> dict[str, int]:
    """Count captured samples per sweep side."""
    counts = {side: 0 for side in TCP_SIDES}
    for sample in samples:
        side = sample.get("side")
        if side not in counts:
            side = tcp_side_from_xy(sample["predicted_x_mm"], sample["predicted_y_mm"])
        counts[side] += 1
    return counts


def tcp_calibration_missing_sides(samples) -> dict[str, int]:
    """Remaining sample slots that still have to be captured."""
    counts = tcp_calibration_side_counts(samples)
    return {
        side: max(0, TCP_CALIBRATION_SIDE_QUOTA[side] - counts[side])
        for side in TCP_SIDES
    }


def tcp_calibration_quota_complete(samples) -> bool:
    """True when every side has its required number of samples."""
    return all(slots == 0 for slots in tcp_calibration_missing_sides(samples).values())


def validate_j1_calibration(points) -> list[tuple[float, float]]:
    calibration = [(float(servo), float(angle)) for servo, angle in points]
    if len(calibration) != len(J1_CALIBRATION_SERVO_ANGLES):
        raise ValueError("J1 calibration requires five samples.")
    if any(
        abs(servo - expected) > 1e-6
        for (servo, _angle), expected in zip(calibration, J1_CALIBRATION_SERVO_ANGLES)
    ):
        raise ValueError("J1 calibration samples must be at -90, -45, 0, 45, and 90 degrees.")
    if any(not math.isfinite(value) for point in calibration for value in point):
        raise ValueError("J1 calibration values must be finite.")

    angles = [angle for _servo, angle in calibration]
    deltas = [second - first for first, second in zip(angles, angles[1:])]
    if not (all(delta > 0 for delta in deltas) or all(delta < 0 for delta in deltas)):
        raise ValueError("Measured J1 angles must change monotonically across the calibration.")
    if abs(angles[-1] - angles[0]) < 90 or abs(angles[-1] - angles[0]) > 220:
        raise ValueError("Measured J1 calibration span is implausible.")
    if abs(angles[2]) > 2:
        raise ValueError("The measured J1 angle at the zero sample must be near zero.")
    return calibration


def validate_tcp_calibration_samples(samples) -> list[TcpCalibrationSample]:
    if not isinstance(samples, list):
        raise ValueError("Saved TCP calibration samples must be a list.")
    if samples and not 3 <= len(samples) <= 5:
        raise ValueError("TCP calibration must contain three to five samples.")

    numeric_fields = (
        "q1_deg",
        "hand_pitch_deg",
        "predicted_x_mm",
        "predicted_y_mm",
        "measured_x_mm",
        "measured_y_mm",
        "correction_forward_mm",
        "correction_left_mm",
    )
    validated: list[TcpCalibrationSample] = []
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"TCP calibration sample {index} must be an object.")
        servo_angles = sample.get("servo_angles_deg")
        if not isinstance(servo_angles, list) or len(servo_angles) != 4:
            raise ValueError(f"TCP calibration sample {index} must contain four servo angles.")
        try:
            angles = [float(value) for value in servo_angles]
            values = {field: float(sample[field]) for field in numeric_fields}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"TCP calibration sample {index} contains invalid values.") from exc
        if any(not math.isfinite(value) for value in (*angles, *values.values())):
            raise ValueError(f"TCP calibration sample {index} values must be finite.")
        side = sample.get("side")
        if side is not None and side not in TCP_SIDES:
            raise ValueError(
                f"TCP calibration sample {index} has an unknown side {side!r}."
            )
        validated.append({
            "servo_angles_deg": angles,
            **values,
            **(
                {"side": side}
                if side is not None
                else {"side": tcp_side_from_xy(values["predicted_x_mm"], values["predicted_y_mm"])}
            ),
        })
    return validated


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve a small dense system with Gauss-Jordan elimination and pivoting."""
    size = len(vector)
    augmented = [list(row) + [vector[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-9:
            raise ValueError(
                "TCP calibration samples do not span both sides of the sweep."
            )
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= pivot_value
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]
    return [augmented[row][size] for row in range(size)]


def fit_tcp_calibration(samples, yaw_sense: float) -> TcpCalibrationFit:
    """Fit a hand-frame tool offset plus a constant world offset.

    A pure tool offset rotates with the hand, so it shows up as the same
    correction for every pose.  When the left and right halves of the sweep
    still need different corrections, part of the error is fixed in the world
    frame.  Model the measured world error as

        error = world + R(-yaw) * tool

    i.e. ``R(yaw) * error = tool + R(yaw) * world``, and solve both terms by
    least squares over the captured samples.
    """
    if not 3 <= len(samples) <= 5:
        raise ValueError("TCP calibration requires three to five samples.")
    if not math.isfinite(yaw_sense) or yaw_sense == 0:
        raise ValueError("TCP calibration requires a non-zero yaw sense.")

    rows: list[list[float]] = []
    targets: list[float] = []
    pitch_cosines: list[float] = []
    for index, sample in enumerate(samples, start=1):
        pitch_cosine = math.cos(math.radians(sample["hand_pitch_deg"]))
        if abs(pitch_cosine) < 0.2:
            raise ValueError("TCP calibration requires the tool to be roughly horizontal.")
        pitch_cosines.append(pitch_cosine)
        yaw = -yaw_sense * math.radians(sample["q1_deg"])
        cosine, sine = math.cos(yaw), math.sin(yaw)
        # Hand-frame error measured by tool_xy_offset_correction, with the
        # forward part projected back to horizontal metres.
        hand_forward = sample["correction_forward_mm"] * pitch_cosine
        hand_left = sample["correction_left_mm"]
        rows.append([1.0, 0.0, cosine, -sine])
        targets.append(hand_forward)
        rows.append([0.0, 1.0, sine, cosine])
        targets.append(hand_left)

    normal = [[0.0] * 4 for _ in range(4)]
    right_hand = [0.0] * 4
    for row, target in zip(rows, targets):
        for i in range(4):
            right_hand[i] += row[i] * target
            for j in range(4):
                normal[i][j] += row[i] * row[j]
    solution = _solve_linear_system(normal, right_hand)

    residuals = [
        sum(coefficient * value for coefficient, value in zip(row, solution)) - target
        for row, target in zip(rows, targets)
    ]
    rms_spread = math.sqrt(sum(residual * residual for residual in residuals) / len(residuals))
    mean_pitch_cosine = sum(pitch_cosines) / len(pitch_cosines)
    return TcpCalibrationFit(
        tool_forward_mm=solution[0] / mean_pitch_cosine,
        tool_left_mm=solution[1],
        world_x_mm=solution[2],
        world_y_mm=solution[3],
        rms_spread_mm=rms_spread,
    )


def average_tcp_calibration_corrections(
    samples: list[TcpCalibrationSample],
) -> tuple[float, float, float]:
    if not 3 <= len(samples) <= 5:
        raise ValueError("TCP calibration requires three to five samples.")
    forward = [sample["correction_forward_mm"] for sample in samples]
    left = [sample["correction_left_mm"] for sample in samples]
    mean_forward = sum(forward) / len(samples)
    mean_left = sum(left) / len(samples)
    rms_spread = math.sqrt(
        sum(
            (forward_value - mean_forward) ** 2 + (left_value - mean_left) ** 2
            for forward_value, left_value in zip(forward, left)
        )
        / len(samples)
    )
    return mean_forward, mean_left, rms_spread


def _interpolate_calibration(points, value: float) -> float:
    if value <= points[0][0]:
        return points[0][1]
    if value >= points[-1][0]:
        return points[-1][1]
    first, second = next(
        (first, second)
        for first, second in zip(points, points[1:])
        if first[0] <= value <= second[0]
    )
    fraction = (value - first[0]) / (second[0] - first[0])
    return first[1] + fraction * (second[1] - first[1])


def j1_servo_to_ik_degrees(
    servo_degrees: float, calibration: list[tuple[float, float]]
) -> float:
    return _interpolate_calibration(calibration, servo_degrees)


def j1_ik_to_servo_degrees(
    ik_degrees: float, calibration: list[tuple[float, float]]
) -> float:
    inverse = sorted((ik, servo) for servo, ik in calibration)
    return _interpolate_calibration(inverse, ik_degrees)


def tool_xy_offset_correction(
    q1: float,
    hand_pitch: float,
    yaw_sense: float,
    predicted_xy: tuple[float, float],
    measured_xy: tuple[float, float],
) -> tuple[float, float]:
    """Return forward/left tool-offset corrections from a camera-measured XY error."""
    values = (q1, hand_pitch, yaw_sense, *predicted_xy, *measured_xy)
    if any(not math.isfinite(value) for value in values) or yaw_sense == 0:
        raise ValueError("TCP calibration inputs must be finite and yaw sense nonzero.")
    pitch_projection = math.cos(hand_pitch)
    if abs(pitch_projection) < 0.2:
        raise ValueError("TCP calibration requires the tool to be roughly horizontal.")

    yaw = -yaw_sense * q1
    cosine, sine = math.cos(yaw), math.sin(yaw)
    error_x = measured_xy[0] - predicted_xy[0]
    error_y = measured_xy[1] - predicted_xy[1]
    forward = (cosine * error_x - sine * error_y) / pitch_projection
    left = sine * error_x + cosine * error_y
    return forward, left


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

# Gripper centre relative to the J4 axis (forward, up, left), taken from the g1_1 link's
# inertial origin in rad_v1.urdf.  The gripper is mounted over the base axis, so the J4
# axis itself sits ~23 mm to the side of the gripper.
RAD_V1_GRIPPER_CENTER = (0.0022779, 0.0, -0.0224214)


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
    tcp: tuple = (0.0, 0.0, 0.0)    # gripper centre from the J4 axis as (forward, up, left)


def geometry_from_joints(js, tcp=(0.0, 0.0, 0.0)) -> ArmGeometry:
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
                       -1.0 if pc[0] < 0 else 1.0, base, tcp)


def default_geometry() -> ArmGeometry:
    return geometry_from_joints(RAD_V1_JOINTS, RAD_V1_GRIPPER_CENTER)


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
    tcp = (0.0, 0.0, 0.0)
    gripper = next((link for link in root.findall("link") if link.get("name") == cur), None)
    inertial_origin = gripper.find("inertial/origin") if gripper is not None else None
    if inertial_origin is not None:
        dx, dy, dz = floats(inertial_origin.get("xyz"), "0 0 0")
        tcp = (dx, dz, dy)
    return geometry_from_joints([j[3] for j in active], tcp)


class ArmIK:
    """Closed-form IK: yaw + 3 parallel pitch joints with q2+q3+q4 = hand pitch (level)."""

    def __init__(self, geom: ArmGeometry):
        self.geom = geom
        self.limits = list(geom.limits)
        self.level = 0.0          # radians; hand pitch that counts as "parallel to the ground"
        self.trim = 0.0           # radians; Revolute_5 (J4) pitch added on top of `level`; never moves the TCP
        self.set_tool(0.0, 0.0, 0.0)

    def set_tool(self, forward: float, up: float, left: float) -> None:
        """Tool point offset from the gripper centre, metres, in the hand frame."""
        g = self.geom
        forward += g.tcp[0]
        up += g.tcp[1]
        left += g.tcp[2]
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


def _max_joint_step_deg(servo_a, servo_b) -> float:
    return max(abs(a - b) for a, b in zip(servo_a, servo_b))


def _uniform_step_entries(entries, q_to_servo, max_step_deg, min_intervals):
    """Resample a solved path so every command changes the largest servo by the
    same amount, holding the joint-space density chosen by the path step (or the
    max joint step when that is finer).  Uneven sample spacing makes the firmware
    ramp alternate between fast and slow steps, which shows up as jitter.
    Waypoints (entries carrying ``wp``) stay exact so corners are not rounded."""
    if len(entries) < 2:
        return entries
    servos = [q_to_servo(entry["q"]) for entry in entries]
    cum = [0.0]
    for first, second in zip(servos, servos[1:]):
        cum.append(cum[-1] + _max_joint_step_deg(first, second))
    total = cum[-1]
    if total <= 1e-9:
        return entries

    target_step = min(max_step_deg, total / max(1, min_intervals))
    anchors = sorted(
        {0, len(entries) - 1}
        | {index for index, entry in enumerate(entries) if entry["wp"] is not None}
    )

    def point_at(distance):
        index = bisect.bisect_right(cum, distance) - 1
        index = max(0, min(len(entries) - 2, index))
        span = cum[index + 1] - cum[index]
        fraction = (distance - cum[index]) / span if span > 1e-12 else 0.0
        fraction = max(0.0, min(1.0, fraction))
        first, second = entries[index], entries[index + 1]
        return {
            "p": tuple(a + (b - a) * fraction for a, b in zip(first["p"], second["p"])),
            "wp": None,
            "ok": True,
            "q": tuple(a + (b - a) * fraction for a, b in zip(first["q"], second["q"])),
            "msg": "ok",
        }

    resampled = []
    for start, end in zip(anchors, anchors[1:]):
        span_distance = cum[end] - cum[start]
        if span_distance > 1e-9:
            intervals = max(
                1,
                math.ceil(span_distance / max_step_deg),
                round(span_distance / target_step),
            )
        else:
            intervals = 1
        for step in range(intervals):
            if step == 0:
                resampled.append(dict(entries[start]))
                continue
            resampled.append(point_at(cum[start] + span_distance * step / intervals))
    resampled.append(dict(entries[anchors[-1]]))
    return resampled


def solve_adaptive_path(samples, solve, q_to_servo, initial_q,
                        max_joint_step_deg: float = IK_PATH_MAX_JOINT_STEP_DEG,
                        max_samples: int = IK_MAX_PATH_SAMPLES,
                        max_passes: int = 4) -> tuple[list[dict], float, bool]:
    if max_joint_step_deg <= 0:
        raise ValueError("Maximum joint step must be positive.")
    if not samples:
        return [], 0.0, False

    refined_samples = list(samples)
    for pass_index in range(max_passes + 1):
        path = []
        max_jump = 0.0
        q_ref = initial_q
        last_servo = None
        for point, waypoint in refined_samples:
            q, message = solve(point, q_ref)
            if q is None:
                path.append({"p": point, "wp": waypoint, "ok": False, "q": None, "msg": message})
                continue
            q_ref = q
            servo = q_to_servo(q)
            if last_servo is not None:
                max_jump = max(max_jump, _max_joint_step_deg(servo, last_servo))
            last_servo = servo
            path.append({"p": point, "wp": waypoint, "ok": True, "q": q, "msg": "ok"})

        intervals_to_refine = []
        for index, (first, second) in enumerate(zip(path, path[1:])):
            if not first["ok"] or not second["ok"]:
                continue
            jump = _max_joint_step_deg(q_to_servo(first["q"]), q_to_servo(second["q"]))
            if jump > max_joint_step_deg:
                intervals_to_refine.append(index)

        if not intervals_to_refine:
            break
        if pass_index == max_passes or len(refined_samples) >= max_samples:
            return path, max_jump, True

        refined = []
        intervals = set(intervals_to_refine)
        remaining_capacity = max_samples - len(refined_samples)
        inserted = 0
        for index, sample in enumerate(refined_samples[:-1]):
            refined.append(sample)
            if index in intervals and inserted < remaining_capacity:
                point = tuple((a + b) / 2 for a, b in zip(sample[0], refined_samples[index + 1][0]))
                refined.append((point, None))
                inserted += 1
        refined.append(refined_samples[-1])
        if inserted == 0:
            return path, max_jump, True
        refined_samples = refined

    if any(not entry["ok"] for entry in path):
        return path, max_jump, False
    smoothed = _uniform_step_entries(
        path, q_to_servo, max_joint_step_deg, max(1, len(samples) - 1)
    )
    if len(smoothed) > max_samples:
        return path, max_jump, True
    max_jump = 0.0
    last_servo = None
    for entry in smoothed:
        servo = q_to_servo(entry["q"])
        if last_servo is not None:
            max_jump = max(max_jump, _max_joint_step_deg(servo, last_servo))
        last_servo = servo
    return smoothed, max_jump, False

