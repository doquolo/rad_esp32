from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from _version import GIT_REV
except ImportError:
    GIT_REV = "dev"

APP_VERSION = f"1.0.0+{GIT_REV}"

APP_TITLE = f"EasyBot - {APP_VERSION}"
DEFAULT_JOINTS = 4
MAX_JOINTS = 4
DEFAULT_BAUD = 115200
DEFAULT_MIN_DEG = -90.0
DEFAULT_MAX_DEG = 90.0
DEFAULT_GRIPPER_MIN_DEG = 0.0
DEFAULT_GRIPPER_MAX_DEG = 180.0
DEFAULT_GRIPPER_OPEN_DEG = 90.0
DEFAULT_GRIPPER_CLOSE_DEG = 45.0
ACK_TIMEOUT_S = 8.0
MIN_MOTION_SPEED_PERCENT = 10
MAX_MOTION_SPEED_PERCENT = 300
CONFIG_PATH = Path(__file__).with_name("config.json")

@dataclass
class Instruction:
    kind: str
    raw: str
    joints: dict[int, float] | None = None
    seconds: float | None = None
    speed_percent: int | None = None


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
        speed_matches = re.findall(
            r"(?i)(?:^|[\s,])SPEED\s*=\s*(\d+)(?=$|[\s,])", payload
        )
        if len(speed_matches) > 1:
            raise CommandError("SPEED may be specified only once in a MOVE command.")
        speed_percent = int(speed_matches[0]) if speed_matches else None
        if speed_percent is not None and not (
            MIN_MOTION_SPEED_PERCENT <= speed_percent <= MAX_MOTION_SPEED_PERCENT
        ):
            raise CommandError(
                f"MOVE speed must be {MIN_MOTION_SPEED_PERCENT}..{MAX_MOTION_SPEED_PERCENT}%."
            )
        payload = re.sub(
            r"(?i)(?:^|[\s,])SPEED\s*=\s*\d+(?=$|[\s,])", " ", payload
        )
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
        return Instruction("move", raw, joints, speed_percent=speed_percent)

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