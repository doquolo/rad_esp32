"""Automatically rectify a taped workspace and read coordinates from camera taps."""

from __future__ import annotations

import itertools
import math
import sys
import threading
from dataclasses import dataclass

import cv2 as cv
import numpy as np


CAMERA_INDEX = 0
FRAME_WIDTH = 1080
FRAME_HEIGHT = 720
VIEWPORT_WIDTH_CM = 67.0
VIEWPORT_HEIGHT_CM = 37.0
SCALE_REFERENCE_MEASURED_MM = 48.1
SCALE_REFERENCE_ACTUAL_MM = 60.0
DISTANCE_SCALE_FACTOR = SCALE_REFERENCE_ACTUAL_MM / SCALE_REFERENCE_MEASURED_MM
RECTIFIED_WIDTH = 1005
RECTIFIED_HEIGHT = round(RECTIFIED_WIDTH * VIEWPORT_HEIGHT_CM / VIEWPORT_WIDTH_CM)
DETECTION_INTERVAL = 10
ROBOT_VIEWPORT_WIDTH_MM = VIEWPORT_WIDTH_CM * 10
ROBOT_VIEWPORT_HEIGHT_MM = VIEWPORT_HEIGHT_CM * 10
BoundarySegments = list[tuple[tuple[float, float], tuple[float, float]]]

CORNER_SPECS = (
    ("top-left", 1, 1, (0.0, 0.32, 0.0, 0.32)),
    ("top-right", -1, 1, (0.68, 1.0, 0.0, 0.32)),
    ("bottom-right", -1, -1, (0.68, 1.0, 0.68, 1.0)),
    ("bottom-left", 1, -1, (0.0, 0.32, 0.68, 1.0)),
)


@dataclass(frozen=True)
class CornerCandidate:
    score: float
    x: float
    y: float
    horizontal: tuple[float, float, float]
    vertical: tuple[float, float, float]


def rectified_pixel_to_robot_mm(
    x: float,
    y: float,
    origin: tuple[float, float],
    frame_angle_rad: float = 0.0,
    xy_offset_mm: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Map a rectified pixel to robot XY using a calibrated J1-zero frame.

    ``xy_offset_mm`` is the world-frame bias measured by TCP calibration: the
    camera-derived coordinate is shifted by it so it matches the robot.
    """
    origin_x, origin_y = origin
    axis_x = (origin_y - y) * ROBOT_VIEWPORT_HEIGHT_MM / (RECTIFIED_HEIGHT - 1)
    axis_y = (origin_x - x) * ROBOT_VIEWPORT_WIDTH_MM / (RECTIFIED_WIDTH - 1)
    cosine, sine = math.cos(frame_angle_rad), math.sin(frame_angle_rad)
    return (
        axis_x * cosine - axis_y * sine - xy_offset_mm[0],
        axis_x * sine + axis_y * cosine - xy_offset_mm[1],
    )


def validate_camera_origin_px(origin: object) -> tuple[float, float]:
    if not isinstance(origin, (list, tuple)) or len(origin) != 2:
        raise ValueError("Saved J1 origin must contain two pixel coordinates.")
    try:
        x, y = (float(value) for value in origin)
    except (TypeError, ValueError) as exc:
        raise ValueError("Saved J1 origin must contain numeric pixel coordinates.") from exc
    if (
        not math.isfinite(x)
        or not math.isfinite(y)
        or not 0 <= x < RECTIFIED_WIDTH
        or not 0 <= y < RECTIFIED_HEIGHT
    ):
        raise ValueError("Saved J1 origin is outside the rectified camera frame.")
    return x, y


def robot_mm_to_rectified_pixel(
    x_mm: float,
    y_mm: float,
    origin: tuple[float, float],
    frame_angle_rad: float = 0.0,
    xy_offset_mm: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Map robot XY to a rectified pixel using the calibrated J1-zero frame."""
    x_mm = x_mm + xy_offset_mm[0]
    y_mm = y_mm + xy_offset_mm[1]
    origin_x, origin_y = origin
    cosine, sine = math.cos(frame_angle_rad), math.sin(frame_angle_rad)
    axis_x = x_mm * cosine + y_mm * sine
    axis_y = -x_mm * sine + y_mm * cosine
    pixel_x = origin_x - axis_y * (RECTIFIED_WIDTH - 1) / ROBOT_VIEWPORT_WIDTH_MM
    pixel_y = origin_y - axis_x * (RECTIFIED_HEIGHT - 1) / ROBOT_VIEWPORT_HEIGHT_MM
    return pixel_x, pixel_y


@dataclass(frozen=True)
class DetectedObject:
    """A detected object (AprilTag or non-white blob) on the work-table surface."""

    x: int
    y: int
    width: int
    height: int
    area: float
    center_x: float
    center_y: float
    tag_id: int | None = None


OBJECT_WHITE_SATURATION_MAX = 70
OBJECT_WHITE_VALUE_MIN = 145
OBJECT_MIN_AREA_FRACTION = 0.0008
OBJECT_MAX_AREA_FRACTION = 0.35
OBJECT_MAX_COUNT = 16
OBJECT_BORDER_MARGIN_FRACTION = 0.006


def detect_workspace_objects(
    frame: np.ndarray,
    *,
    white_saturation_max: int = OBJECT_WHITE_SATURATION_MAX,
    white_value_min: int = OBJECT_WHITE_VALUE_MIN,
    min_area_fraction: float = OBJECT_MIN_AREA_FRACTION,
    max_area_fraction: float = OBJECT_MAX_AREA_FRACTION,
    max_objects: int = OBJECT_MAX_COUNT,
    exclude_mask: np.ndarray | None = None,
) -> list[DetectedObject]:
    """Segment non-white objects lying on the white work-table surface.

    The rectified camera frame is assumed to be the white board, so any pixel
    that is coloured (high saturation) or dark (low value) is treated as
    object area on a white background.  ``exclude_mask`` (same HxW shape) can
    zero out known non-object areas such as the robot arm.  Returns the
    detected blobs ordered from largest to smallest.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return []
    height, width = frame.shape[:2]
    if height < 4 or width < 4:
        return []

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    object_mask = (
        (saturation > white_saturation_max) | (value < white_value_min)
    ).astype(np.uint8) * 255

    margin = max(2, round(min(height, width) * OBJECT_BORDER_MARGIN_FRACTION))
    object_mask[:margin, :] = 0
    object_mask[-margin:, :] = 0
    object_mask[:, :margin] = 0
    object_mask[:, -margin:] = 0
    if exclude_mask is not None and exclude_mask.shape[:2] == object_mask.shape:
        object_mask[exclude_mask > 0] = 0

    kernel_size = max(3, round(min(height, width) * 0.008) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv.morphologyEx(object_mask, cv.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel, iterations=2)

    contours, _hierarchy = cv.findContours(
        cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    frame_area = float(height * width)
    min_area = max(1.0, frame_area * min_area_fraction)
    max_area = frame_area * max_area_fraction

    objects: list[DetectedObject] = []
    for contour in contours:
        area = float(cv.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv.boundingRect(contour)
        moments = cv.moments(contour)
        if moments["m00"] > 1e-6:
            center_x = moments["m10"] / moments["m00"]
            center_y = moments["m01"] / moments["m00"]
        else:
            center_x = x + w / 2.0
            center_y = y + h / 2.0
        objects.append(
            DetectedObject(x, y, w, h, area, float(center_x), float(center_y))
        )

    objects.sort(key=lambda obj: obj.area, reverse=True)
    return objects[:max_objects]


APRILTAG_FAMILY = "tagStandard41h12"
_apriltag_detectors: dict[str, object] = {}
_apriltag_lock = threading.Lock()


def _get_apriltag_detector(family: str) -> object:
    with _apriltag_lock:
        detector = _apriltag_detectors.get(family)
        if detector is not None:
            return detector
        try:
            from pupil_apriltags import Detector
        except ImportError as exc:
            raise RuntimeError(
                "AprilTag detection needs the 'pupil-apriltags' package. "
                "Install it with 'pip install pupil-apriltags'."
            ) from exc
        detector = Detector(
            families=family,
            quad_decimate=1.0,
            refine_edges=True,
        )
        _apriltag_detectors[family] = detector
        return detector


def detect_apriltag_objects(
    frame: np.ndarray,
    *,
    family: str = APRILTAG_FAMILY,
    max_objects: int = OBJECT_MAX_COUNT,
    exclude_mask: np.ndarray | None = None,
) -> list[DetectedObject]:
    """Detect only AprilTags of the given family (default ``tagStandard41h12``).

    Used by auto-detect mode so the robot only reacts to a tag and ignores
    other non-white items on the table.  ``exclude_mask`` (same HxW shape) can
    zero out areas such as the robot arm.  Returns tags ordered largest first.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return []
    height, width = frame.shape[:2]
    if height < 8 or width < 8:
        return []

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    detector = _get_apriltag_detector(family)
    detections = detector.detect(gray)
    mirrored = False
    if not detections:
        # The rectified camera feed is horizontally mirrored to match the robot
        # axes, but AprilTags are not mirror-symmetric and will not decode in a
        # flipped image.  Retry on the un-mirrored frame and map results back.
        detections = detector.detect(cv.flip(gray, 1))
        mirrored = bool(detections)

    objects: list[DetectedObject] = []
    for detection in detections:
        corners = np.asarray(detection.corners, dtype=np.float64)
        center_x, center_y = (float(value) for value in detection.center)
        if mirrored:
            corners[:, 0] = (width - 1) - corners[:, 0]
            center_x = (width - 1) - center_x
        if exclude_mask is not None and exclude_mask.shape[:2] == (height, width):
            mask_x = min(width - 1, max(0, round(center_x)))
            mask_y = min(height - 1, max(0, round(center_y)))
            if exclude_mask[mask_y, mask_x] > 0:
                continue
        min_x, min_y = corners.min(axis=0)
        max_x, max_y = corners.max(axis=0)
        x0 = max(0, int(math.floor(min_x)))
        y0 = max(0, int(math.floor(min_y)))
        x1 = min(width - 1, int(math.ceil(max_x)))
        y1 = min(height - 1, int(math.ceil(max_y)))
        area = float(cv.contourArea(corners.astype(np.float32)))
        objects.append(
            DetectedObject(
                x0,
                y0,
                x1 - x0,
                y1 - y0,
                area,
                center_x,
                center_y,
                int(detection.tag_id),
            )
        )

    objects.sort(key=lambda obj: obj.area, reverse=True)
    return objects[:max_objects]


GRIPPER_DARK_THRESHOLD = 85
GRIPPER_SEARCH_RADIUS_MM = 35.0
GRIPPER_MIN_PIXELS = 120


def detect_black_gripper_center(
    frame: np.ndarray,
    expected_px: tuple[float, float],
    exclude_boxes: tuple[tuple[float, float, float, float], ...] = (),
    *,
    search_radius_px: int = 52,
    dark_threshold: int = GRIPPER_DARK_THRESHOLD,
    min_pixels: int = GRIPPER_MIN_PIXELS,
    reference_px: tuple[float, float] | None = None,
    keep_fraction: float = 0.55,
    weight_sigma_px: float | None = None,
) -> tuple[float, float] | None:
    """Estimate the centre of the black gripper jaws near a predicted pixel.

    Experimental helper for visual-servo alignment.  It looks at dark pixels
    inside a circular window centred on ``expected_px`` (the FK-predicted TCP
    pixel).  ``exclude_boxes`` (x0, y0, x1, y1) let callers ignore the AprilTag
    or other dark clutter.  ``reference_px`` is a pixel on the arm side (e.g.
    the elbow); dark pixels are kept only on the gripper side of the arm (at
    least ``keep_fraction`` of the way from the reference to ``expected_px``),
    which removes the attached arm from the centroid so the result follows the
    black jaws rather than the arm.  An optional Gaussian weight around
    ``expected_px`` can be enabled with ``weight_sigma_px``; it is off by
    default so the measured centre reflects the real jaw position instead of
    being pulled back toward the FK-predicted TCP.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return None
    height, width = frame.shape[:2]
    if height < 8 or width < 8 or search_radius_px <= 0:
        return None

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    cx, cy = float(expected_px[0]), float(expected_px[1])
    x0 = max(0, int(math.floor(cx - search_radius_px)))
    x1 = min(width, int(math.ceil(cx + search_radius_px)) + 1)
    y0 = max(0, int(math.floor(cy - search_radius_px)))
    y1 = min(height, int(math.ceil(cy + search_radius_px)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None

    roi = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (roi < dark_threshold) & (
        (xx - cx) ** 2 + (yy - cy) ** 2 <= search_radius_px ** 2
    )
    for box in exclude_boxes:
        bx0, by0, bx1, by1 = (int(round(value)) for value in box)
        ix0 = max(x0, bx0) - x0
        ix1 = min(x1, bx1) - x0
        iy0 = max(y0, by0) - y0
        iy1 = min(y1, by1) - y0
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0:iy1, ix0:ix1] = False

    if int(np.count_nonzero(mask)) < min_pixels:
        return None
    ys, xs = np.nonzero(mask)
    px = xs.astype(np.float64) + x0
    py = ys.astype(np.float64) + y0

    if reference_px is not None:
        rx, ry = float(reference_px[0]), float(reference_px[1])
        vx, vy = cx - rx, cy - ry
        axis_length = math.hypot(vx, vy)
        if axis_length > 1e-6:
            ux, uy = vx / axis_length, vy / axis_length
            projection = (px - rx) * ux + (py - ry) * uy
            keep = projection >= keep_fraction * axis_length
            if int(np.count_nonzero(keep)) >= min_pixels:
                px, py = px[keep], py[keep]

    if weight_sigma_px and weight_sigma_px > 0:
        weights = np.exp(
            -((px - cx) ** 2 + (py - cy) ** 2) / (2.0 * weight_sigma_px ** 2)
        )
        total = float(weights.sum())
        if total <= 1e-9:
            return None
        return (
            float((px * weights).sum() / total),
            float((py * weights).sum() / total),
        )
    return float(px.mean()), float(py.mean())


def _draw_tick(
    display: np.ndarray,
    center_x: float,
    center_y: float,
    width: float,
    height: float,
) -> None:
    span = max(width, height)
    size = max(7.0, min(22.0, span * 0.32)) if span > 0 else 12.0
    points = np.array(
        [
            [center_x - size, center_y + size * 0.05],
            [center_x - size * 0.2, center_y + size * 0.85],
            [center_x + size, center_y - size * 0.75],
        ],
        dtype=np.int32,
    )
    cv.polylines(display, [points], False, (0, 255, 0), 3, cv.LINE_AA)


def draw_object_detections(
    display: np.ndarray,
    objects: list[DetectedObject],
    picked_index: int | None = None,
    picked_center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw bounding boxes for detected objects and a tick on the picked one."""
    for index, obj in enumerate(objects):
        picked = picked_index == index
        color = (0, 190, 0) if picked else (0, 200, 255)
        cv.rectangle(
            display,
            (obj.x, obj.y),
            (obj.x + obj.width, obj.y + obj.height),
            color,
            2 if picked else 1,
            cv.LINE_AA,
        )
        label = f"ID {obj.tag_id}" if obj.tag_id is not None else f"#{index + 1}"
        cv.putText(
            display,
            label,
            (obj.x, max(14, obj.y - 6)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv.LINE_AA,
        )
        if picked:
            _draw_tick(display, obj.center_x, obj.center_y, obj.width, obj.height)

    if picked_center is not None and picked_index is None:
        _draw_tick(display, picked_center[0], picked_center[1], 0, 0)
    return display


def detect_robot_body_seam_angle(
    frame: np.ndarray, origin: tuple[float, float]
) -> float | None:
    """Estimate the outward J1 heading from the black/white body seam."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return None
    gray = cv.cvtColor(cv.GaussianBlur(frame, (3, 3), 0), cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 35, 110)
    lines = cv.HoughLinesP(
        edges, 1, np.pi / 360, threshold=18, minLineLength=30, maxLineGap=12
    )
    if lines is None:
        return None

    height, width = gray.shape
    best_direction = None
    best_score = float("-inf")
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < 30:
            continue
        endpoint_distances = (
            math.hypot(x1 - origin[0], y1 - origin[1]),
            math.hypot(x2 - origin[0], y2 - origin[1]),
        )
        line_distance = abs(
            dx / length * (origin[1] - y1) - dy / length * (origin[0] - x1)
        )
        if (
            line_distance > 20
            or min(endpoint_distances) > 60
            or max(endpoint_distances) < 45
        ):
            continue

        if endpoint_distances[0] <= endpoint_distances[1]:
            near_x, near_y = float(x1), float(y1)
            far_x, far_y = float(x2), float(y2)
        else:
            near_x, near_y = float(x2), float(y2)
            far_x, far_y = float(x1), float(y1)
        outward = ((far_x - near_x) / length, (far_y - near_y) / length)
        normal = (-outward[1], outward[0])
        near_distance = min(endpoint_distances)
        start_distance = max(3.0, 15.0 - near_distance)
        end_distance = min(length, 110.0 - near_distance)
        if end_distance - start_distance < 22:
            continue
        sample_distances = np.linspace(start_distance, end_distance, 16)

        contrast_scores = []
        for offset in (5.0, 8.0, 11.0):
            center_x = near_x + sample_distances * outward[0]
            center_y = near_y + sample_distances * outward[1]
            plus_x = np.rint(center_x + offset * normal[0]).astype(np.intp)
            plus_y = np.rint(center_y + offset * normal[1]).astype(np.intp)
            minus_x = np.rint(center_x - offset * normal[0]).astype(np.intp)
            minus_y = np.rint(center_y - offset * normal[1]).astype(np.intp)
            valid = (
                (plus_x >= 0) & (plus_x < width) & (plus_y >= 0) & (plus_y < height)
                & (minus_x >= 0) & (minus_x < width) & (minus_y >= 0) & (minus_y < height)
            )
            if np.count_nonzero(valid) < math.ceil(sample_distances.size * 0.75):
                continue
            contrast = (
                gray[plus_y[valid], plus_x[valid]].astype(np.float32)
                - gray[minus_y[valid], minus_x[valid]].astype(np.float32)
            )
            consistency = abs(float(np.mean(contrast)))
            support = np.count_nonzero(np.abs(contrast) >= 30) / contrast.size
            contrast_scores.append(consistency * support)
        if not contrast_scores:
            continue
        contrast_score = max(contrast_scores)
        if contrast_score < 25:
            continue
        score = contrast_score + length * 0.25 - line_distance * 2
        if score > best_score:
            best_score, best_direction = score, outward

    if best_direction is None:
        return None
    pixel_dx, pixel_dy = best_direction
    axis_x, axis_y = -pixel_dy, -pixel_dx
    return math.atan2(axis_y, axis_x)


def encode_rgb_ppm(frame: np.ndarray) -> bytes | None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    height, width = frame.shape[:2]
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + frame.tobytes()


def _edge_segments(frame: np.ndarray) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (3, 3), 0)
    height, width = gray.shape
    scale = min(width / 1080.0, height / 720.0)
    horizontal: set[tuple[int, int, int]] = set()
    vertical: set[tuple[int, int, int]] = set()

    for low, high in ((30, 100), (50, 150), (70, 180)):
        edges = cv.Canny(gray, low, high)
        lines = cv.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=max(8, round(10 * scale)),
            minLineLength=max(8, round(12 * scale)),
            maxLineGap=max(4, round(8 * scale)),
        )
        if lines is None:
            continue

        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) >= 12 * scale and abs(dy) <= max(3 * scale, abs(dx) * 0.16):
                horizontal.add((round(min(x1, x2)), round(max(x1, x2)), round((y1 + y2) / 2)))
            elif abs(dy) >= 12 * scale and abs(dx) <= max(3 * scale, abs(dy) * 0.16):
                vertical.add((round((x1 + x2) / 2), round(min(y1, y2)), round(max(y1, y2))))

    return (
        [(float(x1), float(x2), float(y), float(x2 - x1)) for x1, x2, y in horizontal],
        [(float(x), float(y1), float(y2), float(y2 - y1)) for x, y1, y2 in vertical],
    )


def _patch_mean(gray: np.ndarray, x: float, y: float, sx: int, sy: int, scale: float) -> float:
    near = max(2, round(3 * scale))
    far = max(near + 2, round(13 * scale))
    x1, x2 = sorted((round(x + sx * near), round(x + sx * far)))
    y1, y2 = sorted((round(y + sy * near), round(y + sy * far)))
    patch = gray[max(0, y1):min(gray.shape[0], y2), max(0, x1):min(gray.shape[1], x2)]
    return float(patch.mean()) if patch.size else 0.0


def _find_inner_corner_candidates(
    gray: np.ndarray,
    horizontal: list[tuple[float, ...]],
    vertical: list[tuple[float, ...]],
    sx: int,
    sy: int,
    region: tuple[float, float, float, float],
    scale: float,
) -> list[CornerCandidate]:
    height, width = gray.shape
    rx0, rx1, ry0, ry1 = region
    min_x, max_x = rx0 * width, rx1 * width
    min_y, max_y = ry0 * height, ry1 * height
    max_gap = 16 * scale
    min_arm = 8 * scale
    max_arm = 100 * scale
    margin = round(14 * scale)
    candidates: list[CornerCandidate] = []

    local_horizontal = [
        line for line in horizontal
        if min_x <= (line[0] + line[1]) / 2 <= max_x and min_y <= line[2] <= max_y
    ]
    local_vertical = [
        line for line in vertical
        if min_x <= line[0] <= max_x and min_y <= (line[1] + line[2]) / 2 <= max_y
    ]

    for x1, x2, line_y, _length in local_horizontal:
        for line_x, y1, y2, _length in local_vertical:
            x, y = line_x, line_y
            if not (margin <= x < width - margin and margin <= y < height - margin):
                continue

            horizontal_gap = max(x1 - x, 0.0, x - x2)
            vertical_gap = max(y1 - y, 0.0, y - y2)
            horizontal_inward = x2 - x if sx > 0 else x - x1
            vertical_inward = y2 - y if sy > 0 else y - y1
            if (
                horizontal_gap > max_gap
                or vertical_gap > max_gap
                or not min_arm <= horizontal_inward <= max_arm
                or not min_arm <= vertical_inward <= max_arm
            ):
                continue

            quadrants = (
                _patch_mean(gray, x, y, -sx, -sy, scale),
                _patch_mean(gray, x, y, sx, -sy, scale),
                _patch_mean(gray, x, y, -sx, sy, scale),
                _patch_mean(gray, x, y, sx, sy, scale),
            )
            inside = quadrants[3]
            surrounding = quadrants[:3]
            if inside < 85 or sum(value < 150 for value in surrounding) < 2:
                continue

            contrast = inside - sum(surrounding) / 3
            balance = min(horizontal_inward, vertical_inward) / max(horizontal_inward, vertical_inward)
            score = contrast + 10 * balance - 0.5 * (horizontal_gap + vertical_gap)
            for index, candidate in enumerate(candidates):
                if abs(candidate.x - x) <= 4 * scale and abs(candidate.y - y) <= 4 * scale:
                    if score > candidate.score:
                        candidates[index] = CornerCandidate(
                            score, x, y, (x1, x2, line_y), (line_x, y1, y2)
                        )
                    break
            else:
                candidates.append(CornerCandidate(score, x, y, (x1, x2, line_y), (line_x, y1, y2)))

    return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[:8]


def _fit_line(points: list[tuple[float, float]]) -> tuple[tuple[float, float, float], float]:
    points_array = np.asarray(points, dtype=np.float32)
    vx, vy, x0, y0 = (float(value) for value in cv.fitLine(points_array, cv.DIST_L2, 0, 0.01, 0.01).flatten())
    a, b = -vy, vx
    norm = math.hypot(a, b)
    a, b = a / norm, b / norm
    c = -(a * x0 + b * y0)
    residual = float(np.mean(np.abs(points_array @ np.asarray((a, b), dtype=np.float32) + c)))
    return (a, b, c), residual


def _fit_vertical_border_line(
    segments: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], float]:
    points = [
        point
        for x, y1, y2 in segments
        for point in ((x, y1), (x, y2))
    ]
    return _fit_line(points)


def _fit_horizontal_border_line(
    segments: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], float]:
    points = [
        point
        for x1, x2, y in segments
        for point in ((x1, y), (x2, y))
    ]
    return _fit_line(points)


def _intersect_lines(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> tuple[float, float] | None:
    a1, b1, c1 = first
    a2, b2, c2 = second
    determinant = a1 * b2 - a2 * b1
    if abs(determinant) < 1e-8:
        return None
    return (
        (b1 * c2 - b2 * c1) / determinant,
        (c1 * a2 - c2 * a1) / determinant,
    )


def _rectify_corners(
    combination: tuple[CornerCandidate, ...],
    frame_shape: tuple[int, ...],
) -> tuple[list[tuple[float, float]], float] | None:
    top_left, top_right, bottom_right, bottom_left = combination
    top, top_error = _fit_horizontal_border_line([top_left.horizontal, top_right.horizontal])
    right, right_error = _fit_vertical_border_line([top_right.vertical, bottom_right.vertical])
    bottom, bottom_error = _fit_horizontal_border_line([bottom_right.horizontal, bottom_left.horizontal])
    left, left_error = _fit_vertical_border_line([bottom_left.vertical, top_left.vertical])

    corners = [
        _intersect_lines(top, left),
        _intersect_lines(top, right),
        _intersect_lines(bottom, right),
        _intersect_lines(bottom, left),
    ]
    if any(corner is None for corner in corners):
        return None
    fitted = [corner for corner in corners if corner is not None]
    scale = min(frame_shape[1] / 1080.0, frame_shape[0] / 720.0)
    if any(
        math.dist((candidate.x, candidate.y), point) > 40 * scale
        for candidate, point in zip(combination, fitted)
    ):
        return None
    contour = np.asarray(fitted, dtype=np.float32).reshape((-1, 1, 2))
    if not cv.isContourConvex(contour):
        return None
    if abs(cv.contourArea(contour)) < frame_shape[0] * frame_shape[1] * 0.15:
        return None
    return fitted, top_error + right_error + bottom_error + left_error


def detect_viewport_corners(frame: np.ndarray) -> list[tuple[float, float]] | None:
    """Fit the four viewport borders from the parallel edges of its corner markers."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    horizontal, vertical = _edge_segments(frame)
    scale = min(frame.shape[1] / 1080.0, frame.shape[0] / 720.0)
    corner_candidates = []
    for _name, sx, sy, region in CORNER_SPECS:
        candidates = _find_inner_corner_candidates(gray, horizontal, vertical, sx, sy, region, scale)
        if not candidates:
            return None
        corner_candidates.append(candidates)

    best_corners: list[tuple[float, float]] | None = None
    best_score = float("-inf")
    target_aspect = VIEWPORT_WIDTH_CM / VIEWPORT_HEIGHT_CM
    for combination in itertools.product(*corner_candidates):
        result = _rectify_corners(combination, frame.shape)
        if result is None:
            continue
        corners, line_error = result

        top_width = np.linalg.norm(np.subtract(corners[1], corners[0]))
        bottom_width = np.linalg.norm(np.subtract(corners[2], corners[3]))
        right_height = np.linalg.norm(np.subtract(corners[2], corners[1]))
        left_height = np.linalg.norm(np.subtract(corners[3], corners[0]))
        mean_height = (right_height + left_height) / 2
        if mean_height <= 0:
            continue

        image_aspect = (top_width + bottom_width) / (2 * mean_height)
        aspect_penalty = 200 * abs(math.log(image_aspect / target_aspect))
        score = sum(candidate.score for candidate in combination) - aspect_penalty - 5 * line_error
        if score > best_score:
            best_score = score
            best_corners = corners

    return best_corners


class CoordinatePicker:
    def __init__(self) -> None:
        self.point_a: tuple[int, int, float, float] | None = None
        self.point_b: tuple[int, int, float, float] | None = None
        self.active = False

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if not self.active or event not in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN):
            return
        if not (0 <= x < RECTIFIED_WIDTH and 0 <= y < RECTIFIED_HEIGHT):
            return

        board_x_mm = x * VIEWPORT_WIDTH_CM * 10 / (RECTIFIED_WIDTH - 1) * DISTANCE_SCALE_FACTOR
        board_y_mm = y * VIEWPORT_HEIGHT_CM * 10 / (RECTIFIED_HEIGHT - 1) * DISTANCE_SCALE_FACTOR
        point = (x, y, board_x_mm, board_y_mm)
        if event == cv.EVENT_RBUTTONDOWN:
            self.point_a = point
            self.point_b = None
            print(f"Point A: X={board_x_mm:.1f} mm, Y={board_y_mm:.1f} mm; set B with a left click.")
        else:
            self.point_b = point
            if self.point_a is None:
                print("Point B set. Set point A with a right click.")
            else:
                print(f"Distance A-B: {self.distance_mm:.1f} mm")

    @property
    def distance_mm(self) -> float | None:
        if self.point_a is None or self.point_b is None:
            return None
        return math.hypot(
            self.point_b[2] - self.point_a[2],
            self.point_b[3] - self.point_a[3],
        )

    def clear(self) -> None:
        self.point_a = None
        self.point_b = None

    def draw(self, frame: np.ndarray) -> np.ndarray:
        display = frame.copy()
        for label, point, color in (
            ("A", self.point_a, (0, 255, 255)),
            ("B", self.point_b, (0, 0, 255)),
        ):
            if point is None:
                continue
            x, y = point[:2]
            cv.drawMarker(display, (x, y), color, cv.MARKER_CROSS, 18, 2)
            cv.putText(
                display,
                label,
                (min(x + 10, display.shape[1] - 15), max(y - 8, 48)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

        distance = self.distance_mm
        status = (
            f"A-B distance: {distance:.1f} mm"
            if distance is not None
            else "Right-click A, left-click B | C clears points"
        )
        cv.rectangle(display, (0, 0), (display.shape[1], 38), (0, 0, 0), 0)
        cv.putText(display, status, (10, 27), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return display


def _draw_translucent_band(
    display: np.ndarray, y_start: int, y_end: int, alpha: float = 0.0
) -> None:
    """Darken a horizontal band so text stays readable without hiding the frame."""
    height = display.shape[0]
    y_start = max(0, min(height, y_start))
    y_end = max(y_start, min(height, y_end))
    if y_end <= y_start:
        return
    display[y_start:y_end] = cv.convertScaleAbs(display[y_start:y_end], alpha=1.0 - alpha)


class RobotCameraPicker:
    def __init__(self) -> None:
        self.origin: tuple[float, float] | None = None
        self.frame_angle_rad = 0.0
        self.xy_offset_mm: tuple[float, float] = (0.0, 0.0)
        self.selected: tuple[int, int, float, float] | None = None
        self.boundary_segments: BoundarySegments = []
        self.geometric_segments: BoundarySegments = []
        self.plane_z_mm = 0.0
        self.active = False

    def pixel_to_robot_mm(self, x: float, y: float) -> tuple[float, float]:
        """Convert a rectified pixel using the calibrated origin, angle and bias."""
        if self.origin is None:
            raise ValueError("The J1 origin must be calibrated first.")
        return rectified_pixel_to_robot_mm(
            x, y, self.origin, self.frame_angle_rad, self.xy_offset_mm
        )

    def robot_mm_to_pixel(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        """Convert robot XY back to a rectified pixel (inverse of the above)."""
        if self.origin is None:
            raise ValueError("The J1 origin must be calibrated first.")
        return robot_mm_to_rectified_pixel(
            x_mm, y_mm, self.origin, self.frame_angle_rad, self.xy_offset_mm
        )

    def update_boundary(
        self,
        segments: BoundarySegments,
        plane_z_mm: float,
        geometric_segments: BoundarySegments | None = None,
    ) -> None:
        self.boundary_segments = segments
        self.geometric_segments = geometric_segments or []
        self.plane_z_mm = plane_z_mm

    def calibrate_frame_axis(self, x: int, y: int) -> float | None:
        if self.origin is None:
            return None
        axis_x, axis_y = rectified_pixel_to_robot_mm(x, y, self.origin)
        if math.hypot(axis_x, axis_y) < 40:
            return None
        self.frame_angle_rad = -math.atan2(axis_y, axis_x)
        self.selected = None
        return self.frame_angle_rad

    def calibrate_frame_heading(self, raw_heading_rad: float) -> float:
        self.frame_angle_rad = -raw_heading_rad
        self.selected = None
        return self.frame_angle_rad

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if not self.active or not (0 <= x < RECTIFIED_WIDTH and 0 <= y < RECTIFIED_HEIGHT):
            return
        if event == cv.EVENT_RBUTTONDOWN:
            self.origin = (float(x), float(y))
            self.xy_offset_mm = (0.0, 0.0)
            self.selected = None
        elif event == cv.EVENT_LBUTTONDOWN and self.origin is not None:
            robot_x, robot_y = self.pixel_to_robot_mm(x, y)
            self.selected = (x, y, robot_x, robot_y)

    def draw(
        self, frame: np.ndarray, current_position_mm: tuple[float, float] | None = None
    ) -> np.ndarray:
        display = frame.copy()
        if self.origin is not None:
            for start, end in self.geometric_segments:
                start_px = self.robot_mm_to_pixel(start[0] * 1000, start[1] * 1000)
                end_px = self.robot_mm_to_pixel(end[0] * 1000, end[1] * 1000)
                cv.line(
                    display,
                    tuple(round(value) for value in start_px),
                    tuple(round(value) for value in end_px),
                    (255, 190, 0),
                    1,
                    cv.LINE_AA,
                )
            for start, end in self.boundary_segments:
                start_px = self.robot_mm_to_pixel(start[0] * 1000, start[1] * 1000)
                end_px = self.robot_mm_to_pixel(end[0] * 1000, end[1] * 1000)
                cv.line(
                    display,
                    tuple(round(value) for value in start_px),
                    tuple(round(value) for value in end_px),
                    (0, 140, 255),
                    2,
                    cv.LINE_AA,
                )
            origin_px = tuple(round(value) for value in self.origin)
            cv.drawMarker(display, origin_px, (255, 255, 0), cv.MARKER_CROSS, 22, 2)
            cv.putText(
                display, "J1 origin", (min(origin_px[0] + 10, display.shape[1] - 100), max(origin_px[1] - 10, 52)),
                cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2,
            )
            frame_axis_px = self.robot_mm_to_pixel(80.0, 0.0)
            cv.arrowedLine(
                display,
                tuple(round(value) for value in self.robot_mm_to_pixel(0.0, 0.0)),
                tuple(round(value) for value in frame_axis_px),
                (0, 255, 0),
                2,
                cv.LINE_AA,
                tipLength=0.2,
            )
            cv.putText(
                display, "J1=0°", (round(frame_axis_px[0]) + 6, round(frame_axis_px[1])),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
            )
            if current_position_mm is not None:
                tcp_px = self.robot_mm_to_pixel(*current_position_mm)
                tcp_px = tuple(round(value) for value in tcp_px)
                cv.circle(display, tcp_px, 8, (0, 0, 255), -1, cv.LINE_AA)
                cv.circle(display, tcp_px, 10, (255, 255, 255), 1, cv.LINE_AA)

        if self.selected is not None:
            x, y, robot_x, robot_y = self.selected
            cv.drawMarker(display, (x, y), (0, 255, 255), cv.MARKER_CROSS, 18, 2)
            status = f"X={robot_x:.1f}, Y={robot_y:.1f}, Z={self.plane_z_mm:.1f} mm · Enter moves"
        elif self.origin is None:
            status = "Right-click the J1 axis to calibrate the camera origin"
        else:
            status = (
                f"Z={self.plane_z_mm:.1f} mm · left-click target, Enter moves · "
                "right-click recalibrates origin"
            )
        _draw_translucent_band(display, 0, 38)
        cv.putText(display, status, (10, 27), cv.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        _draw_translucent_band(display, display.shape[0] - 25, display.shape[0])
        cv.putText(
            display, "Orange: centered IK estimate  |  Cyan: geometric max  |  Red dot: TCP estimate",
            (10, display.shape[0] - 7), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )
        return display


class RectifiedCameraFeed:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._frame: np.ndarray | None = None
        self._status = "Camera stopped."
        self._active = False
        self._thread: threading.Thread | None = None
        self._state = "stopped"
        self._restart_requested = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def running(self) -> bool:
        return self.state in ("starting", "running", "stopping")

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._state == "running" and self._active

    def start(self) -> None:
        with self._lock:
            if self._state in ("starting", "running"):
                return
            if self._state == "stopping":
                self._restart_requested = True
                self._status = "Camera restart queued until the current stream closes."
                return
            if self._state == "error":
                self._frame = None
                self._active = False
            self._restart_requested = False
            self._stop_event.clear()
            self._state = "starting"
            self._frame = None
            self._status = "Starting camera…"
            self._active = False
            self._launch_locked()

    def stop(self) -> None:
        with self._lock:
            self._restart_requested = False
            if self._state in ("starting", "running"):
                self._state = "stopping"
                self._status = "Stopping camera…"
                self._stop_event.set()
            elif self._state == "error":
                self._state = "stopped"
                self._frame = None
                self._status = "Camera stopped."
                self._active = False

    def snapshot(self) -> tuple[np.ndarray | None, str, bool]:
        with self._lock:
            frame = self._frame.copy() if self._frame is not None else None
            return frame, self._status, self._active

    def _publish(self, frame: np.ndarray | None, status: str, active: bool) -> None:
        with self._lock:
            if self._state == "stopping":
                return
            self._frame = frame.copy() if frame is not None else None
            self._status = status
            self._active = active

    def _launch_locked(self) -> None:
        self._thread = threading.Thread(
            target=self._capture, name="rectified-camera-feed", daemon=True
        )
        try:
            self._thread.start()
        except Exception as exc:
            self._thread = None
            self._state = "error"
            self._status = f"Camera thread could not start: {exc}"

    def _capture(self) -> None:
        cap = None
        transform = None
        frame_number = 0
        failed = False
        try:
            cap = cv.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                self._publish(None, f"Cannot open camera {CAMERA_INDEX}.", False)
                failed = True
                return

            cap.set(cv.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv.CAP_PROP_FPS, 30)
            with self._lock:
                if self._state == "starting":
                    self._state = "running"

            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    self._publish(None, "Cannot read a frame from the camera.", False)
                    failed = True
                    return

                if transform is None and frame_number % DETECTION_INTERVAL == 0:
                    corners = detect_viewport_corners(frame)
                    if corners is not None:
                        source = np.asarray(corners, dtype=np.float32)
                        target = np.asarray(
                            [
                                [0, 0],
                                [RECTIFIED_WIDTH - 1, 0],
                                [RECTIFIED_WIDTH - 1, RECTIFIED_HEIGHT - 1],
                                [0, RECTIFIED_HEIGHT - 1],
                            ],
                            dtype=np.float32,
                        )
                        transform = cv.getPerspectiveTransform(source, target)

                if transform is None:
                    display = _show_detection_message(frame)
                    status = "Looking for the four workspace corner markers…"
                else:
                    display = cv.warpPerspective(frame, transform, (RECTIFIED_WIDTH, RECTIFIED_HEIGHT))
                    display = cv.flip(display, 1)
                    status = "Workspace rectified and mirrored to match the robot's top-down axes."
                self._publish(display, status, transform is not None)
                frame_number += 1
        except Exception as exc:
            self._publish(None, f"Camera error: {exc}", False)
            failed = True
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                if self._restart_requested:
                    self._restart_requested = False
                    self._stop_event.clear()
                    self._state = "starting"
                    self._frame = None
                    self._status = "Restarting camera…"
                    self._active = False
                    self._launch_locked()
                elif self._stop_event.is_set():
                    self._state = "stopped"
                    self._frame = None
                    self._status = "Camera stopped."
                    self._active = False
                elif failed:
                    self._state = "error"
                else:
                    self._state = "stopped"
                    self._status = "Camera stopped."
                    self._active = False


def _show_detection_message(frame: np.ndarray) -> np.ndarray:
    display = frame.copy()
    message = "Looking for the four black corner markers..."
    cv.rectangle(display, (0, 0), (display.shape[1], 34), (0, 0, 0), -1)
    cv.putText(display, message, (10, 24), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return display


def main() -> int:
    cap = cv.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Cannot open camera {CAMERA_INDEX}.", file=sys.stderr)
        return 1

    cap.set(cv.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv.CAP_PROP_FPS, 30)

    window_name = "Rectified viewport coordinate picker"
    cv.namedWindow(window_name, cv.WINDOW_AUTOSIZE)
    print(
        f"Distance scale correction: {DISTANCE_SCALE_FACTOR:.4f} "
        f"({SCALE_REFERENCE_MEASURED_MM:g} mm measured as {SCALE_REFERENCE_ACTUAL_MM:g} mm)."
    )
    print("Right-click to set A, left-click to set B. Press C to clear points, R to redetect, or Q to quit.")
    picker = CoordinatePicker()
    cv.setMouseCallback(window_name, picker.on_mouse)
    transform = None
    frame_number = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read a frame from the camera.", file=sys.stderr)
                return 1

            if transform is None and frame_number % DETECTION_INTERVAL == 0:
                corners = detect_viewport_corners(frame)
                if corners is not None:
                    source = np.asarray(corners, dtype=np.float32)
                    target = np.asarray(
                        [
                            [0, 0],
                            [RECTIFIED_WIDTH - 1, 0],
                            [RECTIFIED_WIDTH - 1, RECTIFIED_HEIGHT - 1],
                            [0, RECTIFIED_HEIGHT - 1],
                        ],
                        dtype=np.float32,
                    )
                    transform = cv.getPerspectiveTransform(source, target)
                    picker.active = True
                    print(f"Detected viewport corners: {[(round(x), round(y)) for x, y in corners]}")
                    print(
                        f"Corrected feed: {VIEWPORT_WIDTH_CM:g} x {VIEWPORT_HEIGHT_CM:g} cm. "
                        "Right-click A and left-click B to measure."
                    )

            if transform is None:
                display = _show_detection_message(frame)
            else:
                rectified = cv.warpPerspective(frame, transform, (RECTIFIED_WIDTH, RECTIFIED_HEIGHT))
                display = picker.draw(rectified)

            cv.imshow(window_name, display)
            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                transform = None
                picker.active = False
                picker.clear()
                frame_number = -1
            elif key in (ord("c"), ord("C")):
                picker.clear()

            frame_number += 1
    finally:
        cap.release()
        cv.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
