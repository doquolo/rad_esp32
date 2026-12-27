import json
import math
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2 as cv
import numpy as np

from camera import (
    RECTIFIED_HEIGHT,
    RECTIFIED_WIDTH,
    ROBOT_VIEWPORT_HEIGHT_MM,
    RectifiedCameraFeed,
    RobotCameraPicker,
    detect_black_gripper_center,
    detect_robot_body_seam_angle,
    detect_workspace_objects,
    encode_rgb_ppm,
    rectified_pixel_to_robot_mm,
    robot_mm_to_rectified_pixel,
    validate_camera_origin_px,
)
from dashboard import IK_2D_BOUNDARY_REFINE_M, RobotDashboard
from invkin import (
    IK_PATH_MAX_JOINT_STEP_DEG,
    ArmIK,
    TCP_CALIBRATION_SIDE_QUOTA,
    average_tcp_calibration_corrections,
    default_geometry,
    fit_tcp_calibration,
    j1_ik_to_servo_degrees,
    j1_servo_to_ik_degrees,
    parse_urdf_geometry,
    sample_path,
    solve_adaptive_path,
    tcp_calibration_missing_sides,
    tcp_calibration_quota_complete,
    tcp_calibration_side_counts,
    tcp_side_from_xy,
    tool_xy_offset_correction,
    validate_tcp_calibration_samples,
    validate_j1_calibration,
)


class AdaptivePathTests(unittest.TestCase):
    @staticmethod
    def solve(point, _reference):
        return [point[0], 0.0, 0.0, 0.0], "ok"

    def test_refines_large_joint_steps_until_the_limit(self):
        samples = [((0.0, 0.0, 0.0), 0), ((16.0, 0.0, 0.0), 1)]
        path, max_jump, limit_reached = solve_adaptive_path(
            samples, self.solve, lambda q: q, [0.0, 0.0, 0.0, 0.0],
            max_joint_step_deg=2.0, max_samples=100
        )

        self.assertEqual(len(path), 9)
        self.assertLessEqual(max_jump, 2.0)
        self.assertFalse(limit_reached)

    def test_reports_when_sample_limit_prevents_refinement(self):
        samples = [((0.0, 0.0, 0.0), 0), ((16.0, 0.0, 0.0), 1)]
        path, max_jump, limit_reached = solve_adaptive_path(
            samples, self.solve, lambda q: q, [0.0, 0.0, 0.0, 0.0],
            max_joint_step_deg=2.0, max_samples=2
        )

        self.assertEqual(len(path), 2)
        self.assertEqual(max_jump, 16.0)
        self.assertTrue(limit_reached)


class PathSmoothingTests(unittest.TestCase):
    @staticmethod
    def _bounce_samples(step_mm: float):
        example = Path(__file__).parent / "examples" / "bounce_path.json"
        data = json.loads(example.read_text(encoding="utf-8"))
        waypoints = [tuple(value / 1000.0 for value in point) for point in data["waypoints_mm"]]
        return sample_path(
            waypoints,
            str(data["method"]).startswith("Spline"),
            step_mm / 1000.0,
            bool(data.get("closed", False)),
        )

    @staticmethod
    def _solve(samples, ik):
        return solve_adaptive_path(
            samples,
            ik.solve,
            lambda q: [math.degrees(value) for value in q],
            [0.0] * 4,
        )

    def test_resampling_equalizes_uneven_joint_steps(self):
        def solve(point, _reference):
            return [point[0], 0.0, 0.0, 0.0], "ok"

        samples = [((0.0, 0.0, 0.0), 0), ((0.1, 0.0, 0.0), None), ((1.0, 0.0, 0.0), 1)]
        path, _max_jump, limit_reached = solve_adaptive_path(
            samples, solve, lambda q: q, [0.0] * 4, max_joint_step_deg=10.0
        )

        steps = [abs(second["q"][0] - first["q"][0]) for first, second in zip(path, path[1:])]
        self.assertFalse(limit_reached)
        self.assertEqual(len(steps), 2)
        for step in steps:
            self.assertAlmostEqual(step, 0.5, places=6)
        self.assertEqual([entry["wp"] for entry in path], [0, None, 1])

    def test_bounce_example_path_is_reachable_smooth_and_bounded(self):
        ik = ArmIK(default_geometry())
        path, max_jump, limit_reached = self._solve(self._bounce_samples(35.0), ik)

        self.assertFalse(limit_reached)
        self.assertTrue(all(entry["ok"] for entry in path))
        self.assertLessEqual(max_jump, IK_PATH_MAX_JOINT_STEP_DEG)
        self.assertEqual({entry["wp"] for entry in path if entry["wp"] is not None}, {0, 1, 2, 3, 4})

        steps = []
        previous = None
        for entry in path:
            servo = [math.degrees(value) for value in entry["q"]]
            if previous is not None:
                steps.append(max(abs(a - b) for a, b in zip(servo, previous)))
            previous = servo
        self.assertLess(max(steps) / min(steps), 1.5)

        heights = [entry["p"][2] for entry in path]
        peaks = sum(
            1 for before, middle, after in zip(heights, heights[1:], heights[2:])
            if middle > before and middle >= after
        )
        self.assertGreaterEqual(peaks, 2)

    def test_finer_path_step_produces_more_commands(self):
        ik = ArmIK(default_geometry())
        coarse, _jump, _limited = self._solve(self._bounce_samples(35.0), ik)
        fine, _jump, _limited = self._solve(self._bounce_samples(20.0), ik)

        self.assertGreater(len(fine), len(coarse))


class IKTopDownProjectionTests(unittest.TestCase):
    def test_xy_projection_round_trips_with_front_up_and_left_left(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.ik = SimpleNamespace(
            reach=lambda: 0.25,
            origin=(0.03, -0.02, 0.04),
        )
        cx, cy, _scale, to_screen, to_world = dashboard._ik_2d_transform(640, 480)
        target = (0.13, 0.06)

        px, py = to_screen(*target)
        x, y = to_world(px, py)

        self.assertAlmostEqual(x, target[0])
        self.assertAlmostEqual(y, target[1])
        self.assertLess(py, cy)
        self.assertLess(px, cx)


class CameraTcpCalibrationInteractionTests(unittest.TestCase):
    def test_clicking_a_sample_keeps_multi_point_calibration_active(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard._camera_image_region = (10, 20, 100, 50, 200, 100)
        dashboard.camera_picker = SimpleNamespace(active=True)
        dashboard._camera_calibrating_tcp = True
        dashboard.camera_action_status_var = SimpleNamespace(set=mock.Mock())
        dashboard._camera_capture_tcp_point = mock.Mock()
        dashboard.camera_canvas = SimpleNamespace(focus_set=mock.Mock())
        dashboard._render_camera_frame = mock.Mock()

        dashboard._camera_canvas_pick(SimpleNamespace(x=20, y=30, num=1))

        self.assertTrue(dashboard._camera_calibrating_tcp)
        dashboard._camera_capture_tcp_point.assert_called_once_with(20, 20)


class CameraGripperControlTests(unittest.TestCase):
    def test_camera_buttons_highlight_only_the_selected_endpoint(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.camera_grip_open_btn = mock.Mock()
        dashboard.camera_grip_close_btn = mock.Mock()

        for level, expected_open, expected_close in (
            (0, "GripActive.TButton", "TButton"),
            (100, "TButton", "GripActive.TButton"),
            (50, "TButton", "TButton"),
        ):
            dashboard.gripper_level_var = SimpleNamespace(get=lambda level=level: level)
            dashboard._camera_update_gripper_buttons()
            self.assertEqual(
                dashboard.camera_grip_open_btn.configure.call_args.kwargs["style"],
                expected_open,
            )
            self.assertEqual(
                dashboard.camera_grip_close_btn.configure.call_args.kwargs["style"],
                expected_close,
            )

    def test_safe_height_input_saves_valid_values_and_rejects_invalid_values(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.grip_clearance_mm = 10.0
        dashboard.grip_clearance_var = mock.Mock()
        dashboard.grip_clearance_var.get.side_effect = ["25", "0"]
        dashboard.camera_action_status_var = mock.Mock()
        dashboard._save_config = mock.Mock()

        self.assertTrue(dashboard._camera_commit_grip_clearance())
        self.assertEqual(dashboard.grip_clearance_mm, 25.0)
        dashboard._save_config.assert_called_once_with()

        self.assertFalse(dashboard._camera_commit_grip_clearance())
        self.assertEqual(dashboard.grip_clearance_mm, 25.0)
        dashboard.grip_clearance_var.set.assert_called_with("25")
        dashboard._save_config.assert_called_once_with()


class WorkspaceObjectDetectionTests(unittest.TestCase):
    def test_non_white_regions_are_detected_as_objects(self):
        frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        cv.rectangle(frame, (60, 70), (110, 120), (20, 20, 200), -1)

        objects = detect_workspace_objects(frame)

        self.assertEqual(len(objects), 1)
        obj = objects[0]
        self.assertAlmostEqual(obj.center_x, 85.0, delta=3)
        self.assertAlmostEqual(obj.center_y, 95.0, delta=3)
        self.assertLessEqual(obj.x, 60)
        self.assertGreaterEqual(obj.x + obj.width, 111)

    def test_blank_white_board_has_no_objects(self):
        frame = np.full((120, 160, 3), 255, dtype=np.uint8)
        self.assertEqual(detect_workspace_objects(frame), [])

    def test_invalid_frame_returns_empty_list(self):
        self.assertEqual(detect_workspace_objects(np.zeros((10, 10), dtype=np.uint8)), [])

    def test_exclude_mask_removes_robot_region(self):
        frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        cv.rectangle(frame, (60, 70), (110, 120), (20, 20, 200), -1)
        exclude = np.zeros((200, 300), dtype=np.uint8)
        exclude[60:130, 50:120] = 255

        self.assertEqual(detect_workspace_objects(frame, exclude_mask=exclude), [])


class GripperCenterDetectionTests(unittest.TestCase):
    def test_black_gripper_centroid_is_found(self):
        frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        cv.rectangle(frame, (110, 80), (150, 120), (10, 10, 10), -1)

        center = detect_black_gripper_center(frame, (130, 100), search_radius_px=60)

        self.assertIsNotNone(center)
        self.assertAlmostEqual(center[0], 130.0, delta=2)
        self.assertAlmostEqual(center[1], 100.0, delta=2)

    def test_excluded_tag_box_is_ignored(self):
        frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        cv.rectangle(frame, (110, 80), (150, 120), (10, 10, 10), -1)  # gripper
        cv.rectangle(frame, (160, 80), (200, 120), (10, 10, 10), -1)  # tag beside it

        center = detect_black_gripper_center(
            frame, (130, 100), [(154, 74, 206, 126)], search_radius_px=60
        )

        self.assertIsNotNone(center)
        self.assertAlmostEqual(center[0], 130.0, delta=2)

    def test_blank_frame_returns_none(self):
        frame = np.full((120, 160, 3), 255, dtype=np.uint8)
        self.assertIsNone(
            detect_black_gripper_center(frame, (80, 60), search_radius_px=40)
        )

    def test_reference_direction_ignores_arm_blob(self):
        frame = np.full((220, 360, 3), 255, dtype=np.uint8)
        cv.rectangle(frame, (110, 80), (150, 120), (10, 10, 10), -1)  # gripper at 130
        cv.rectangle(frame, (150, 96), (255, 104), (10, 10, 10), -1)  # arm to the right

        center = detect_black_gripper_center(
            frame, (130, 100), search_radius_px=70, reference_px=(230, 100)
        )

        self.assertIsNotNone(center)
        self.assertLess(abs(center[0] - 130.0), 8.0)


class AutopilotDwellTests(unittest.TestCase):
    @staticmethod
    def make_dashboard(dwell="5"):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard._autopilot_track = {}
        dashboard._camera_pick_place_active = False
        dashboard.cycle_thread = None
        dashboard._deposit_box_px = None
        dashboard.autopilot_dwell_seconds = float(dwell)
        dashboard.autopilot_dwell_var = SimpleNamespace(get=lambda: dwell)
        dashboard.picked = []
        dashboard._camera_autopilot_pick = lambda obj: dashboard.picked.append(obj)
        return dashboard

    def test_tag_must_hold_still_for_dwell_before_pick(self):
        dashboard = self.make_dashboard("5")
        tag = SimpleNamespace(tag_id=3, center_x=100.0, center_y=80.0)
        dashboard._camera_autopilot_update([tag], 10.0)
        dashboard._camera_autopilot_update([tag], 14.9)
        self.assertEqual(dashboard.picked, [])
        dashboard._camera_autopilot_update([tag], 15.1)
        self.assertEqual([obj.tag_id for obj in dashboard.picked], [3])

    def test_missing_tag_resets_dwell(self):
        dashboard = self.make_dashboard("5")
        tag = SimpleNamespace(tag_id=3, center_x=100.0, center_y=80.0)
        dashboard._camera_autopilot_update([tag], 0.0)
        dashboard._camera_autopilot_update([], 2.0)  # tag disappeared
        dashboard._camera_autopilot_update([tag], 4.0)  # reappears, dwell restarts
        dashboard._camera_autopilot_update([tag], 6.0)
        self.assertEqual(dashboard.picked, [])

    def test_tag_in_deposit_zone_is_ignored(self):
        dashboard = self.make_dashboard("5")
        dashboard._deposit_box_px = (90, 70, 120, 100)
        tag = SimpleNamespace(tag_id=7, center_x=100.0, center_y=80.0)
        dashboard._camera_autopilot_update([tag], 0.0)
        dashboard._camera_autopilot_update([tag], 10.0)
        self.assertEqual(dashboard.picked, [])

    def test_moving_tag_restarts_dwell(self):
        dashboard = self.make_dashboard("5")
        tag = SimpleNamespace(tag_id=1, center_x=100.0, center_y=80.0)
        dashboard._camera_autopilot_update([tag], 0.0)
        tag.center_x = 140.0
        dashboard._camera_autopilot_update([tag], 4.0)
        dashboard._camera_autopilot_update([tag], 6.0)
        self.assertEqual(dashboard.picked, [])

    def test_picks_tag_nearest_deposit_zone(self):
        dashboard = self.make_dashboard("5")
        dashboard._deposit_box_px = (300, 100, 340, 140)
        near_tag = SimpleNamespace(tag_id=2, center_x=360.0, center_y=120.0)
        far_tag = SimpleNamespace(tag_id=1, center_x=100.0, center_y=100.0)
        dashboard._camera_autopilot_update([far_tag, near_tag], 0.0)
        dashboard._camera_autopilot_update([far_tag, near_tag], 6.0)
        self.assertEqual([obj.tag_id for obj in dashboard.picked], [2])


class CameraPickAndPlaceRouteTests(unittest.TestCase):
    @staticmethod
    def make_dashboard():
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.ik_geom = default_geometry()
        dashboard.ik = ArmIK(dashboard.ik_geom)
        dashboard.ik_signs = [1.0] * 4
        dashboard.ik_offs = [0.0] * 4
        dashboard.min_deg = -90.0
        dashboard.max_deg = 90.0
        dashboard.j1_calibration = None
        dashboard.grip_clearance_mm = 10.0
        dashboard.gripper_open_deg = 180.0
        dashboard.gripper_close_deg = 17.0
        q0, _message = dashboard.ik.solve((0.12, 0.0, 0.10), [0.0] * 4)
        servo0 = dashboard._ik_q_to_servo(q0)
        dashboard.joint_values = {i + 1: v for i, v in enumerate(servo0)}
        dashboard.joint_values[5] = 180.0
        return dashboard

    def test_pick_and_place_route_closes_then_opens_gripper(self):
        dashboard = self.make_dashboard()

        instructions, _max_jump = dashboard._camera_pick_and_place_instructions(
            (120.0, 40.0, 0.0), (120.0, -40.0, 0.0), 40
        )

        raws = [ins.raw for ins in instructions]
        close_index = next(i for i, r in enumerate(raws) if r.startswith("J5 17"))
        open_index = next(i for i, r in enumerate(raws) if r.startswith("J5 180"))
        self.assertLess(close_index, open_index)
        self.assertTrue(any(ins.kind == "wait" for ins in instructions))
        self.assertTrue(any(r.startswith("MOVE ") for r in raws))

    def test_start_at_pick_skips_approach_and_closes_first(self):
        dashboard = self.make_dashboard()

        instructions, _max_jump = dashboard._camera_pick_and_place_instructions(
            (120.0, 40.0, 0.0), (120.0, -40.0, 0.0), 40, start_at_pick=True
        )

        raws = [ins.raw for ins in instructions]
        self.assertTrue(raws[0].startswith("J5 17"))
        open_index = next(i for i, r in enumerate(raws) if r.startswith("J5 180"))
        self.assertLess(0, open_index)
        self.assertTrue(any(r.startswith("MOVE ") for r in raws))

    def test_deposit_center_includes_plane_z(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard._deposit_box_px = (450, 240, 550, 280)
        picker = RobotCameraPicker()
        picker.origin = (500.0, 260.0)
        picker.frame_angle_rad = 0.0
        dashboard.camera_picker = picker

        deposit = dashboard._camera_deposit_center_mm(100.0)

        self.assertEqual(len(deposit), 3)
        self.assertEqual(deposit[2], 100.0)

    def test_deposit_height_does_not_raise_pick_approach(self):
        dashboard = self.make_dashboard()
        pick = (120.0, 40.0, 0.0)

        low, _ = dashboard._camera_pick_and_place_instructions(
            pick, (120.0, -40.0, 0.0), 40
        )
        high, _ = dashboard._camera_pick_and_place_instructions(
            pick, (120.0, -40.0, 60.0), 40
        )

        low_raw = [ins.raw for ins in low]
        high_raw = [ins.raw for ins in high]
        close_low = next(i for i, r in enumerate(low_raw) if r.startswith("J5 17"))
        close_high = next(i for i, r in enumerate(high_raw) if r.startswith("J5 17"))
        self.assertEqual(low_raw[:close_low], high_raw[:close_high])
        self.assertNotEqual(low_raw[close_low:], high_raw[close_high:])

    def test_deposit_height_override_is_used(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard._deposit_box_px = (450, 240, 550, 280)
        picker = RobotCameraPicker()
        picker.origin = (500.0, 260.0)
        dashboard.camera_picker = picker
        dashboard.ik_deposit_z_var = SimpleNamespace(get=lambda: "55")

        deposit = dashboard._camera_deposit_center_mm(30.0)

        self.assertEqual(deposit[2], 55.0)

    def test_out_of_reach_tag_is_rejected(self):
        dashboard = self.make_dashboard()
        picker = RobotCameraPicker()
        picker.origin = (500.0, 260.0)
        picker.frame_angle_rad = 0.0
        dashboard.camera_picker = picker
        reach_mm = dashboard.ik.reach() * 1000.0
        near_px = picker.robot_mm_to_pixel(120.0, 0.0)
        far_px = picker.robot_mm_to_pixel(reach_mm + 500.0, 0.0)
        near = SimpleNamespace(center_x=near_px[0], center_y=near_px[1])
        far = SimpleNamespace(center_x=far_px[0], center_y=far_px[1])

        self.assertTrue(dashboard._camera_object_reachable(near, 100.0))
        self.assertFalse(dashboard._camera_object_reachable(far, 100.0))

    def test_pick_and_place_home_cycle_starts_and_ends_at_home(self):
        dashboard = self.make_dashboard()

        instructions, _max_jump = dashboard._camera_pick_and_place_instructions(
            (120.0, 40.0, 0.0), (120.0, -40.0, 0.0), 40, home_cycle=True
        )

        home = dashboard._camera_home_instruction(40).raw
        self.assertEqual(instructions[0].raw, home)
        self.assertEqual(instructions[-1].raw, home)
        self.assertIn("J1=0.0", home)
        self.assertIn("J2=-90.0", home)
        self.assertIn("J3=90.0", home)
        self.assertIn("J4=-80.0", home)

    def test_grip_home_cycle_starts_and_ends_at_home(self):
        dashboard = self.make_dashboard()

        instructions, _max_jump = dashboard._camera_grip_instructions(
            (120.0, 40.0, 0.0), 40, home_cycle=True
        )

        home = dashboard._camera_home_instruction(40).raw
        self.assertEqual(instructions[0].raw, home)
        self.assertEqual(instructions[-1].raw, home)


class CameraOriginPersistenceTests(unittest.TestCase):
    def test_saved_origin_is_validated_in_rectified_frame_coordinates(self):
        self.assertEqual(
            validate_camera_origin_px([RECTIFIED_WIDTH - 1, 0]),
            (float(RECTIFIED_WIDTH - 1), 0.0),
        )

        with self.assertRaisesRegex(ValueError, "outside"):
            validate_camera_origin_px([RECTIFIED_WIDTH, 0])
        with self.assertRaisesRegex(ValueError, "numeric"):
            validate_camera_origin_px([None, 20])


class IKReachabilityBoundaryTests(unittest.TestCase):
    @staticmethod
    def make_dashboard():
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.ik_geom = default_geometry()
        dashboard.ik = ArmIK(dashboard.ik_geom)
        dashboard.ik_signs = [1.0] * 4
        dashboard.ik_offs = [0.0] * 4
        dashboard.min_deg = -90.0
        dashboard.max_deg = 90.0
        dashboard.j1_calibration = None
        dashboard.joint_values = {}
        return dashboard

    def test_j1_five_point_calibration_maps_both_directions(self):
        calibration = validate_j1_calibration(
            [(-90, -82), (-45, -40), (0, 0), (45, 39), (90, 76)]
        )

        self.assertAlmostEqual(j1_servo_to_ik_degrees(22.5, calibration), 19.5)
        self.assertAlmostEqual(j1_ik_to_servo_degrees(19.5, calibration), 22.5)
        self.assertAlmostEqual(j1_servo_to_ik_degrees(100, calibration), 76)
        self.assertAlmostEqual(j1_ik_to_servo_degrees(90, calibration), 90)

    def test_j1_calibration_rejects_non_monotonic_measurements(self):
        with self.assertRaisesRegex(ValueError, "monotonically"):
            validate_j1_calibration(
                [(-90, -80), (-45, -30), (0, 0), (45, -5), (90, 80)]
            )

    def test_j1_calibration_supports_reversed_servo_direction(self):
        calibration = validate_j1_calibration(
            [(-90, 82), (-45, 40), (0, 0), (45, -39), (90, -76)]
        )

        self.assertAlmostEqual(j1_servo_to_ik_degrees(45, calibration), -39)
        self.assertAlmostEqual(j1_ik_to_servo_degrees(-39, calibration), 45)

    def test_camera_tcp_calibration_recovers_forward_and_left_tool_offsets(self):
        ik = ArmIK(default_geometry())
        q = [0.6, 0.2, -0.1, 0.3]
        ik.set_tool(0.0, 0.0, 0.0)
        predicted = ik.tool_point(q)
        ik.set_tool(0.028, 0.0, -0.006)
        measured = ik.tool_point(q)

        forward, left = tool_xy_offset_correction(
            q[0],
            ik.hand_pitch(q),
            ik.geom.s1,
            (predicted[0], predicted[1]),
            (measured[0], measured[1]),
        )

        self.assertAlmostEqual(forward, 0.028)
        self.assertAlmostEqual(left, -0.006)

    def test_camera_tcp_calibration_rejects_nearly_vertical_tool_orientation(self):
        with self.assertRaisesRegex(ValueError, "roughly horizontal"):
            tool_xy_offset_correction(
                0.0, math.pi / 2, 1.0, (0.0, 0.0), (0.01, 0.0)
            )

    def test_tcp_side_classification_and_sample_quota(self):
        self.assertEqual(tcp_side_from_xy(50.0, 150.0), "left")
        self.assertEqual(tcp_side_from_xy(50.0, -150.0), "right")
        self.assertEqual(tcp_side_from_xy(200.0, 10.0), "center")

        samples = [
            {"predicted_x_mm": 50.0, "predicted_y_mm": 150.0, "side": "left"},
            {"predicted_x_mm": 80.0, "predicted_y_mm": 120.0, "side": "left"},
            {"predicted_x_mm": 50.0, "predicted_y_mm": -150.0, "side": "right"},
            {"predicted_x_mm": 200.0, "predicted_y_mm": 5.0, "side": "center"},
        ]
        self.assertEqual(
            tcp_calibration_side_counts(samples),
            {"left": 2, "right": 1, "center": 1},
        )
        self.assertEqual(
            tcp_calibration_missing_sides(samples),
            {"left": 0, "right": 1, "center": 0},
        )
        self.assertFalse(tcp_calibration_quota_complete(samples))
        self.assertEqual(TCP_CALIBRATION_SIDE_QUOTA, {"left": 2, "right": 2, "center": 1})

    def test_tcp_fit_recovers_tool_and_workspace_offsets(self):
        ik = ArmIK(default_geometry())
        ik.set_tool(0.0, 0.0, 0.0)
        tool_forward, tool_left = 0.006, -0.004
        world = (-0.020, 0.015)
        targets = (
            (0.057, 0.082, 0.10),
            (0.034, 0.094, 0.14),
            (0.057, -0.082, 0.10),
            (0.034, -0.094, 0.14),
            (0.100, 0.0, 0.10),
        )
        samples = []
        for index, target in enumerate(targets):
            q, message = ik.solve(target, [0.0] * 4)
            self.assertEqual(message, "ok")
            predicted = ik.tool_point(q)
            pitch = ik.hand_pitch(q)
            yaw = -ik.geom.s1 * q[0]
            cosine, sine = math.cos(yaw), math.sin(yaw)
            hand_forward = tool_forward * math.cos(pitch)
            error_x = world[0] + cosine * hand_forward + sine * tool_left
            error_y = world[1] - sine * hand_forward + cosine * tool_left
            measured = (predicted[0] + error_x, predicted[1] + error_y)
            forward, left = tool_xy_offset_correction(
                q[0], pitch, ik.geom.s1,
                (predicted[0], predicted[1]), measured,
            )
            samples.append({
                "servo_angles_deg": [0.0, 0.0, 0.0, 0.0],
                "q1_deg": math.degrees(q[0]),
                "hand_pitch_deg": math.degrees(pitch),
                "predicted_x_mm": predicted[0] * 1000,
                "predicted_y_mm": predicted[1] * 1000,
                "measured_x_mm": measured[0] * 1000,
                "measured_y_mm": measured[1] * 1000,
                "correction_forward_mm": forward * 1000,
                "correction_left_mm": left * 1000,
                "side": tcp_side_from_xy(predicted[0] * 1000, predicted[1] * 1000),
            })

        self.assertTrue(tcp_calibration_quota_complete(samples))
        fit = fit_tcp_calibration(samples, ik.geom.s1)
        self.assertAlmostEqual(fit.tool_forward_mm, tool_forward * 1000, places=1)
        self.assertAlmostEqual(fit.tool_left_mm, tool_left * 1000, places=1)
        self.assertAlmostEqual(fit.world_x_mm, world[0] * 1000, places=1)
        self.assertAlmostEqual(fit.world_y_mm, world[1] * 1000, places=1)
        self.assertLess(fit.rms_spread_mm, 0.5)

    def test_picker_mapping_round_trips_with_workspace_offset(self):
        picker = RobotCameraPicker()
        picker.origin = (500.0, 300.0)
        picker.frame_angle_rad = math.radians(4.0)
        picker.xy_offset_mm = (-18.0, 12.0)

        robot_x, robot_y = picker.pixel_to_robot_mm(430, 250)
        pixel_x, pixel_y = picker.robot_mm_to_pixel(robot_x, robot_y)

        self.assertAlmostEqual(pixel_x, 430.0, places=3)
        self.assertAlmostEqual(pixel_y, 250.0, places=3)
        shifted_x, shifted_y = picker.pixel_to_robot_mm(500, 300)
        self.assertAlmostEqual(shifted_x, 18.0, places=3)
        self.assertAlmostEqual(shifted_y, -12.0, places=3)

    def test_camera_grip_route_lifts_travels_and_finishes_at_target_pitch(self):
        dashboard = self.make_dashboard()
        current_q, message = dashboard.ik.solve((0.15, 0.0, 0.09), [0.0] * 4)
        self.assertEqual(message, "ok")
        current_servo = dashboard._ik_q_to_servo(current_q)
        dashboard.joint_values = {
            index + 1: angle for index, angle in enumerate(current_servo)
        }
        dashboard.ik_path_step_var = SimpleNamespace(get=lambda: "10")
        dashboard.grip_clearance_mm = 10.0

        instructions, _max_jump = dashboard._camera_grip_instructions(
            (140.0, 0.0, 90.0), 100
        )

        self.assertEqual(len(instructions), 3)
        self.assertTrue(all(instruction.speed_percent == 100 for instruction in instructions))
        expected_poses = (
            (0.15, 0.0, 0.10),
            (0.14, 0.0, 0.10),
            (0.14, 0.0, 0.09),
        )
        final_q = None
        for instruction, expected_pose in zip(instructions, expected_poses):
            servo = [instruction.joints[index + 1] for index in range(4)]
            q = dashboard._ik_servo_to_q(servo)
            actual_pose = dashboard.ik.tool_point(q)
            for actual, expected in zip(actual_pose, expected_pose):
                self.assertAlmostEqual(actual, expected, places=3)
            final_q = q

        self.assertLessEqual(
            abs(
                dashboard.ik.hand_pitch(final_q)
                - (dashboard.ik.level + dashboard.ik.trim)
            ),
            math.radians(0.15),
        )

    def test_tcp_samples_round_trip_through_json_and_average_offsets(self):
        sample_template = {
            "servo_angles_deg": [0, 10, 20, 30],
            "q1_deg": 0,
            "hand_pitch_deg": 0,
            "predicted_x_mm": 100,
            "predicted_y_mm": 50,
            "measured_x_mm": 110,
            "measured_y_mm": 46,
            "correction_forward_mm": 10,
            "correction_left_mm": -4,
        }
        raw_samples = []
        for index, (forward, left) in enumerate(((10, -4), (20, -2), (30, 0))):
            sample = dict(sample_template)
            sample["servo_angles_deg"] = [0, 10 + index * 10, 20, 30]
            sample["correction_forward_mm"] = forward
            sample["correction_left_mm"] = left
            raw_samples.append(sample)

        restored = validate_tcp_calibration_samples(
            json.loads(json.dumps(raw_samples))
        )
        forward, left, rms_spread = average_tcp_calibration_corrections(restored)

        self.assertEqual(len(restored), 3)
        self.assertAlmostEqual(forward, 20)
        self.assertAlmostEqual(left, -2)
        self.assertAlmostEqual(rms_spread, math.sqrt(208 / 3))

        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.ik_signs = [1.0] * 4
        dashboard.ik_offs = [0.0] * 4
        dashboard.j1_calibration = None
        dashboard.tcp_calibration_samples = restored
        dashboard.ik_tool_vars = [
            SimpleNamespace(get=lambda value=value: str(value))
            for value in (20, 0, -2)
        ]
        dashboard.ik_level_var = SimpleNamespace(get=lambda: "0")
        dashboard.ik_step_var = SimpleNamespace(get=lambda: "5")
        dashboard.ik_path_step_var = SimpleNamespace(get=lambda: "20")
        dashboard._ik_speed_percent = lambda: 100
        dashboard.ik_method_var = SimpleNamespace(get=lambda: "Thẳng (Linear)")
        dashboard.ik_closed_var = SimpleNamespace(get=lambda: False)
        dashboard.ik_urdf_path = ""
        dashboard.ik_pick_z_var = SimpleNamespace(get=lambda: "100")
        dashboard.ik_trim_deg = 0.0
        saved_config = json.loads(json.dumps(dashboard._ik_config_dict()))
        self.assertEqual(
            validate_tcp_calibration_samples(saved_config["tcp_calibration_samples"]),
            restored,
        )

        with self.assertRaisesRegex(ValueError, "three to five"):
            validate_tcp_calibration_samples(raw_samples[:2])

    def test_dashboard_uses_calibration_for_j1_limits_and_inverse_mapping(self):
        dashboard = self.make_dashboard()
        dashboard.j1_calibration = validate_j1_calibration(
            [(-90, -82), (-45, -40), (0, 0), (45, 39), (90, 76)]
        )
        dashboard._ik_update_limits()

        q = dashboard._ik_servo_to_q([22.5, 0, 0, 0])
        servo = dashboard._ik_q_to_servo(q)

        self.assertAlmostEqual(math.degrees(q[0]), 19.5)
        self.assertAlmostEqual(servo[0], 22.5)
        self.assertAlmostEqual(math.degrees(dashboard.ik.limits[0][0]), -82)
        self.assertAlmostEqual(math.degrees(dashboard.ik.limits[0][1]), 76)

        target_q = [math.radians(19.5), 0.2, -0.3, 0.1]
        target = dashboard.ik.tool_point(target_q)
        solved_q, message = dashboard.ik.solve(target, target_q)
        self.assertEqual(message, "ok")
        self.assertIsNotNone(solved_q)
        if solved_q is not None:
            servo_target = dashboard._ik_q_to_servo(solved_q)
            recovered_q = dashboard._ik_servo_to_q(servo_target)
            self.assertAlmostEqual(recovered_q[0], solved_q[0], places=6)

    def test_solver_returns_a_finite_boundary_for_a_reachable_z_slice(self):
        dashboard = self.make_dashboard()

        segments = dashboard._ik_2d_solve_boundary(0.1)

        self.assertTrue(segments)
        self.assertTrue(
            all(math.isfinite(value) for segment in segments for point in segment for value in point)
        )

    def test_default_tcp_is_the_gripper_centre(self):
        dashboard = self.make_dashboard()
        plane_z = 0.1

        self.assertLess(abs(dashboard.ik.d), 0.002)
        for y in (-0.1362, 0.1362):
            self.assertIsNotNone(
                dashboard.ik.solve((0.0221, y, plane_z), [0.0] * 4)[0]
            )

    def test_boundary_is_symmetric_about_the_j1_centerline(self):
        dashboard = self.make_dashboard()
        points = [
            point for segment in dashboard._ik_2d_solve_boundary(0.1)
            for point in segment
        ]
        origin_y = dashboard.ik.origin[1]

        worst = max(
            min(math.dist((x, 2 * origin_y - y), (qx, qy)) for qx, qy in points)
            for x, y in points
        )
        self.assertLess(worst, 0.003)

    def test_parsed_urdf_gripper_centre_matches_the_bundled_geometry(self):
        urdf = Path(__file__).parent / "urdf_radv1" / "rad_v1" / "urdf" / "rad_v1.urdf"
        parsed = parse_urdf_geometry(str(urdf))

        for parsed_value, bundled_value in zip(parsed.tcp, default_geometry().tcp):
            self.assertAlmostEqual(parsed_value, bundled_value, places=5)

    def test_boundary_points_lie_on_the_ik_transition(self):
        dashboard = self.make_dashboard()
        plane_z = 0.1
        points = [
            point for segment in dashboard._ik_2d_solve_boundary(plane_z)
            for point in segment
        ]
        self.assertTrue(points)

        offset = 2 * IK_2D_BOUNDARY_REFINE_M
        for x, y in points:
            inside = any(
                dashboard.ik.solve((x + dx, y + dy, plane_z), [0.0] * 4)[0] is not None
                for dx, dy in ((offset, 0), (-offset, 0), (0, offset), (0, -offset))
            )
            self.assertTrue(inside, (x, y))

    def test_camera_calibration_pose_uses_furthest_ik_valid_radius_at_100_mm(self):
        dashboard = self.make_dashboard()
        start_servo = [0.0, 0.0, 0.0, 0.0]

        servo, radius = dashboard._camera_furthest_calibration_pose(start_servo)

        self.assertIsNotNone(servo)
        self.assertGreater(radius, 0.17)
        origin_x, origin_y, _origin_z = dashboard.ik.origin
        target = (origin_x + radius, origin_y, 0.1)
        q, message = dashboard.ik.solve(
            target, dashboard._ik_servo_to_q(start_servo)
        )
        self.assertEqual(message, "ok")
        self.assertIsNotNone(q)
        if q is not None:
            self.assertAlmostEqual(dashboard.ik.tool_point(q)[2], 0.1, places=6)

        farther_target = (
            origin_x + radius + 0.001,
            origin_y,
            0.1,
        )
        farther_q, _message = dashboard.ik.solve(
            farther_target, dashboard._ik_servo_to_q(start_servo)
        )
        self.assertIsNone(farther_q)

    def test_geometric_limit_is_a_larger_symmetric_reach_sector(self):
        dashboard = self.make_dashboard()
        plane_z = 0.05

        geometric = dashboard._ik_2d_geometric_boundary(plane_z)
        solver = dashboard._ik_2d_solve_boundary(plane_z)
        geometric_points = [point for segment in geometric for point in segment]
        solver_points = [point for segment in solver for point in segment]
        origin_x, origin_y, origin_z = dashboard.ik.origin
        geometric_radius = max(math.dist((origin_x, origin_y), point) for point in geometric_points)
        solver_radius = max(math.dist((origin_x, origin_y), point) for point in solver_points)
        y_values = [point[1] for point in geometric_points]

        self.assertGreater(geometric_radius, solver_radius)
        self.assertAlmostEqual(min(y_values) + max(y_values), 2 * origin_y, delta=1e-6)
        self.assertAlmostEqual(
            geometric_radius,
            math.sqrt(dashboard.ik.reach() ** 2 - (plane_z - origin_z) ** 2),
            places=6,
        )


class CameraCoordinateMappingTests(unittest.TestCase):
    def test_body_seam_heading_detection_is_symmetric_and_rejects_blank_frames(self):
        origin = (RECTIFIED_WIDTH / 2, RECTIFIED_HEIGHT - 150)

        def make_frame(expected_degrees, start_radius, end_radius):
            frame = np.full((RECTIFIED_HEIGHT, RECTIFIED_WIDTH, 3), 125, dtype=np.uint8)
            angle = math.radians(expected_degrees)
            direction = (-math.sin(angle), -math.cos(angle))
            normal = (-direction[1], direction[0])

            def point(radius, offset):
                return (
                    round(origin[0] + radius * direction[0] + offset * normal[0]),
                    round(origin[1] + radius * direction[1] + offset * normal[1]),
                )

            cv.fillConvexPoly(
                frame,
                np.array([
                    point(start_radius, 0), point(end_radius, 0),
                    point(end_radius, 35), point(start_radius, 35),
                ]),
                (245, 245, 245),
            )
            cv.fillConvexPoly(
                frame,
                np.array([
                    point(start_radius, 0), point(end_radius, 0),
                    point(end_radius, -35), point(start_radius, -35),
                ]),
                (20, 20, 20),
            )
            return frame

        for expected_degrees in (-75, -35, 0, 40, 75):
            for start_radius, end_radius in ((20, 200), (12, 80)):
                with self.subTest(angle=expected_degrees, seam_length=end_radius - start_radius):
                    frame = make_frame(expected_degrees, start_radius, end_radius)
                    detected = detect_robot_body_seam_angle(frame, origin)

                    self.assertIsNotNone(detected)
                    if detected is not None:
                        self.assertAlmostEqual(
                            math.degrees(detected), expected_degrees, delta=2.0
                        )

        blank = np.full((RECTIFIED_HEIGHT, RECTIFIED_WIDTH, 3), 128, dtype=np.uint8)
        self.assertIsNone(detect_robot_body_seam_angle(blank, origin))

    def test_disconnected_camera_stays_in_error_state_without_a_frame(self):
        class ClosedCapture:
            def isOpened(self):
                return False

            def release(self):
                pass

        feed = RectifiedCameraFeed()
        with mock.patch("camera.cv.VideoCapture", return_value=ClosedCapture()):
            feed.start()
            deadline = time.monotonic() + 1
            while feed.state == "starting" and time.monotonic() < deadline:
                time.sleep(0.01)

        frame, status, active = feed.snapshot()
        self.assertEqual(feed.state, "error")
        self.assertFalse(feed.running)
        self.assertFalse(feed.connected)
        self.assertIsNone(frame)
        self.assertFalse(active)
        self.assertIn("Cannot open camera", status)

        feed.stop()
        self.assertEqual(feed.state, "stopped")
        self.assertIn("stopped", feed.snapshot()[1].lower())

    def test_rectified_camera_axes_match_robot_top_down_axes(self):
        origin = (410.0, 270.0)

        forward_x, forward_y = rectified_pixel_to_robot_mm(410, 260, origin)
        left_x, left_y = rectified_pixel_to_robot_mm(400, 270, origin)

        self.assertGreater(forward_x, 0)
        self.assertAlmostEqual(forward_y, 0)
        self.assertAlmostEqual(left_x, 0)
        self.assertGreater(left_y, 0)

    def test_camera_pixel_mapping_round_trips(self):
        origin = (410.0, 270.0)
        pixel = (370.0, 240.0)
        frame_angle = math.radians(17.0)

        robot_point = rectified_pixel_to_robot_mm(*pixel, origin, frame_angle)
        mapped_pixel = robot_mm_to_rectified_pixel(*robot_point, origin, frame_angle)

        self.assertAlmostEqual(mapped_pixel[0], pixel[0])
        self.assertAlmostEqual(mapped_pixel[1], pixel[1])

    def test_frame_axis_calibration_aligns_the_selected_axis_with_positive_x(self):
        origin = (410.0, 270.0)
        axis_pixel = robot_mm_to_rectified_pixel(150.0, 40.0, origin)
        picker = RobotCameraPicker()
        picker.origin = origin

        frame_angle = picker.calibrate_frame_axis(round(axis_pixel[0]), round(axis_pixel[1]))

        self.assertIsNotNone(frame_angle)
        if frame_angle is None:
            return
        mapped_axis = rectified_pixel_to_robot_mm(
            round(axis_pixel[0]), round(axis_pixel[1]), origin, frame_angle
        )
        self.assertGreater(mapped_axis[0], 0)
        self.assertAlmostEqual(mapped_axis[1], 0.0, delta=1.0)

    def test_frame_axis_calibration_rejects_a_point_too_close_to_origin(self):
        picker = RobotCameraPicker()
        picker.origin = (410.0, 270.0)

        self.assertIsNone(picker.calibrate_frame_axis(411, 270))

    def test_robot_mapping_uses_rectified_viewport_scale_once(self):
        origin = (410.0, 270.0)
        forward_x, _forward_y = rectified_pixel_to_robot_mm(410, 269, origin)

        self.assertAlmostEqual(forward_x, ROBOT_VIEWPORT_HEIGHT_MM / (RECTIFIED_HEIGHT - 1))

    def test_tk_ppm_data_is_raw_ppm_bytes(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 255]]], dtype=np.uint8)
        image_data = encode_rgb_ppm(rgb)

        self.assertIsNotNone(image_data)
        if image_data is None:
            return
        self.assertTrue(image_data.startswith(b"P6\n2 1\n255\n"))
        self.assertEqual(image_data[len(b"P6\n2 1\n255\n"):], bytes((255, 0, 0, 0, 255, 255)))

    def test_robot_picker_draws_the_current_tcp_marker(self):
        picker = RobotCameraPicker()
        picker.origin = (500.0, 250.0)
        frame = np.zeros((RECTIFIED_HEIGHT, 1005, 3), dtype=np.uint8)

        rendered = picker.draw(frame, (0.0, 0.0))

        self.assertEqual(tuple(rendered[250, 500]), (0, 0, 255))

    def test_start_requested_while_stopping_reopens_after_release(self):
        first_read_started = threading.Event()
        release_first_read = threading.Event()
        second_read_started = threading.Event()
        frames = np.zeros((20, 20, 3), dtype=np.uint8)
        captures = []

        class FakeCapture:
            def __init__(self, number):
                self.number = number

            def isOpened(self):
                return True

            def set(self, _property, _value):
                return True

            def read(self):
                if self.number == 0:
                    first_read_started.set()
                    release_first_read.wait(2)
                    return False, None
                second_read_started.set()
                time.sleep(0.005)
                return True, frames

            def release(self):
                pass

        def open_capture(_index):
            capture = FakeCapture(len(captures))
            captures.append(capture)
            return capture

        def wait_until(predicate):
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if predicate():
                    return True
                time.sleep(0.01)
            return predicate()

        feed = RectifiedCameraFeed()
        with (
            mock.patch("camera.cv.VideoCapture", side_effect=open_capture),
            mock.patch("camera.detect_viewport_corners", return_value=None),
        ):
            try:
                feed.start()
                self.assertTrue(first_read_started.wait(1))
                feed.stop()
                self.assertEqual(feed.state, "stopping")
                feed.start()
                release_first_read.set()

                self.assertTrue(second_read_started.wait(1))
                self.assertTrue(wait_until(lambda: feed.state == "running"))
                self.assertEqual(len(captures), 2)
            finally:
                feed.stop()
                release_first_read.set()
                self.assertTrue(wait_until(lambda: feed.state == "stopped"))


if __name__ == "__main__":
    unittest.main()
