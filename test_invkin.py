import math
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from camera import (
    RECTIFIED_HEIGHT,
    ROBOT_VIEWPORT_HEIGHT_MM,
    RectifiedCameraFeed,
    RobotCameraPicker,
    encode_rgb_ppm,
    rectified_pixel_to_robot_mm,
    robot_mm_to_rectified_pixel,
)
from dashboard import IK_2D_BOUNDARY_REFINE_M, RobotDashboard
from invkin import ArmIK, default_geometry, parse_urdf_geometry, solve_adaptive_path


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


class IKReachabilityBoundaryTests(unittest.TestCase):
    @staticmethod
    def make_dashboard():
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.ik = ArmIK(default_geometry())
        dashboard.ik_signs = [1.0] * 4
        dashboard.ik_offs = [0.0] * 4
        dashboard.joint_values = {}
        return dashboard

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
