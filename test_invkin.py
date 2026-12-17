import math
import unittest
from types import SimpleNamespace

from dashboard import RobotDashboard
from invkin import ArmIK, default_geometry, solve_adaptive_path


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
    def test_solver_returns_a_finite_boundary_for_a_reachable_z_slice(self):
        dashboard = RobotDashboard.__new__(RobotDashboard)
        dashboard.ik = ArmIK(default_geometry())
        dashboard.ik_signs = [1.0] * 4
        dashboard.ik_offs = [0.0] * 4
        dashboard.joint_values = {}

        segments = dashboard._ik_2d_solve_boundary(0.1)

        self.assertTrue(segments)
        self.assertTrue(
            all(math.isfinite(value) for segment in segments for point in segment for value in point)
        )


if __name__ == "__main__":
    unittest.main()
