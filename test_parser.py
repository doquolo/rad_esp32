import math
import threading
import unittest

from invkin import IK_PATH_APPROACH_MAX_JOINT_STEP_DEG, IK_PATH_APPROACH_SPEED_PERCENT
from common import MAX_MOTION_SPEED_PERCENT
from robot_dashboard import (
    CommandError,
    RobotDashboard,
    SerialLink,
    heading_cardinal,
    parse_instruction,
    parse_status_angles,
)


class FakeSerial:
    def __init__(self, link, response_prefix="OK"):
        self.is_open = True
        self.link = link
        self.response_prefix = response_prefix
        self.written = []

    def write(self, data):
        self.written.append(data.decode("ascii"))
        request_id = self.written[-1].split()[0][1:]
        self.link.rx_ack.put(f"{self.response_prefix} @{request_id} test-response")
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.is_open = False


class ParserTests(unittest.TestCase):
    def parse(self, line, **kwargs):
        defaults = dict(joint_count=4, min_deg=-90, max_deg=90,
                        gripper_min_deg=0, gripper_max_deg=180,
                        gripper_open_deg=60, gripper_close_deg=10)
        defaults.update(kwargs)
        return parse_instruction(line, **defaults)

    def test_j1_is_rotating_base(self):
        command = self.parse("J1 45")
        self.assertEqual(command.kind, "move")
        self.assertEqual(command.joints, {1: 45.0})

    def test_base_is_alias_for_j1(self):
        command = self.parse("BASE -30")
        self.assertEqual(command.joints, {1: -30.0})

    def test_j2_is_first_arm_joint(self):
        self.assertEqual(self.parse("J2 12").joints, {2: 12.0})

    def test_j3_is_second_arm_joint_not_base(self):
        self.assertEqual(self.parse("J3 -25").joints, {3: -25.0})

    def test_j4_is_third_arm_joint(self):
        self.assertEqual(self.parse("J4 40").joints, {4: 40.0})

    def test_j5_is_gripper_direct_servo_angle(self):
        self.assertEqual(self.parse("J5 35").joints, {5: 35.0})

    def test_multi_axis_move_maps_all_five_servos(self):
        command = self.parse("MOVE J1=30 J2=-20 J3=45 J4=10 J5=35")
        self.assertEqual(command.joints, {1: 30.0, 2: -20.0, 3: 45.0, 4: 10.0, 5: 35.0})

    def test_move_speed_is_parsed_and_preserved(self):
        command = self.parse("MOVE J1=30 J2=-20 SPEED=150")
        self.assertEqual(command.joints, {1: 30.0, 2: -20.0})
        self.assertEqual(command.speed_percent, 150)
        self.assertEqual(command.raw, "MOVE J1=30 J2=-20 SPEED=150")

    def test_move_speed_can_precede_joint_targets(self):
        command = self.parse("MOVE SPEED=120, J1=30")
        self.assertEqual(command.joints, {1: 30.0})
        self.assertEqual(command.speed_percent, 120)

    def test_ik_move_command_includes_feedrate_override(self):
        raw = RobotDashboard._ik_move_command([1, -2, 3, 4], 100)
        self.assertEqual(raw, "MOVE J1=1.0 J2=-2.0 J3=3.0 J4=4.0 SPEED=100")
        self.assertEqual(self.parse(raw).speed_percent, 100)

    def test_ik_path_approach_is_slow_and_subdivided(self):
        instructions = RobotDashboard._ik_approach_instructions(
            [0.0, 0.0, 0.0, 0.0], [35.0, -7.0, 0.0, 0.0], 100
        )
        self.assertEqual(
            len(instructions), math.ceil(35 / IK_PATH_APPROACH_MAX_JOINT_STEP_DEG)
        )
        self.assertTrue(all(
            instruction.speed_percent == min(100, IK_PATH_APPROACH_SPEED_PERCENT)
            for instruction in instructions
        ))
        self.assertEqual(instructions[-1].joints, {1: 35.0, 2: -7.0, 3: 0.0, 4: 0.0})

    def test_path_approach_runs_only_before_first_repeated_lap(self):
        approach = [self.parse("J1 5")]
        path = [self.parse("J1 10"), self.parse("J1 0")]
        batches = RobotDashboard._cycle_batches(path, approach, repeat=True)

        self.assertEqual(next(batches), approach + path)
        self.assertEqual(next(batches), path)

    def test_move_speed_must_be_in_range(self):
        for speed in (9, MAX_MOTION_SPEED_PERCENT + 1):
            with self.subTest(speed=speed), self.assertRaises(CommandError):
                self.parse(f"MOVE J1=30 SPEED={speed}")

    def test_move_cannot_repeat_speed(self):
        with self.assertRaises(CommandError):
            self.parse("MOVE J1=30 SPEED=100 SPEED=150")

    def test_base_and_j1_are_duplicate_aliases(self):
        with self.assertRaises(CommandError):
            self.parse("MOVE BASE=30 J1=40")

    def test_j1_and_j3_are_distinct_axes(self):
        command = self.parse("MOVE J1=10 J3=20")
        self.assertEqual(command.joints, {1: 10.0, 3: 20.0})

    def test_duplicate_gripper(self):
        with self.assertRaises(CommandError):
            self.parse("MOVE J5=20 J5=30")

    def test_grip_open_uses_configured_open_angle(self):
        command = self.parse("GRIP OPEN", gripper_open_deg=72)
        self.assertEqual(command.kind, "move")
        self.assertEqual(command.raw, "J5 72")
        self.assertEqual(command.joints, {5: 72})

    def test_grip_close_uses_configured_close_angle(self):
        command = self.parse("GRIP CLOSE", gripper_close_deg=12)
        self.assertEqual(command.raw, "J5 12")
        self.assertEqual(command.joints, {5: 12})

    def test_gripper_out_of_range(self):
        with self.assertRaises(CommandError):
            self.parse("J5 181")

    def test_heading_cardinal_convention_is_j1_base_heading(self):
        self.assertEqual(heading_cardinal(0), "N")
        self.assertEqual(heading_cardinal(45), "NE")
        self.assertEqual(heading_cardinal(90), "E")
        self.assertEqual(heading_cardinal(-90), "W")
        self.assertEqual(heading_cardinal(180), "S")

    def test_status_angle_reads_all_axes_and_base_alias(self):
        values = parse_status_angles(
            "STATUS @12 ARMED=1 ESTOP=0 J1=1.0 J2=2 J3=3 J4=4 J5=33.0"
        )
        self.assertEqual(values, {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 5: 33.0})
        self.assertEqual(parse_status_angles("STATUS BASE=-45.5"), {1: -45.5})

    def test_wait(self):
        command = self.parse("WAIT 1.5")
        self.assertEqual(command.kind, "wait")
        self.assertEqual(command.seconds, 1.5)

    def test_stop_in_program(self):
        command = self.parse("STOP")
        self.assertEqual(command.kind, "stop")

    def test_comments_and_empty_lines(self):
        self.assertIsNone(self.parse(""))
        self.assertIsNone(self.parse("# comment"))
        self.assertIsNone(self.parse("; comment"))

    def test_out_of_range_any_rotary_axis(self):
        for axis in ("J1", "J2", "J3", "J4"):
            with self.subTest(axis=axis), self.assertRaises(CommandError):
                self.parse(f"{axis} 91")

    def test_j6_is_not_defined(self):
        with self.assertRaises(CommandError):
            self.parse("J6 20")

    def test_j4_requires_four_rotary_axes(self):
        with self.assertRaises(CommandError):
            parse_instruction("J4 10", 3, -90, 90)

    def test_duplicate_joint(self):
        with self.assertRaises(CommandError):
            self.parse("MOVE J2=10 J2=20")

    def test_bad_move_residue(self):
        with self.assertRaises(CommandError):
            self.parse("MOVE J1=10 XX J2=20")

    def test_uart_ack_uses_request_id_and_ignores_stale_ack(self):
        link = SerialLink(lambda _event: None)
        link.request_id = 40
        link.ser = FakeSerial(link)
        link.rx_ack.put("OK @40 stale-response")
        reply = link.send_and_wait_ack("MOVE J1=10 J2=20 J3=30 J4=40 J5=50", 0.5, threading.Event())
        self.assertEqual(reply, "OK @41 test-response")
        self.assertEqual(link.ser.written, ["@41 MOVE J1=10 J2=20 J3=30 J4=40 J5=50\n"])

    def test_uart_error_is_matched_to_current_request_id(self):
        link = SerialLink(lambda _event: None)
        link.ser = FakeSerial(link, response_prefix="ERR")
        with self.assertRaisesRegex(RuntimeError, "ESP32 trả về"):
            link.send_and_wait_ack("J5 181", 0.5, threading.Event())


if __name__ == "__main__":
    unittest.main()
