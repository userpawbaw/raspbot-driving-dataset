import json
import math
import unittest
from pathlib import Path

from raspbot_receiver import wheel_powers
from simulation.raspbot_sim import Pose, TrackSimulator, demo


class RaspbotV2Test(unittest.TestCase):
    def setUp(self):
        config = Path(__file__).with_name('example.json')
        self.sim = TrackSimulator(json.loads(config.read_text(encoding='utf-8')))
        self.sim.reset(offset_m=(0, 0))

    def test_mecanum_patterns_match_the_manual(self):
        motion = self.sim.vehicle.motion
        self.assertEqual(motion((1, 1, 1, 1)).forward_m_s, 1)
        self.assertEqual(motion((-1, 1, 1, -1)).left_m_s, 1)
        self.assertEqual(motion((1, -1, -1, 1)).left_m_s, -1)
        self.assertEqual(motion((-1, -1, 1, 1)).turn_radius_m, 0)
        self.assertGreater(motion((-1, -1, 1, 1)).yaw_rad_s, 0)
        self.assertTrue(math.isinf(motion((1, 1, 1, 1)).turn_radius_m))

    def test_independent_powers_reach_physics(self):
        start = self.sim.status.pose
        status = self.sim.step_motor_powers(-60, 60, 60, -60)
        self.assertAlmostEqual(status.pose.x, start.x)
        self.assertGreater(status.pose.y, start.y)
        self.assertAlmostEqual(status.pose.yaw, start.yaw)

    def test_arc_radius_uses_both_axle_distances(self):
        self.sim.step(b'WA', speed=60)
        inner, _, outer, _ = wheel_powers(b'WA', 60)
        vehicle = self.sim.vehicle
        expected = (inner + outer) / (outer - inner) * (vehicle.wheelbase_m + vehicle.wheel_track_m) / 2
        self.assertAlmostEqual(self.sim.motion.turn_radius_m, expected)

    def test_wheel_hits_a_wall_while_body_is_clear(self):
        body = self.sim.footprints[0]
        wheel_touch = Pose(0.5, 0.07, 0)
        self.assertFalse(body.hits(wheel_touch, self.sim.track_size, self.sim.obstacle, self.sim.obstacle_size))
        self.assertTrue(self.sim.collides(wheel_touch))
        while self.sim.status.result == 'running':
            self.sim.step_motor_powers(200, -200, -200, 200)
        self.assertEqual(self.sim.status.result, 'collision')
        self.assertIn(self.sim.status.contact_part, ('right_front', 'right_rear'))

    def test_body_nose_hits_an_obstacle_before_the_wheels(self):
        obstacle_left = self.sim.obstacle[0] - self.sim.obstacle_size[0] / 2
        pose = Pose(obstacle_left - 0.10, self.sim.obstacle[1], 0)
        parts = [part.name for part in self.sim.footprints
                 if part.hits(pose, self.sim.track_size, self.sim.obstacle, self.sim.obstacle_size)]
        self.assertEqual(parts, ['body'])

    def test_camera_follows_body_heading(self):
        vehicle = self.sim.vehicle
        camera = vehicle.camera_pose(Pose(2, 1, math.pi / 2))
        self.assertAlmostEqual(camera.x, 2)
        self.assertAlmostEqual(camera.y, 1 + vehicle.camera_x_m)
        self.assertAlmostEqual(camera.z, vehicle.camera_z_m)
        self.assertAlmostEqual(camera.yaw, math.pi / 2)

    def test_demo_finishes_on_four_extreme_obstacle_placements(self):
        dx, dy = self.sim.offset_limits
        for offset in ((-dx, -dy), (-dx, dy), (dx, -dy), (dx, dy)):
            with self.subTest(offset=offset):
                self.sim.reset(offset_m=offset)
                demo(self.sim)
                self.assertEqual((self.sim.status.result, self.sim.status.laps), ('finished', 3))


if __name__ == '__main__':
    unittest.main()
