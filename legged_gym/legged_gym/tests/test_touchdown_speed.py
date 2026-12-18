import unittest

import isaacgym
import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.minich.minich_config import MiniChRoughCfg
from legged_gym.utils.touchdown_speed import TouchdownSpeed


class TestTouchdownSpeed(unittest.TestCase):
    def setUp(self):
        r = self.robot = LeggedRobot.__new__(LeggedRobot)
        r.cfg = MiniChRoughCfg()
        r.num_envs, r.device, r.feet_indices = 2, 'cpu', torch.arange(4)
        r.dt = r.cfg.control.decimation * r.cfg.sim.dt
        r.reward_scales = dict(touchdown_speed=r.cfg.rewards.scales.touchdown_speed)
        r._prepare_reward_function()
        self.s = r.touchdown_speed

    def frame(self, fz, vz=-3.):
        self.s.update(torch.as_tensor(fz).expand(2, 4), torch.as_tensor(vz).expand(2, 4))
        return self.robot.reward_functions[0]() * self.robot.reward_scales['touchdown_speed']

    def test_confirmation_uses_pre_contact_velocity_and_scales_once(self):
        for f in (5., 5., 1., 1.):
            self.assertFalse(self.frame(f).any())
        self.frame(1., [[-1.2, -1.7, -2.2, 3.], [-5.] * 4])
        self.assertFalse(self.frame(5., 2.).any())
        expected = torch.tensor([-.0125, -.04])
        torch.testing.assert_close(self.frame(5., 0.), expected)
        torch.testing.assert_close(self.robot._reward_touchdown_speed() * (-.01 * .02), expected)
        self.assertFalse(self.frame(5.).any())

    def test_initial_fall_and_brief_dropouts_do_not_arm(self):
        for f in (5., 0., 0., 0., 5., 5., 1., 1., 2., 1., 1., 5., 5.):
            self.assertFalse(self.frame(f).any())
            self.assertFalse(self.s.event.any())

    def test_single_tap_replaced_and_partial_reset_cancels_candidate(self):
        for f in (5., 5., 0., 0., 0., 5.):
            self.frame(f)
        self.frame(4., -1.7)
        self.frame(5.)
        self.s.reset(torch.tensor([0]))
        torch.testing.assert_close(self.frame(5.), torch.tensor([0., -.01]))
        self.assertFalse(self.s.event[0].any())
        self.assertTrue(self.s.event[1].all())

    def test_feet_are_independent_and_soft_landing_consumes_event(self):
        self.frame(5.)
        self.frame(5.)
        for _ in range(3):
            self.frame([0., 5., 5., 0.], [-3., -3., -3., 1.])
        self.frame(5.)
        torch.testing.assert_close(self.frame(5.), torch.full((2,), -.01))
        self.assertEqual(self.s.event[0].tolist(), [True, False, False, True])
        for f in (0., 5., 5.):
            self.assertFalse(self.frame(f).any())

    def test_invalid_timing_bounds_and_missing_force(self):
        cfg = self.robot.cfg
        with self.assertRaises(ValueError):
            TouchdownSpeed(2, 4, 'cpu', cfg.rewards, .005)
        cfg.sim.physx.contact_collection = 0
        with self.assertRaises(ValueError):
            self.robot._prepare_reward_function()
        cfg.rewards.touchdown_speed_cap = 1.2
        with self.assertRaises(ValueError):
            TouchdownSpeed(2, 4, 'cpu', cfg.rewards, .02)
