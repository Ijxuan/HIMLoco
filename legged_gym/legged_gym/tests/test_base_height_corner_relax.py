"""Tests for 2D half-window slope-break corner relaxation in _reward_base_height."""
import math
import types
import unittest

import isaacgym  # Must precede torch.
import torch
from isaacgym.torch_utils import quat_from_euler_xyz

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
from legged_gym.envs.minich.minich_config import MiniChRoughCfg


def _stair_heights_raw(world_x, step_height, tread_depth, num_steps, start_x=0.5):
    """Exact staircase surface on X-aligned stairs."""
    level = torch.floor((world_x - start_x) / tread_depth + 1e-5) + 1
    level = torch.where(world_x < start_x - 1e-5, torch.zeros_like(level), level)
    return level.clamp(0.0, float(num_steps)) * step_height


def _stair_heights_on_grid(world_x, step_height, tread_depth, num_steps, start_x=0.5, grid_scale=0.1):
    """Match _get_heights() 0.1 m min-vertex heightfield sampling on X-aligned stairs."""
    gx = torch.floor(world_x / grid_scale) * grid_scale
    return torch.minimum(
        _stair_heights_raw(gx, step_height, tread_depth, num_steps, start_x=start_x),
        _stair_heights_raw(gx + grid_scale, step_height, tread_depth, num_steps, start_x=start_x),
    )


class TestBaseHeightCornerRelax(unittest.TestCase):
    def make_robot(self, yaw=0.0, corner_relax=True, measure_heights=True, **overrides):
        r = LeggedRobot.__new__(LeggedRobot)
        rewards_dict = {
            k: getattr(MiniChRoughCfg.rewards, k)
            for k in (
                'base_height_target',
                'base_height_corner_relax',
                'base_height_corner_half_length',
                'base_height_corner_half_width',
                'base_height_corner_min_weight',
                'base_height_corner_slope_scale',
            )
        }
        rewards_dict['base_height_corner_relax'] = corner_relax
        rewards_dict.update(overrides)
        r.cfg = types.SimpleNamespace(
            rewards=types.SimpleNamespace(**rewards_dict),
            terrain=types.SimpleNamespace(measure_heights=measure_heights, mesh_type='plane'),
        )
        r.num_envs, r.device, r.dt = 1, 'cpu', 0.02
        x, y = torch.meshgrid(torch.arange(-8, 9) * 0.1, torch.arange(-5, 6) * 0.1, indexing='ij')
        r.height_points = torch.stack((x.flatten(), y.flatten(), torch.zeros(x.numel())), dim=1)[None]
        r.base_quat = quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.tensor([yaw]))
        r.root_states = torch.zeros(1, 13)
        r.root_states[0, 2] = 0.20  # 6 cm below 0.26 m target when ground=0 -> raw error^2 = 0.0036
        r.measured_heights = torch.zeros(1, x.numel())
        if corner_relax:
            r._init_base_height_corner_reference()
        return r

    def _measure_stair_at(self, r, center_x, step_height, tread_depth, num_steps, yaw=0.0, start_x=0.5, use_grid=True):
        p = r.height_points[0]
        world_x = center_x + p[:, 0] * math.cos(yaw) - p[:, 1] * math.sin(yaw)
        fn = _stair_heights_on_grid if use_grid else _stair_heights_raw
        r.measured_heights[0] = fn(world_x, step_height, tread_depth, num_steps, start_x=start_x)

    def test_flat_and_tilted_planes_keep_full_weight(self):
        for yaw in (0.0, 0.65, math.pi / 2.0):
            r = self.make_robot(yaw=yaw)
            p = r.height_points[0]
            wx = p[:, 0] * math.cos(yaw) - p[:, 1] * math.sin(yaw)
            wy = p[:, 0] * math.sin(yaw) + p[:, 1] * math.cos(yaw)
            r.measured_heights[0] = 0.40 * wx - 0.25 * wy + 20.0
            weight = r._get_base_height_corner_weight()
            torch.testing.assert_close(weight, torch.tensor([1.0]), atol=1e-6, rtol=0.0)
            expected_cost = (0.20 - r.cfg.rewards.base_height_target) ** 2
            self.assertAlmostEqual(r._reward_base_height().item(), expected_cost, places=6)

    def test_stair_entry_midsection_exit_and_up_down_symmetry(self):
        for step_h, tread_d, num_steps, mid_x in (
            (0.08, 0.15, 6, 0.95),
            (0.12, 0.20, 6, 1.11),
        ):
            r_up = self.make_robot()
            r_dn = self.make_robot()

            # Exact staircase surface: upstairs and downstairs weights are strictly symmetric.
            for cx in (-0.20, 0.42, mid_x, 0.5 + num_steps * tread_d - 0.05):
                self._measure_stair_at(r_up, cx, step_h, tread_d, num_steps, use_grid=False)
                self._measure_stair_at(r_dn, cx, -step_h, tread_d, num_steps, use_grid=False)
                self.assertAlmostEqual(
                    r_up._get_base_height_corner_weight().item(),
                    r_dn._get_base_height_corner_weight().item(),
                    places=6,
                )

            # 0.1 m min-grid sampling (matching _get_heights in training):
            # Flat approach before stairs
            self._measure_stair_at(r_up, -0.20, step_h, tread_d, num_steps)
            self._measure_stair_at(r_dn, -0.20, -step_h, tread_d, num_steps)
            self.assertAlmostEqual(r_up._get_base_height_corner_weight().item(), 1.0, places=6)
            self.assertAlmostEqual(r_dn._get_base_height_corner_weight().item(), 1.0, places=6)

            # First riser entry (start_x = 0.50 m; min-grid shifts drop 0.1 m earlier for downstairs)
            self._measure_stair_at(r_up, 0.42, step_h, tread_d, num_steps)
            self._measure_stair_at(r_dn, 0.32, -step_h, tread_d, num_steps)
            for w_entry in (
                r_up._get_base_height_corner_weight().item(),
                r_dn._get_base_height_corner_weight().item(),
            ):
                self.assertGreaterEqual(w_entry, 0.20)
                self.assertLess(w_entry, 0.30)

            # Continuous stair midsection recovers >= 0.90 (exact 1.0 on 20 cm tread)
            self._measure_stair_at(r_up, mid_x, step_h, tread_d, num_steps)
            self.assertGreaterEqual(r_up._get_base_height_corner_weight().item(), 0.90)

            # Top landing exit (convex corner)
            top_exit_x = 0.5 + num_steps * tread_d - 0.05
            self._measure_stair_at(r_up, top_exit_x, step_h, tread_d, num_steps)
            w_exit = r_up._get_base_height_corner_weight().item()
            self.assertGreaterEqual(w_exit, 0.20)
            self.assertLess(w_exit, 0.30)

    def test_all_heading_approaches_relax_at_first_riser(self):
        for yaw_deg in (0.0, 45.0, 90.0, 180.0):
            yaw = math.radians(yaw_deg)
            r = self.make_robot(yaw=yaw)
            self._measure_stair_at(r, 0.40, 0.12, 0.20, 6, yaw=yaw)
            w = r._get_base_height_corner_weight().item()
            self.assertLess(w, 0.35, f"Expected relaxation at yaw={yaw_deg} deg, got {w}")
            self.assertGreaterEqual(w, 0.20)

    def test_stateless_legacy_disabled_and_config_validation(self):
        # Repeated queries must be stateless
        r = self.make_robot()
        self._measure_stair_at(r, 0.42, 0.12, 0.20, 6)
        first = r._reward_base_height()
        second = r._reward_base_height()
        torch.testing.assert_close(first, second)
        self.assertLess(first.item(), (0.20 - r.cfg.rewards.base_height_target) ** 2 * 0.30)

        # Disabled flag (and base LeggedRobotCfg default) leaves raw cost unchanged
        self.assertFalse(LeggedRobotCfg.rewards.base_height_corner_relax)
        r_off = self.make_robot(corner_relax=False)
        self._measure_stair_at(r_off, 0.42, 0.12, 0.20, 6)
        self.assertFalse(hasattr(r_off, 'base_height_corner_fit'))
        self.assertAlmostEqual(r_off._reward_base_height().item(), (0.20 - r_off.cfg.rewards.base_height_target) ** 2, places=6)

        # Invalid parameters raise ValueError
        with self.assertRaises(ValueError):
            self.make_robot(measure_heights=False)
        for bad in (
            {'base_height_corner_min_weight': -0.1},
            {'base_height_corner_min_weight': 1.1},
            {'base_height_corner_slope_scale': 0.0},
            {'base_height_corner_half_length': 0.0},
            {'base_height_corner_half_width': 0.0},
            {'base_height_corner_half_length': 0.1, 'base_height_corner_half_width': 0.05},
        ):
            with self.assertRaises(ValueError):
                self.make_robot(**bad)

        # Enabling flag after init without initializing reference raises RuntimeError
        r_off.cfg.rewards.base_height_corner_relax = True
        with self.assertRaises(RuntimeError):
            r_off._reward_base_height()


if __name__ == '__main__':
    unittest.main()
