"""Regression cases for the terrain curriculum used in 4cc2bbe."""
import unittest
from types import SimpleNamespace

import isaacgym
import torch
from legged_gym.envs.base.legged_robot import LeggedRobot


class TestTerrainCurriculum(unittest.TestCase):
    def robot(self, n):
        r = LeggedRobot.__new__(LeggedRobot)
        r.init_done = True
        r.root_states = torch.zeros(n, 13)
        r.commands = torch.zeros(n, 4)
        r.max_episode_length_s = 20.
        r.time_out_buf = torch.ones(n, dtype=torch.bool)
        r.terrain = SimpleNamespace(env_length=8.)
        r.terrain_levels = torch.full((n,), 3, dtype=torch.long)
        r.terrain_types = torch.zeros(n, dtype=torch.long)
        r.max_terrain_level = 10
        r.terrain_origins = torch.zeros(10, 1, 3)
        r.env_origins = torch.zeros(n, 3)
        return r

    def finish(self, r):
        r._update_terrain_curriculum(torch.arange(len(r.terrain_levels)))
        return r.terrain_levels.tolist()

    def test_ordinary_terrain_uses_final_distance_and_command(self):
        r = self.robot(4)
        r.env_origins[:, 0] = 10.
        r.root_states[:, 0] = torch.tensor([14.5, 14., 12., 12.])
        r.commands[:, 0] = torch.tensor([.3, .3, .3, 0.])
        r.time_out_buf[0] = False  # A fall after crossing 4 m still promotes.
        self.assertEqual(self.finish(r), [4, 3, 2, 3])

    def test_in_place_turn_holds_on_timeout_and_demotes_on_fall(self):
        r = self.robot(2)
        r.root_states[:, 0] = 4.5
        r.commands[:, 2] = .5
        r.time_out_buf[1] = False
        self.assertEqual(self.finish(r), [3, 2])

    def test_long_stairs_use_landing_timeout_and_final_command(self):
        r = self.robot(4)
        r.cfg = SimpleNamespace(terrain=SimpleNamespace(long_stairs_start_level=2))
        r.long_stair_mask = torch.ones(4, dtype=torch.bool)
        r.long_stair_success = torch.tensor([True, True, False, False])
        r.time_out_buf[1] = False
        r.commands[2, 0] = .1
        self.assertEqual(self.finish(r), [4, 2, 2, 3])


if __name__ == '__main__':
    unittest.main()
