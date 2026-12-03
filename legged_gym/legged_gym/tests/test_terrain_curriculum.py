"""Episode accounting and failure priority for the terrain curriculum."""
import isaacgym
import unittest
from types import SimpleNamespace
import torch
from legged_gym.envs.base.legged_robot import LeggedRobot


class TestTerrainCurriculum(unittest.TestCase):
    def robot(self, n=1):
        r = LeggedRobot.__new__(LeggedRobot)
        r.init_done = True
        r.dt = 1.
        r.root_states = torch.zeros(n, 13)
        r.root_states[:, 6] = 1.
        r.base_quat = r.root_states[:, 3:7]
        r.commands = torch.zeros(n, 4)
        r.terrain_start_xy = torch.zeros(n, 2)
        r.terrain_previous_xy = torch.zeros(n, 2)
        r.terrain_step_command = torch.zeros(n, 2)
        r.terrain_command_distance = torch.zeros(n)
        r.terrain_command_progress = torch.zeros(n)
        r.terrain_failure_buf = torch.zeros(n, dtype=torch.bool)
        r.time_out_buf = torch.ones(n, dtype=torch.bool)
        r.terrain = SimpleNamespace(env_length=8.)
        r.terrain_levels = torch.full((n,), 3, dtype=torch.long)
        r.terrain_types = torch.zeros(n, dtype=torch.long)
        r.max_terrain_level = 10
        r.terrain_origins = torch.zeros(10, 1, 3)
        r.env_origins = torch.zeros(n, 3)
        return r

    def advance(self, r, vx, dx, steps=1):
        for _ in range(steps):
            r.commands[:, 0] = vx
            r._begin_terrain_progress_step()
            r.root_states[:, 0] += dx
            r._accumulate_terrain_progress()

    def finish(self, r):
        r._update_terrain_curriculum(torch.arange(len(r.terrain_levels)))
        return r.terrain_levels.tolist()

    def test_spawn_offsets_do_not_change_result(self):
        for travel, expected in [(3.5, [3, 3]), (4.5, [4, 4])]:
            r = self.robot(2)
            r.root_states[:, 0] = torch.tensor([-1., 1.])
            r._reset_terrain_progress(torch.arange(2))
            self.advance(r, travel, travel)
            self.assertEqual(self.finish(r), expected)

    def test_perfect_reversal_holds_level(self):
        r = self.robot()
        self.advance(r, .3, .3, 10)
        self.advance(r, -.3, -.3, 10)
        self.assertAlmostEqual(r.terrain_command_distance.item(), 6., places=5)
        self.assertAlmostEqual(r.terrain_command_progress.item(), 6., places=5)
        self.assertEqual(self.finish(r), [3])

    def test_new_unexecuted_command_does_not_change_result(self):
        for final_speed in [0., .8, -1.]:
            r = self.robot()
            self.advance(r, .2, .15, 20)
            r.commands[:, 0] = final_speed
            self.assertEqual(self.finish(r), [3])

    def test_wrong_direction_or_stall_demotes(self):
        for dx in [0., -.2]:
            r = self.robot()
            self.advance(r, .2, dx, 10)
            self.assertEqual(self.finish(r), [2])

    def test_turn_and_stand_have_no_translation_demand(self):
        r = self.robot()
        r.commands[:, 2] = .5
        self.advance(r, 0., .01, 20)
        self.assertEqual(r.terrain_command_distance.item(), 0.)
        self.assertEqual(self.finish(r), [3])

    def test_world_direction_and_pre_resampling_command(self):
        r = self.robot()
        r.base_quat[:] = torch.tensor([[0., 0., 2**-.5, 2**-.5]])
        r.commands[:, 0] = .3
        r._begin_terrain_progress_step()
        r.commands[:, 0] = -.8
        r.root_states[:, 1] += .3
        r._accumulate_terrain_progress()
        self.assertAlmostEqual(r.terrain_command_progress.item(), .3, places=6)
        self.assertAlmostEqual(r.terrain_command_distance.item(), .3, places=6)

    def test_failure_overrides_distance_including_timeout_collision(self):
        for timeout in [False, True]:
            r = self.robot(2)
            r.root_states[:, 0] = torch.tensor([3., 4.5])
            r.terrain_command_distance[:] = 4.
            r.terrain_command_progress[:] = 4.
            r.contact_forces = torch.zeros(2, 1, 3)
            r.contact_forces[:, 0, 2] = 2.
            r.termination_contact_indices = [0]
            r.max_episode_length = 20
            r.episode_length_buf = torch.full((2,), 21 if timeout else 10)
            r.check_termination()
            self.assertTrue(r.reset_buf.all())
            self.assertEqual(self.finish(r), [2, 2])

    def test_partial_reset_clears_only_selected_episode(self):
        r = self.robot(2)
        self.advance(r, .3, .2, 5)
        r.terrain_failure_buf[:] = True
        r._reset_terrain_progress(torch.tensor([0]))
        torch.testing.assert_close(r.terrain_start_xy[0], r.root_states[0, :2])
        self.assertEqual(r.terrain_command_distance[0].item(), 0.)
        self.assertEqual(r.terrain_command_progress[0].item(), 0.)
        self.assertFalse(r.terrain_failure_buf[0])
        self.assertGreater(r.terrain_command_distance[1].item(), 0.)
        self.assertTrue(r.terrain_failure_buf[1])

    def test_special_stairs_use_episode_demand_and_failure_priority(self):
        r = self.robot(4)
        r.cfg = SimpleNamespace(terrain=SimpleNamespace(long_stairs_start_level=2))
        r.long_stair_mask = torch.ones(4, dtype=torch.bool)
        r.long_stair_success = torch.tensor([False, False, True, True])
        # All last commands are standing: only the second episode never moved.
        r.terrain_command_distance[:] = torch.tensor([2., 0., 2., 2.])
        r.terrain_failure_buf[3] = True
        self.assertEqual(self.finish(r), [2, 3, 4, 2])

    def test_four_meter_threshold_is_preserved(self):
        r = self.robot()
        self.advance(r, .2, .2, 1)
        r.root_states[:, 0] = 4.
        self.assertEqual(self.finish(r), [3])


if __name__ == '__main__':
    unittest.main()
