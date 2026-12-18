import isaacgym
import unittest
from types import SimpleNamespace
import torch
from legged_gym.envs.minich.minich_config import MiniChRoughCfg
from legged_gym.utils.swing_peak_height import SwingPeakHeight, peak_height_score
import test_command_stages


class TestPeakHeight(unittest.TestCase):
    def setUp(self):
        # Legacy fixtures use 0.20 s cycles and omit the optional period.
        self.cfg = SimpleNamespace(**{
            key: value for key, value in vars(MiniChRoughCfg.rewards).items()
            if key.startswith('swing_peak_height_') and key != 'swing_peak_height_reference_period'
        })
        self.cfg.swing_peak_height_stance_time = .06
        self.cfg.swing_peak_height_min_air_time = .08
        self.r = SwingPeakHeight(2, 4, 'cpu', self.cfg, .02)
        self.h = torch.zeros(2,4)
        self.contact = torch.ones(2,4,dtype=torch.bool)
        self.cmd = torch.tensor([[.3,0.,0.],[-.3,0.,0.]])
        self.enabled = torch.tensor([True,False])

    def step(self,n=1):
        total=torch.zeros(2)
        for _ in range(n):
            self.r.update(self.h,self.contact,self.cmd,self.enabled)
            total += self.r.score*.02
        return total

    def swing(self,height):
        self.step(3);self.contact.zero_();self.h[:]=height
        credit=self.step(5)
        self.contact.fill_(True);credit+=self.step(2)
        return credit

    def set_period(self, period):
        self.cfg.swing_peak_height_reference_period = period
        self.r = SwingPeakHeight(2, 4, 'cpu', self.cfg, .02)

    def test_zero_reference_period_preserves_repeated_credit(self):
        self.set_period(0.)
        for _ in range(3):
            torch.testing.assert_close(self.swing(.05), torch.tensor([4., 0.]))

    def test_positive_reward_rate_bounded_at_short_period(self):
        for extra_stance_steps, cycles in [(0, 4), (10, 2)]:
            self.set_period(.40)
            torch.testing.assert_close(self.swing(.05), torch.tensor([4., 0.]))
            total = torch.zeros(2)
            for _ in range(cycles):
                self.step(extra_stance_steps)
                total += self.swing(.05)
            # Both schedules cover 0.80 s, with four feet at the target.
            torch.testing.assert_close(total / .80, torch.tensor([10., 0.]))

    def test_negative_scores_and_timeouts_keep_full_penalty(self):
        self.cfg.swing_peak_height_timeout = .16
        self.set_period(.40)
        self.swing(.05)
        torch.testing.assert_close(self.swing(.0125), torch.tensor([-1., 0.]))
        self.step(3)
        self.contact.zero_()
        torch.testing.assert_close(self.step(8), torch.tensor([-4., 0.]))
        self.assertTrue(self.r.timed_out[0].all())

    def test_reset_restores_first_event_budget_only_for_reset_env(self):
        self.set_period(.40)
        self.enabled.fill_(True)
        self.swing(.05)
        self.r.reset(torch.tensor([0]))
        torch.testing.assert_close(self.swing(.05), torch.tensor([4., 2.]))

    def test_cancelled_time_cannot_refill_budget(self):
        self.set_period(.40)
        self.swing(.05)
        self.enabled.zero_()
        self.step(20)
        self.enabled[0] = True
        torch.testing.assert_close(self.swing(.05), torch.tensor([2., 0.]))

    def test_invalid_reference_period(self):
        for period in (-.01, float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'swing_peak_height_reference_period'):
                self.set_period(period)

    def test_curve_sign_peak_continuity(self):
        h=torch.tensor([0.,.0125,.025,.0625,.10,.14,.18,.22,.26])
        expected=torch.tensor([-1.,-.25,0.,.75,1.,.75,0.,-.25,-1.])
        torch.testing.assert_close(peak_height_score(h, lower=.025, target=.10, upper=.18),expected,atol=1e-6,rtol=1e-6)
        for edge in [.025,.10,.18]:
            scores=peak_height_score(torch.tensor([edge-1e-7,edge,edge+1e-7]), lower=.025, target=.10, upper=.18)
            self.assertLess((scores.max()-scores.min()).item(),1e-4)

    def test_once_per_swing_and_only_selected_envs(self):
        total=self.swing(.05)
        torch.testing.assert_close(total,torch.tensor([4.,0.]))
        self.assertEqual(self.step(20).sum(),0)
        self.assertEqual(self.r.stats['count'][0].sum(),4)
        self.assertEqual(self.r.stats['count'][1].sum(),0)

    def test_peak_not_landing_height(self):
        self.step(3);self.contact.zero_();self.h[:]=.05;self.step(4)
        self.h.zero_();self.step();self.contact.fill_(True)
        torch.testing.assert_close(self.step(2),torch.tensor([4.,0.]))

    def test_overshoot_not_erased_by_lowering(self):
        self.step(3);self.contact.zero_();self.h[:]=.31;self.step(4)
        self.h[:]=.05;self.step();self.contact.fill_(True)
        torch.testing.assert_close(self.step(2),torch.tensor([-4.,0.]))

    def test_underheight_negative(self):
        torch.testing.assert_close(self.swing(.0125),torch.tensor([-1.,0.]))

    def test_timeout_once_no_hanging_credit(self):
        self.step(3);self.contact.zero_();self.h[:]=.05
        torch.testing.assert_close(self.step(30),torch.tensor([-4.,0.]))
        self.assertEqual(self.step(50).sum(),0)
        self.assertEqual(self.r.stats['timeout'][0].sum(),4)

    def test_no_initial_airborne_or_stance_credit(self):
        self.contact.zero_();self.h[:]=.05
        self.assertEqual(self.step(50).sum(),0)
        self.contact.fill_(True)
        self.assertEqual(self.step(50).sum(),0)

    def test_short_dropout_cannot_earn_positive_reward(self):
        self.step(3);self.contact.zero_();self.h[:]=.05;self.step()
        self.contact.fill_(True)
        self.assertEqual(self.step(2).sum(),0)

    def test_cancel_and_reset_do_not_carry_old_peak(self):
        self.step(3);self.contact.zero_();self.h[:]=.05;self.step(4)
        self.enabled.zero_();self.step()
        self.assertFalse(self.r.active.any())
        self.enabled[0]=True
        self.assertEqual(self.step(30).sum(),0)
        self.r.reset(torch.tensor([0]))
        self.assertEqual(self.r.peak.sum(),0)

    def test_reverse_command_cancels_old_cycle(self):
        self.step(3);self.contact.zero_();self.h[:]=.05;self.step(4)
        self.cmd*=-1;self.step()
        self.assertFalse(self.r.active.any())
        self.assertEqual(self.step(30).sum(),0)

    def test_duration_invariant_event_budget(self):
        for n in [4,10,20]:
            self.setUp();self.step(3);self.contact.zero_();self.h[:]=.05
            total=self.step(n);self.contact.fill_(True);total+=self.step(2)
            torch.testing.assert_close(total,torch.tensor([4.,0.]))

    def test_independent_feet(self):
        self.step(3);self.contact[:,0]=False;self.h[:,0]=.05;self.step(5)
        self.contact.fill_(True)
        torch.testing.assert_close(self.step(2),torch.tensor([1.,0.]))

    def test_v4_height_and_reference_period(self):
        self.assertEqual(self.cfg.swing_peak_height_max, .11)
        self.set_period(MiniChRoughCfg.rewards.swing_peak_height_reference_period)
        self.assertEqual(self.r.reference_period, 24 * self.r.dt)
        torch.testing.assert_close(self.swing(.05), torch.tensor([4., 0.]))
        torch.testing.assert_close(self.swing(.05), torch.tensor([4. * 10 / 24, 0.]))
        torch.testing.assert_close(self.swing(.11), torch.zeros(2))
        torch.testing.assert_close(self.swing(.12), torch.tensor([-4. / 36, 0.]))


class TestGaitSampling(unittest.TestCase):
    def robot(self):
        r=test_command_stages.TestCommandStages().make_robot(n=100)
        r.cfg.commands.gait_training_fraction=.2
        r.cfg.commands.gait_training_speed_range=[.2,.5]
        return r

    def test_low_speed_group_no_turns_even_with_high_curriculum(self):
        r=self.robot();r.command_ranges['lin_vel_x']=[-3.,3.]
        r.cfg.commands.in_place_turn_probability=1.
        r.cfg.commands.turn_to_stand_probability=0.
        for _ in range(20):
            r._resample_commands(torch.arange(100))
            self.assertTrue((r.commands[:20,0].abs()>=.2).all())
            self.assertTrue((r.commands[:20,0].abs()<=.5).all())
            self.assertFalse(r.commands[:20,1:3].any())
            self.assertFalse(r.in_place_turn_buf[:20].any())
            self.assertTrue(r.in_place_turn_buf[20:].all())
            self.assertTrue((r.command_stage[:20]==r.COMMAND_NORMAL).all())
        r._post_physics_step_callback()
        self.assertFalse(r.commands[:20,2].any())
        self.assertTrue((r.commands[20:,2].abs()>0).any())

    def test_explicit_zero_range_and_subset(self):
        r=self.robot();r.command_ranges['lin_vel_x']=[0.,0.]
        r.commands.fill_(.123)
        r._resample_commands(torch.tensor([3,7]))
        self.assertFalse(r.commands[[3,7],:3].any())
        self.assertTrue((r.commands[0]==.123).all())

    def test_exact_minimum_speed_not_removed_by_deadband(self):
        r=self.robot();r.cfg.commands.gait_training_speed_range=[.2,.2]
        r._resample_commands(torch.arange(100))
        torch.testing.assert_close(r.commands[:20,0].abs(),torch.full((20,),.2))

    def test_curriculum_cannot_expand_gait_group(self):
        r=self.robot();before=list(r.command_ranges['lin_vel_x'])
        r.update_command_curriculum(torch.arange(100))
        self.assertEqual(r.command_ranges['lin_vel_x'],before)

if __name__=='__main__':unittest.main()
