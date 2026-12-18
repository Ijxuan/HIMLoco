"""MuJoCo 回放的 CPU 回归测试。无需策略文件、训练环境或显示器。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import play_minich_mujoco as sim
except ModuleNotFoundError as exc:
    if exc.name != "mujoco":
        raise
    raise unittest.SkipTest("可选 MuJoCo 依赖未安装，见 readme-zh.md") from exc


class TestMiniChMujoco(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.initial = sim.build_scene()

    def setUp(self):
        self.data = sim.mj.MjData(self.model)
        self.data.qpos[:] = self.initial.qpos
        self.ctrl = sim.Controller(self.model, None)

    def test_import_and_joint_mapping(self):
        self.assertEqual((self.model.nq, self.model.nv), (19, 18))
        # 训练设置下 CPU PhysX 读回的总质量，含无显式惯量的 trunk。
        self.assertAlmostEqual(self.model.body_mass.sum(), 15.00100414, places=6)
        np.testing.assert_allclose(self.ctrl.limit, [18., 18., 26.] * 4)
        for i, leg in enumerate(("FL", "FR", "RL", "RR")):
            for j, part in enumerate(("hip", "thigh", "calf")):
                joint = self.model.joint(f"{leg}_{part}_joint")
                self.assertEqual(joint.qposadr[0], self.ctrl.pos[3*i+j])
                self.assertEqual(joint.dofadr[0], self.ctrl.vel[3*i+j])
            foot = self.model.geom(f"{leg}_foot_collision0")
            self.assertAlmostEqual(foot.friction[0], 2.)
            self.assertFalse(foot.contype[0] & foot.conaffinity[0])
            self.assertTrue(foot.conaffinity[0] & self.model.geom("ground").contype[0])

    def test_observations(self):
        self.data.qvel[3:6] = [1., 2., 3.]
        self.data.qvel[self.ctrl.vel] = np.arange(12)
        self.data.qpos[self.ctrl.pos] += np.arange(12) * .01
        self.ctrl.action = np.arange(12) * -.1
        obs = self.ctrl.observe(self.data, .4).numpy().copy()
        self.assertEqual(obs.shape, (1, 270))
        np.testing.assert_allclose(obs[0, :9], [.8, 0, 0, .25, .5, .75, 0, 0, -1])
        np.testing.assert_allclose(obs[0, 9:21], np.arange(12) * .01)
        np.testing.assert_allclose(obs[0, 21:33], np.arange(12) * .05)
        np.testing.assert_allclose(obs[0, 33:45], self.ctrl.action)
        self.assertFalse(obs[0, 45:].any())
        self.data.qpos[3:7] = [np.sqrt(.5), 0., np.sqrt(.5), 0.]
        new = self.ctrl.observe(self.data, 0.).numpy()
        np.testing.assert_allclose(new[0, 6:9], [1, 0, 0], atol=1e-6)
        np.testing.assert_array_equal(new[0, 45:90], obs[0, :45])

    def test_course_boxes_and_down_start(self):
        for i, x, z in [(0, .5, .08), (7, 1.55, .64), (8, 1.7, .64),
                        (9, 2.5, .60), (13, 3.3, .12)]:
            geom = self.model.geom(f"step_{i}")
            self.assertAlmostEqual(geom.pos[0] - geom.size[0], x)
            self.assertAlmostEqual(geom.pos[2] + geom.size[2], z)
            self.assertAlmostEqual(geom.size[1], .4)
        m, d = sim.build_scene("down", height=.12, count=8)
        self.assertAlmostEqual(d.qpos[2], .96 + .36)
        self.assertAlmostEqual(m.geom("step_0").size[2] * 2, .96)
        self.assertAlmostEqual(m.geom("step_7").size[2] * 2, .12)
        self.assertEqual(d.ncon, 0)

    def test_pd_timing_and_limits(self):
        class FixedPolicy:
            def act_inference(self, obs):
                return sim.torch.full((1, 12), 100.)
        self.ctrl.policy = FixedPolicy()
        self.ctrl.step(self.model, self.data, 0.)
        self.assertAlmostEqual(self.data.time, .02)
        self.assertAlmostEqual(self.model.opt.timestep, .005)
        np.testing.assert_allclose(self.data.qfrc_applied[self.ctrl.vel], self.ctrl.limit)
        np.testing.assert_array_equal(self.data.qfrc_applied[:6], 0.)


if __name__ == "__main__":
    unittest.main()
