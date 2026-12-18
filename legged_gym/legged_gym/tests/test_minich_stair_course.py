"""直接检查回放碰撞网格和高度图，无需加载 Isaac Gym。"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import minich_stair_course as course


class StairCourseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = SimpleNamespace(border_size=4., horizontal_scale=course.SAMPLE_SPACING_M,
                              vertical_scale=.005)
        terrain = course.build_course(cfg, 3, .5, 1., 15.)
        # 转回世界坐标，以厘米检查 PhysX 实际接收的每个三角形。
        points = (terrain.vertices - [4., 4., 0.]) * 100
        np.testing.assert_allclose(points, points.round(), atol=.0001)
        triangles = points.round().astype(int)[terrain.triangles]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        cls.normals = np.sign(normals)
        cls.lo, cls.hi = triangles.min(axis=1), triangles.max(axis=1)
        cls.samples = terrain.heightsamples * cfg.vertical_scale * 100

    def test_full_profile_and_clear_width(self):
        # X 从 50 cm 开始。单独写出预期长度和标高，避免复用生成代码。
        expected = np.repeat([8, 16, 24, 32, 40, 48, 56, 64, 64, 60, 48, 36, 24, 12, 0],
                             [15] * 8 + [80] + [20] * 6)
        for center in (400, 500, 600):
            lane = self.samples[450:770, center-45:center+45]
            np.testing.assert_allclose(lane[:, 5:85], np.tile(expected[:, None], (1, 80)))
            self.assertFalse(lane[:, :5].any())
            self.assertFalse(lane[:, 85:].any())
        self.assertFalse(self.samples[:450].any())
        self.assertFalse(self.samples[770:].any())

    def test_riser_positions_heights_and_normals(self):
        self.assertTrue((np.abs(self.normals).sum(axis=1) == 1).all())
        for y in (0, 100, 200):
            mask = (self.normals[:, 0] != 0) & (self.lo[:, 1] == y-40) & (self.hi[:, 1] == y+40)
            faces = np.column_stack((self.lo[mask, 0], self.lo[mask, 2],
                                     self.hi[mask, 2], self.normals[mask, 0]))
            up = [(50 + i*15, i*8, (i+1)*8, -1) for i in range(8)]
            down = [(250, 60, 64, 1)] + [(270 + i*20, 48 - i*12, 60 - i*12, 1) for i in range(5)]
            np.testing.assert_array_equal(faces, np.repeat(up + down, 2, axis=0))

    def test_collision_surfaces_match_sampling_grid(self):
        # 遍历每个水平面内部的网格点。最后一级由贯穿全场的地平面提供。
        self.assertFalse((self.normals[:, 2] < 0).any())
        top = np.zeros_like(self.samples)
        for lo, hi in zip(self.lo[self.normals[:, 2] > 0], self.hi[self.normals[:, 2] > 0]):
            x, y, z = lo
            top[x+400:hi[0]+400, y+400:hi[1]+400] = z
        np.testing.assert_allclose(top, self.samples)

    def test_open_sides_end_at_tread_height(self):
        self.assertEqual(np.count_nonzero(self.normals[:, 1]), 3 * 2 * 14 * 2)
        for y in (0, 100, 200):
            for side in (-1, 1):
                wall = (self.lo[:, 1] == y + side*40) & (self.normals[:, 1] == side)
                self.assertEqual(wall.sum(), 2 * 14)
                np.testing.assert_array_equal(self.lo[wall, 2], 0)
                tread = self.samples[self.lo[wall, 0] + 400, y + 400]
                np.testing.assert_allclose(self.hi[wall, 2], tread)


if __name__ == "__main__":
    unittest.main()
