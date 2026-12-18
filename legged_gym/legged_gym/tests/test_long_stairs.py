import isaacgym
import unittest
import copy
import types
import numpy as np
import torch
from legged_gym.envs.minich.minich_config import MiniChRoughCfg
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.terrain import (
    Terrain, compact_heightfield_to_trimesh, exact_pyramid_stairs_terrain, long_tread_stairs, long_stair_height,
)
from isaacgym import terrain_utils


class TestLongStairs(unittest.TestCase):
    def test_exact_geometry(self):
        t=terrain_utils.SubTerrain(width=80,length=80,horizontal_scale=.1,vertical_scale=.005)
        long_tread_stairs(t)
        h=t.height_field_raw[:,40]
        self.assertEqual(h[40],0)
        self.assertEqual(h[52],16)
        self.assertEqual(h[64],32)
        self.assertEqual(h[51],0)
        self.assertTrue(np.all(h[52:64]==16))
        self.assertTrue(np.all(h[64:]==32))
        np.testing.assert_array_equal(h[1:40],h[79:40:-1])

    def test_default_course_riser_heights(self):
        cfg = MiniChRoughCfg().terrain
        cfg.mesh_type = 'heightfield'
        cfg.border_size = 0.
        terrain = Terrain(cfg, 20)
        # Centre line of the final dedicated column, from spawn towards +X.
        approach = int(round(cfg.long_stairs_approach / cfg.horizontal_scale))
        depth = int(round(cfg.long_stairs_depth / cfg.horizontal_scale))
        for level, rise_cm in enumerate([0, 0, 8, 10, 12, 12, 12, 12, 12, 12]):
            centre = level * terrain.length_per_env_pixels + terrain.length_per_env_pixels // 2
            y = (cfg.num_cols - 1) * terrain.width_per_env_pixels + terrain.width_per_env_pixels // 2
            profile = terrain.height_field_raw[centre:centre + approach + depth + 1, y]
            rise = round(rise_cm / (100 * cfg.vertical_scale))
            np.testing.assert_array_equal(profile, [0] * approach + [rise] * depth + [2 * rise])

    def test_columns_and_levels(self):
        cfg=types.SimpleNamespace(**{k:getattr(MiniChRoughCfg.terrain,k) for k in dir(MiniChRoughCfg.terrain) if not k.startswith('_')})
        cfg.mesh_type='heightfield';cfg.border_size=0.
        # Explicitly exercise the retained short-tread course, with 20 cm treads.
        cfg.long_stairs_short_depths = ()
        cfg.long_stairs_height_levels=[.08,.10,.12,.15,.18];cfg.long_stairs_depth=.20
        t=Terrain(cfg,20)
        self.assertEqual(t.long_stair_columns,3)
        rows = t.length_per_env_pixels
        cols = t.width_per_env_pixels
        centre_row = rows // 2
        centre_col = cols // 2
        approach = int(round(cfg.long_stairs_approach / cfg.horizontal_scale))
        depth = int(round(cfg.long_stairs_depth / cfg.horizontal_scale))
        for j in range(17,20):
            for i in range(cfg.num_rows):
                tile=t.height_field_raw[i*rows:(i+1)*rows,j*cols:(j+1)*cols]
                rise = int(round(long_stair_height(cfg, i) / cfg.vertical_scale))
                self.assertEqual(tile.max(), 2 * rise)
                self.assertEqual(tile[centre_row + approach - 1, centre_col], 0)
                np.testing.assert_array_equal(tile[centre_row + approach:centre_row + approach + depth, centre_col], [rise] * depth)
                self.assertTrue(np.all(tile[centre_row + approach + depth:, centre_col] == 2 * rise))
                self.assertEqual(t.env_origins[i,j,2],0)
        r = LeggedRobot.__new__(LeggedRobot)
        r.cfg = types.SimpleNamespace(terrain=cfg)
        r.num_envs = 20; r.device = 'cpu'; r.terrain = t
        r._get_env_origins()
        self.assertTrue((r.terrain_levels[r.long_stair_mask] <= cfg.long_stairs_start_level).all())
        torch.testing.assert_close(r.long_stair_step_heights,
                                  torch.tensor([0.,0.,.08,.10,.12,.15,.18,.18,.18,.18]))
        cfg.long_stairs_enabled=False
        old=Terrain(cfg,20)
        self.assertEqual(old.long_stair_columns,0)

    def robot(self):
        r=LeggedRobot.__new__(LeggedRobot)
        r.cfg=MiniChRoughCfg();r.cfg.terrain.long_stairs_height_levels=[.08,.10,.12,.15,.18]
        r.cfg.terrain.long_stairs_depth=.20;r.num_envs=3;r.device='cpu';r.dt=.02
        r.long_stair_mask=torch.tensor([True,True,False])
        r.long_stair_counts=torch.tensor([2,2,0])
        r.long_stair_landing_x=torch.tensor([1.4,1.4,0.])
        r.terrain_levels=torch.tensor([2,2,2]);r.terrain_types=torch.zeros(3,dtype=torch.long)
        r.long_stair_success=torch.zeros(3,dtype=torch.bool);r.long_stair_hold=torch.zeros(3)
        r.long_stair_step_heights=torch.tensor([long_stair_height(r.cfg.terrain,i) for i in range(10)])
        r.env_origins=torch.zeros(3,3);r.feet_pos=torch.zeros(3,4,3)
        r.feet_pos[...,0]=2.8;r.feet_pos[...,2]=.18
        r.feet_indices=torch.arange(4);r.contact_forces=torch.zeros(3,4,3);r.contact_forces[...,2]=10
        r.projected_gravity=torch.tensor([[0.,0.,-1.]]*3)
        return r

    def test_mixed_columns_use_actual_last_riser_for_promotion(self):
        r = self.robot()
        r.cfg = MiniChRoughCfg()
        cfg = r.cfg.terrain
        cfg.mesh_type = 'heightfield'
        cfg.border_size = 0.
        r.terrain = Terrain(cfg, 20)
        r.num_envs = 20
        r._get_env_origins()
        self.assertEqual(r.long_stair_counts[-3:].tolist(), [5, 5, 2])
        torch.testing.assert_close(r.long_stair_landing_x[-3:], torch.tensor([1.8, 2., 2.4]))
        for col, depth, count in ((17, 3, 5), (18, 4, 5), (19, 24, 2)):
            for row in range(10):
                tile = r.terrain.height_field_raw[row*160:(row+1)*160, col*160:(col+1)*160]
                rise = [0, 0, 16, 20, 24][min(row, 4)]
                profile = np.repeat(np.arange(1, count), depth) * rise
                expected = np.r_[np.zeros(24), profile, np.full(56-len(profile), count*rise)]
                np.testing.assert_array_equal(tile[80:, 80], expected)
                np.testing.assert_array_equal(tile[80:0:-1, 80], expected)

        r.terrain_levels[:] = 4
        r.env_origins = r.terrain_origins[r.terrain_levels, r.terrain_types]
        r.contact_forces = torch.full((20, 4, 3), 10.)
        r.projected_gravity = torch.tensor([[0., 0., -1.]] * 20)
        r.feet_pos = r.env_origins[:, None, :].repeat(1, 4, 1)
        r.feet_pos[-3:, :, 0] += torch.tensor([[1.90], [-1.90], [2.50]])
        r.feet_pos[-3:, :, 2] += torch.tensor([[.50], [.62], [.26]])
        for _ in range(11):
            r._update_long_stair_success()
        # 15 cm column is too low. 20 cm column has not crossed its last riser.
        self.assertEqual(r.long_stair_success[-3:].tolist(), [False, False, True])
        r.feet_pos[-3, :, 2] += .12
        r.feet_pos[-2, :, 0] -= .20
        for _ in range(11):
            r._update_long_stair_success()
        self.assertTrue(r.long_stair_success[-3:].all())

    def test_success_requires_hold_all_feet_and_tile(self):
        r=self.robot();r.feet_pos[1,0,0]=1.3
        for _ in range(11):r._update_long_stair_success()
        self.assertEqual(r.long_stair_success.tolist(),[True,False,False])
        r.long_stair_success.zero_();r.long_stair_hold.zero_();r.feet_pos[...,1]=5
        for _ in range(11):r._update_long_stair_success()
        self.assertFalse(r.long_stair_success.any())

    def test_success_uses_current_height_and_both_landings(self):
        r=self.robot();r.terrain_levels[:2]=torch.tensor([2,6])
        r.feet_pos[...,0]=1.6
        # Low-stage height must not count as success on the 18 cm stage.
        for _ in range(11):r._update_long_stair_success()
        self.assertEqual(r.long_stair_success.tolist(),[True,False,False])
        r.feet_pos[1,:,0]=-1.6;r.feet_pos[1,:,2]=.38
        for _ in range(11):r._update_long_stair_success()
        self.assertTrue(r.long_stair_success[1])

    def test_height_schedule_and_invalid_geometry(self):
        cfg=MiniChRoughCfg().terrain
        cfg.long_stairs_height_levels=[.08,.10,.12,.15,.18]
        self.assertEqual([long_stair_height(cfg,i) for i in range(2,7)], [.08,.10,.12,.15,.18])
        t=terrain_utils.SubTerrain(width=80,length=80,horizontal_scale=.1,vertical_scale=.005)
        for approach in [0., -.1, .25, 4.]:
            with self.assertRaises(ValueError):
                long_tread_stairs(t, .18, .2, 2, approach=approach)

    def test_curriculum_no_distance_shortcut(self):
        r=self.robot();r.init_done=True
        r.terrain=types.SimpleNamespace(env_length=8.)
        r.root_states=torch.zeros(3,13);r.root_states[:,1]=5
        r.commands=torch.tensor([[.5,0.,0.]]*3);r.max_episode_length_s=20
        r.time_out_buf=torch.ones(3,dtype=torch.bool);r.max_terrain_level=10
        r.terrain_origins=torch.zeros(10,1,3)
        r.long_stair_success[1]=True
        r._update_terrain_curriculum(torch.arange(3))
        self.assertEqual(r.terrain_levels.tolist(),[1,3,3])

    def test_narrow_pyramid_stairs_exact_widths(self):
        cfg = MiniChRoughCfg().terrain
        cfg.mesh_type = 'heightfield'
        cfg.border_size = 0.
        t = Terrain(cfg, 20)
        rows = t.length_per_env_pixels
        cols = t.width_per_env_pixels
        centre_col = cols // 2
        expected_widths = (0.15, 0.15, 0.20, 0.20, 0.30)
        row = 4
        step_h = 0.05 + 0.18 * (row / cfg.num_rows)
        rise = int(round(step_h / cfg.vertical_scale))
        for sign, base_col in ((-1, 6), (1, 11)):
            for offset, width_m in enumerate(expected_widths):
                w = int(round(width_m / cfg.horizontal_scale))
                col = base_col + offset
                tile = t.height_field_raw[row * rows:(row + 1) * rows, col * cols:(col+1)*cols]
                short = col in (7, 8, 12, 13, 14)
                margin = 26 if short else 0
                for profile in (tile[:, centre_col], tile[rows//2, :]):
                    np.testing.assert_array_equal(profile, profile[::-1])
                    edges = np.flatnonzero(np.diff(profile[:rows//2])) + 1
                    np.testing.assert_array_equal(edges, np.arange(margin+w, 50+w, w))
                    np.testing.assert_array_equal(np.diff(profile)[edges-1], sign * rise)
                    self.assertEqual(profile[0], 0)
                    if short:
                        self.assertEqual(len(edges), 8 if w == 3 else 6)
                        self.assertEqual(rows - 2*edges[-1], 60)  # 3 m central platform
                        self.assertIn(edges[0], (29, 30))  # 1.45 / 1.50 m per side
        bad = terrain_utils.SubTerrain(width=80, length=80, horizontal_scale=0.1, vertical_scale=0.005)
        with self.assertRaises(ValueError):
            exact_pyramid_stairs_terrain(bad, 0.15, 0.10, platform_size=3.0)
        for margin in (-.1, 1.35, 2.5, float('nan')):
            with self.assertRaises(ValueError):
                exact_pyramid_stairs_terrain(bad, .20, .10, platform_size=3., outer_margin=margin)

    def test_compact_heightfield_to_trimesh_preserves_geometry_and_compacts(self):
        h, v = 0.05, 0.005
        # Combine flat border + 0.15 m pyramid stairs + long_tread_stairs + smooth slope.
        tile_s = terrain_utils.SubTerrain(width=80, length=80, horizontal_scale=h, vertical_scale=v)
        exact_pyramid_stairs_terrain(tile_s, 0.15, 0.12, platform_size=1.0)
        tile_l = terrain_utils.SubTerrain(width=80, length=80, horizontal_scale=h, vertical_scale=v)
        long_tread_stairs(tile_l, 0.12, 0.60, 2, approach=0.60)
        tile_r = terrain_utils.SubTerrain(width=80, length=80, horizontal_scale=h, vertical_scale=v)
        terrain_utils.pyramid_sloped_terrain(tile_r, slope=0.25, platform_size=1.0)

        hf = np.zeros((100, 260), dtype=np.int16)
        hf[10:90, 10:90] = tile_s.height_field_raw
        hf[10:90, 90:170] = tile_l.height_field_raw
        hf[10:90, 170:250] = tile_r.height_field_raw

        verts, tris = compact_heightfield_to_trimesh(hf, h, v, slope_threshold=0.75)
        raw_tris = 2 * (hf.shape[0] - 1) * (hf.shape[1] - 1)
        self.assertLess(len(tris), raw_tris // 2)
        self.assertTrue(np.all(tris < len(verts)))
        self.assertEqual(len(np.unique(tris)), len(verts))

        p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        area3d = 0.5 * np.linalg.norm(cross, axis=1)
        self.assertTrue(np.all(area3d > 1e-8))
        # Upward (+Z) projected XY area matches the exact grid domain area.
        up_area = 0.5 * cross[cross[:, 2] > 0, 2].sum()
        expected_area = (hf.shape[0] - 1) * (hf.shape[1] - 1) * h * h
        self.assertAlmostEqual(float(up_area), expected_area, places=2)
        # Flat merged triangles share identical Z and upward (+Z) normal.
        same_z = (p0[:, 2] == p1[:, 2]) & (p0[:, 2] == p2[:, 2])
        self.assertTrue(np.all(cross[same_z, 2] > 0))
        # Spot-check sampled surface elevation at flat border and pyramid stair center.
        max_z = hf.max() * v
        self.assertTrue(np.any(np.isclose(p0[same_z, 2], max_z)))
        self.assertTrue(np.any(np.isclose(p0[same_z, 2], 0.0)))
        # Default max_flat_span=0.10 caps interior flat-platform triangles (away from risers).
        cx = (p0[:, 0] + p1[:, 0] + p2[:, 0]) / 3.0
        cy = (p0[:, 1] + p1[:, 1] + p2[:, 1]) / 3.0
        dx = np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0]) - np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])
        dy = np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1]) - np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])
        pyr_top = same_z & np.isclose(p0[:, 2], max_z) & (cx > 2.15) & (cx < 2.85) & (cy > 2.15) & (cy < 2.85)
        self.assertTrue(pyr_top.any())
        self.assertLessEqual(float(dx[pyr_top].max()), 0.10 + 1e-6)
        self.assertLessEqual(float(dy[pyr_top].max()), 0.10 + 1e-6)
        long_mid = same_z & np.isclose(p0[:, 2], 0.0) & (cx > 2.15) & (cx < 2.85) & (cy > 6.1) & (cy < 6.9)
        self.assertTrue(long_mid.any())
        self.assertLessEqual(float(dx[long_mid].max()), 0.10 + 1e-6)
        self.assertLessEqual(float(dy[long_mid].max()), 0.10 + 1e-6)

    def test_compact_heightfield_to_trimesh_border_and_validation(self):
        h, v = 0.05, 0.005
        hf = np.zeros((160, 160), dtype=np.int16)
        hf[60:100, 60:100] = 20  # Elevated 2m x 2m flat pad inside a 3m flat border.

        verts_no_border, tris_no_border = compact_heightfield_to_trimesh(hf, h, v, slope_threshold=0.75, border_cells=0)
        verts_b, tris_b = compact_heightfield_to_trimesh(hf, h, v, slope_threshold=0.75, border_cells=60)
        self.assertLess(len(tris_b), len(tris_no_border))

        p0, p1, p2 = verts_b[tris_b[:, 0]], verts_b[tris_b[:, 1]], verts_b[tris_b[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        up_area = 0.5 * cross[cross[:, 2] > 0, 2].sum()
        expected_area = (hf.shape[0] - 1) * (hf.shape[1] - 1) * h * h
        self.assertAlmostEqual(float(up_area), expected_area, places=2)

        # Elevated interior flat pad remains bounded to <= 0.10 m.
        top = (p0[:, 2] == p1[:, 2]) & (p0[:, 2] == p2[:, 2]) & np.isclose(p0[:, 2], 20 * v)
        dx = np.maximum(np.maximum(p0[top, 0], p1[top, 0]), p2[top, 0]) - np.minimum(np.minimum(p0[top, 0], p1[top, 0]), p2[top, 0])
        dy = np.maximum(np.maximum(p0[top, 1], p1[top, 1]), p2[top, 1]) - np.minimum(np.minimum(p0[top, 1], p1[top, 1]), p2[top, 1])
        self.assertTrue(top.any())
        self.assertLessEqual(float(dx.max()), 0.10 + 1e-6)
        self.assertLessEqual(float(dy.max()), 0.10 + 1e-6)

        with self.assertRaises(ValueError):
            compact_heightfield_to_trimesh(hf, h, v, max_flat_span=0.0)
        with self.assertRaises(ValueError):
            compact_heightfield_to_trimesh(hf, h, v, max_flat_span=-0.1)
        with self.assertRaises(ValueError):
            compact_heightfield_to_trimesh(hf, h, v, border_cells=-1)

if __name__=='__main__':unittest.main()
