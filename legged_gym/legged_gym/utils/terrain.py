# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import numpy as np
from numpy.random import choice
from scipy import interpolate

from isaacgym import terrain_utils
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg


def long_stair_height(cfg, level):
    """Per-riser height for a curriculum row; introductory rows stay flat."""
    if level < cfg.long_stairs_start_level:
        return 0.0
    heights = getattr(cfg, "long_stairs_height_levels", None)
    if heights is None:
        return cfg.long_stairs_height
    if not heights or any(not np.isfinite(h) or h <= 0 for h in heights):
        raise ValueError("Long stair height levels must be finite and positive")
    if any(b <= a for a, b in zip(heights, heights[1:])):
        raise ValueError("Long stair height levels must be strictly increasing")
    if cfg.long_stairs_start_level + len(heights) > cfg.num_rows:
        raise ValueError("Not enough terrain rows for the long stair height curriculum")
    return heights[min(level - cfg.long_stairs_start_level, len(heights) - 1)]


class Terrain:
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots) -> None:

        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", 'plane']:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.proportions = [np.sum(cfg.terrain_proportions[:i+1]) for i in range(len(cfg.terrain_proportions))]

        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        self.long_stair_columns = 0
        if cfg.curriculum and getattr(cfg, "long_stairs_enabled", False):
            if not 0 < cfg.long_stairs_fraction < 1:
                raise ValueError("long_stairs_fraction must be between 0 and 1")
            self.long_stair_columns = max(1, int(round(cfg.num_cols * cfg.long_stairs_fraction)))
            if self.long_stair_columns >= cfg.num_cols:
                raise ValueError("Long stairs require at least one ordinary terrain column")


        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)

        self.border = int(cfg.border_size/self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows , self.tot_cols), dtype=np.int16)
        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:    
            self.randomized_terrain()   
        
        self.heightsamples = self.height_field_raw
        if self.type=="trimesh":
            self.vertices, self.triangles = compact_heightfield_to_trimesh(
                self.height_field_raw,
                self.cfg.horizontal_scale,
                self.cfg.vertical_scale,
                self.cfg.slope_treshold,
                border_cells=self.border,
            )
    
    def randomized_terrain(self):
        stair_widths = getattr(self.cfg, "stairs_step_widths", None)
        if stair_widths is not None:
            stair_widths = tuple(stair_widths)
            if not stair_widths:
                raise ValueError("stairs_step_widths must be non-empty when set")
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            stair_step_width = float(np.random.choice(stair_widths)) if stair_widths is not None else None
            terrain = self.make_terrain(choice, difficulty, stair_step_width=stair_step_width)
            self.add_terrain_to_map(terrain, i, j)
        
    def curiculum(self):
        stair_widths = getattr(self.cfg, "stairs_step_widths", None)
        if stair_widths is not None:
            stair_widths = tuple(stair_widths)
            if not stair_widths:
                raise ValueError("stairs_step_widths must be non-empty when set")
        ordinary_cols = self.cfg.num_cols - self.long_stair_columns
        short_depths = getattr(self.cfg, "long_stairs_short_depths", ())
        self.long_stair_counts = np.zeros(self.cfg.num_cols, dtype=np.int32)
        self.long_stair_landing_x = np.zeros(self.cfg.num_cols, dtype=np.float32)
        stairs_down_col = 0
        stairs_up_col = 0
        for j in range(self.cfg.num_cols):
            choice = j / ordinary_cols + 0.001
            stair_step_width = None
            margin = 0.
            if j < ordinary_cols and stair_widths is not None:
                if self.proportions[1] <= choice < self.proportions[2]:
                    stair_step_width = stair_widths[stairs_down_col % len(stair_widths)]
                    if stairs_down_col in getattr(self.cfg, "stairs_down_short_columns", ()):
                        margin = self.cfg.stairs_outer_margin
                    stairs_down_col += 1
                elif self.proportions[2] <= choice < self.proportions[3]:
                    stair_step_width = stair_widths[stairs_up_col % len(stair_widths)]
                    if stairs_up_col in getattr(self.cfg, "stairs_up_short_columns", ()):
                        margin = self.cfg.stairs_outer_margin
                    stairs_up_col += 1
            if j >= ordinary_cols:
                index = j - ordinary_cols
                if index < len(short_depths):
                    depth, count = short_depths[index], self.cfg.long_stairs_short_count
                else:
                    depth, count = self.cfg.long_stairs_depth, self.cfg.long_stairs_count
                approach = getattr(self.cfg, "long_stairs_approach", depth)
                self.long_stair_counts[j] = count
                self.long_stair_landing_x[j] = approach + (count - 1) * depth
            for i in range(self.cfg.num_rows):
                difficulty = i / self.cfg.num_rows
                if j >= ordinary_cols:
                    terrain = terrain_utils.SubTerrain("long_stairs", width=self.length_per_env_pixels,
                        length=self.width_per_env_pixels, vertical_scale=self.cfg.vertical_scale,
                        horizontal_scale=self.cfg.horizontal_scale)
                    if i >= self.cfg.long_stairs_start_level:
                        long_tread_stairs(terrain, long_stair_height(self.cfg, i), depth, count, approach)
                else:
                    terrain = self.make_terrain(choice, difficulty, stair_step_width=stair_step_width,
                                                stair_outer_margin=margin)
                self.add_terrain_to_map(terrain, i, j)

    def selected_terrain(self):
        terrain_type = self.cfg.terrain_kwargs.pop('type')
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            terrain = terrain_utils.SubTerrain("terrain",
                              width=self.width_per_env_pixels,
                              length=self.width_per_env_pixels,
                              vertical_scale=self.vertical_scale,
                              horizontal_scale=self.horizontal_scale)

            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)
    
    def make_terrain(self, choice, difficulty, stair_step_width=None, stair_outer_margin=0.):
        terrain = terrain_utils.SubTerrain(   "terrain",
                                width=self.width_per_env_pixels,
                                length=self.width_per_env_pixels,
                                vertical_scale=self.cfg.vertical_scale,
                                horizontal_scale=self.cfg.horizontal_scale)
        slope = difficulty * 0.4
        amplitude = 0.01 + 0.07 * difficulty
        step_height = 0.05 + 0.18 * difficulty
        discrete_obstacles_height = 0.05 + difficulty * 0.1
        stepping_stones_size = 1.5 * (1.05 - difficulty)
        stone_distance = 0.05 if difficulty==0 else 0.1
        gap_size = 1. * difficulty
        pit_depth = 1. * difficulty
        if choice < self.proportions[0]:
            if choice < self.proportions[0]/ 2:
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
        elif choice < self.proportions[1]:
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
            terrain_utils.random_uniform_terrain(terrain, min_height=-amplitude, max_height=amplitude, step=0.005, downsampled_scale=0.2)
        elif choice < self.proportions[3]:
            if choice<self.proportions[2]:
                step_height *= -1
            if stair_step_width is None:
                terrain_utils.pyramid_stairs_terrain(terrain, step_width=0.30, step_height=step_height, platform_size=3.)
            else:
                exact_pyramid_stairs_terrain(terrain, step_width=stair_step_width, step_height=step_height,
                                             platform_size=3., outer_margin=stair_outer_margin)
        elif choice < self.proportions[4]:
            num_rectangles = 20
            rectangle_min_size = 1.
            rectangle_max_size = 2.
            terrain_utils.discrete_obstacles_terrain(terrain, discrete_obstacles_height, rectangle_min_size, rectangle_max_size, num_rectangles, platform_size=3.)
        elif choice < self.proportions[5]:
            terrain_utils.stepping_stones_terrain(terrain, stone_size=stepping_stones_size, stone_distance=stone_distance, max_height=0., platform_size=4.)
        elif choice < self.proportions[6]:
            gap_terrain(terrain, gap_size=gap_size, platform_size=3.)
        else:
            pit_terrain(terrain, depth=pit_depth, platform_size=4.)
        
        return terrain

    def add_terrain_to_map(self, terrain, row, col):
        i = row
        j = col
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x: end_x, start_y:end_y] = terrain.height_field_raw

        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length/2. - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length/2. + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width/2. - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width/2. + 1) / terrain.horizontal_scale)
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2])*terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]

def gap_terrain(terrain, gap_size, platform_size=1.):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size
   
    terrain.height_field_raw[center_x-x2 : center_x + x2, center_y-y2 : center_y + y2] = -1000
    terrain.height_field_raw[center_x-x1 : center_x + x1, center_y-y1 : center_y + y1] = 0

def pit_terrain(terrain, depth, platform_size=1.):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth


def _merge_flat_quads(mask, ix, iy, hf, num_cols, max_cells=None):
    """Merge contiguous axis-aligned flat cells into quads, optionally capped to max_cells."""
    if not mask.any():
        return np.zeros((0, 3), dtype=np.int64)
    if max_cells is None:
        pad = np.pad(mask, ((0, 0), (1, 1)), constant_values=False)
        r_s, c_s = np.nonzero((~pad[:, :-1]) & pad[:, 1:])
        r_e, c_e = np.nonzero(pad[:, :-1] & (~pad[:, 1:]))
    else:
        prev_m = np.zeros_like(mask)
        prev_m[:, 1:] = mask[:, :-1]
        next_m = np.zeros_like(mask)
        next_m[:, :-1] = mask[:, 1:]
        col_idx = np.arange(mask.shape[1])
        col_cut = (col_idx % max_cells == 0)[None, :]
        col_end_cut = ((col_idx + 1) % max_cells == 0)[None, :]
        wide_y = (iy[:-1, 1:] - iy[:-1, :-1]) >= max_cells
        prev_wide = np.zeros_like(wide_y)
        prev_wide[:, 1:] = wide_y[:, :-1]
        next_wide = np.zeros_like(wide_y)
        next_wide[:, :-1] = wide_y[:, 1:]
        starts = mask & ((~prev_m) | col_cut | wide_y | prev_wide)
        ends = mask & ((~next_m) | col_end_cut | wide_y | next_wide)
        r_s, c_s = np.nonzero(starts)
        r_e, c_e_inc = np.nonzero(ends)
        c_e = c_e_inc + 1
    x_lo = ix[r_s, c_s]
    x_hi = ix[r_s + 1, c_s]
    y_lo = iy[r_s, c_s]
    y_hi = iy[r_e, c_e]
    z_run = hf[r_s, c_s]
    order = np.lexsort((r_s, x_lo, z_run, y_hi, y_lo))
    r_s, c_s, c_e = r_s[order], c_s[order], c_e[order]
    x_lo, x_hi, y_lo, y_hi, z_run = x_lo[order], x_hi[order], y_lo[order], y_hi[order], z_run[order]
    same_prev = np.zeros(len(r_s), dtype=bool)
    same_prev[1:] = (
        (y_lo[1:] == y_lo[:-1]) & (y_hi[1:] == y_hi[:-1])
        & (z_run[1:] == z_run[:-1]) & (x_lo[1:] == x_hi[:-1])
        & (r_s[1:] == r_s[:-1] + 1)
    )
    if max_cells is not None:
        same_prev[1:] &= (
            ((r_s[1:] // max_cells) == (r_s[:-1] // max_cells))
            & ((x_hi[1:] - x_lo[1:]) < max_cells)
            & ((x_hi[:-1] - x_lo[:-1]) < max_cells)
        )
    start_idx = np.flatnonzero(~same_prev)
    end_idx = np.append(start_idx[1:] - 1, len(r_s) - 1)
    v0 = r_s[start_idx].astype(np.int64) * num_cols + c_s[start_idx]
    v1 = r_s[start_idx].astype(np.int64) * num_cols + c_e[start_idx]
    v2 = (r_s[end_idx] + 1).astype(np.int64) * num_cols + c_s[end_idx]
    v3 = (r_s[end_idx] + 1).astype(np.int64) * num_cols + c_e[end_idx]
    tris = np.empty((2 * len(start_idx), 3), dtype=np.int64)
    tris[0::2, 0] = v0; tris[0::2, 1] = v3; tris[0::2, 2] = v1
    tris[1::2, 0] = v0; tris[1::2, 1] = v2; tris[1::2, 2] = v3
    return tris


def compact_heightfield_to_trimesh(
    height_field_raw,
    horizontal_scale,
    vertical_scale,
    slope_threshold=None,
    max_flat_span=0.10,
    border_cells=0,
):
    """Convert a heightfield to a trimesh with bounded flat-quad merging and vertex compaction."""
    if max_flat_span is not None and (not np.isfinite(max_flat_span) or max_flat_span <= 0):
        raise ValueError("max_flat_span must be finite and positive")
    if int(border_cells) != border_cells or border_cells < 0:
        raise ValueError("border_cells must be a non-negative integer")
    hf = np.asarray(height_field_raw)
    num_rows, num_cols = hf.shape
    ix = np.broadcast_to(np.arange(num_rows, dtype=np.int32)[:, None], (num_rows, num_cols)).copy()
    iy = np.broadcast_to(np.arange(num_cols, dtype=np.int32)[None, :], (num_rows, num_cols)).copy()

    if slope_threshold is not None:
        thresh = slope_threshold * horizontal_scale / vertical_scale
        hf_i = hf.astype(np.int32)
        mx = np.zeros((num_rows, num_cols), dtype=np.int8)
        my = np.zeros((num_rows, num_cols), dtype=np.int8)
        mc = np.zeros((num_rows, num_cols), dtype=np.int8)
        mx[:-1, :] += (hf_i[1:, :] - hf_i[:-1, :] > thresh)
        mx[1:, :] -= (hf_i[:-1, :] - hf_i[1:, :] > thresh)
        my[:, :-1] += (hf_i[:, 1:] - hf_i[:, :-1] > thresh)
        my[:, 1:] -= (hf_i[:, :-1] - hf_i[:, 1:] > thresh)
        mc[:-1, :-1] += (hf_i[1:, 1:] - hf_i[:-1, :-1] > thresh)
        mc[1:, 1:] -= (hf_i[:-1, :-1] - hf_i[1:, 1:] > thresh)
        only_corner = (mx == 0) & (my == 0)
        ix += mx + mc * only_corner
        iy += my + mc * only_corner

    z00, z01, z10, z11 = hf[:-1, :-1], hf[:-1, 1:], hf[1:, :-1], hf[1:, 1:]
    x00, x01, x10, x11 = ix[:-1, :-1], ix[:-1, 1:], ix[1:, :-1], ix[1:, 1:]
    y00, y01, y10, y11 = iy[:-1, :-1], iy[:-1, 1:], iy[1:, :-1], iy[1:, 1:]

    same_z = (z00 == z01) & (z00 == z10) & (z00 == z11)
    aa_flat = (
        same_z
        & (x00 == x01) & (x10 == x11) & (y00 == y10) & (y01 == y11)
        & (x10 > x00) & (y01 > y00)
    )
    vert_x = (
        (x00 == x01) & (x00 == x10) & (x00 == x11)
        & (y00 == y10) & (y01 == y11) & (y01 > y00)
        & (z00 == z01) & (z10 == z11) & (z00 != z10)
    )
    vert_y = (
        (y00 == y01) & (y00 == y10) & (y00 == y11)
        & (x00 == x01) & (x10 == x11) & (x10 > x00)
        & (z00 == z10) & (z01 == z11) & (z00 != z01)
    )

    tri_chunks = []
    if aa_flat.any():
        if max_flat_span is None:
            tri_chunks.append(_merge_flat_quads(aa_flat, ix, iy, hf, num_cols, max_cells=None))
        else:
            max_cells = max(1, int(round(max_flat_span / horizontal_scale)))
            halo_cells = int(round(2.0 / horizontal_scale))
            outer = max(0, int(border_cells) - halo_cells)
            if outer > 0 and 2 * outer < min(num_rows - 1, num_cols - 1):
                fine = np.zeros_like(aa_flat)
                fine[outer:num_rows - 1 - outer, outer:num_cols - 1 - outer] = True
                tri_chunks.append(_merge_flat_quads(aa_flat & fine, ix, iy, hf, num_cols, max_cells=max_cells))
                tri_chunks.append(_merge_flat_quads(aa_flat & (~fine), ix, iy, hf, num_cols, max_cells=None))
            else:
                tri_chunks.append(_merge_flat_quads(aa_flat, ix, iy, hf, num_cols, max_cells=max_cells))

    if vert_x.any():
        pad_vx = np.pad(vert_x, ((0, 0), (1, 1)), constant_values=False)
        rx_s, cx_s = np.nonzero((~pad_vx[:, :-1]) & pad_vx[:, 1:])
        _, cx_e = np.nonzero(pad_vx[:, :-1] & (~pad_vx[:, 1:]))
        v0 = rx_s.astype(np.int64) * num_cols + cx_s
        v1 = rx_s.astype(np.int64) * num_cols + cx_e
        v2 = (rx_s + 1).astype(np.int64) * num_cols + cx_s
        v3 = (rx_s + 1).astype(np.int64) * num_cols + cx_e
        vx_tris = np.empty((2 * len(rx_s), 3), dtype=np.int64)
        vx_tris[0::2, 0] = v0; vx_tris[0::2, 1] = v3; vx_tris[0::2, 2] = v1
        vx_tris[1::2, 0] = v0; vx_tris[1::2, 1] = v2; vx_tris[1::2, 2] = v3
        tri_chunks.append(vx_tris)

    if vert_y.any():
        pad_vy = np.pad(vert_y.T, ((0, 0), (1, 1)), constant_values=False)
        cy_s, ry_s = np.nonzero((~pad_vy[:, :-1]) & pad_vy[:, 1:])
        _, ry_e = np.nonzero(pad_vy[:, :-1] & (~pad_vy[:, 1:]))
        v0 = ry_s.astype(np.int64) * num_cols + cy_s
        v1 = v0 + 1
        v2 = ry_e.astype(np.int64) * num_cols + cy_s
        v3 = v2 + 1
        vy_tris = np.empty((2 * len(cy_s), 3), dtype=np.int64)
        vy_tris[0::2, 0] = v0; vy_tris[0::2, 1] = v3; vy_tris[0::2, 2] = v1
        vy_tris[1::2, 0] = v0; vy_tris[1::2, 1] = v2; vy_tris[1::2, 2] = v3
        tri_chunks.append(vy_tris)

    rem = (~aa_flat) & (~vert_x) & (~vert_y)
    if rem.any():
        ri, ci = np.nonzero(rem)
        ind0 = ri.astype(np.int64) * num_cols + ci
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        rem_tris = np.empty((2 * len(ri), 3), dtype=np.int64)
        rem_tris[0::2, 0] = ind0; rem_tris[0::2, 1] = ind3; rem_tris[0::2, 2] = ind1
        rem_tris[1::2, 0] = ind0; rem_tris[1::2, 1] = ind2; rem_tris[1::2, 2] = ind3
        ix_f = ix.ravel().astype(np.int64)
        iy_f = iy.ravel().astype(np.int64)
        hf_f = hf.ravel().astype(np.int64)
        p0x, p0y, p0z = ix_f[rem_tris[:, 0]], iy_f[rem_tris[:, 0]], hf_f[rem_tris[:, 0]]
        ux, uy, uz = ix_f[rem_tris[:, 1]] - p0x, iy_f[rem_tris[:, 1]] - p0y, hf_f[rem_tris[:, 1]] - p0z
        vx, vy, vz = ix_f[rem_tris[:, 2]] - p0x, iy_f[rem_tris[:, 2]] - p0y, hf_f[rem_tris[:, 2]] - p0z
        non_deg = ((uy * vz - uz * vy) != 0) | ((uz * vx - ux * vz) != 0) | ((ux * vy - uy * vx) != 0)
        tri_chunks.append(rem_tris[non_deg])

    triangles = np.concatenate(tri_chunks, axis=0) if tri_chunks else np.zeros((0, 3), dtype=np.int64)
    used = np.zeros(num_rows * num_cols, dtype=bool)
    if len(triangles):
        used[triangles] = True
    remap = np.cumsum(used, dtype=np.uint32) - np.uint32(1)
    triangles = remap[triangles]
    used_idx = np.flatnonzero(used)
    ur, uc = used_idx // num_cols, used_idx % num_cols
    vertices = np.empty((len(used_idx), 3), dtype=np.float32)
    vertices[:, 0] = ix[ur, uc] * horizontal_scale
    vertices[:, 1] = iy[ur, uc] * horizontal_scale
    vertices[:, 2] = hf[ur, uc] * vertical_scale
    return vertices, triangles


def exact_pyramid_stairs_terrain(terrain, step_width, step_height, platform_size=1., outer_margin=0.):
    """Inset the original rings, leaving the outer landing at tile-edge height."""
    if not np.isfinite(step_width) or step_width <= 0:
        raise ValueError("Pyramid stair step_width must be finite and positive")
    if not np.isfinite(platform_size) or platform_size <= 0:
        raise ValueError("Pyramid stair platform_size must be finite and positive")
    width_cells = int(round(step_width / terrain.horizontal_scale))
    if width_cells <= 0 or not np.isclose(width_cells * terrain.horizontal_scale, step_width):
        raise ValueError("Pyramid stair step_width must be representable on the height grid")
    platform_cells = int(round(platform_size / terrain.horizontal_scale))
    if platform_cells <= 0 or not np.isclose(platform_cells * terrain.horizontal_scale, platform_size):
        raise ValueError("Pyramid stair platform_size must be representable on the height grid")
    if not np.isfinite(outer_margin) or outer_margin < 0:
        raise ValueError("Pyramid stair outer margin must be finite and nonnegative")
    margin_cells = int(round(outer_margin / terrain.horizontal_scale))
    if (not np.isclose(margin_cells * terrain.horizontal_scale, outer_margin)
            or 2 * margin_cells + platform_cells >= min(terrain.width, terrain.length)):
        raise ValueError("Pyramid stair outer margin must fit the grid and leave room for stairs")
    height_cells = int(round(step_height / terrain.vertical_scale))

    height = 0
    start_x = start_y = margin_cells
    stop_x = terrain.width - margin_cells
    stop_y = terrain.length - margin_cells
    while (stop_x - start_x) > platform_cells and (stop_y - start_y) > platform_cells:
        start_x += width_cells
        stop_x -= width_cells
        start_y += width_cells
        stop_y -= width_cells
        height += height_cells
        terrain.height_field_raw[start_x: stop_x, start_y: stop_y] = height
    return terrain


def long_tread_stairs(terrain, step_height=0.08, step_depth=1.2, count=2, approach=None):
    """Central flat approach with symmetric +/-X ascending stairs.

    Round grid dimensions explicitly: int(1.2 / .1) would lose one cell.
    Approach is center-to-first-riser distance; default preserves legacy geometry.
    Each outer landing must retain at least one full tread before the tile edge.
    """
    rise = int(round(step_height / terrain.vertical_scale))
    depth = int(round(step_depth / terrain.horizontal_scale))
    approach = step_depth if approach is None else approach
    if not np.isfinite(approach) or approach <= 0:
        raise ValueError("Long stair approach must be finite and positive")
    approach_cells = int(round(approach / terrain.horizontal_scale))
    if rise <= 0 or depth <= 0 or approach_cells <= 0 or count < 1 or int(count) != count:
        raise ValueError("Invalid long stair dimensions/count")
    if (not np.isclose(rise * terrain.vertical_scale, step_height)
            or not np.isclose(depth * terrain.horizontal_scale, step_depth)
            or not np.isclose(approach_cells * terrain.horizontal_scale, approach)):
        raise ValueError("Long stair dimensions must be representable on the height grid")
    center = terrain.height_field_raw.shape[0] // 2
    if min(center, terrain.height_field_raw.shape[0] - center) < approach_cells + count * depth:
        raise ValueError("Terrain too short for long stairs and full outer landings")
    offset = np.abs(np.arange(terrain.height_field_raw.shape[0]) - center)
    levels = np.clip((offset - approach_cells) // depth + 1, 0, count)
    terrain.height_field_raw[:] = (levels * rise).astype(np.int16)[:, None]
