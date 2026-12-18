# SPDX-License-Identifier: BSD-3-Clause
"""实物楼梯回放地形。尺寸用厘米，网格和高度采样共用同一份截面。"""
from types import SimpleNamespace

import numpy as np


WIDTH_CM = 80
UP_COUNT = 8
UP_RISE_CM = 8
UP_DEPTH_CM = 15
LANDING_CM = 80  # 第 8 级踏面之后的平台
DOWN_DROPS_CM = (4, 12, 12, 12, 12, 12)
DOWN_DEPTH_CM = 20
SAMPLE_SPACING_M = 0.01


def course_sections():
    """按前进方向给出各段的水平长度和踏面标高，单位 cm。"""
    z = 0
    for _ in range(UP_COUNT):
        z += UP_RISE_CM
        yield UP_DEPTH_CM, z
    yield LANDING_CM, z
    for drop in DOWN_DROPS_CM:
        z -= drop
        yield DOWN_DEPTH_CM, z
    if z != 0:
        raise ValueError("下楼末级应回到起点地面")


def build_course(cfg, num_envs, start_x, spacing, end_x):
    """每条通道独立建模。只生成外露的碰撞面，避免相邻台阶之间有隐藏挡墙。"""
    half = WIDTH_CM / 200
    if spacing < 2 * half:
        raise ValueError("通道间距小于楼梯宽度")
    border = cfg.border_size
    y_max = (num_envs - 1) * spacing + border

    def index(pos):
        cell = (pos + border) / cfg.horizontal_scale
        if abs(cell - round(cell)) > 1e-6:
            raise ValueError(f"地形边界 {pos:g} m 未对齐高度采样网格")
        return round(cell)

    heights = np.zeros((index(end_x) + 1, index(y_max) + 1), dtype=np.int16)
    vertices, triangles = [], []

    def quad(a, b, c, d):
        i = len(vertices)
        vertices.extend((a, b, c, d))
        triangles.extend(((i, i + 1, i + 2), (i, i + 2, i + 3)))

    def x_face(x, y0, y1, before, after):
        # 上阶面朝 -X，下阶面朝 +X。
        if before != after:
            quad((x, y0, before), (x, y0, after), (x, y1, after), (x, y1, before))

    # 一整块平地贯穿起步区、通道间隙、末级踏面和走出区。
    quad((-border, -border, 0), (end_x, -border, 0),
         (end_x, y_max, 0), (-border, y_max, 0))
    for lane in range(num_envs):
        y = lane * spacing
        y0, y1 = y - half, y + half
        previous = 0
        x0 = start_x
        for depth, height in course_sections():
            x1 = x0 + depth / 100
            z = height / 100
            x_face(x0, y0, y1, previous, z)
            if z > 0:
                quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))
                # 楼梯本体的两侧只从地面封到踏面。
                quad((x0, y0, 0), (x1, y0, 0), (x1, y0, z), (x0, y0, z))
                quad((x0, y1, z), (x1, y1, z), (x1, y1, 0), (x0, y1, 0))
                heights[index(x0):index(x1), index(y0):index(y1)] = round(z / cfg.vertical_scale)
            x0, previous = x1, z

    # LeggedRobot._create_trimesh 会将 X、Y 平移 -border。
    vertices = np.asarray(vertices, dtype=np.float32)
    vertices[:, :2] += border
    return SimpleNamespace(cfg=cfg, vertices=vertices,
                           triangles=np.asarray(triangles, dtype=np.uint32),
                           heightsamples=heights, tot_rows=heights.shape[0],
                           tot_cols=heights.shape[1])
