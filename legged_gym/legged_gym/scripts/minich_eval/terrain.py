"""Exact collision mesh and signed sensing grid for paired ascent/descent."""
from types import SimpleNamespace
import numpy as np

from .common import ground

GROUND_BACK_M = 4.
ENV_SPACING_M = 3.
TOP_LANDING_END_X_M = 20.


def build_terrain(cfg, num_envs, geometry):
    """Exact horizontal treads and vertical risers, plus a sensing height grid.

    The collision mesh is constructed directly rather than converting a sampled
    heightfield, so 20 cm treads and vertical 15 cm faces stay exact.
    Mesh coordinates include border_size for the inherited mesh transform.
    """
    rise, depth, count, edge = geometry
    y_min = -GROUND_BACK_M
    y_max = (num_envs - 1) * ENV_SPACING_M + GROUND_BACK_M
    vertices, triangles = [], []

    def quad(corners):
        first = len(vertices)
        vertices.extend(corners)
        triangles.extend(((first, first + 1, first + 2),
                          (first, first + 2, first + 3)))

    def tread(x0, x1, height):
        # Upward-facing horizontal surface.
        quad(((x0, y_min, height), (x1, y_min, height),
              (x1, y_max, height), (x0, y_max, height)))

    tread(-GROUND_BACK_M, edge, 0.0)
    for step in range(count):
        x0 = edge + step * depth
        x1 = edge + (step + 1) * depth
        z0, z1 = step * rise, (step + 1) * rise
        tread(x0, x1, z1)
        # Signed rise orients the face toward the lower tread.
        quad(((x0, y_min, z0), (x0, y_min, z1),
              (x0, y_max, z1), (x0, y_max, z0)))
    stair_end = edge + count * depth
    tread(stair_end, TOP_LANDING_END_X_M, count * rise)
    vertices = np.asarray(vertices, dtype=np.float32)
    vertices[:, :2] += cfg.border_size

    # The inherited height sensing indexes world positions with border_size.
    rows = int(round((TOP_LANDING_END_X_M + GROUND_BACK_M) / cfg.horizontal_scale)) + 1
    cols = int(round((y_max + GROUND_BACK_M) / cfg.horizontal_scale)) + 1
    sample_x = np.arange(rows) * cfg.horizontal_scale - cfg.border_size
    profile = np.rint(ground(sample_x, geometry) / cfg.vertical_scale).astype(np.int16)
    heights = np.repeat(profile[:, None], cols, axis=1)
    return SimpleNamespace(
        cfg=cfg, vertices=vertices,
        triangles=np.asarray(triangles, dtype=np.uint32),
        heightsamples=heights, tot_rows=rows, tot_cols=cols,
    )
