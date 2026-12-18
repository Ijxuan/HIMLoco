# SPDX-License-Identifier: BSD-3-Clause
"""三台 Mini Cheetah 分道回放实物楼梯。尺寸见 minich_stair_course.py。

From this directory:
    conda activate gym4
    python -u play_minich_stairs.py --task=minich

Headless GPU playback:
    python -u play_minich_stairs.py --headless --sim_device cuda:0 --rl_device cuda:0 --seed 1
"""
from types import SimpleNamespace
import math

import play_minich_flat_height as flat  # Import Isaac Gym before torch.
import minich_stair_course as course
import numpy as np
import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils import get_args, task_registry

# 仅用于本脚本的三段楼梯回放。地面和其他部位的摩擦系数不变。
FOOT_FRICTION = 2.0
ENABLE_VEL_LIMIT = False     # 只限制四个小腿关节，False 恢复原始控制和模型上限
MAX_JOINT_VEL = 15.0        # rad/s，小腿目标角变化率和仿真速度上限，实际速度仍可能瞬时超出

POLICY_SPECS = (
    ("manual_1", -1, -1),
    ("manual_2", -1, -1),
    ("latest", -1, -1),
)
# POLICY_SPECS = (
#     ("manual_1", "Oct23_19-43-17_smoke_minich", 500),#最右
#     ("manual_2", "Oct23_19-43-17_smoke_minich", 500),
#     ("latest", "Oct23_19-43-17_smoke_minich", 500),
# )#8cm历史最佳
# POLICY_SPECS = (
#     ("manual_1", "Dec08_11-09-57_smoke_minich", -1),#最右
#     ("manual_2", "Dec08_11-09-57_smoke_minich", -1),
#     ("latest", "Dec08_11-09-57_smoke_minich", -1),
# )
STAIR_START_X_M = 0.5
ENV_SPACING_M = 1.0
# 以下三个参数只供复用本脚本的等高楼梯诊断使用。
STAIR_HEIGHT_M = 0.10
STAIR_DEPTH_M = 0.2  # 每级台阶沿前进方向的水平深度，单位：米；0.20 为 20 厘米，改为 0.30 即 30 厘米。
STAIR_COUNT = 20
INITIAL_BASE_HEIGHT_M = flat.INITIAL_BASE_HEIGHT_M
ACTION_SCALE = flat.ACTION_SCALE
CALF_KP = 24.0
CALF_KD = 0.8
STAIR_GAIT_FREQUENCY_HZ = 2.0  # 仅回放覆盖；先按训练时的约定加载模型。
# 前进目标速度：平均值 ± 波动幅度；默认恒速 0.4 m/s。
# 平均值是波形中心/完整周期均值，不含前后站立阶段。
FORWARD_SPEED_MEAN_M_S = 0.4
FORWARD_SPEED_AMPLITUDE_M_S = 0.0  # 半幅；设为 0 可恢复恒速。
FORWARD_SPEED_RATE_M_S2 = 0.4  # 线性上升/下降斜率的绝对值。
FORWARD_SPEED_WAVEFORM = "linear"  # 当前支持 linear（三角波）；后续可扩展 sine。
STAND_BEFORE_S = 3.0
FORWARD_S = 14.0  # 留出楼梯减速和后脚走出末级的时间。
STAND_AFTER_S = 6.0
HEIGHT_PRINT_INTERVAL_S = flat.HEIGHT_PRINT_INTERVAL_S
IMU_PRINT_INTERVAL_S = flat.IMU_PRINT_INTERVAL_S
FOOT_FORCE_PRINT_INTERVAL_S = flat.FOOT_FORCE_PRINT_INTERVAL_S

GROUND_BACK_M = 4.0
TOP_LANDING_END_X_M = 15.0
HEIGHT_SAMPLE_RESOLUTION_M = 0.02
VERTICAL_RESOLUTION_M = 0.005
# 相机使用环境初始视角；播放中由用户手动调整并保持固定。


def stair_height_at_x(x):
    """等高楼梯诊断用的一维地面高度。"""
    x = np.asarray(x, dtype=np.float64)
    # Tolerance only stabilizes exact tread boundaries in floating point.
    level = np.floor((x - STAIR_START_X_M) / STAIR_DEPTH_M + 1e-9) + 1
    level = np.where(x < STAIR_START_X_M, 0, level)
    return np.clip(level, 0, STAIR_COUNT) * STAIR_HEIGHT_M


def build_stair_terrain(cfg, num_envs):
    """保留摆腿高度测试和策略诊断依赖的等高楼梯。"""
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

    tread(-GROUND_BACK_M, STAIR_START_X_M, 0.0)
    for step in range(STAIR_COUNT):
        x0 = STAIR_START_X_M + step * STAIR_DEPTH_M
        x1 = STAIR_START_X_M + (step + 1) * STAIR_DEPTH_M
        z0, z1 = step * STAIR_HEIGHT_M, (step + 1) * STAIR_HEIGHT_M
        tread(x0, x1, z1)
        # Riser normal faces the approaching robot (-X).
        quad(((x0, y_min, z0), (x0, y_min, z1),
              (x0, y_max, z1), (x0, y_max, z0)))
    stair_end = STAIR_START_X_M + STAIR_COUNT * STAIR_DEPTH_M
    tread(stair_end, TOP_LANDING_END_X_M, STAIR_COUNT * STAIR_HEIGHT_M)
    vertices = np.asarray(vertices, dtype=np.float32)
    vertices[:, :2] += cfg.border_size

    # The inherited height sensing indexes world positions with border_size.
    rows = int(round((TOP_LANDING_END_X_M + GROUND_BACK_M) / cfg.horizontal_scale)) + 1
    cols = int(round((y_max + GROUND_BACK_M) / cfg.horizontal_scale)) + 1
    sample_x = np.arange(rows) * cfg.horizontal_scale - cfg.border_size
    profile = np.rint(stair_height_at_x(sample_x) / cfg.vertical_scale).astype(np.int16)
    heights = np.repeat(profile[:, None], cols, axis=1)
    return SimpleNamespace(
        cfg=cfg, vertices=vertices,
        triangles=np.asarray(triangles, dtype=np.uint32),
        heightsamples=heights, tot_rows=rows, tot_cols=cols,
    )


class StairPlaybackRobot(LeggedRobot):
    """Playback-only terrain; training environment and reward methods inherited."""

    def _build_terrain(self):
        return build_stair_terrain(self.cfg.terrain, self.num_envs)

    def create_sim(self):
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(
            self.sim_device_id, self.graphics_device_id,
            self.physics_engine, self.sim_params,
        )
        self.terrain = self._build_terrain()
        self._create_trimesh()
        self._create_envs()

    def _get_env_origins(self):
        # All dogs face +X and start at x=0. Parallel Y lanes have the same
        # distance to the first riser, unlike the flat viewer's X-axis lineup.
        self.custom_origins = False
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        self.env_origins[:, 1] = torch.arange(self.num_envs, device=self.device) * ENV_SPACING_M


class StairCourseRobot(StairPlaybackRobot):
    def _build_terrain(self):
        return course.build_course(self.cfg.terrain, self.num_envs, STAIR_START_X_M,
                                   ENV_SPACING_M, TOP_LANDING_END_X_M)

    def _process_dof_props(self, props, env_id):
        if env_id == 0:
            self.calf_ids = [self.dof_names.index(f"{leg}_calf_joint")
                             for leg in ("FL", "FR", "RL", "RR")]
        if ENABLE_VEL_LIMIT:
            # 基类会缓存此处的上限，并将返回的属性写入 PhysX。
            props = props.copy()
            props["velocity"][self.calf_ids] = np.minimum(
                props["velocity"][self.calf_ids], MAX_JOINT_VEL)
        return super()._process_dof_props(props, env_id)

    def _init_buffers(self):
        super()._init_buffers()
        self.peak_joint_vel = torch.zeros_like(self.dof_vel)
        self.calf_idx = torch.tensor(self.calf_ids, device=self.device, dtype=torch.long)
        if ENABLE_VEL_LIMIT:
            # 基类对小腿只应用 action_scale。15 rad/s × 0.005 s = 0.075 rad。
            self.max_calf_step = (self.dof_vel_limits[self.calf_idx] * self.sim_params.dt
                                  / abs(self.cfg.control.action_scale))
            self.calf_actions = torch.zeros_like(self.actions[:, self.calf_idx])

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.peak_joint_vel[env_ids] = 0
        if ENABLE_VEL_LIMIT:
            # 固定回放以默认关节角起步，即零动作。
            self.calf_actions[env_ids] = 0

    def _compute_torques(self, actions):
        # 每个物理步记录上一步的实测速度。保留原始策略输出和仿真状态。
        torch.maximum(self.peak_joint_vel, self.dof_vel.abs(), out=self.peak_joint_vel)
        if ENABLE_VEL_LIMIT:
            delta = actions.index_select(1, self.calf_idx) - self.calf_actions
            self.calf_actions.add_(delta.clamp(-self.max_calf_step, self.max_calf_step))
            actions = actions.index_copy(1, self.calf_idx, self.calf_actions)
        return super()._compute_torques(actions)

    def _foot_shapes(self, env, actor):
        # 刚体和碰撞形状的编号不同，一个刚体也可能有多个碰撞形状。
        ranges = self.gym.get_actor_rigid_body_shape_indices(env, actor)
        for body in self.feet_indices.tolist():
            span = ranges[body]
            if not span.count:
                raise RuntimeError(f"足端刚体 {body} 没有碰撞形状")
            yield from range(span.start, span.start + span.count)

    def refresh_actor_rigid_shape_props(self, env_ids):
        super().refresh_actor_rigid_shape_props(env_ids)
        # 基类在每次重置时恢复全身材料，在它之后只覆盖四足。
        for i in env_ids.tolist():
            env, actor = self.envs[i], self.actor_handles[i]
            props = self.gym.get_actor_rigid_shape_properties(env, actor)
            for shape in self._foot_shapes(env, actor):
                props[shape].friction = FOOT_FRICTION
            self.gym.set_actor_rigid_shape_properties(env, actor, props)

    def verify_playback_properties(self):
        expected = self.dof_vel_limits.cpu().numpy()
        for i, (env, actor) in enumerate(zip(self.envs, self.actor_handles)):
            props = self.gym.get_actor_rigid_shape_properties(env, actor)
            feet = set(self._foot_shapes(env, actor))
            other_friction = self.friction_coeffs[i, 0].item()
            for j, prop in enumerate(props):
                friction = FOOT_FRICTION if j in feet else other_friction
                if not np.isclose(prop.friction, friction):
                    raise RuntimeError(f"通道 {i} 碰撞形状 {j} 摩擦系数回读异常 {prop.friction} != {friction}")
            velocity = self.gym.get_actor_dof_properties(env, actor)["velocity"]
            if not np.allclose(velocity, expected):
                raise RuntimeError(f"通道 {i} 关节速度上限回读异常 {velocity} != {expected}")
        print(f"回读确认：四足摩擦系数 {FOOT_FRICTION:g}，小腿速度上限 "
              f"{np.unique(expected[self.calf_ids]).tolist()} rad/s，髋和大腿保留模型上限 "
              f"{np.unique(np.delete(expected, self.calf_ids)).tolist()} rad/s，"
              f"小腿额外限速{'开启' if ENABLE_VEL_LIMIT else '关闭'}",
              flush=True)


def configure_stair_env(cfg):
    flat.configure_flat_sequence_env(cfg)
    cfg.env.num_envs = len(POLICY_SPECS)
    cfg.env.episode_length_s = max(20., STAND_BEFORE_S + FORWARD_S + STAND_AFTER_S + 1.)
    cfg.init_state.pos[2] = INITIAL_BASE_HEIGHT_M
    cfg.control.action_scale = ACTION_SCALE
    # 楼梯播放的小腿增益；增益随机化由平地播放配置关闭。
    cfg.control.stiffness = {**cfg.control.stiffness, "calf_joint": CALF_KP}
    cfg.control.damping = {**cfg.control.damping, "calf_joint": CALF_KD}
    # Compare policies with matching dynamics. The flat helper leaves these
    # training randomizations enabled; independent delays/COMs change each dog.
    cfg.domain_rand.randomize_com_displacement = False
    cfg.domain_rand.randomize_motor_strength = False
    cfg.domain_rand.randomize_initial_joint_pos = False
    cfg.domain_rand.delay = False
    cfg.terrain.mesh_type = "trimesh"
    cfg.terrain.curriculum = False
    cfg.terrain.horizontal_scale = HEIGHT_SAMPLE_RESOLUTION_M
    cfg.terrain.vertical_scale = VERTICAL_RESOLUTION_M
    cfg.terrain.border_size = GROUND_BACK_M
    cfg.commands.resampling_time = cfg.env.episode_length_s + 1.


def scheduled_phase(step, dt):
    before = int(round(STAND_BEFORE_S / dt))
    forward_end = before + int(round(FORWARD_S / dt))
    if step < before:
        return "stand_before"
    if step < forward_end:
        return "forward"
    return "stand_after"


def validate_speed_profile():
    if FORWARD_SPEED_WAVEFORM != "linear":
        raise ValueError("FORWARD_SPEED_WAVEFORM currently supports only 'linear'")
    values = (FORWARD_SPEED_MEAN_M_S, FORWARD_SPEED_AMPLITUDE_M_S,
              FORWARD_SPEED_RATE_M_S2)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Forward speed parameters must be finite")
    if FORWARD_SPEED_AMPLITUDE_M_S < 0 or FORWARD_SPEED_RATE_M_S2 <= 0:
        raise ValueError("Speed amplitude must be >= 0 and speed rate must be > 0")


def scheduled_command(step, dt):
    """Start at the lower bound; ramp up/down using forward-phase sim time."""
    if scheduled_phase(step, dt) != "forward":
        return (0., 0., 0.)
    amplitude = FORWARD_SPEED_AMPLITUDE_M_S
    speed = FORWARD_SPEED_MEAN_M_S
    if amplitude > 0:
        elapsed = (step - int(round(STAND_BEFORE_S / dt))) * dt
        # Travel 0 -> 2A -> 0 at the configured rate; period = 4A / rate.
        travel = (elapsed * FORWARD_SPEED_RATE_M_S2) % (4. * amplitude)
        speed += amplitude - abs(travel - 2. * amplitude)
    return (speed, 0., 0.)


def load_policies(env, args, train_cfg):
    policies = []
    original_load = torch.load

    def load_on_policy_device(*a, **kw):
        kw.setdefault("map_location", env.device)
        return original_load(*a, **kw)

    # The reference runner loads GPU-saved checkpoints without map_location.
    # Scope this adaptation to playback loading, including CPU smoke runs.
    torch.load = load_on_policy_device
    try:
        for label, run, checkpoint in POLICY_SPECS:
            train_cfg.runner.resume = True
            train_cfg.runner.load_run = run
            train_cfg.runner.checkpoint = checkpoint
            runner, _ = task_registry.make_alg_runner(
                env=env, name="minich", args=args, train_cfg=train_cfg,
            )
            policies.append(runner.get_inference_policy(device=env.device))
            print(f"已加载策略 {label}: run={run}, checkpoint={checkpoint}", flush=True)
    finally:
        torch.load = original_load
    return policies


@torch.no_grad()
def play(args):
    validate_speed_profile()
    if not math.isfinite(FOOT_FRICTION) or FOOT_FRICTION < 0:
        raise ValueError("FOOT_FRICTION 必须是非负有限数")
    if ENABLE_VEL_LIMIT and (not math.isfinite(MAX_JOINT_VEL) or MAX_JOINT_VEL <= 0):
        raise ValueError("开启限速时 MAX_JOINT_VEL 必须是正有限数")
    if len(POLICY_SPECS) != 3 or POLICY_SPECS[-1][0] != "latest":
        raise ValueError("Specify three policies, with latest in the last slot")
    if args.rl_device == "cpu":
        torch.set_num_threads(1)
    args.task = "minich"
    args.num_envs = 3
    args.load_run = args.checkpoint = None
    cfg, train_cfg = task_registry.get_cfgs("minich")
    configure_stair_env(cfg)
    cfg.terrain.horizontal_scale = course.SAMPLE_SPACING_M
    task_name = "minich_stairs_playback"
    task_registry.register(task_name, StairCourseRobot, cfg, train_cfg)
    env, _ = task_registry.make_env(name=task_name, args=args, env_cfg=cfg)
    original_specs = flat.POLICY_SPECS
    flat.POLICY_SPECS = POLICY_SPECS  # Shared printers/meters use these labels.
    try:
        flat.install_fixed_reset(env)
        flat.reset_to_fixed_state(env)
        flat.install_termination_override(env)
        policies = load_policies(env, args, train_cfg)
        if hasattr(env, "stair_gait"):
            env.stair_gait.cfg.stair_gait_frequency = STAIR_GAIT_FREQUENCY_HZ
            print(f"楼梯回放步态频率: {STAIR_GAIT_FREQUENCY_HZ:g} Hz", flush=True)
        flat.reset_to_fixed_state(env)
        env.verify_playback_properties()
        meter = flat.install_latest_policy_reward_meter(env)
        steps = int(round((STAND_BEFORE_S + FORWARD_S + STAND_AFTER_S) / env.dt))
        height_interval = max(1, int(round(HEIGHT_PRINT_INTERVAL_S / env.dt))) if HEIGHT_PRINT_INTERVAL_S > 0 else None
        imu_interval = max(1, int(round(IMU_PRINT_INTERVAL_S / env.dt))) if IMU_PRINT_INTERVAL_S > 0 else None
        forces = flat.FootContactForcePrinter(env, FOOT_FORCE_PRINT_INTERVAL_S) if FOOT_FORCE_PRINT_INTERVAL_S > 0 else None
        print(
            f"实物楼梯回放，3 条通道，首阶 x={STAIR_START_X_M:.2f} m，"
            f"楼梯宽 {course.WIDTH_CM} cm，"
            f"上楼 {course.UP_COUNT} 级（高 {course.UP_RISE_CM} cm，深 {course.UP_DEPTH_CM} cm），"
            f"平台长 {course.LANDING_CM} cm，下楼依次降 {course.DOWN_DROPS_CM} cm"
            f"（深 {course.DOWN_DEPTH_CM} cm）。"
            f"sequence={STAND_BEFORE_S}s stand -> {FORWARD_S}s forward "
            f"-> {STAND_AFTER_S}s stand; "
            f"target waveform={FORWARD_SPEED_WAVEFORM}, "
            f"mean={FORWARD_SPEED_MEAN_M_S:g}m/s, "
            f"range=[{FORWARD_SPEED_MEAN_M_S - FORWARD_SPEED_AMPLITUDE_M_S:g}, "
            f"{FORWARD_SPEED_MEAN_M_S + FORWARD_SPEED_AMPLITUDE_M_S:g}]m/s, "
            f"rate=±{FORWARD_SPEED_RATE_M_S2:g}m/s², "
            f"period={4. * FORWARD_SPEED_AMPLITUDE_M_S / FORWARD_SPEED_RATE_M_S2:g}s",
            flush=True,
        )
        for step in range(steps):
            phase = scheduled_phase(step, env.dt)
            meter.set_phase(phase)
            command = scheduled_command(step, env.dt)
            flat.set_command(env, command)
            # As in flat playback, only env.step() advances the history.
            scaled_commands = env.commands[:, :3] * env.commands_scale
            env.obs_buf[:, :3] = scaled_commands
            env.privileged_obs_buf[:, :3] = scaled_commands
            obs = env.get_observations()
            actions = torch.cat([policy(obs[i:i+1].detach()) for i, policy in enumerate(policies)])
            env.step(actions.detach())
            if height_interval is not None and step % height_interval == 0:
                heights = flat.get_base_heights_above_ground(env)
                positions = env.root_states[:, 0].cpu().tolist()
                values = [f"{spec[0]}: x={x:.3f}m, world_z={world:.3f}m, above_ground={ground:.3f}m, error={error:+.3f}m"
                          for spec, x, (world, ground, error) in zip(POLICY_SPECS, positions, heights)]
                print(f"[台阶回放] t={(step+1)*env.dt:.2f}s, phase={phase}, target_vx={command[0]:.3f}m/s; " + " | ".join(values), flush=True)
            if imu_interval is not None and step % imu_interval == 0:
                angles = flat.get_base_imu_angles_deg(env)
                print(f"[IMU] t={(step+1)*env.dt:.2f}s; " + " | ".join(
                    f"{spec[0]}: roll={r:+.2f}, pitch={p:+.2f}, yaw={y:+.2f} deg"
                    for spec, (r, p, y) in zip(POLICY_SPECS, angles)), flush=True)
            if forces is not None:
                forces.sample(env, step, phase)
        peak = torch.maximum(env.peak_joint_vel, env.dof_vel.abs()).cpu().numpy()
        for spec, row in zip(POLICY_SPECS, peak):
            calf = row[env.calf_ids]
            print(f"{spec[0]} 实测速度绝对峰值（rad/s），小腿按左前、右前、左后、右后排列 "
                  f"{calf.round(3)}，髋和大腿最大值 {np.delete(row, env.calf_ids).max():.3f}", flush=True)
        meter.print_summary()
    finally:
        flat.POLICY_SPECS = original_specs
        if env.viewer is not None:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    play(get_args())
