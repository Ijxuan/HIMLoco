#!/opt/miniconda3/envs/gym4/bin/python
# SPDX-License-Identifier: BSD-3-Clause
"""Mini Cheetah HIM 策略的独立 MuJoCo 回放。仅加载可信的本地训练检查点。"""
import argparse
import contextlib
import csv
import io
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".venv/mujoco-py38"))
sys.path.insert(0, str(ROOT / "rsl_rl"))

import mujoco as mj
import numpy as np
import torch

import minich_stair_course as course
from rsl_rl.modules import HIMActorCritic

URDF = ROOT / "legged_gym/resources/robots/mini_cheetah/urdf/mini_cheetah.urdf"
RUNS = ROOT / "legged_gym/logs/rough_minich"
LEGS = ("FL", "FR", "RL", "RR")  # Isaac Gym 实际顺序与 URDF 文件顺序不同
JOINTS = [f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")]
DEFAULT = np.array([[.1 if leg.endswith("L") else -.1, -.8, 1.62] for leg in LEGS]).ravel()
KP = np.tile([17., 17., 24.], 4)
KD = np.tile([.4, .4, .8], 4)
DT = .005
DECIMATION = 4
CONTROL_DT = DT * DECIMATION
START = .5


def robot_xml():
    """让 MuJoCo 解析原始关节、网格和惯量，随后再添加外部场景。"""
    robot = ET.parse(URDF).getroot()
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler",
                  meshdir=str(URDF.parent / "meshes"), discardvisual="false",
                  fusestatic="false", balanceinertia="true")  # 见 INERTIAL_AUDIT.md
    ET.SubElement(robot, "link", name="world")
    joint = ET.SubElement(robot, "joint", name="root", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="base")
    for link in robot.findall("link"):
        for kind in ("collision", "visual"):
            for i, geom in enumerate(link.findall(kind)):
                geom.set("name", f"{link.get('name')}_{kind}{i}")
    model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "robot.xml"
        mj.mj_saveLastXML(str(path), model)
        return ET.parse(path).getroot()


def stair_profile(scene, height, depth, count):
    """返回初始地面高度和各实体块的 (左界, 右界, 顶面)，单位 m。"""
    if scene == "flat":
        return 0., []
    if scene == "course":
        sections = [(d / 100, z / 100) for d, z in course.course_sections()]
    elif scene == "up":
        sections = [(depth, i * height) for i in range(1, count + 1)]
    elif scene == "down":
        sections = [(depth, i * height) for i in reversed(range(count))]
    else:
        raise ValueError(f"未知场景 {scene}")
    initial = count * height if scene == "down" else 0.
    blocks = [(-4., START, initial)] if initial else []
    x = START
    for length, top in sections:
        if top > 0:
            blocks.append((x, x + length, top))
        x += length
    if scene == "up":
        left, _, top = blocks[-1]
        blocks[-1] = (left, x + 15., top)
    return initial, blocks


def build_scene(scene="course", height=.08, depth=.20, count=8, foot_friction=2.):
    xml = robot_xml()
    ET.SubElement(xml, "option", timestep=str(DT), integrator="implicitfast",
                  cone="elliptic", gravity="0 0 -9.81")
    world = xml.find("worldbody")
    for geom in world.iter("geom"):
        name = geom.get("name")
        if "_collision" in name:
            # 机器人只与环境碰撞。保留碰撞形状，隐藏其重复的外观。
            geom.attrib.update(contype="2", conaffinity="1", rgba="0 0 0 0")
            if name == "trunk_collision0":
                # trunk 无独立惯量。沿用训练 asset.density，否则默认密度会多算约 4.14 kg。
                geom.set("density", ".001")
            if "_foot_" in name:
                geom.attrib.update(priority="1", friction=f"{foot_friction} .005 .0001")
        else:
            geom.set("rgba", ".92 .52 .12 1" if "trunk" in name else ".18 .23 .29 1")
    assets = xml.find("asset")
    ET.SubElement(assets, "texture", type="2d", name="grid", builtin="checker",
                  rgb1=".27 .32 .37", rgb2=".34 .39 .44", width="128", height="128")
    ET.SubElement(assets, "material", name="floor", texture="grid",
                  texrepeat="2 2", texuniform="true")
    ET.SubElement(world, "light", pos="1 -2 5", dir="0 .3 -1", directional="true")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 .1", material="floor")
    initial, blocks = stair_profile(scene, height, depth, count)
    half_width = course.WIDTH_CM / 200 if scene == "course" else 2.
    for i, (left, right, top) in enumerate(blocks):
        ET.SubElement(world, "geom", name=f"step_{i}", type="box",
                      pos=f"{(left + right)/2} 0 {top/2}",
                      size=f"{(right - left)/2} {half_width} {top/2}",
                      rgba=".42 .56 .68 1" if i % 2 else ".58 .69 .77 1")
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mj.MjData(model)
    data.qpos[2] = initial + .36
    data.qpos[[model.joint(name).qposadr[0] for name in JOINTS]] = DEFAULT
    mj.mj_forward(model, data)
    return model, data


def load_policy(checkpoint):
    if checkpoint is None:
        checkpoint = max(RUNS.glob("*/model_[0-9]*.pt"), key=lambda p: p.stat().st_mtime,
                         default=None)
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError("未找到模型，请用 --checkpoint 指定可信的 model_*.pt")
    print(f"策略 {checkpoint.resolve()}", flush=True)
    state = torch.load(checkpoint, map_location="cpu")["model_state_dict"]
    with contextlib.redirect_stdout(io.StringIO()):
        policy = HIMActorCritic(270, 238, 45, 12)
    policy.load_state_dict(state, strict=True)
    return policy.eval()


class Controller:
    def __init__(self, model, policy):
        self.policy = policy
        joints = [model.joint(n) for n in JOINTS]
        self.pos = np.array([j.qposadr[0] for j in joints])
        self.vel = np.array([j.dofadr[0] for j in joints])
        self.limit = np.array([model.jnt_actfrcrange[j.id, 1] for j in joints])
        if not np.all(self.limit > 0):
            raise ValueError("URDF 关节力矩上限缺失")
        self.history = np.zeros((6, 45), dtype=np.float32)
        self.action = np.zeros(12)

    def observe(self, data, speed):
        # 浮动关节角速度在机身系。由当前四元数计算重力，避免使用上一个子步的 xmat。
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, data.qpos[3:7])
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = np.concatenate((
            [2. * speed, 0., 0.], data.qvel[3:6] * .25, -rotation[6:],
            data.qpos[self.pos] - DEFAULT, data.qvel[self.vel] * .05, self.action))
        np.clip(self.history[0], -100, 100, out=self.history[0])
        return torch.from_numpy(self.history.reshape(1, -1))

    @torch.inference_mode()
    def step(self, model, data, speed):
        action = self.policy.act_inference(self.observe(data, speed))[0].numpy()
        if not np.isfinite(action).all():
            raise RuntimeError("策略输出非有限值")
        self.action = np.clip(action, -100, 100)
        target = DEFAULT + .25 * self.action
        for _ in range(DECIMATION):
            torque = KP * (target - data.qpos[self.pos]) - KD * data.qvel[self.vel]
            data.qfrc_applied[self.vel] = np.clip(torque, -self.limit, self.limit)
            mj.mj_step(model, data)
        if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
            raise RuntimeError(f"MuJoCo 在 {data.time:.3f} s 出现数值异常")


@contextlib.contextmanager
def open_viewer(model, data):
    import mujoco.viewer

    # 3.2.3 的 close() 只请求退出。等待本次启动的渲染线程释放窗口，
    # 避免解释器在渲染线程仍使用 GLFW 时调用 glfw.terminate()。
    previous = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    workers = set(threading.enumerate()) - previous
    try:
        yield viewer
    finally:
        viewer.close()
        for worker in workers:
            worker.join()


def run(args):
    torch.set_num_threads(1)
    policy = load_policy(args.checkpoint)
    model, data = build_scene(args.scene, args.height, args.depth, args.count, args.foot_friction)
    controller = Controller(model, policy)
    print(f"MuJoCo {mj.__version__}，{args.scene}，质量 {model.body_mass.sum():.3f} kg，"
          f"足端摩擦 {args.foot_friction:g}，目标 {args.speed:g} m/s，惯量自动平衡开启")
    if args.scene == "course":
        print(f"宽 {course.WIDTH_CM} cm，上 {course.UP_COUNT} 级，每级高 {course.UP_RISE_CM} cm、"
              f"深 {course.UP_DEPTH_CM} cm，平台长 {course.LANDING_CM} cm，"
              f"下楼各级落差 {course.DOWN_DROPS_CM} cm，深 {course.DOWN_DEPTH_CM} cm")
    elif args.scene != "flat":
        print(f"{args.count} 级，阶高 {args.height:g} m，踏深 {args.depth:g} m")
    before = round(3 / CONTROL_DT)
    end = before + round(args.duration / CONTROL_DT)
    with contextlib.ExitStack() as stack:
        if args.csv:
            log = csv.writer(stack.enter_context(args.csv.open("x", newline="")))
            log.writerow(["t_s", "cmd_m_s", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"])
        viewer = None
        if not args.headless:
            viewer = stack.enter_context(open_viewer(model, data))
            with viewer.lock():
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 105, -18, 2.6
        start = time.monotonic()
        max_x = max_z = 0.
        outside = False
        last_drop = START + sum(d for d, _ in course.course_sections()) / 100 - course.DOWN_DEPTH_CM / 100
        for step in range(end + round(6 / CONTROL_DT)):
            if viewer and not viewer.is_running():
                break
            speed = args.speed if before <= step < end else 0.
            controller.step(model, data, speed)
            max_x = max(max_x, data.qpos[0])
            max_z = max(max_z, data.qpos[2])
            if (args.scene == "course" and not outside and START <= data.qpos[0] < last_drop
                    and abs(data.qpos[1]) > course.WIDTH_CM / 200):
                outside = True
                print(f"机身中心越过楼梯侧边 t={data.time:.2f} s，x={data.qpos[0]:.3f} m",
                      flush=True)
            if args.csv:
                log.writerow([data.time, speed, *data.qpos[:7]])
            if viewer:
                with viewer.lock():
                    viewer.cam.lookat[:] = data.qpos[:3] + [.3, 0., 0.]
                viewer.sync()
                time.sleep(max(0., start + data.time - time.monotonic()))
        x, y, z = data.qpos[:3]
        print(f"结束 t={data.time:.2f} s，机身位置 ({x:.3f}, {y:.3f}, {z:.3f}) m，"
              f"最大 x={max_x:.3f} m，最大 z={max_z:.3f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="可信的本地 .pt，默认取修改时间最新的训练模型")
    parser.add_argument("--scene", choices=["course", "up", "down", "flat"], default="course",
                        help="实物组合楼梯、单独上楼、单独下楼、平地")
    parser.add_argument("--speed", type=float, default=.4, help="前进速度 m/s")
    parser.add_argument("--duration", type=float, default=14., help="前进秒数，另有前站 3 秒和后站 6 秒")
    parser.add_argument("--foot-friction", type=float, default=2., help="足端滑动摩擦系数")
    parser.add_argument("--height", type=float, help="仅 up/down，阶高 m，默认 0.08")
    parser.add_argument("--depth", type=float, help="仅 up/down，踏深 m，默认 0.20")
    parser.add_argument("--count", type=int, help="仅 up/down，级数，默认 8")
    parser.add_argument("--headless", action="store_true", help="无窗口全速运行")
    parser.add_argument("--csv", type=Path, help="新建 50 Hz 机身轨迹文件")
    args = parser.parse_args()
    for name, default in (("height", .08), ("depth", .20), ("count", 8)):
        if getattr(args, name) is None:
            setattr(args, name, default)
        elif args.scene not in ("up", "down"):
            parser.error(f"--{name} 只适用于 --scene up 或 --scene down")
    for name in ("height", "depth", "count", "duration", "foot_friction"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} 需要为正有限数")
    if not math.isfinite(args.speed):
        parser.error("速度需要为有限数")
    run(args)


if __name__ == "__main__":
    main()
