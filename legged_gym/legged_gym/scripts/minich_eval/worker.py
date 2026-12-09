"""One isolated GPU replay. Started only by the guarded collect mode."""
import sys
from pathlib import Path
import hashlib
import json

import play_minich_stairs as stairs  # Isaac Gym must initialize before torch.
import torch
import numpy as np
from legged_gym.utils import class_to_dict, task_registry, get_args
from legged_gym.utils.foot_vertical_force import FootVerticalForce
from .common import GEOMETRY, ROOT, layout, sha, verify_lock, write
from .evidence import snapshot
from .terrain import build_terrain


class ForceRecorder(FootVerticalForce):
    def begin(self, *args):
        super().begin(*args)
        self.samples = []

    def accumulate(self, forces):
        super().accumulate(forces)
        self.samples.append(forces[...,2].clone())


@torch.no_grad()
def collect(job):
    scene, role = job['scene'], job['role']
    identity = job['identity']
    checkpoint = Path(identity['path'])
    verify_lock(identity)
    speeds, offsets = layout(scene)
    output = Path(job['output'])
    output.mkdir()
    args = get_args()
    args.task, args.num_envs = 'minich',len(speeds)
    args.checkpoint = args.load_run = None
    torch.set_num_threads(1)
    stairs.STAIR_HEIGHT_M, stairs.STAIR_DEPTH_M, stairs.STAIR_COUNT, stairs.STAIR_START_X_M = GEOMETRY[scene]
    stairs.ENV_SPACING_M, stairs.TOP_LANDING_END_X_M = 3.,20.

    stairs.build_stair_terrain = lambda cfg,n: build_terrain(cfg,n,GEOMETRY[scene])

    class PairedStairs(stairs.StairPlaybackRobot):
        def _get_env_origins(self):
            super()._get_env_origins()
            self.env_origins[:,0] = torch.tensor(offsets,device=self.device)

    cfg, train = task_registry.get_cfgs('minich')
    historical = snapshot(checkpoint)
    rewards = cfg.rewards
    for key,val in historical['parameters'].items():
        if key.startswith('env.rewards.') and key.count('.')==2:
            setattr(rewards,key.split('.')[-1],val)
    defaults = {'orientation_window_rear_length':rewards.orientation_window_half_length,
                'base_height_corner_relax':False}
    for k,val in defaults.items():
        if 'env.rewards.'+k not in historical['parameters']:
            setattr(rewards,k,val)
    weights = historical['snapshot'].get('configured_scales')
    if weights is None:
        weights = {k.split('.')[-1]:v for k,v in historical['parameters'].items() if k.startswith('env.rewards.scales.')}
    for k in dir(rewards.scales):
        if not k.startswith('_') and isinstance(getattr(rewards.scales,k),(float,int)):
            setattr(rewards.scales,k,weights.get(k,0.))
    stairs.configure_stair_env(cfg)
    cfg.env.num_envs = len(speeds)
    cfg.env.episode_length_s = 45.
    cfg.commands.resampling_time = 10000.
    for k in dir(cfg.domain_rand):
        if isinstance(getattr(cfg.domain_rand,k),bool):
            setattr(cfg.domain_rand,k,False)
    task_registry.register('paired_suite',PairedStairs,cfg,train)
    env,_ = task_registry.make_env('paired_suite',args=args,env_cfg=cfg)
    try:
        if not (str(env.device)=='cuda:0' and env.sim_params.use_gpu_pipeline and env.sim_params.physx.use_gpu
                and env.viewer is None and cfg.control.decimation==4 and abs(env.dt-.02)<1e-7):
            raise ValueError('Expected headless GPU PhysX at 50/200 Hz')
        env.foot_vertical_force = ForceRecorder(env.num_envs,env.device,rewards,cfg.control.decimation)
        stairs.flat.install_fixed_reset(env)
        stairs.flat.install_termination_override(env)
        train.runner.resume = False
        runner,_ = task_registry.make_alg_runner(env,args=args,train_cfg=train,log_root=None)
        verify_lock(identity)
        runner.load(str(checkpoint),load_optimizer=False)
        verify_lock(identity)
        policy = runner.get_inference_policy(env.device)
        if hasattr(env,'stair_gait'):
            env.stair_gait.cfg.stair_gait_frequency = stairs.STAIR_GAIT_FREQUENCY_HZ
        stairs.flat.reset_to_fixed_state(env)
        initial = env.root_states.cpu().tolist()
        before,moving = round(3/env.dt),round(18/env.dt)
        v = torch.tensor(speeds,device=env.device)
        hip_ids = [env.gym.find_actor_rigid_body_handle(env.envs[0],env.actor_handles[0],n+'_hip')
                   for n in ('FL','FR','RL','RR')]
        if min(hip_ids)<0 or len(set(hip_ids))!=4:
            raise ValueError('Missing hip handles')
        records = {}
        for i in range(before+(10 if job["short"] else moving)):
            env.commands.zero_()
            if i>=before:
                env.commands[:,0] = v
            scaled = env.commands[:,:3]*env.commands_scale
            env.obs_buf[:,:3] = env.privileged_obs_buf[:,:3] = scaled
            result = env.step(policy(env.get_observations().detach()))
            fields = dict(hips=env.rigid_body_states.view(env.num_envs,env.num_bodies,13)[:,hip_ids,:3],
                          qerr=(env.joint_pos_target-env.dof_pos).abs().amax(dim=1),
                          target=env.orientation_target_normal,root=env.root_states,feet=env.feet_pos,
                          foot_velocity=env.feet_vel,force=env.contact_forces[:,env.feet_indices],
                          gravity=env.projected_gravity,commands=env.commands[:,:3],done=result[3],
                          substep_fz=torch.stack(env.foot_vertical_force.samples,dim=1),
                          fz_threshold=env.foot_vertical_force.threshold)
            if job['power']:
                fields.update(torques=env.torques,dof_vel=env.dof_vel,actions=env.actions)
            for key,value in fields.items():
                records.setdefault(key,[]).append(value.cpu().numpy().copy())
        verify_lock(identity)
        raw = output/'samples.npz'
        np.savez_compressed(raw,**{k:np.stack(v) for k,v in records.items()})
        mesh = hashlib.sha256(env.terrain.vertices.tobytes()+env.terrain.triangles.tobytes()).hexdigest()
        asset = Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(ROOT)))
        sources = [checkpoint,asset,Path(__file__),Path(stairs.__file__),Path(stairs.flat.__file__),
                   ROOT/'legged_gym/envs/base/legged_robot.py']
        if historical['snapshot']:
            sources.append(checkpoint.parent/'reward_weights.json')
        write(output/'metadata.json',dict(geometry=GEOMETRY[scene],policy=role,checkpoint=str(checkpoint),
              hashes={str(p):sha(p) for p in sources},raw_sha256=sha(raw),mesh_sha256=mesh,
              feet=env.feet_names,joints=env.dof_names,before=before,moving=moving,dt=env.dt,
              seed=args.seed,speeds=speeds,offsets=offsets,initial=initial,device=str(env.device),
              gpu_pipeline=True,gpu_physx=True,headless=True,config=class_to_dict(cfg),
              p_gains=env.p_gains.tolist(),d_gains=env.d_gains.tolist(),
              random_factors={k:getattr(env,k).tolist() for k in ('Kp_factors','Kd_factors','motor_strength_factors','com_displacements') if hasattr(env,k)}))
    finally:
        env.gym.destroy_sim(env.sim)


if __name__=='__main__':
    job = json.loads(sys.argv.pop(1))
    collect(job)
