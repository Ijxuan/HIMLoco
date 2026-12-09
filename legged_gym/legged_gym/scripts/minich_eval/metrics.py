"""Score one trajectory, using the December paired replay definitions."""
from collections import Counter
import numpy as np

from .common import ground


def sustained(mask, frames):
    if len(mask) < frames:
        return None
    matches = np.flatnonzero(np.convolve(mask.astype(int), np.ones(frames, int), 'valid') == frames)
    return int(matches[0]) if len(matches) else None


def contacts(force):
    state = bool(force[0] >= 5)
    mask = np.empty(len(force), bool)
    run = 0
    for i, value in enumerate(force):
        mask[i] = state
        qualifies = value <= 1 if state else value >= 5
        run = run + 1 if qualifies else 0
        if run >= (3 if state else 2):
            state = not state
            mask[i-run+1:i+1] = state
            run = 0
    return mask


def stat(values, op):
    return float(op(values)) if len(values) else np.nan


def observation_limits(root, gravity_z, initial_y, geometry, dt):
    x = root[:,0]
    # The historical ascent scorer uses the rear support surface. On descent
    # the rear tread can still be 24 cm above the tread supporting the base.
    support = ground(x-.2 if geometry[0]>0 else x,geometry)
    fall = sustained((root[:,2]-support<.10) | (gravity_z>-.5), round(.2/dt))
    lane = sustained(np.abs(root[:,1]-initial_y)>1.25, round(.2/dt))
    return fall,lane


def aligned_horizons(groups):
    """Pair on the candidate's lane exit, never integrate beyond any observed fall."""
    limits = {}
    for role,(meta,arrays) in groups.items():
        for j,speed in enumerate(meta['speeds']):
            if speed!=1:
                continue
            root = arrays['root'][:,j]
            dt = meta['dt']
            fall,lane = observation_limits(root,arrays['gravity'][:,j,2],meta['initial'][j][1],meta['geometry'],dt)
            cutoffs = [len(root)-1]
            if fall is not None:
                cutoffs.append(fall)
            if role=='latest' and lane is not None:
                cutoffs.append(lane)
            seconds = max(0,(min(cutoffs)-meta['before']+1)*dt)
            limits[j] = min(seconds,limits.get(j,seconds))
    return limits


def score(scene, role, m, a, j, aligned_seconds=None):
    b, dt = m['before'], m['dt']
    h, depth, count, edge = m['geometry']
    speed, offset = m['speeds'][j], m['offsets'][j]
    identity = dict(g=scene, p=role, v=speed, offset=offset)
    root, feet, hips, forces = (a[k][:, j] for k in ('root', 'feet', 'hips', 'force'))
    x, y, z = root[:, :3].T
    vx, vy = root[:, 7:9].T
    qx, qy, qz, qw = root[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz)))
    drift = np.degrees(yaw-yaw[b-1])
    roll = np.degrees(np.arctan2(2*(qw*qx+qy*qz), 1-2*(qx*qx+qy*qy)))
    pitch = np.degrees(np.arcsin(np.clip(2*(qx*qz-qw*qy), -1, 1)))
    normal = a['target'][:, j]
    target = np.degrees(np.arctan2(-normal[:, 0], normal[:, 2]))
    dy = y-m['initial'][j][1]
    terrain = lambda pos: ground(pos, m['geometry'])
    clearance = (hips[:, :, 2]-terrain(hips[:, :, 0]))*100
    front, rear = clearance[:, :2].min(axis=1), clearance[:, 2:].min(axis=1)
    force = forces[:, :, 2]
    fx = np.abs(forces[:, :, 0]).max(axis=1)
    grav = a['gravity'][:, j, 2]
    hold = round(.2/dt)
    fall,lane = observation_limits(root,grav,m['initial'][j][1],m['geometry'],dt)
    stop = len(root)
    end = min(i for i in (stop, fall, lane) if i is not None)
    active = np.stack([contacts(v) for v in force.T], axis=1)

    def pass_at(level, gravity_limit=-.866, limit=end):
        beyond = feet[:, :, 0] >= edge+(level-1)*depth
        height_ok = feet[:, :, 2] >= level*h-.01
        if h < 0:
            height_ok = feet[:, :, 2] <= level*h+.04
        loaded = active & (force>=5) & beyond & height_ok
        passed = np.maximum.accumulate(loaded[b:limit], axis=0).all(axis=1)
        return sustained(passed & beyond[b:limit].all(axis=1) & (grav[b:limit]<gravity_limit), hold)

    top = pass_at(count)
    first = pass_at(1)
    idx = np.arange(b, end if top is None else b+top+1)
    pre = idx[:next((i for i,k in enumerate(idx) if x[k]>=edge), len(idx))]
    trans = idx[(x[idx]>=.45) & (x[idx]<=.60)]
    climb = idx[feet[idx,:,0].max(axis=1)>=edge-.08]
    stand = slice(b-round(.5/dt), b)
    row = dict(identity, first=int(pass_at(1,-.5) is not None), strict_first=int(first is not None),
               top=int(top is not None), fall=int(top is None and fall==end),
               lane=int(top is None and lane==end), max_x=stat(x[b:end], np.max),
               stand_cm=z[stand].mean()*100, stand_deg=pitch[stand].mean(),
               pre_cm=stat(z[pre], np.min)*100, pre_fhip=(stat(hips[pre,:2,2],np.min)-h)*100,
               trans_n=len(trans), min_body_cm=stat(z[idx]-terrain(x[idx]),np.min)*100,
               nose_down_deg=stat(np.maximum(-pitch[idx],0),np.max))
    for name, vec in [('pitch',pitch), ('target',target), ('fhip',front), ('rhip',rear)]:
        row[name] = stat(vec[trans], np.mean)
        row[name+'_peak'] = stat(vec[trans], np.max)
    for side in ('L','R'):
        foot = m['feet'].index('F'+side+'_foot')
        crossing = np.flatnonzero(feet[idx,foot,0]>=edge)
        before_cross = idx[:crossing[0]] if len(crossing) else idx
        row['sole'+side] = (stat(feet[before_cross,foot,2], np.max)-.02)*100
        row['sole_'+side] = (stat(feet[pre,foot,2], np.max)-.02)*100
        row['cross'+side] = (crossing[0]+1)*dt if len(crossing) else np.nan
    row.update(top_ignoring_lane=int(pass_at(count,limit=fall if fall is not None else stop) is not None),
               lane_exit_s=(lane-b+1)*dt if lane is not None else np.nan,
               vx_rmse=np.sqrt(stat((vx[idx]-speed)**2,np.mean)), max_y_drift=stat(abs(dy[idx]),np.max),
               strict_first_s=(first+1)*dt if first is not None else np.nan,
               end_reason='top' if top is not None else 'fall' if fall==end else 'lane' if lane==end else 'timeout',
               fz95=stat(force[climb].max(axis=1),lambda v: np.percentile(v,95)),
               qmax=stat(a['qerr'][climb,j],np.max), top_s=(top+1)*dt if top is not None else np.nan,
               fx95=stat(fx[climb],lambda v: np.percentile(v,95)), fxmax=stat(fx[climb],np.max),
               wx=np.sqrt(stat(root[climb,10]**2,np.mean)), wy=np.sqrt(stat(root[climb,11]**2,np.mean)))
    if 'substep_fz' in a:
        peaks = a['substep_fz'][climb,j].max(axis=-1)
        row['substep_peak_N'] = stat(peaks,np.max)
        row['substep_exceed_fraction'] = stat(peaks > a['fz_threshold'][climb,j,None], np.mean)
    if 'torques' in a:
        tau = a['torques'][climb,j]
        calf = [i for i,name in enumerate(m['joints']) if name.endswith('_calf_joint')]
        row['mechanical_abs_W'] = stat(abs(tau*a['dof_vel'][climb,j]).sum(axis=1),np.mean)
        row['sum_tau2'] = stat((tau**2).sum(axis=1),np.mean)
        row['calf_peak_Nm'] = stat(abs(tau[:,calf]),np.max)
    cycles = np.diff(np.flatnonzero(np.diff(active[idx,0].astype(int))==1))*dt
    row['FL_cadence_Hz'] = 1/cycles.mean() if len(cycles) else np.nan
    if speed == 1:
        last = min(stop-1, fall if fall is not None else stop-1)
        if aligned_seconds is None:
            k = min(last, lane if lane is not None else last)
        else:
            k = min(last, b+round(aligned_seconds/dt)-1)
        k = max(b,k)
        window = slice(b,k+1)
        heading = (vx*np.cos(yaw)+vy*np.sin(yaw))*np.sin(yaw)
        row.update(t_match=(k-b+1)*dt, dy_end=dy[k], vy_end=vy[k], vx_end=vx[k], roll_end=roll[k],
                   dy2=dy[b+round(2/dt)-1], dy4=dy[b+round(4/dt)-1], yaw_end=drift[k],
                   yaw_mean=drift[window].mean(), yaw_abspeak=abs(drift[window]).max(),
                   heading_m=dt*heading[window].sum(), lateral_m=dt*(vy-heading)[window].sum(),
                   dy_at_score_end=dy[idx[-1]] if len(idx) else np.nan,
                   yaw6=abs(drift[b:b+round(6/dt)]).max())
    frames = []
    if top is None:
        center = end if end<stop else b+np.argmax(x[b:end])
        for k in np.linspace(max(0,center-25,b if end>=b else 0),min(stop-1,center+10),6).round().astype(int):
            frames.append(dict(identity,t=(k-b+1)*dt,x=x[k],y=y[k],yaw=drift[k],roll=roll[k],pitch=pitch[k],
                               target=target[k],vx=vx[k],vy=vy[k],fhip=front[k],rhip=rear[k],
                               Fz=force[k].max(),Fx=fx[k]))
    return row, frames


def verify_frames(rows, frames):
    key = lambda r: tuple(r[k] for k in ('g','p','v','offset'))
    expected = {key(r): 6 for r in rows if not r['top']}
    if Counter(key(f) for f in frames) != expected:
        raise ValueError('Expected six frames per failed trial')
