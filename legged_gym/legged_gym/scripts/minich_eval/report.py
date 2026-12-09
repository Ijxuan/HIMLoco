"""Single-file handoff. The overview and diagnostic tables use the same trial rows."""
import numpy as np
from collections import defaultdict

from .evidence import parent_run


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['g'],row['p'],row['v'])].append(row)
    return groups


def median(rows, key):
    values = [r[key] for r in rows if key in r and np.isfinite(r[key])]
    return float(np.median(values)) if values else np.nan


def table(columns, rows):
    def cell(value):
        if isinstance(value,(float,np.floating)):
            return f'{value:.4g}' if np.isfinite(value) else 'NA'
        return str(value).replace('|','\\|')
    return ['|'+'|'.join(map(cell,row))+'|' for row in [columns,['---']*len(columns),*rows]]


def summary(validation, rows, frames, training, weights, entry, verdict, diffs):
    lines = ['# Mini Cheetah 配对回放','']
    errors = validation['errors']
    lines += ['**🔴 采集校验 FAIL**',*['- '+e for e in errors]] if errors else ['**采集校验 PASS**']
    lines += ['','## 模型与早筛','']
    for p,identity in validation['models'].items():
        ev = weights.get(p,{})
        data = ev.get('snapshot',{})
        git = data.get('git',{})
        rev = ev.get('revision','未知')
        lines.append(f"- {p} · `{identity['path']}` · SHA-256 `{identity['sha256'][:12]}` · "
                     f"{rev[:8]}{'（历史重建）' if ev.get('reconstructed') else ''} · "
                     f"已跟踪改动/未跟踪文件 {git.get('tracked_changed_count','NA')}/{git.get('untracked_file_count','NA')} · "
                     f"续训父目录 {parent_run(data) or '无记录'}，起始轮 {data.get('start_learning_iteration','NA')}")
        if not data:
            lines.append('  缺少训练权重快照；此处列出的版本只用于重建回放参数。')
    lines += ['','基线 → 待测模型（奖励为乘 dt 前）；absent 表示该版本未声明。','']
    for typ,changes in diffs.items():
        lines.append('- '+typ+'：'+'，'.join(f'`{k}` {v[0]} → {v[1]}' for k,v in changes.items()))
    lines += ['','实验条目：'+(entry.splitlines()[0] if entry else '未匹配'),'']
    lines += table(['1000 轮红线（该权重阶段实测）','实测','判定'],verdict) if verdict else ['本条目无适用早筛阈值。']
    if rows:
        lines += ['','## 配对回放','',
                  '20 级，踏深 15 cm，三起点。通过列为次数，其余为逐次结果的中位数。高度 cm，角度 °，力 N，速度 m/s。','']
        cols = ['max_x','top_s','vx_rmse','stand_cm','stand_deg','pre_cm','pre_fhip','soleL','soleR',
                'pitch','pitch_peak','target','target_peak','fhip','fhip_peak','rhip','rhip_peak',
                'fz95','fx95','fxmax','wx','wy','qmax','max_y_drift']
        groups = grouped(rows).items()
        probe_cols = [k for k in ('substep_peak_N','substep_exceed_fraction','mechanical_abs_W',
                                  'sum_tau2','calf_peak_Nm') if any(k in r for r in rows)]
        cols.append('FL_cadence_Hz')
        matrix = []
        probe = []
        yaw = []
        down = []
        for (g,p,v), sub in groups:
            med = lambda k: median(sub,k)
            key = f'{g}/{p}/{v:g}'
            counts = '/'.join(str(sum(r[k] for r in sub)) for k in ['first','top','top_ignoring_lane'])
            matrix.append([key,counts,*[med(k) for k in cols]])
            probe.append([key,*[med(k) for k in probe_cols]])
            if v==1:
                yaw.append([key,*[med(k) for k in ['t_match','dy2','dy4','dy_end','yaw_mean','yaw_abspeak','yaw_end',
                                      'vy_end','heading_m','lateral_m']]])
            if g=='down12':
                down.append([key,np.mean([r['top'] for r in sub]),np.mean([r['fall'] for r in sub]),
                             med('nose_down_deg'),med('min_body_cm'),med('fz95')])
        lines += table(['场景/模型/速度','首/道内/不限道',*cols],matrix)
        lines += ['','soleL/R 各截到该足首次越过 0.50 m 前；姿态及髋净空为机身 x=0.45–0.60 m 窗内均值及峰值。','',
                  '高速偏航相对起步，位移分解投回世界 y。','']
        lines += table(['组','对齐 s','Δy@2s','Δy@4s','Δy@stop','yaw均','绝对峰','末yaw','末vy','航向 m','侧向 m'],yaw)
        lines += ['','专项探针。子步超限率按每子步四足最大 Fz 与当步阈值比较。机械功率取 Σ|τ·ω| 均值。旧样本缺少子步或关节通道时显示 NA。','']
        if probe_cols:
            lines += table(['组',*probe_cols],probe)
        else:
            lines.append('200 Hz 峰值/超限率、机械功率/Στ²/小腿峰值：NA。')
        if down:
            lines += ['','正面下 12 cm，前倾与最低身高相对当地踏面。','']
            lines += table(['组','通过率','摔倒率','最大前倾 °','最低身高 cm','Fz95 N'],down)
    lines += ['','## 完整训练窗口和失败切片','','连续 50 轮算术均值，窗口终点不含在内。','']
    tags = sorted({k for stage in training.values() for k in stage['mean']})
    lines += table(['标量',*training],[[k,*[s['mean'].get(k,'NA') for s in training.values()]] for k in tags])
    columns = ['g','p','v','offset','t','x','y','yaw','roll','pitch','target','vx','vy','fhip','rhip','Fz','Fx']
    lines += ['',f'未道内通过的逐次切片，共 {len(frames)} 帧。Fx 为逐帧最大绝对前向足力。','']
    lines += table(columns,[[f[k] for k in columns] for f in frames])
    return '\n'.join(lines)+'\n'
