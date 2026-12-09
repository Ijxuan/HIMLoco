"""Training evidence from saved run snapshots, historical config source and events."""
import ast
from collections import defaultdict
import hashlib
import operator
from pathlib import Path
import re
import subprocess

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

from .common import ALIASES, ROOT, iteration, read

CONFIG = 'legged_gym/legged_gym/envs/minich/minich_config.py'
BASE = 'legged_gym/legged_gym/envs/base/legged_robot_config.py'
SCALARS = {'others/terrain_level_long_stairs', 'others/terrain_level_stairs_down',
           'others/long_stairs_success','others/PhaseReward/translate/clipped_fraction',
           'Policy/mean_noise_std'}


def parameters(source, result):
    """Read class assignments including inherited defaults without importing historical code."""
    def visit(nodes, prefix):
        local = {}
        def value(node):
            if isinstance(node, ast.Name):
                return local[node.id]
            if isinstance(node, ast.BinOp):
                ops = {ast.Mult: operator.mul, ast.Add: operator.add, ast.Pow: operator.pow,
                       ast.Sub: operator.sub, ast.Div: operator.truediv}
                return ops[type(node.op)](value(node.left), value(node.right))
            return ast.literal_eval(node)
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix+[node.name])
            elif isinstance(node, ast.Assign):
                for dest in node.targets:
                    if isinstance(dest, ast.Name):
                        local[dest.id] = value(node.value)
                        result['.'.join(prefix+[dest.id])] = local[dest.id]
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef):
            visit(node.body, ['ppo'] if node.name.endswith('PPO') else ['env'])


def snapshot(path):
    path = Path(path)
    file = path.parent/'reward_weights.json'
    data = read(file) if file.exists() else {}
    reconstructed = str(path).endswith(ALIASES['Dec04']) or str(path).endswith(ALIASES['Oct23'])
    commit = data.get('git',{}).get('commit')
    if not commit and not reconstructed:
        raise ValueError('Unknown training config provenance for '+str(path))
    revision = commit or 'ca8c264'
    config = {}
    for filename in (BASE, CONFIG):
        source = subprocess.check_output(['git','show',revision+':'+filename],cwd=ROOT.parent)
        if filename == CONFIG and data.get('source_sha256',{}).get('config'):
            expected = data['source_sha256']['config']
            if hashlib.sha256(source).hexdigest()!=expected:
                source = (ROOT.parent/filename).read_bytes()
                if hashlib.sha256(source).hexdigest()!=expected:
                    raise ValueError('Training config source hash unavailable: '+str(path))
        parameters(source.decode(),config)
    return dict(snapshot=data,parameters=config,revision=revision,reconstructed=not bool(commit))


def diff(base, new):
    return {k:[base.get(k,'absent'),new.get(k,'absent')] for k in sorted(base.keys()|new.keys())
            if k not in base or k not in new or base[k]!=new[k]}


def stages(new, base):
    candidates = (1000,1500,new) if new>1500 else (500,1000,new)
    n = sorted({s for s in candidates if s<=new})
    d = sorted({min(new,base),base})
    return n,d


def parent_run(data):
    args = data.get('argv',[])
    for i,arg in enumerate(args):
        if arg.startswith('--load_run='):
            return arg.split('=',1)[1]
        if arg=='--load_run':
            return args[i+1]


def training(path, ends, data):
    run = Path(path).parent
    by_run = defaultdict(list)
    for end in ends:
        source, snap = run, data
        visited = set()
        while end <= snap.get('start_learning_iteration',0):
            parent = parent_run(snap)
            if not parent or source in visited:
                raise ValueError('Missing or cyclic resume lineage for '+str(source))
            visited.add(source)
            source = source.parent/parent
            snap = read(source/'reward_weights.json')
        by_run[source].append(end)
    result = {}
    for folder, windows in by_run.items():
        buckets = {end:defaultdict(dict) for end in windows}
        for file in sorted(folder.glob('events.out.tfevents*')):
            for event in LegacyEventFileLoader(str(file)).Load():
                for end in windows:
                    if end-50<=event.step<end:
                        for v in event.summary.value:
                            if v.tag in SCALARS or v.tag.startswith('Episode/rew_'):
                                buckets[end][v.tag][event.step] = v.simple_value
        for end, columns in buckets.items():
            required = SCALARS | {'Episode/rew_'+k for k in data.get('active_scales_before_dt',{})}
            if required-columns.keys():
                raise ValueError(f'{folder}/{end} missing scalars: {sorted(required-columns.keys())}')
            means = {}
            for tag, values in columns.items():
                if set(values)!=set(range(end-50,end)) or not np.isfinite(list(values.values())).all():
                    raise ValueError(f'{folder}/{end}: incomplete 50-step window {tag}')
                means[tag] = sum(values.values())/50
            result[end] = dict(run=folder.name,first=end-50,last=end-1,mean=means)
    return result


def ledger_entry(text, path, evidence):
    entries = re.findall(r'^#### (.*?)(?=^#### |^### |\Z)',text,re.M|re.S)
    run = Path(path).parent.name
    for entry in entries:
        if run in entry.splitlines()[0]:
            return entry
    revision = evidence['revision'][:7]
    for entry in entries:
        if re.search(r'^- \*\*Commit\*\*[^\n]*'+re.escape(revision),entry,re.M):
            return entry
    # Pending ledger entries can predate the actual commit/run name. Match their
    # recorded config signature, including the five changed diagnostic mechanisms.
    cfg = evidence['parameters']
    for entry in entries:
        if '[待训练]' not in entry.splitlines()[0]:
            continue
        pairs = re.findall(r'`(\w+)=(True|False|-?[\d.]+(?:e[+-]?\d+)?)',entry)
        matched = []
        for k, literal in pairs:
            keys = [name for name in cfg if name.endswith('.'+k)]
            if len(keys)==1:
                matched.append(cfg[keys[0]]==ast.literal_eval(literal))
        if len(matched)>=5 and all(matched):
            return entry
    return ''


def red_lines(entry):
    block = re.search(r'早筛止损红线\*\*[^\n]*\n((?:  - [^\n]*\n?)+)',entry)
    return [s.strip()[2:] for s in block[1].splitlines()] if block else []


def verdicts(entry, df, scalars):
    """Interpret the ledger's supported rule forms; keep unfamiliar rules visible."""
    result = []
    from .report import grouped, median
    new = [r for r in df if r['p']=='latest']
    paired = grouped(df)
    def add(rule, actual, passed):
        result.append((rule, actual, 'PASS' if passed else 'FAIL'))
    for rule in red_lines(entry):
        numbers = lambda pattern: re.search(pattern,rule)
        if '站高' in rule and numbers(r'([\d.]+)\s*~\s*([\d.]+) cm') and numbers(r'<\s*([\d.]+)°'):
            lo,hi = map(float,numbers(r'([\d.]+)\s*~\s*([\d.]+) cm').groups())
            height,pitch = (median(new,k) for k in ('stand_cm','stand_deg'))
            add(rule,f'{height:.2f} cm / {pitch:.2f}°',lo<=height<=hi and pitch<float(numbers(r'<\s*([\d.]+)°')[1]))
        elif 'rew_swing_peak_height' in rule and numbers(r'>\s*([\d.]+)'):
            val = scalars['Episode/rew_swing_peak_height']
            add(rule,f'{val:.4f}',val<=float(numbers(r'>\s*([\d.]+)')[1]))
        elif '偏航' in rule and '6 秒' in rule and '8 cm @ 1.0' in rule and numbers(r'<\s*([\d.]+)°'):
            fast = paired['s8','latest',1.]
            exits = sum(r['lane_exit_s']<=6 for r in fast)
            peak = max(r['yaw6'] for r in fast)
            add(rule,f'{peak:.2f}° / {exits} 次出道',peak<float(numbers(r'<\s*([\d.]+)°')[1]) and not exits)
        elif 'Fz95' in rule and numbers(r'等级 `>\s*([\d.]+)'):
            for key in ('fz95','fx95','wx','wy'):
                delta = np.array([median(paired[g,'latest',v],key)-median(paired[g,'dec',v],key)
                                  for g in ('s8','s12') for v in (.4,1.)])
                add(key+' 相对基线下降（各阶高/速度）',','.join(f'{v:+.3f}' for v in delta), (delta<0).all())
            val = scalars['others/terrain_level_long_stairs']
            add(rule.split('且')[-1],f'{val:.3f}',val>float(numbers(r'等级 `>\s*([\d.]+)')[1]))
        else:
            result.append((rule,'未识别的实测口径','WARN'))
    return result
