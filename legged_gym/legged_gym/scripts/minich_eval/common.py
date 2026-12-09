"""CPU-only checkpoint resolution, scenario definitions and evidence helpers."""
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'logs/rough_minich'
ALIASES = {'Dec04': 'Dec04_14-33-11_smoke_minich/model_2000.pt',
           'Oct23': 'Oct23_19-43-17_smoke_minich/model_500.pt'}
OFFSETS = [0., -.06, .06]
GEOMETRY = {'s8': (.08, .15, 20, .5), 's12': (.12, .15, 20, .5),
            'down12': (-.12, .15, 20, .5)}


def layout(scene):
    speeds = [.4] if scene == 'down12' else [.4, 1.]
    return np.repeat(speeds, len(OFFSETS)).tolist(), OFFSETS * len(speeds)


def ground(x, geometry):
    rise, depth, count, edge = geometry
    return rise * np.clip(np.floor((x-edge)/depth + 1.e-9) + 1, 0, count)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def iteration(path):
    return int(re.fullmatch(r'model_(\d+)\.pt', Path(path).name)[1])


def lock(spec, runs=RUNS):
    if spec in ('latest', '最新'):
        candidates = [p for p in runs.glob('*/model_*.pt') if re.fullmatch(r'model_\d+\.pt', p.name)]
        if not candidates:
            raise ValueError('No checkpoints in ' + str(runs))
        # Snapshot creation time identifies the run even after old files are copied/touched.
        runs_with_models = {}
        for candidate in candidates:
            runs_with_models.setdefault(candidate.parent, []).append(candidate)

        def run_timestamp(folder):
            snapshot = folder / 'reward_weights.json'
            recorded = read(snapshot).get('recorded_at') if snapshot.exists() else None
            if recorded:
                return datetime.fromisoformat(recorded).timestamp()
            return max(p.stat().st_mtime for p in runs_with_models[folder])

        newest = max(runs_with_models, key=lambda folder: (run_timestamp(folder), folder.name))
        path = max(runs_with_models[newest], key=iteration)
    else:
        path = runs / ALIASES[spec] if spec in ALIASES else Path(spec).expanduser()
        if not path.is_absolute() and not path.exists():
            path = runs / path
    path = path.resolve(strict=True)
    iteration(path)
    return dict(path=str(path), sha256=sha(path))


def verify_lock(identity):
    if sha(identity['path']) != identity['sha256']:
        raise ValueError('Checkpoint changed: ' + identity['path'])
