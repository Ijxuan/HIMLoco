"""Paired Mini Cheetah evaluation. Offline mode imports only CPU analysis modules.

gym4/bin/python eval_minich_suite.py --mode offline --input-dir PATH --output-dir NEW
gym4/bin/python eval_minich_suite.py --model latest --baseline Dec04 --downstairs
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import csv

from minich_eval.common import ALIASES, GEOMETRY, ROOT, iteration, layout, lock, read, sha, verify_lock, write
from minich_eval.evidence import diff, ledger_entry, snapshot, stages, training, verdicts
from minich_eval.metrics import aligned_horizons, score, verify_frames
from minich_eval.report import summary

SCRIPTS = Path(__file__).resolve().parent
GROUP_KEYS = ('initial','mesh_sha256','p_gains','d_gains','random_factors','dt','seed','before','moving')
SHAPES = {'root':(13,), 'hips':(4,3), 'feet':(4,3), 'foot_velocity':(4,3),
          'gravity':(3,), 'commands':(3,), 'force':(4,3), 'target':(3,), 'done':(), 'qerr':()}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def gpu_idle():
    result = subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name',
                                      '--format=csv,noheader'],text=True).strip()
    check(not result,'GPU 0 has active compute processes: '+result)


def launch(output,scene,role,identity,power,short=False):
    gpu_idle()
    job = dict(output=str(output),scene=scene,role=role,identity=identity,power=power,short=short)
    command = [sys.executable,'-m','minich_eval.worker',json.dumps(job),'--headless',
               '--sim_device','cuda:0','--rl_device','cuda:0','--seed','1']
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'  # Same physical device inspected by gpu_idle().
    env['LD_LIBRARY_PATH'] = str(Path(sys.executable).resolve().parents[1]/'lib')+':'+env.get('LD_LIBRARY_PATH','')
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(command,cwd=SCRIPTS,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def prefix_check(full, short):
    with np.load(short) as prefix:
        return set(prefix.files)==set(full) and all(
            len(prefix[k])>0 and np.array_equal(v[:len(prefix[k])],prefix[k]) for k,v in full.items())


def load_group(folder, scene, role, identity, power, version, reference):
    meta = read(folder/'metadata.json')
    verify_lock(identity)
    check(meta['policy']==role and meta['checkpoint']==identity['path'] and
          meta['hashes'][identity['path']]==identity['sha256'],'checkpoint identity mismatch')
    for file,digest in meta['hashes'].items():
        if Path(file).name=='reward_weights.json':
            check(sha(file)==digest,'training snapshot changed')
    speeds,offsets = layout(scene)
    check(meta['geometry']==list(GEOMETRY[scene]) and meta['speeds']==speeds and meta['offsets']==offsets,
          'geometry, speeds or offsets mismatch')
    check(np.allclose(np.array(meta['initial'])[:,0], offsets, atol=1e-6),'actual initial x mismatch')
    check(meta['device']=='cuda:0' and all(meta[k] for k in ('headless','gpu_physx','gpu_pipeline')),
          'expected recorded GPU PhysX headless settings')
    check(len(meta['mesh_sha256'])==64 and meta['seed']==1 and abs(meta['dt']-.02)<1e-7 and
          (meta['before'],meta['moving'])==(150,900),'mesh or timing mismatch')
    cfg = meta['config']
    fixed = {k:meta[k] for k in GROUP_KEYS}
    fixed.update({k:cfg[k] for k in ('sim','control','domain_rand','noise','asset')})
    fixed['asset_hashes'] = {k:v for k,v in meta['hashes'].items() if k.endswith('.urdf')}
    check(fixed['asset_hashes'] and not cfg['noise']['add_noise'],'asset or noise settings missing')
    check(set(meta['feet'])=={n+'_foot' for n in ('FL','FR','RL','RR')},'expected four named feet')
    check(cfg['control']['decimation']==4 and abs(cfg['sim']['dt']-.005)<1e-7,'incorrect physics substeps')
    if reference:
        check(reference==fixed,'paired mesh, initial state, physics, gains or randomization differ')
    with np.load(folder/'samples.npz',allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    shapes = dict(SHAPES)
    if version or 'substep_fz' in arrays:
        shapes.update(substep_fz=(4,4),fz_threshold=())
    if power or 'torques' in arrays:
        shapes.update(torques=(12,),dof_vel=(12,),actions=(12,))
        check(len(meta['joints'])==12 and sum(k.endswith('_calf_joint') for k in meta['joints'])==4,'joint order missing')
    for k,shape in shapes.items():
        check(k in arrays and arrays[k].shape==(1050,len(speeds))+shape,'missing or invalid shape: '+k)
    check(all(a.size and np.isfinite(a).all() for a in arrays.values()),'empty/nonfinite samples')
    b = meta['before']
    check(not arrays['done'].any() and np.allclose(arrays['commands'][:b],0) and
          np.allclose(arrays['commands'][b:,:,0],speeds) and np.allclose(arrays['commands'][b:,:,1:],0),
          'unexpected reset or commands')
    return meta, arrays, fixed


def discover(source, manifest, model, baseline):
    if manifest:
        models = manifest['models']
    else:
        models = {}
        for role,spec in [('latest',model),('dec',baseline),('oct','Oct23')]:
            groups = sorted(source.glob('*_'+role+'/metadata.json'))
            if not groups and role=='oct':
                continue
            check(groups, 'missing metadata for role '+role)
            recorded = read(groups[0])['checkpoint']
            path = spec or recorded
            if role=='dec' and Path(recorded).parent.name==Path(ALIASES['Dec04']).parent.name:
                check(Path(recorded)==ROOT/'logs/rough_minich'/ALIASES['Dec04'],'unexpected Dec04 checkpoint')
            models[role] = lock(path)
    for role,spec in [('latest',model),('dec',baseline)]:
        check(role in models,'missing role '+role)
        if spec:
            check(models[role]==lock(spec),'input checkpoint differs from requested '+role)
    return models


def run(args,out):
    offline = args.mode=='offline'
    source = args.input_dir.resolve() if offline else out
    validation = dict(errors=[],models={},groups=[],source=str(source))
    rows,frames,train,weights,changes = [],[],{},{},{}
    entry, verdict = '',[]
    try:
        manifest = read(source/'suite.json') if offline and (source/'suite.json').exists() else {}
        scenes = ['s8','s12']
        if args.downstairs or 'down12' in manifest.get('scenes',[]) or any(source.glob('down12_*')):
            scenes.append('down12')
        power = args.power or manifest.get('power',False)
        if offline:
            models = discover(source,manifest,args.model,args.baseline)
        else:
            models = {'latest':lock(args.model or 'latest'),'dec':lock(args.baseline or 'Dec04')}
            manifest = dict(models=models,scenes=scenes,power=power)
            write(out/'suite.json',manifest)
        validation.update(models=models,expected_scenes=scenes,power=power)
        old = source/'validation.json'
        historical = {g['group']:g for g in read(old).get('groups',[])} if old.exists() else {}
        if historical:
            check(set(historical)=={s+'_'+p for s in scenes for p in models} or args.downstairs,
                  'requested groups differ from archived group inventory')
        for scene in scenes:
            ref = None
            loaded = {}
            for role,identity in models.items():
                name = scene+'_'+role
                folder = source/name
                group = dict(group=name,checkpoint=identity['path'],checkpoint_sha256=identity['sha256'])
                validation['groups'].append(group)
                try:
                    if not offline:
                        launch(folder,scene,role,identity,power)
                    m,a,ref = load_group(folder,scene,role,identity,power,bool(manifest),ref)
                    digest = sha(folder/'samples.npz')
                    group.update(raw_sha256=digest,mesh_sha256=m['mesh_sha256'])
                    if not offline:
                        with tempfile.TemporaryDirectory(dir=out) as tmp:
                            short = Path(tmp)/name
                            launch(short,scene,role,identity,power,short=True)
                            matched = prefix_check(a,short/'samples.npz')
                            # Archive the independent short run for future raw-only reaggregation.
                            (short/'samples.npz').rename(folder/'prefix.npz')
                        group['prefix_match'] = matched
                    elif manifest:
                        golden = historical.get(name,{})
                        if (folder/'prefix.npz').exists():
                            group['prefix_match'] = digest==m['raw_sha256'] and prefix_check(a,folder/'prefix.npz')
                        else:
                            group['prefix_match'] = (golden.get('prefix_match') is True and
                                                 golden.get('raw_sha256')==digest==m['raw_sha256'])
                    else:
                        golden = historical[name]
                        check(golden['raw_sha256']==digest and golden['checkpoint_sha256']==identity['sha256'],
                              'archived raw/checkpoint hash mismatch')
                        short = source.with_name(source.name.replace('_extended','_latest'))/name/'samples.npz'
                        group['prefix_match'] = (prefix_check(a,short) if short.exists() and short.parent!=folder
                                                 else golden.get('prefix_match') is True)
                    check(group['prefix_match'],'prefix verification failed')
                    loaded[role] = (m,a)
                except Exception as exc:
                    validation['errors'].append(f'{name}: {type(exc).__name__} {exc}')
            aligned = aligned_horizons(loaded)
            for role,(m,a) in loaded.items():
                for j in range(len(m['speeds'])):
                    row,ff = score(scene,role,m,a,j,aligned.get(j))
                    rows.append(row)
                    frames.extend(ff)
        expected = sum(len(layout(s)[0])*len(models) for s in scenes)
        check(len(rows)==expected,f'{len(rows)} of {expected} expected trials')
        verify_frames(rows,frames)
        for role,identity in models.items():
            verify_lock(identity)
            weights[role] = snapshot(identity['path'])
        base,new = weights['dec'],weights['latest']
        changes['奖励权重'] = diff(base['snapshot']['configured_scales'] if base['snapshot'] else
                                {k.split('.')[-1]:v for k,v in base['parameters'].items() if '.rewards.scales.' in k},
                                new['snapshot'].get('configured_scales',{k.split('.')[-1]:v for k,v in new['parameters'].items() if '.rewards.scales.' in k}))
        changes['非权重参数'] = diff(*[{k:v for k,v in w['parameters'].items() if '.rewards.scales.' not in k}
                                    for w in (base,new)])
        n,d = [iteration(models[p]['path']) for p in ('latest','dec')]
        for role,label,ends in zip(('latest','dec'),('N','D'),stages(n,d)):
            for end,result in training(models[role]['path'],ends,weights[role]['snapshot']).items():
                train[label+str(end)] = result
        # Older implementations used a symmetric window and had no corner relaxation.
        effective = {}
        for k,default in [('orientation_window_rear_length','orientation_window_half_length'),
                          ('base_height_corner_relax',False)]:
            key = 'env.rewards.'+k
            values = [w['parameters'].get(key,w['parameters'].get('env.rewards.'+str(default),default))
                      for w in (base,new)]
            if key in changes['非权重参数'] and values[0]!=values[1]:
                effective[k] = values
        if effective:
            changes['历史默认值折算后'] = effective
        entry = ledger_entry((ROOT.parent/'EXPERIMENTS.md').read_text(),models['latest']['path'],new)
        check(entry,'no matching experiment ledger entry')
        verdict = verdicts(entry,rows,train['N'+str(n)]['mean'])
    except Exception as exc:
        validation['errors'].append(f'{type(exc).__name__}: {exc}')
    validation.update(passed=not validation['errors'],trials=len(rows),failure_frames=len(frames),
                      expected_failure_frames=6*sum(1-r['top'] for r in rows))
    write(out/'validation.json',validation)
    write(out/'weights.json',weights)
    write(out/'training.json',train)
    for filename, records, columns in [
            ('trials.csv', rows, list(dict.fromkeys(k for row in rows for k in row))),
            ('failure_frames.csv', frames, ['g','p','v','offset','t','x','y','yaw','roll','pitch','target','vx','vy','fhip','rhip','Fz','Fx'])]:
        with (out/filename).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,columns)
            writer.writeheader()
            writer.writerows(records)
    (out/'summary.md').write_text(summary(validation,rows,frames,train,weights,entry,verdict,changes))
    print(out/'summary.md', 'PASS' if validation['passed'] else 'FAIL',flush=True)
    return 0 if validation['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['collect','offline'],default='collect')
    parser.add_argument('--model',help='latest, Dec04, Oct23, or model path; offline defaults to recorded identity')
    parser.add_argument('--baseline',help='default Dec04 for collection')
    parser.add_argument('--input-dir',type=Path)
    parser.add_argument('--output-dir',type=Path,help='new directory (never overwrite a previous evaluation)')
    parser.add_argument('--downstairs',action='store_true')
    parser.add_argument('--power',action='store_true')
    args = parser.parse_args()
    if (args.mode=='offline') != bool(args.input_dir):
        parser.error('--input-dir is required exclusively in offline mode')
    if args.mode=='collect':
        gpu_idle()
    out = (args.output_dir or ROOT/'logs'/datetime.now().strftime('policy_eval_%Y%m%d_%H%M%S_suite')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    return run(args,out)


if __name__=='__main__':
    sys.exit(main())
