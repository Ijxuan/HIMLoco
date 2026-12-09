"""CPU-only contract tests; the golden test uses the archived Dec09 replay if installed."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
import eval_minich_suite as suite
from minich_eval import evidence, metrics
from minich_eval.common import GEOMETRY, OFFSETS, ROOT, layout, lock, read, verify_lock
from minich_eval.terrain import build_terrain

GOLD = ROOT/'logs/policy_eval_20261209_1633_extended'


def load_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class SuiteTests(unittest.TestCase):
    def test_checkpoint_is_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            run.mkdir()
            (run/'model_500.pt').write_bytes(b'first')
            identity = lock('latest',Path(tmp))
            (run/'model_1000.pt').write_bytes(b'second')
            self.assertNotEqual(identity,lock('latest',Path(tmp)))
            verify_lock(identity)
            Path(identity['path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Checkpoint changed'):
                verify_lock(identity)

    def test_stage_alignment(self):
        self.assertEqual(evidence.stages(1000,2000),([500,1000],[1000,2000]))
        self.assertEqual(evidence.stages(2000,2000),([1000,1500,2000],[2000]))
        self.assertEqual(evidence.stages(500,500),([500],[500]))

    def test_ledger_matching_and_verdict(self):
        ledger = (ROOT.parent/'EXPERIMENTS.md').read_text()
        name = 'Dec09_10-34-57_smoke_minich_resume_2000/model_2000.pt'
        old = evidence.ledger_entry(ledger,name,{'revision':'0999da1'})
        self.assertIn('续训至 2000',old.splitlines()[0])
        self.assertFalse(evidence.red_lines(old))
        entry = ledger.split('#### `[待训练]`')[1].split('\n---')[0]
        self.assertEqual(len(evidence.red_lines(entry)),4)
        rows = [dict(g=g,p=p,v=v,stand_cm=26,stand_deg=3,yaw6=11,lane_exit_s=np.nan,
                     **dict.fromkeys(['fz95','fx95','wx','wy'],1 if p=='latest' else 2))
                for g in ('s8','s12') for p in ('latest','dec') for v in (.4,1.)]
        scalars = {'Episode/rew_swing_peak_height':.16,'others/terrain_level_long_stairs':3.6}
        result = evidence.verdicts(entry,rows,scalars)
        self.assertEqual([r[2] for r in result],['PASS','FAIL','FAIL']+['PASS']*5)

    def test_missing_frames_per_identity(self):
        row = dict(g='s8',p='dec',v=1.,offset=0.,top=0)
        other = dict(row,offset=.06)
        metrics.verify_frames([row,other],[row]*6+[other]*6)
        with self.assertRaises(ValueError):
            metrics.verify_frames([row,other],[row]*7+[other]*5)

    def test_downstairs_mesh_and_sensing_grid(self):
        cfg = SimpleNamespace(horizontal_scale=.02,vertical_scale=.005,border_size=4.)
        speeds,offsets = layout('down12')
        self.assertEqual((speeds,offsets),([.4]*3,OFFSETS))
        terrain = build_terrain(cfg,3,GEOMETRY['down12'])
        np.testing.assert_allclose(terrain.vertices[::4,2][1:41:2],-.12*np.arange(1,21))
        heights = terrain.heightsamples[:,0]*cfg.vertical_scale
        for x,z in ((0,0),(.48,0),(.50,-.12),(.66,-.24),(4.,-2.4)):
            self.assertAlmostEqual(heights[round((x+4)/.02)],z)
        a,b,c = terrain.vertices[terrain.triangles[4]]
        self.assertGreater(np.cross(b-a,c-a)[0],0)
        if GOLD.exists():
            terrain = build_terrain(cfg,6,GEOMETRY['s8'])
            digest = hashlib.sha256(terrain.vertices.tobytes()+terrain.triangles.tobytes()).hexdigest()
            self.assertEqual(digest,read(GOLD/'s8_dec/metadata.json')['mesh_sha256'])

    def test_collect_guard(self):
        with patch('subprocess.check_output',return_value='123, training'):
            with self.assertRaisesRegex(ValueError,'active compute'):
                suite.gpu_idle()

    def test_incomplete_offline_marks_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(mode='offline',input_dir=root,downstairs=True,power=False,model=None,baseline=None)
            with patch.object(suite,'gpu_idle',side_effect=AssertionError):
                self.assertEqual(suite.run(args,root),1)
            self.assertFalse(read(root/'validation.json')['passed'])
            self.assertIn('🔴', (root/'summary.md').read_text())


@unittest.skipUnless(GOLD.exists(),'Dec09 raw archive unavailable')
class GoldenTests(unittest.TestCase):
    def test_offline_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(os.environ.get('MINICH_GOLDEN_OUTPUT',str(Path(tmp)/'result')))
            env = dict(os.environ,CUDA_VISIBLE_DEVICES='')
            subprocess.run([sys.executable,str(SCRIPTS/'eval_minich_suite.py'),'--mode','offline',
                            '--input-dir',str(GOLD),'--output-dir',str(out)],env=env,check=True)
            self.compare_golden(out)

    def compare_golden(self,out):
        validation = read(out/'validation.json')
        self.assertTrue(validation['passed'],validation['errors'])
        self.assertEqual((validation['trials'],validation['failure_frames']),(36,30))
        self.assertTrue(all(g['prefix_match'] for g in validation['groups']))
        def key(row):
            return row['g'],row['p'],float(row['v']),float(row['offset'])
        rows = {key(r):r for r in load_csv(out/'trials.csv')}
        for file in ('trials.csv','supplement_trials.csv'):
            for golden in load_csv(GOLD/file):
                actual = rows[key(golden)]
                for k, val in golden.items():
                    if k in ('g','p','end_reason','end'):
                        self.assertEqual(val,actual['end_reason' if k=='end' else k])
                        continue
                    col = 'lane_exit_s' if k=='exit_s' else k
                    measured = float(actual.get(col) or 'nan')
                    if val:
                        self.assertAlmostEqual(measured,float(val),delta=.000006,msg=str((key(golden),k)))
                    else:
                        self.assertTrue(np.isnan(measured))
        frames = {(key(r),round(float(r['t']),3)):r for r in load_csv(out/'failure_frames.csv')}
        aliases = dict(up='pitch',fz='Fz',y_world_m='y',yaw_deg='yaw',roll_deg='roll',vx_world='vx',vy_world='vy')
        for ref in load_csv(GOLD/'supplement_frames.csv'):
            actual = frames[key(ref),round(float(ref['t']),3)]
            for k in ('x','up','target','fhip','rhip','fz','y_world_m','yaw_deg','roll_deg','vx_world','vy_world'):
                self.assertAlmostEqual(float(actual[aliases.get(k,k)]),float(ref[k]),delta=.00051)
        train = read(out/'training.json')
        for label,record in zip(('N1000','N1500','N2000','D2000'),load_csv(GOLD/'supplement_training.csv')):
            record.pop('run_window_end_exclusive')
            self.assertEqual(set(record),set(train[label]['mean']))
            for k,val in record.items():
                self.assertAlmostEqual(float(val),train[label]['mean'][k],delta=5e-7)
        # Independently reconstruct the rounded rows printed in the original short report.
        for line in (GOLD/'summary.md').read_text().splitlines():
            if not re.match(r'^(8|12) ',line):
                continue
            h,v,role,counts,*cells = line.split()
            group = [r for (g,p,s,_),r in rows.items() if (g,p,s)==
                     ('s'+h,{'N':'latest','D':'dec','O':'oct'}[role],float(v))]
            self.assertEqual(counts,'/'.join(str(sum(int(r[k]) for r in group)) for k in ('first','top','top_ignoring_lane')))
            keys = ['max_x','pre_cm','pre_fhip','sole_L','sole_R','pitch','pitch_peak','target',
                    'target_peak','fhip','fhip_peak','rhip','rhip_peak','fz95','qmax']
            for k,expected in zip(keys,'/'.join(cells).split('/')):
                digits = len(expected.partition('.')[2])
                value = np.nanmedian([float(r[k]) for r in group])
                self.assertEqual(f'{value:.{digits}f}',expected)
        summary = (out/'summary.md').read_text()
        for key_name in ('200 Hz','航向','侧向','soleL','N1500','|Fz|Fx|'):
            self.assertIn(key_name,summary)


if __name__=='__main__':
    unittest.main()
