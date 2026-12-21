"""Verify fixed-budget mixed-FPS outputs and compare them to the archived scene table."""
import os
import sys
sys.dont_write_bytecode = True
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent.parent
DEFAULT_BASE = DEFAULT_ROOT/'output/点云质量优化_20261215'
DEFAULT_TABLE = DEFAULT_ROOT/'output/逐场景结果_20261214/四方法_逐场景.csv'
PAPER = ('PoinTr','GenPC','ComPC')
EVALUATED = ('ComPC','Current','New')
DISTANCES = ('UCD','UHD')
DETAIL = ('F1','seam','recall','precision','support3_pct_100','plane_rms_155',
          'plane_p95_155','sparse_pct_155','spacing','spacing95','p95_error')
LOW = (*DISTANCES,'rough','rough95','spacing','spacing95','bad2','p95_error','uneven','variation',
       *(name+tag for tag in ('125','155','185') for name in ('plane_rms_','plane_p95_','sparse_pct_')))
HIGH = ('F1','recall','precision','recall05','recall2','seam','hit','support3_pct_80','support3_pct_100','support3_pct_120')
EPS = 1e-10


def load_code(path):
    spec = importlib.util.spec_from_file_location('frozen_recheck', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_fps(args):
    choices = [args.fps] if args.fps else [HERE/'fps.so', args.base/'code/fps.so',
                                             DEFAULT_ROOT/'tmp/quality_20261215/isolated/fps.so']
    lib = next((p.resolve() for p in choices if p.is_file()), None)
    if lib is None:
        raise FileNotFoundError('Compile code/exact_fps.cpp and specify --fps path/to/fps.so')
    fn = ctypes.CDLL(str(lib)).fps3
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
    fn.restype = ctypes.c_int

    def sample(native):
        xyz = np.ascontiguousarray(native, dtype=np.float32)
        if xyz.shape != (len(native),3) or not np.isfinite(xyz).all() or len(xyz)<16384:
            raise ValueError('Invalid native point array')
        idx = np.empty(16384,dtype=np.uintp)
        if fn(xyz.ctypes.data,len(xyz),len(idx),idx.ctypes.data)!=0:
            raise RuntimeError('FPS failed')
        if idx[0] != 0 or idx.max() >= len(xyz) or len(np.unique(idx)) != 16384:
            raise ValueError('Invalid FPS index array')
        return idx
    return lib, sample


def audit(key, variant, root, scan, rc, sample):
    scene = root/key
    native = rc.points(scene/'native.ply')
    pred = rc.points(scene/'eval16384.ply',expected=16384)
    np.testing.assert_array_equal(native[:len(scan)], scan, err_msg=f'{variant}/{key}: scan prefix changed')
    if len(np.unique(pred,axis=0)) != 16384:
        raise ValueError(f'{variant}/{key}: duplicate evaluation points')
    idx = sample(native)
    np.testing.assert_array_equal(native[idx],pred,err_msg=f'{variant}/{key}: evaluation differs from mixed FPS')
    saved = 'not_recorded'
    if (scene/'origin.npz').exists():
        with np.load(scene/'origin.npz',allow_pickle=False) as data:
            if 'mixed_indices' in data.files:
                np.testing.assert_array_equal(data['mixed_indices'],idx,err_msg=f'{variant}/{key}: index mismatch')
                saved = 'matched'
    return dict(key=key,variant=variant,scan_n=len(scan),native_n=len(native),generated_n=len(native)-len(scan),
                native_prefix_exact=True,eval_n=len(pred),eval_unique_n=16384,eval_generated_n=int((idx>=len(scan)).sum()),
                mixed_fps_exact=True,origin_index_check=saved,
                native_sha256=rc.sha(scene/'native.ply'),eval_sha256=rc.sha(scene/'eval16384.ply'),
                indices_sha256=hashlib.sha256(idx.astype('<u8').tobytes()).hexdigest())


def table_records(table,rc,catalog):
    result = {}
    for row in rc.read_csv(table):
        key = row['样本编号'].strip()
        if not key:
            continue
        if key in result or key not in catalog or catalog[key]['dataset'] != row['数据集']:
            raise ValueError(f'Unexpected or duplicate key in baseline table: {key}')
        result[key] = {method:{metric:float(row[f'{method} {metric} ×{scale}'])
                               for metric,scale in (('UCD',10000),('UHD',100))} for method in PAPER}
        if not all(np.isfinite(v) and v>=0 for m in result[key].values() for v in m.values()):
            raise ValueError(f'Invalid baseline metric for {key}')
    if result.keys() != catalog.keys():
        raise ValueError('Baseline table and reference keys differ')
    return result


def outcome(delta, higher=False):
    change = delta if higher else -delta
    return 'win' if change>EPS else 'loss' if change < -EPS else 'tie'


def make_scene(values):
    new = values['New']
    r = {k:new[k] for k in ('key','dataset','scene')}
    for metric in DISTANCES:
        for method in (*PAPER,'Current','New'):
            r[method+'_'+metric] = values[method][metric]
        best = min(PAPER,key=lambda name:values[name][metric])
        delta = new[metric] - values[best][metric]
        r['best_baseline_'+metric] = best
        r['delta_vs_best_'+metric] = delta
        r['vs_best_'+metric] = outcome(delta)
    r['both_better_than_three'] = all(r['vs_best_'+k]=='win' for k in DISTANCES)
    for method in (*PAPER,'Current'):
        r['both_better_than_'+method] = all(outcome(new[k]-values[method][k])=='win' for k in DISTANCES)
    for metric in DETAIL:
        for method in EVALUATED:
            r[method+'_'+metric] = values[method][metric]
    return r


def aggregate(records):
    means, wins, paired = [], [], []
    for dataset in ('All','Synthetic','Redwood'):
        rows = [r for r in records if dataset=='All' or r['New']['dataset']==dataset]
        if not rows:
            continue
        keys = list(rows[0]['New'])[4:]
        for method in (*PAPER,'Current','New'):
            row = dict(dataset=dataset,variant=method,scenes=len(rows))
            for col in keys:
                row[col] = float(np.mean([v[method][col] for v in rows])) if col in rows[0][method] else ''
            means.append(row)
        for method in (*PAPER,'Current','BestOfThree'):
            cols = (*LOW,*HIGH) if method in ('ComPC','Current') else DISTANCES
            joint = np.ones((len(rows),2),dtype=int)
            for name in cols:
                basevals = np.array([min(r[b][name] for b in PAPER) if method=='BestOfThree' else r[method][name]
                                     for r in rows])
                newvals = np.array([r['New'][name] for r in rows])
                diff = newvals-basevals
                change = diff if name in HIGH else -diff
                if name in DISTANCES:
                    joint[:,DISTANCES.index(name)] = np.where(change>EPS,1,np.where(change< -EPS,-1,0))
                wins.append(dict(dataset=dataset,baseline=method,metric=name,
                                 better='higher' if name in HIGH else 'lower',
                                 mean_delta_new_minus_baseline=float(np.mean(diff)),
                                 new_wins=int((change>EPS).sum()), ties=int((np.abs(change)<=EPS).sum()),
                                 new_losses=int((change< -EPS).sum())))
            both = (joint==1).all(axis=1)
            paired.append(dict(dataset=dataset,baseline=method,scenes=len(rows),both_better=int(both.sum()),
                               tied_or_better=int((joint>=0).all(axis=1).sum()),
                               not_both_better='|'.join(r['New']['key'] for r,ok in zip(rows,both) if not ok)))
    return means,wins,paired


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--new',type=Path,required=True,help='Parent of {key}/eval16384.ply and {key}/native.ply')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--base',type=Path,default=DEFAULT_BASE)
    ap.add_argument('--table',type=Path,default=DEFAULT_TABLE)
    ap.add_argument('--fps',type=Path,help='Library compiled from code/exact_fps.cpp')
    ap.add_argument('--keys',nargs='+',help='Explicit subset of scene IDs. All scenes by default.')
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O to enable all assertions in recheck.py')
    rc=load_code(args.base/'code/recheck.py')
    library,sample=load_fps(args)
    catalog=json.loads((args.base/'reference/index.json').read_text())
    paper=table_records(args.table,rc,catalog)
    keys=list(dict.fromkeys(args.keys or catalog.keys()))
    archived=rc.read_csv(args.base/'metrics/metrics.csv')
    old={(r['key'],r['variant']):r for r in archived}
    records, audits, metrics, discrepancies, baseline_errors=[], [], [], [], []
    current=args.base/'clouds'
    for i,key in enumerate(keys,1):
        meta = catalog[key]
        ref = args.base/'reference'/(key+'.npz')
        if rc.sha(ref)!=meta['reference_sha256']:
            raise ValueError(f'Invalid reference checksum for {key}')
        with np.load(ref,allow_pickle=False) as z:
            scan = z['scan']
        frozen = args.base/'inputs'/(key+'.npz')
        if frozen.exists():
            if rc.sha(frozen)!=meta['frozen_sha256']:
                raise ValueError(f'Invalid input checksum for {key}')
            with np.load(frozen,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['obs'],scan)
        for name,root in (('Current',current),('New',args.new)):
            a=audit(key,name,root,scan,rc,sample)
            a['frozen_scan_checked']=frozen.exists()
            audits.append(a)
        comp,_,cur=rc.scene((key,current/key/'eval16384.ply',meta))
        cur['variant']='Current'
        if audits[-2]['eval_sha256']==audits[-1]['eval_sha256']:
            new=dict(cur,variant='New')
        else:
            new=rc.scene((key,args.new/key/'eval16384.ply',meta))[-1]
        for r in (comp,cur,new):
            if r['unique_n']!=16384 or not all(np.isfinite(v) for v in list(r.values())[4:]):
                raise ValueError(f'Invalid metrics for {key} {r["variant"]}')
            metrics.append(r)
        for r,oldlabel in ((comp,'ComPC'),(cur,'New')):
            expected = old[key,oldlabel]
            for name,v in list(r.items())[4:]:
                discrepancies.append(abs(float(v)-float(expected[name])))
                if not np.isclose(v,float(expected[name]),rtol=1e-8,atol=1e-9):
                    raise ValueError(f'Archived metric mismatch for {key} {oldlabel} {name}')
        for col in DISTANCES:
            baseline_errors.append(abs(comp[col]-paper[key]['ComPC'][col]))
            np.testing.assert_allclose(comp[col],paper[key]['ComPC'][col],atol=EPS,rtol=0)
        # Use recomputed ComPC values after confirming the prior table agrees.
        records.append(dict(paper[key],ComPC=comp,Current=cur,New=new))
        print(f'{i}/{len(keys)} {key} verified',flush=True)
    scenes=[make_scene(r) for r in records]
    means,wins,paired=aggregate(records)
    summary=dict(scenes=len(keys),full_set=(len(keys)==18==len(catalog)),
                 verified_scan_prefixes=len(audits),verified_mixed_fps=len(audits),
                 frozen_scans_verified=sum(a['frozen_scan_checked'] for a in audits if a['variant']=='New'),
                 same_eval_as_current=sum(audits[i]['eval_sha256']==audits[i+1]['eval_sha256']
                                          for i in range(0,len(audits),2)),
                 baseline_table_comparison='PoinTr and GenPC from archived table. ComPC recomputed and checked.',
                 max_abs_error_comPC_table=float(max(baseline_errors)),
                 max_abs_error_archived_metrics=float(max(discrepancies)),
                 strict_win_margin=EPS,new_beats_each_baseline_on_both=sum(r['both_better_than_three'] for r in scenes),
                 not_better_on_both=[r['key'] for r in scenes if not r['both_better_than_three']],
                 sha256=dict(recheck=rc.sha(args.base/'code/recheck.py'),fps=rc.sha(library),
                             table=rc.sha(args.table),index=rc.sha(args.base/'reference/index.json'),
                             verify=rc.sha(Path(__file__))))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('metrics',metrics),('means',means),('wins',wins),('joint_wins',paired),('audit',audits),('scenes',scenes)]:
        rc.write_csv(args.out/(name+'.csv'),rows)
    (args.out/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
