"""Rebuild without any reference, competitor or per-scene parameters."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, json, hashlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from surface import complete
from continuity import alternatives, decide, sample
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,xyz,generated):
    rec=np.empty(len(xyz),dtype=[('xyz','<f8',3),('rgb','u1',3)])
    rec['xyz']=xyz
    rec['rgb']=np.where(generated[:,None],[235,125,42],[50,136,191])
    hd=['ply','format binary_little_endian 1.0',f'element vertex {len(xyz)}',
        'property double x','property double y','property double z',
        'property uchar red','property uchar green','property uchar blue','end_header']
    with path.open('xb')as f:
        f.write(('\n'.join(hd)+'\n').encode())
        rec.tofile(f)

def process(job):
    source,out=job
    path=out/source.stem
    if path.exists():raise FileExistsError(path)
    with np.load(source,allow_pickle=False) as d:data=dict(d)
    old,orig_idx,log=complete(data)
    local,guide=[sample(data,source,3) for source in alternatives(data,old,log)]
    choose=decide(local[-1],guide[-1])
    native,idx,part,info=guide if choose else local
    n=len(data['obs'])
    np.testing.assert_array_equal(native[:n],data['obs'])
    assert len(native)==n+32768 and np.isfinite(native).all()
    assert len(idx)==len(np.unique(native[idx],axis=0))==16384
    path.mkdir(parents=True)
    write(path/'native.ply',native,np.arange(len(native))>=n)
    write(path/'eval16384.ply',native[idx],idx>=n)
    np.savez(path/'origin.npz',mixed_indices=idx,n_scan=n,native_arch=part,eval_arch=part[idx],h=log['h'])
    rec=dict(key=source.stem,scan=n,native=len(native),guide_seed=int(log['guide']),
        chosen='guide' if choose else 'local',local=local[-1],guide=guide[-1],
        arch_native=int(part.sum()),arch_eval=int(part[idx].sum()),added_eval=int((idx>=n).sum()),
        original_eval_xyz_sha256=hashlib.sha256(old[orig_idx].tobytes()).hexdigest(),
        input_sha256=sha(source),sha256={f.name:sha(f) for f in path.iterdir()})
    (path/'record.json').write_text(json.dumps(rec,indent=2))
    print(source.stem,rec['chosen'],rec['arch_eval'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=ROOT.parent/'点云质量优化_20261215'/'inputs')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args()
    paths=sorted(a.inputs.glob('*.npz')) if a.inputs.is_dir() else [a.inputs]
    if not paths:raise FileNotFoundError(a.inputs)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(process,[(p,a.out) for p in paths]))
