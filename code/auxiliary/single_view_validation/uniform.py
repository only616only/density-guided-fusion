"""Single input view, four frozen hypotheses. Run this stage without the evaluation data."""
import os
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,time,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from two_view import assemble,read,write,sha,fps
from symmetric import work
from seam_check import mirror, assess, decide
ROOT=Path(__file__).resolve().parents[1]
seeds=[42,43,44,45]

def save(folder,x,idx,obs,rec):
    n=len(obs)
    assert len(x)==n+32768 and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:n],obs)
    assert len(idx)==len(np.unique(x[idx],axis=0))==16384
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'native.ply',x,np.arange(len(x))>=n)
    write(folder/'eval16384.ply',x[idx],idx>=n)
    np.savez(folder/'origin.npz',mixed_indices=idx,n_scan=n)
    info=dict(rec,scan=n,native=len(x),added_eval=int((idx>=n).sum()),
              sha256={f.name:sha(f) for f in folder.iterdir()})
    (folder/'record.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def process(arg):
    source,anchors,out,protocol=arg
    key=source.stem
    a=anchors/key
    t=time.time()
    with np.load(source,allow_pickle=False) as z:
        data=dict(z)
    obs=data['obs']
    raw=[data[str(i)] for i in seeds]
    assert all(q.shape==(163840,3) and np.isfinite(q).all() for q in raw)
    info=json.loads((a/'record.json').read_text())
    assert info['input_sha256']==sha(source)
    for f in ['native.ply','eval16384.ply']:
        assert sha(a/f)==info['sha256'][f]
    prior=read(a/'native.ply')
    np.testing.assert_array_equal(prior[:len(obs)],obs)
    prior_idx=fps(prior,16384)
    np.testing.assert_array_equal(prior[prior_idx],read(a/'eval16384.ply'))
    base=assess(prior,prior_idx,obs)
    guide,idx0,details=assemble(obs,raw,[prior[len(obs):]])
    assert details['anchor_group']==0
    alternative,src,ids,log=work(data,guide)
    idx=fps(alternative,16384) if log['triggered'] else idx0
    control=assess(alternative,idx,obs)
    half=None;use=False
    if log['triggered']:
        h=log['scale'];n=np.asarray(log['plane'][:3]);c=log['plane'][3]
        x=np.vstack((obs,mirror(obs/h,guide/h,n,c)*h))
        j=fps(x,16384)
        half=assess(x,j,obs)
        use=decide(control,half)
        if use:alternative,idx=x,j
    tested=half if use else control
    take=decide(base,tested)
    rec=dict(key=key,views=1,seeds=seeds,unit='scan_coordinates',input_sha256=sha(source),
       anchor_sha256=sha(a/'native.ply'),protocol_sha256=protocol,guide=details,
       symmetry=log,partial=control,whole=half,use_whole=use,anchor=base,proposal=tested,
       accept_proposal=take)
    save(out/'proposals'/key,alternative,idx,obs,dict(rec,branch='proposal'))
    final,ids=(alternative,idx) if take else (prior,prior_idx)
    save(out/'clouds'/key,final,ids,obs,dict(rec,branch='proposal' if take else 'anchor'))
    print(key,details['guide_seed'],'mirror',log['triggered'],'half',use,'accept',take,'secs',round(time.time()-t,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,default=ROOT.parent/'点云质量优化_20261215/inputs')
    ap.add_argument('--anchors',type=Path,default=ROOT.parent/'曲面补全验证_20261215/clouds')
    ap.add_argument('--out',type=Path,default=ROOT)
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    files=sorted(args.inputs.glob('*.npz'))
    assert len(files)==18
    args.out.mkdir(exist_ok=True,parents=True)
    protocol=args.out/'protocol.json'
    if not protocol.exists():
        rec=dict(views=1,seeds=seeds,additions=32768,eval=16384,
          rule='Adopt the deformed surface if the share of one-sided neighborhoods drops by >5% relative, and both scan RMS and maximum distance increase by at most 2%. Otherwise retain the anchor. Same test for complete vs local mirror when enabled.',
          sha256={name:sha(ROOT/'code'/name)for name in ['uniform.py','two_view.py','symmetric.py','seam_check.py','continuity.py','surface.py','rebuild.py','sampling.py','exact_fps.cpp']},
          inputs={p.stem:sha(p)for p in files})
        with protocol.open('x')as f:json.dump(rec,f,indent=2)
    meta=json.loads(protocol.read_text())
    assert all(sha(ROOT/'code'/f)==h for f,h in meta['sha256'].items())
    assert all(sha(p)==meta['inputs'][p.stem] for p in files)
    jobs=[(p,args.anchors,args.out,sha(protocol))for p in files if not(args.out/'clouds'/p.stem/'record.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:list(ex.map(process,jobs))
