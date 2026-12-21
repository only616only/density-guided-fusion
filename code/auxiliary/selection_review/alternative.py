"""Re-run the selected rule without fitting any new screening parameters."""
import os,tarfile,sys,json,hashlib,time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import prepare as prep
from prepare import fu,ROOT,X,ROLES,TMP,OUT,read,cKDTree
from compare import fps,EVAL,FIXED,samples,ground,score
from rebalance import rebalance
ALT=TMP/'alternate'
ALT.mkdir(exist_ok=True)
NAMES=('teapot','max-planck','homer','stanford-bunny')
def extract():
    folder=ROOT/'实验代码备份/当前论文复现_20261023/server_archives'
    source=folder/'04_synthetic_pose_inputs.tar.gz'
    info=read(folder/'04_synthetic_pose_inputs.verified.json')
    assert source.stat().st_size==info['bytes'] and fu.sha256(source)==info['sha256']
    names=['spatial_models.npz','gate_fields.npz']+['registration_'+s+'/aligned.npz' for s in ROLES]
    paths={info['source_paths'][0]+'/'+name+'/'+p:ALT/name/p for name in NAMES for p in names}
    with tarfile.open(source,'r|gz') as f:
        for m in f:
            if m.name in paths:
                assert m.isfile()
                path=paths.pop(m.name)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(f.extractfile(m).read())
    assert not paths
    print('ALTERNATE_INPUTS_VERIFIED')
def run(name):
    key='synthetic_'+name
    first=prep.ROUTES[name]
    folder=ALT/name
    def load(kk):
        assert key==kk
        scan=X/'archives/data/upload/plyobj/indata'/(name+'.ply')
        assert fu.sha256(scan)==read(X/'verified'/key/'report.json')['raw_scan_sha256']
        obs=fu.read_scan(scan);qs=[]
        for role in ROLES:
            path=Path(f'registration_{role}/aligned.npz')
            assert fu.sha256(folder/path)!=fu.sha256(first/path)
            with np.load(folder/path) as f:
                registered=f['source_pcd_xyz']
                if not qs:reg=registered
                np.testing.assert_allclose(registered,reg,atol=1e-6,rtol=0)
                qs.append(f['target_pcd_xyz'])
        assert len(obs)==len(reg) and cKDTree(obs).query(reg)[0].max()<1e-6
        ratio=fu.baseline_density(folder,qs[0],qs[1:])
        fields=fu.select_candidates(obs,qs[0],qs[1:],ratio,fu.FusionConfig())
        return obs,reg,qs,fields
    prep.ROUTES[name]=folder
    prep.CACHE=ALT
    prep.read_scene=load
    prep.prepare(key)
    z=dict(np.load(ALT/(key+'.npz')))
    obs=z['obs'];q=z['q']
    variants={'density':q[z['density']],'default':q[z['default']],'single':q[z['core']|z['extra']],
              'protect_novel':rebalance(z)['protect_novel'][0]}
    assert len(variants['single'])==len(variants['protect_novel'])
    assert min(map(len,variants.values()))>=FIXED
    locked=obs[fps(obs,EVAL-FIXED)]
    ref=ground(key,obs)
    rows=[]
    for label,cloud in variants.items():
        for protocol,lock in [('fixed',locked),('mixed',None)]:
            ev,new=samples(obs,cloud,lock,protocol)
            if lock is not None:np.testing.assert_array_equal(ev[~new],locked)
            rows.append(dict(key=key,method=label,protocol=protocol,before_fps=len(cloud),observed_fps=int((~new).sum()),added_fps=int(new.sum()),**score(obs,ev,ev[new],ref)))
    (folder/'scores.json').write_text(json.dumps(rows,indent=2))
    print('DONE',name)
if __name__=='__main__':
    if '--prepared' not in sys.argv:extract()
    if '--only-extract' not in sys.argv:
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run,NAMES))
