"""Rebuild the three development cases independently of GT, stored metrics and the manual controls.
Usage: python3 -B code/reproduce.py --out ../my_new_directory
--refit also recalculates the new dual GMM pairs from the registered raw hypotheses.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,subprocess,sys,os,json,numpy as np,hashlib,shutil,time
P=Path(__file__).resolve().parents[1]
O=P.parent
D=O/'点云质量优化_20261215'
PRE=O/'曲面补全验证_20261215'
TAG={'cow':'synthetic_cow','max-planck':'synthetic_max-planck','06830':'redwood_06830'}
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run(*args):
    env={**os.environ,'PYTHONPATH':str(PRE/'code')+os.pathsep+os.getenv('PYTHONPATH','')}
    subprocess.run([sys.executable,'-B',*map(str,args)],env=env,check=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--refit',action='store_true')
    a=ap.parse_args()
    target=a.out.resolve()
    if target.parent!=O:ap.error('Use a fresh sibling directory next to the previous outputs')
    start=time.time()
    target.mkdir(exist_ok=False)
    code=target/'code';code.mkdir()
    for name in ['adapter.py','combine.py','symmetric.py','seam_check.py','two_view.py']:
        shutil.copy2(P/'code'/name,code/name)
    def pre(t):
        k=TAG[t]
        f=k+'.npz'
        src=P/t/'inputs'/f
        inp=target/t/'inputs'/f
        inp.parent.mkdir(parents=True)
        if a.refit:
            run(code/'adapter.py',D/'inputs'/f,P/'registered'/(t+'.npz'),inp)
            with np.load(src)as old,np.load(inp)as cur:
                assert sorted(old.files)==sorted(cur.files)
                for name in old.files:np.testing.assert_array_equal(cur[name],old[name])
        else:shutil.copy2(src,inp)
        run(PRE/'code/rebuild.py','--inputs',inp,'--out',target/t/'clouds','--workers',1)
        run(code/'combine.py',t)
    with ThreadPoolExecutor(a.workers)as pool:list(pool.map(pre,TAG))
    run(code/'seam_check.py')
    checked=[]
    for t,k in TAG.items():
        for stage in ['single','two_view','combined','seam_check']:
            folder=Path(t)/'clouds'/k if stage=='single' else Path(stage)/t/'clouds'/k
            for f in ['native.ply','eval16384.ply']:
                before=sha(P/folder/f);after=sha(target/folder/f)
                assert before==after,(k,stage,f)
                if stage=='seam_check':assert before==sha(P/'point_clouds'/k/f)
                checked.append(dict(tag=t,stage=stage,file=f,matched=True,sha256=after))
    result=dict(dual_GMM_refit=a.refit,seconds=time.time()-start,matched_ply=len(checked),checks=checked)
    (target/'reproduced.json').write_text(json.dumps(result,indent=2))
    print('REPRODUCED',len(checked),'PLY files, dual GMM refit',a.refit)
if __name__=='__main__':main()

