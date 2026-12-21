"""Recompute all four newly registered hypotheses with the same frozen Dec 15 method.
Launch from project root. A separately defined control is scored the same way.
"""
from pathlib import Path
import os,subprocess,sys,hashlib,numpy as np,time,json,csv
from scipy.spatial import cKDTree as Tree
from scipy.sparse import csr_matrix
P=Path(__file__).resolve().parent.parent
ROOT=P.parents[1]
D=ROOT/'output/点云质量优化_20261215'
PRE=ROOT/'output/曲面补全验证_20261215'
sys.path[:0]=[str(PRE/'code'),str(D/'code')]
import recheck as rc,measure, evaluate
from sampling import fps
keys={'06830_prior':'redwood_06830','cow':'synthetic_cow','max-planck':'synthetic_max-planck','06830':'redwood_06830','06830_rgb1':'redwood_06830'}
def run(*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],check=True)
def score(tag,key,folder):
    meta=json.loads((D/'reference/index.json').read_text())[key]
    bundle=folder/'clouds'/key
    file=bundle/'eval16384.ply'
    with np.load(D/'reference'/(key+'.npz'))as z:
        obs=z['scan'];gt=z['gt'];compc=z['ComPC']
    with np.load(folder/'inputs'/(key+'.npz')) as d:
        assert np.array_equal(d['obs'],obs)
        raw=np.vstack([d[str(i)]for i in range(42,46)])
    prev=PRE/'clouds'/key/'eval16384.ply'
    native=rc.points(bundle/'native.ply')
    np.testing.assert_array_equal(native[:len(obs)],obs)
    y=rc.points(file,expected=16384)
    idx=fps(native,16384)
    np.testing.assert_array_equal(native[idx],y)
    assert len(np.unique(y,axis=0))==16384
    with np.load(bundle/'origin.npz')as z:np.testing.assert_array_equal(idx,z['mixed_indices'])
    evaluator=evaluate.Evaluator(obs,gt)
    tmp=rc.scene((key,file,meta))
    values=[tmp[0],rc.scene((key,prev,meta))[-1],tmp[-1]]
    ref=[r for r in rc.read_csv(PRE/'metrics/scenes.csv') if r['key']==key][0]
    masks=measure.masks(gt,obs,evaluator.tol)
    u,v,d=measure.edges(gt,evaluator.tol)
    G=csr_matrix((np.ones(len(u),np.uint8),(u,v)),shape=(len(gt),len(gt)))
    metric=[];regions=[]
    for r,method,x in zip(values,['ComPC','Previous','New'],[compc,rc.points(prev),y]):
        r['variant']=method
        if method=='Previous':
            for c in ['UCD','UHD','F1','seam']:
                np.testing.assert_allclose(r[c],float(ref['New_'+c]),atol=1.e-10,rtol=0.)
        for c in ['UCD','UHD']:
            best=min(float(ref[m+'_'+c]) for m in ['GenPC','PoinTr','ComPC'])
            r['best_other_'+c]=best
        r['beats_3']=all(r[c]<r['best_other_'+c]-1.e-10 for c in ('UCD','UHD'))
        dist=Tree(x).query(gt)[0]
        for name,m in masks.items():
            r[name+'_largest_pct']=measure.component_stats(G,m&(dist>evaluator.tol),int(m.sum()))[1]
        metric.append(r)
    for label,x in (('raw_union',raw),('Previous',rc.points(prev)),('New',y),('ComPC',compc)):
        dist=Tree(x).query(gt)[0]
        zones=dict(missing=masks['missing'])
        if key=='redwood_06830':
            zones['top_quarter_missing']=masks['missing']&(gt[:,1]>gt[:,1].max()-.25*np.ptp(gt[:,1]))
        for zone,m in zones.items():
            regions.append(dict(zone=zone,method=label,reference=int(m.sum()),n=len(x),
               hit05=int(sum(dist[m]<=.5*evaluator.tol)),hit10=int(sum(dist[m]<=evaluator.tol)),hit15=int(sum(dist[m]<=1.5*evaluator.tol)),
               y_max=float(x[:,1].max())))
    rc.write_csv(folder/'metrics.csv',metric);rc.write_csv(folder/'regions.csv',regions)
    for a in metric:
        print(tag,a['variant'],*[k+'=%.5f'%a[k] for k in ('UCD','UHD','seam','seam_largest_pct','F1','missing_largest_pct','plane_rms_155','sparse_pct_155')])
    return metric[-1]['beats_3']
def work(t,src):
    key=keys[t];dest=P/t
    dest.mkdir(exist_ok=True)
    case=dest/'inputs'/(key+'.npz')
    if not case.exists():
        run(P/'code/adapter.py',D/'inputs'/(key+'.npz'),src,case)
    if not (dest/'clouds'/key/'record.json').exists():
        run(PRE/'code/rebuild.py','--inputs',case,'--out',dest/'clouds','--workers','1')
    ok=score(t,key,dest)
    (dest/'finished.json').write_text(json.dumps(dict(tag=t,key=key,strict_both_win=bool(ok),raw_sha=rc.sha(src),check_fps=True),indent=2))
if __name__=='__main__':
    inbox=Path(sys.argv[1]);wanted=sys.argv[2:]
    pending=set(wanted)
    for _ in range(720):
        for t in wanted:
            if t not in pending:continue
            if not (inbox/(t+'.npz')).is_file():continue
            print(time.ctime(),'evaluating',t,flush=True)
            work(t,inbox/(t+'.npz'))
            pending.remove(t)
        if not pending: break
        time.sleep(10)
    if pending:raise RuntimeError(sorted(pending))
