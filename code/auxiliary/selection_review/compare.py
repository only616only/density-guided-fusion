"""Separate ordinary mixed FPS, controlled split FPS and mask membership."""
import csv,json,sys,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
import consensus_guided_fusion as fu
from prepare import ROOT,X,CACHE,OUT,TMP,KEYS,read
from exact_fps import load_fps
from coverage_filter import _extend
fps=load_fps(TMP/'fps.so')
EVAL=16384
FIXED=5120
STATS=TMP/'comparisons'
STATS.mkdir(exist_ok=True)
def tuned(key,z):
    tune=ROOT/'output/consensus_tuning_20261211'
    name=key.split('_',1)[1]
    if key=='redwood_05452':
        return np.load(tune/'out_chair_tuned/best_output/gate_fields.npz')['accepted_mask']
    configs=read(tune/'best_configs.json')
    if key=='synthetic_ogre':
        configs[name]=read(tune/'ogre_tuned/best_config.json')
    if name not in configs:return z['default']
    f=dict(np.load(CACHE/'Ogre_default_fields.npz' if key=='synthetic_ogre' else X/'verified'/key/'gate_fields.npz'))
    cfg=fu.FusionConfig(**configs[name])
    mask=fu.adaptive_observation_mask(z['obs'],cKDTree(z['q']),f['generated_local_spacing'],float(f['epsilon_reg']),cfg)['observation_mask']
    c=np.maximum(0,f['mean_support']-cfg.consensus_lambda*f['support_std'])
    return fu.density_gate(mask,f['density_log_advantage'],c,cfg)[1]
def pool(z):
    tag=['s43','s44','s45']
    for j,t in enumerate(tag,1):
        assert j not in z[t+'_refs'] and len(z[t+'_refs'])==3
    pack=lambda nm:np.concatenate([z[t+'_'+nm] for t in tag])
    return dict(points=pack('pts'),ratio=pack('ratio'),c=pack('c'),s=pack('mean'),
                other=np.sort(pack('z'),axis=1),dist=np.sort(pack('d'),axis=1),
                index=pack('idx'),role=np.repeat([43,44,45],[len(z[t+'_idx']) for t in tag]))
def local_additions(bg,p,h,mode):
    c=p['c'];r=p['ratio'];d=p['other']
    if mode=='strict':
        permit=(d[:,1]<=2)&(c>0)&(r+.25*np.log(np.maximum(c,1e-12))>0)
        rank=c
    elif mode=='pair':
        permit=(d[:,0]<=2)&(r+.25*np.log(np.maximum(p['s'],1e-12))>0)
        rank=p['s']
    elif mode=='near':
        permit=(d[:,0]<=2)&(r+.25*np.log(np.maximum(p['s'],1e-12))>0)
        permit &= cKDTree(bg).query(p['points'],distance_upper_bound=3*h)[0]<=3*h
        rank=p['s']
    else:raise ValueError(mode)
    # Run deterministic spatial suppression. The query order is independent of reference GT.
    result=_extend(bg,p['points'],np.zeros(len(c),dtype=bool),permit,rank,h)
    return np.flatnonzero(result)
def methods(key,z):
    obs=z['obs']; q=z['q']; core=z['core']; extra=z['extra']; single=core|extra
    h=float(z['h'])
    b=q[single]

    variants={'paper':q[tuned(key,z)],'density':q[z['density']],'default':q[z['default']],
              'core':q[core],'single':b}
    p=pool(z)
    meta={}
    for mode in ('strict','pair','near'):
        ids=local_additions(np.vstack((obs,b)),p,h,mode)
        additions=p['points'][ids]
        assert np.all(p['ratio'][ids]>0)
        if len(ids):
            assert cKDTree(np.vstack((obs,b))).query(additions)[0].min()>=h-1e-10
        variants[mode]=np.vstack((b,additions))
        weak=np.vstack((q[extra],additions))
        n=extra.sum()
        # Reallocate only the single method's low-consensus budget. Keep primary core.
        select=fps(weak,int(n)).astype(np.intp)
        keep=np.zeros(len(q),dtype=bool)
        keep[core]=True
        keep[np.flatnonzero(extra)[select[select<n]]]=True
        take=np.sort(select[select>=n]-n)
        swapped=np.vstack((q[keep],additions[take]))
        assert len(swapped)==len(b)
        variants['swap_'+mode]=swapped
        meta[mode]=dict(new=len(ids),replaced=len(take),by_role=[int((p['role'][ids]==s).sum()) for s in (43,44,45)])
    for seed in (42,43,44):
        ids=np.random.default_rng(seed).choice(np.flatnonzero(z['admissible']),len(b),replace=False)
        variants['random'+str(seed)]=q[np.sort(ids)]
    return variants,meta
def ground(key,obs):
    gt=fu.read_scan(TMP/'gt'/(key+'.ply'))
    tree=cKDTree(gt); tol=.01*np.linalg.norm(np.ptp(gt,axis=0))
    sites=np.unique(obs,axis=0)
    spacing=fu.surface_spacing(sites,8)
    p95=float(np.quantile(tree.query(obs)[0],.95))
    d,j=cKDTree(sites).query(gt)
    margin=d-np.maximum(3*spacing[j],p95)
    missing=gt[margin>tol]; seam=gt[(margin>0)&(margin<=tol)]
    if key.startswith('synthetic'):
        src=ROOT/'output/consensus_ablation_20261211/missing_region.csv'
        historic=next(r for r in csv.DictReader(src.open()) if r['key']==key)
        assert len(missing)==int(historic['missing_points'])
    assert len(missing)>0 and len(seam)>0
    if key=='redwood_05452':assert len(missing)==6008
    return gt,tree,tol,p95,missing,seam,cKDTree(missing)
def score(obs,ev,added,reference):
    gt,tg,tol,p95,missing,seam,tm=reference
    tr=cKDTree(ev)
    scan=tr.query(obs)[0]
    miss=tr.query(missing)[0]/tol
    prec=tm.query(added)[0]/tol
    dist=tg.query(added)[0]/tol
    seam_error=tr.query(seam)[0]/tol
    c=float(np.mean(miss<=1)*100);p=float(np.mean(prec<=1)*100)
    return dict(UCD_x10000=float(1e4*np.mean(scan**2)),UHD_x100=float(1e2*scan.max()),
        coverage=c, inlier=float(100*np.mean(dist<=1)),missing_precision=p,missing_F=2*p*c/(p+c) if p+c else 0.,
        seam_p95=float(np.quantile(seam_error,.95)),missing_p95=float(np.quantile(miss,.95)),
        coverage05=float(100*np.mean(miss<=.5)),coverage2=float(100*np.mean(miss<=2)),
        outlier_gt2=float(100*np.mean(dist>2)),seam_hit=float(100*np.mean(seam_error<=1)))
def samples(obs,added,lock,protocol):
    if protocol=='mixed':
        cloud=np.vstack([obs,added]); idx=fps(cloud,EVAL)
        new=idx>=len(obs)
        return cloud[idx],new
    n=EVAL-len(lock)
    take=fps(added,n)
    return np.vstack([lock,added[take]]),np.arange(EVAL)>=len(lock)
def test(key):
    start=time.time()
    z=dict(np.load(CACHE/(key+'.npz')))
    obs=z['obs']
    options,meta=methods(key,z)
    # These quotas are fixed before reading any reference shape.
    assert min(map(len,options.values()))>=FIXED
    lock=obs[fps(obs,EVAL-FIXED)]
    quota=min(10240,min(map(len,options.values())))
    lock2=obs[fps(obs,EVAL-quota)]
    ref=ground(key,obs)
    pilot=ROOT/'output/筛选机制预实验_20261214/per_scene.csv'
    old={r['variant']:r for r in csv.DictReader(pilot.open(encoding='utf-8-sig')) if r['key']==key}
    mapping={'paper':'paper_tuned','single':'r80','core':'core80','default':'ours','density':'density_only',
             **{'random'+str(s):'sample80_'+str(s) for s in (42,43,44)}}
    if key=='synthetic_ogre':
        lookup=read(ROOT/'output/consensus_tuning_20261211/ogre_tuned/summary.json')
        mapping={'paper':'best','default':'default'}
        old={k:dict(accepted=v['accepted'],UCD_x10000=v['ucd'],UHD_x100=v['uhd'],
                    coverage_post=v['fps_covered']*100/lookup['missing_gt_points']) for k,v in lookup.items() if k in ('best','default')}
    store=[];store_dir=STATS/key;store_dir.mkdir(exist_ok=True)
    for name,cloud in options.items():
        if name in mapping:assert len(cloud)==int(old[mapping[name]]['accepted'])
        for protocol,locked in [('mixed',None),('fixed',lock),('paired',lock2)]:
            ev,new=samples(obs,cloud,locked,protocol)
            yes=int(new.sum())
            assert len(ev)==EVAL and 0<yes<EVAL
            if locked is not None:
                assert yes==EVAL-len(locked)
                np.testing.assert_array_equal(ev[~new],locked)
            row=dict(key=key,method=name,protocol=protocol,observed_fps=EVAL-yes,added_fps=yes,before_fps=len(cloud),
                     scan_to_gt_p95_pct=ref[3]/ref[2],missing_count=len(ref[4]),**score(obs,ev,ev[new],ref))
            if name in mapping and protocol=='mixed':
                a=old[mapping[name]]
                for cur,prev in [('UCD_x10000','UCD_x10000'),('UHD_x100','UHD_x100'),('observed_fps','observed_fps'),('coverage','coverage_post'),('inlier','inlier_post')]:
                    if a.get(prev):np.testing.assert_allclose(row[cur],float(a[prev]),rtol=1e-9,atol=1e-10)
            if protocol=='mixed' and name not in ('random42','random43','random44','density'):
                np.savez(store_dir/(name+'.npz'),ev=ev,is_new=new)
            store.append(row)
    (store_dir/'scores.json').write_text(json.dumps(store,indent=2))
    (store_dir/'selection.json').write_text(json.dumps(meta,indent=2))
    print(key,'validated',len(store),'rows',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(test,sys.argv[1:] or KEYS))
