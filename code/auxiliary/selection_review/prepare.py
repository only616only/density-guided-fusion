"""Prepare frozen baseline and leave-one-hypothesis-out pools. No GT is read here."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os, sys, time, json, hashlib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import consensus_guided_fusion as fu
import coverage_filter as cf
OUT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get("CLOUD_ROOT",OUT.parents[1]))
X=Path(os.environ.get("CLOUD_ARCHIVES", Path.cwd())).expanduser().resolve()
TMP=Path(os.environ.get("CLOUD_WORK",ROOT/"tmp/pdfs/无卡复核_20261214"))
CACHE=TMP/"cache"
CACHE.mkdir(exist_ok=True,parents=True)
def read(p):
    return json.loads(p.read_text())
PROJECT_ROOT=Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())).expanduser().resolve()
def relative_archive_parent(value):
    path=Path(value)
    if path.is_absolute():
        try:
            path=path.relative_to(PROJECT_ROOT)
        except ValueError:
            path=Path(*path.parts[-5:])
    return X/'archives'/path.parent
ROUTES={r['scene_id']:relative_archive_parent(r['output_path_original'])
        for r in read(X/'metrics_exact.json')['records'] if r['method']=='Ours'}
KEYS=sorted((p.name for p in (X/'verified').iterdir() if p.is_dir() and p.name!='synthetic_ogre'),
    key=lambda k:(k.split('_')[1] not in ('max-planck','teapot','horse'),not k.startswith('synthetic'),k))
KEYS.append('synthetic_ogre')
ROUTES['ogre']=TMP/'ogre'
ROLES=['source','43','44','45']
def read_scene(key):
    name=key.split('_',1)[1]
    paths=[ROUTES[name]/('registration_'+s)/'aligned.npz' for s in ROLES]
    ver=X/'verified'/key
    r=read(ROOT/'output/consensus_ablation_20261211/ogre_report.json')['fusion'] if key=='synthetic_ogre' else read(ver/'report.json')
    if key=='synthetic_ogre':
        paths=[ROUTES[name]/x for x in ('source.npz','ref_43.npz','ref_44.npz','ref_45.npz')]
    for role,path in zip(ROLES,paths):
        assert fu.sha256(path)==r['aligned_sha256'][role]
    assert fu.sha256(ROUTES[name]/'spatial_models.npz')==r['baseline_gmm_sha256']
    scan=X/'archives/data/upload'/('plyobj' if key.startswith('synthetic_') else 'redwood')/'indata'/(name+'.ply')
    if key=='synthetic_ogre':scan=ROUTES[name]/'ogre.ply'
    assert fu.sha256(scan)==r['raw_scan_sha256']
    obs=fu.read_scan(scan)
    with np.load(paths[0]) as a:
        reg=a['source_pcd_xyz']
    assert len(obs)==len(reg) and cKDTree(obs).query(reg)[0].max()<1e-6
    clouds=[]
    for path in paths:
        with np.load(path) as a:
            np.testing.assert_allclose(a['source_pcd_xyz'],reg,atol=1e-6,rtol=0)
            clouds.append(a['target_pcd_xyz'])
    if key=='synthetic_ogre':
        ratio=fu.baseline_density(ROUTES[name],clouds[0],clouds[1:])
        f=fu.select_candidates(obs,clouds[0],clouds[1:],ratio,fu.FusionConfig())
        summary=read(ROOT/'output/consensus_tuning_20261211/ogre_tuned/summary.json')
        assert hashlib.sha256(np.packbits(f['accepted_mask']).tobytes()).hexdigest()==summary['default']['mask_sha256']
        np.savez(CACHE/'Ogre_default_fields.npz',**f)
        return obs,reg,clouds,f
    f=dict(np.load(ver/'gate_fields.npz'))
    native=fu.read_scan(ver/'native.ply')
    np.testing.assert_array_equal(np.vstack((obs,clouds[0][f['accepted_mask']])),native)
    return obs,reg,clouds,f
def refit_sample(samples,reg):
    center=(samples[0].min(0)+samples[0].max(0))/2
    scale=float(np.linalg.norm(np.ptp(samples[0],axis=0)))
    x=(reg-center)/scale
    y=(np.concatenate(samples)-center)/scale
    spacing=float(np.median(cKDTree(x).query(x,k=9)[0][:,-1]/np.sqrt(8)))
    _,idx=np.unique(np.floor(x/spacing).astype(np.int64),axis=0,return_index=True)
    if len(idx)>8192:idx=idx[np.random.default_rng(42).choice(len(idx),8192,replace=False)]
    def fit(v):
        g=GaussianMixture(n_components=64,covariance_type='full',random_state=42,
                           n_init=1,max_iter=150,reg_covar=(spacing*.5)**2).fit(v)
        if not g.converged_:raise RuntimeError("A density fit did not converge")
        return g
    return center,scale,fit(x[idx]),fit(y)
def density(pts,model):
    center,scale,g0,g1=model
    a=(pts-center)/scale
    r=np.concatenate([g1.score_samples(p)-g0.score_samples(p) for p in np.array_split(a,max(1,(len(a)+4095)//4096))])
    assert np.isfinite(r).all()
    return r
def summarize_source(key,obs,qs,f):
    h=np.linalg.norm(np.ptp(np.vstack([obs,qs[0]]),axis=0))/128
    core,extra=cf.select_points(obs,qs[0],f)
    return h,core,extra
def prepare(key):
    start=time.time()
    dest=CACHE/(key+'.npz')
    if dest.exists():return
    with threadpool_limits(limits=1):
        obs,reg,qs,f=read_scene(key)
        h,core,extra=summarize_source(key,obs,qs,f)
        cfg=fu.FusionConfig()
        trees=[cKDTree(q) for q in qs]
        unique=[np.unique(q,axis=0) for q in qs]
        samples=[u[np.random.default_rng(42+j).choice(len(u),4096,replace=False)] for j,u in enumerate(unique)]
        with np.load(ROUTES[key.split('_',1)[1]]/'spatial_models.npz') as src:
            np.testing.assert_array_equal(np.concatenate(samples[1:]),src['reference_samples'])
        # All alternate points must be far enough from the primary strong set and scan.
        existing=cKDTree(np.vstack([obs,qs[0][core]]))
        z={'obs':obs,'q':qs[0],'h':h,'core':core,'extra':extra,'default':f['accepted_mask'],
           'density':f['density_log_advantage']>0,'admissible':(f['density_log_advantage']>0)&~f['observation_mask']}
        for j in [1,2,3]:
            same=[a for a in range(4) if a!=j]
            assert len(same)==3 and j not in same
            q=qs[j]
            ho=fu.surface_spacing(q,16)
            res=float(np.median(trees[j].query(obs)[0]))
            mask=fu.adaptive_observation_mask(obs,trees[j],ho,res,cfg)['observation_mask']
            pool=np.flatnonzero(~mask & (existing.query(q,distance_upper_bound=.75*h)[0]>=.75*h))
            sigma=np.hypot(ho[pool],res)
            d=np.column_stack([trees[a].query(q[pool])[0] for a in same])
            rel=d/sigma[:,None]
            s=np.exp(-.5*rel**2)
            mean=s.mean(1)
            consensus=np.maximum(0,mean-s.std(1))
            model=refit_sample([samples[a] for a in same],reg)
            r=density(q[pool],model)
            use=(r>0)&(rel.min(axis=1)<=2.)
            tag='s'+str(42+j)
            z.update({tag+'_idx':pool[use],tag+'_pts':q[pool[use]],tag+'_mean':mean[use],tag+'_d':d[use],
                      tag+'_z':rel[use],tag+'_c':consensus[use],tag+'_ratio':r[use],
                      tag+'_models':np.array([model[2].n_iter_,model[3].n_iter_]),tag+'_refs':np.array(same)})
        tmp=dest.with_suffix('.new.npz')
        np.savez(tmp,**z)
        tmp.replace(dest)
        print('PREPARED',key,'primary',int(core.sum()+extra.sum()),'proposals',*[len(z[f's{j}_idx']) for j in (43,44,45)],
              'seconds',round(time.time()-start,1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS','3'))) as pool:
        list(pool.map(prepare,sys.argv[1:] or KEYS))
