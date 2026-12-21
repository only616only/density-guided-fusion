"""Apply the connected-patch filter to one registered scene. No GPU or GT is used."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(var,'1')
import csv,json,sys,argparse
from pathlib import Path
from collections import deque
import numpy as np
from scipy.spatial import cKDTree
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from fpsample import fps_sampling
import consensus_guided_fusion as fu
import coverage_filter as cf
from coverage_filter import _extend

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
    if not len(pts):return np.empty(0)
    a=(pts-center)/scale
    r=np.concatenate([g1.score_samples(p)-g0.score_samples(p) for p in np.array_split(a,max(1,(len(a)+4095)//4096))])
    assert np.isfinite(r).all()
    return r
def summarize_source(key,obs,qs,f):
    h=np.linalg.norm(np.ptp(np.vstack([obs,qs[0]]),axis=0))/128
    core,extra=cf.select_points(obs,qs[0],f)
    return h,core,extra

def assemble(scene,obs,reg,qs,f):
    with threadpool_limits(limits=1):
        h,core,extra=summarize_source(None,obs,qs,f)
        cfg=fu.FusionConfig()
        trees=[cKDTree(q) for q in qs]
        unique=[np.unique(q,axis=0) for q in qs]
        samples=[u[np.random.default_rng(42+j).choice(len(u),4096,replace=False)] for j,u in enumerate(unique)]
        with np.load(scene/'spatial_models.npz') as src:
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
        return z

def pool(z):
    tag=['s43','s44','s45']
    for j,t in enumerate(tag,1):
        assert j not in z[t+'_refs'] and len(z[t+'_refs'])==3
    pack=lambda nm:np.concatenate([z[t+'_'+nm] for t in tag])
    return dict(points=pack('pts'),ratio=pack('ratio'),c=pack('c'),s=pack('mean'),
                other=np.sort(pack('z'),axis=1),dist=np.sort(pack('d'),axis=1),
                index=pack('idx'),role=np.repeat([43,44,45],[len(z[t+'_idx']) for t in tag]))
def redundant(obs,b,h,budget):
    # Check all affected sites, including the input. Protect existing sparse regions.
    xyz=np.vstack([b,obs])
    tree=cKDTree(xyz)
    near=tree.query_ball_point(b,1.5*h)
    count=tree.query_ball_point(xyz,1.5*h,return_length=True)-1
    order=np.argsort(-count[:len(b)],kind='stable')
    removed=np.zeros(len(b),bool)
    ids=[]
    for j in order:
        if len(ids)>=budget:break
        if count[j]<6:continue
        row=np.asarray(near[j])
        row=row[row!=j]
        row=row[(row>=len(b))|(~removed[np.minimum(row,len(b)-1)])]
        if (count[row]<4).any():continue
        # The site has to lie inside a dense neighbourhood rather than on its rim.
        if np.linalg.norm(xyz[row].mean(axis=0)-b[j])>.5*h:continue
        ids.append(j)
        count[row]-=1
        removed[j]=True
    return np.asarray(ids,dtype=np.intp)

def anchored(x,base,rank,h,budget):
    if not len(x) or not budget:return np.empty(0,dtype=np.intp)
    cs=cKDTree(x).query_ball_point(x,1.5*h)
    links=cKDTree(base).query_ball_point(x,1.5*h,return_length=True)
    # Explore connected sites from the retained surface in order of local support.
    import heapq
    pending=[(-rank[i],int(i)) for i in np.flatnonzero(links)]
    heapq.heapify(pending)
    live=np.zeros(len(x),bool)
    n=0
    while pending and n<budget:
        _,j=heapq.heappop(pending)
        if live[j] or links[j]+len(cs[j])-1<3:continue
        live[j]=True
        n+=1
        for k in cs[j]:
            if not live[k]:heapq.heappush(pending,(-rank[k],k))
    # Iteratively remove isolated points and check that all patches still attach.
    degree=np.array([links[j]+np.sum(live[r])-1 for j,r in enumerate(cs)])
    queue=deque(np.flatnonzero(live&(degree<3)))
    while queue:
        j=queue.popleft()
        if not live[j]:continue
        live[j]=False
        for k in cs[j]:
            if live[k]:
                degree[k]-=1
                if degree[k]<3:queue.append(k)
    attached=live&(links>0)
    queue=deque(np.flatnonzero(attached))
    while queue:
        j=queue.popleft()
        for k in cs[j]:
            if live[k] and not attached[k]:
                attached[k]=True
                queue.append(k)
    return np.flatnonzero(attached)

def select(z):
    obs=z['obs'];q=z['q']
    main=np.flatnonzero(z['core']|z['extra'])
    b=q[main]; h=float(z['h']); full=np.vstack((obs,b))
    p=pool(z); c=p['c']; r=p['ratio']
    # The source cloud is the first of the three held-out references for each alternate.
    source_dist=np.concatenate([z[f's{s}_d'][:,0] for s in (43,44,45)])
    qualified=(source_dist>h)&(p['dist'][:,1]<=h)&(p['other'][:,1]<=2)&(c>0)&(r+.25*np.log(np.maximum(c,1e-12))>0)
    qualified &= cKDTree(obs).query(p['points'],distance_upper_bound=2*h)[0]>=2*h
    added=np.flatnonzero(_extend(full,p['points'],np.zeros(len(c),bool),qualified,c,.8*h))
    # Limit the exchange to the size of the original secondary set.
    elim=redundant(obs,b,h,int(z['extra'].sum()))
    retain=np.ones(len(b),bool)
    retain[elim]=False
    take=added[anchored(p['points'][added],b[retain],c[added],h,len(elim))]
    retain[elim[len(take):]]=True
    preserved=b[retain]
    pts=np.vstack((preserved,p['points'][take]))
    assert len(pts)==len(b)
    if len(take):
        deg=cKDTree(pts).query_ball_point(p['points'][take],1.5*h,return_length=True)-1
        assert np.min(deg)>=3
    roles=np.r_[np.full(len(preserved),42),p['role'][take]]
    indices=np.r_[main[retain],p['index'][take]]
    return pts,roles,indices


def run(folder,scan,destination):
    if destination.exists():
        raise FileExistsError('Choose an unused output path')
    roles=['source','43','44','45']
    if (folder/'source.npz').exists():
        paths=[folder/'source.npz']+[folder/('ref_'+s+'.npz') for s in roles[1:]]
    else:paths=[folder/('registration_'+s)/'aligned.npz' for s in roles]
    obs=fu.read_scan(scan)
    qs=[]
    for path in paths:
        with np.load(path) as a:
            if not qs:reg=a['source_pcd_xyz']
            np.testing.assert_allclose(reg,a['source_pcd_xyz'],rtol=0,atol=1e-6)
            qs.append(fu.xyz(a['target_pcd_xyz'],path))
    if len(obs)!=len(reg) or cKDTree(obs).query(reg)[0].max()>1e-6 or cKDTree(reg).query(obs)[0].max()>1e-6:
        raise ValueError("The scan and registrations do not agree")
    if len({fu.sha256(p) for p in paths})!=4:
        raise ValueError("Duplicate registration files")
    ratio=fu.baseline_density(folder,qs[0],qs[1:])
    f=fu.select_candidates(obs,qs[0],qs[1:],ratio,fu.FusionConfig())
    z=assemble(folder,obs,reg,qs,f)
    points,labels,origin=select(z)
    for j,q in enumerate(qs):
        ok=labels==42+j
        np.testing.assert_array_equal(q[origin[ok]],points[ok])
    cloud=np.vstack((obs,points))
    if len(cloud)<16384:raise ValueError("Fewer than 16384 input and selected points")
    ids=fps_sampling(np.ascontiguousarray(cloud,dtype=np.float32),16384,start_idx=0)
    if len(np.unique(ids))!=16384:raise ValueError("Degenerate output")
    ev=cloud[ids]
    err=cKDTree(ev).query(obs)[0]
    colors=np.empty((len(cloud),3))
    colors[:len(obs)]=np.array([31.,134.,202.])/255.
    colors[len(obs):]=np.array([233.,132.,45.])/255.
    report=dict(observed=len(obs),added=len(points),from_other_candidates=int((labels!=42).sum()),
            eval_count=len(ids),observed_fps=int((ids<len(obs)).sum()),UCD_x10000=float((err**2).mean()*1e4),
            UHD_x100=float(err.max()*100),input_sha256=fu.sha256(scan),sources={s:fu.sha256(p) for s,p in zip(roles,paths)})
    destination.mkdir(parents=True,exist_ok=False)
    fu.write_cloud(destination/'native.ply',cloud,colors)
    fu.write_cloud(destination/'eval16384.ply',ev,colors[ids])
    np.testing.assert_array_equal(fu.read_scan(destination/'eval16384.ply'),ev)
    np.savez_compressed(destination/'origin.npz',added_roles=labels,added_source_indices=origin,mixed_indices=ids)
    (destination/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registered',type=Path,help='Scene with four registrations, spatial_models.npz and original gate_fields.npz')
    parser.add_argument('scan',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.registered,args.scan,args.output)
