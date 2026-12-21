"""Local registered-candidate adapter. Inputs are a raw scan and four registered clouds.
Dec14 default dual-GMM/consensus and patch selection, Dec15 extension pool.
Uses no complete reference, labels or scene-dependent rules.
"""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse, json, hashlib, time, tempfile
from collections import deque
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import scipy, sklearn
from scipy.spatial import cKDTree
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

REFERENCE_SEEDS = (43, 44, 45)


@dataclass(frozen=True)
class FusionConfig:
    alpha: float = 1.0
    beta: float = 1.0
    k_min: int = 4
    k_max: int = 64
    observation_neighbors: int = 8
    surface_neighbors: int = 16
    consensus_lambda: float = 1.0
    gamma: float = 0.25
    tau: float = 0.0
    log_floor: float = 1e-12

    def __post_init__(self):
        for k in (self.k_min, self.k_max, self.observation_neighbors, self.surface_neighbors):
            if type(k) is not int or k < 1:
                raise ValueError("Neighborhood sizes must be positive integers")
        if self.k_min > self.k_max:
            raise ValueError("k_min must be <= k_max")
        for weight in (self.alpha, self.beta, self.consensus_lambda, self.gamma):
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("Weights must be finite and nonnegative")
        if not np.isfinite(self.tau) or not 0 < self.log_floor < 1:
            raise ValueError("Require finite tau and 0 < log_floor < 1")


def xyz(points, name):
    points = np.ascontiguousarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{name} must be a nonempty finite N x 3 array")
    return points


def surface_spacing(points, neighbors):
    """Estimate area-equivalent spacing using distinct neighboring surface sites."""
    sites, inverse = np.unique(points, axis=0, return_inverse=True)
    count = min(neighbors, len(sites) - 1)
    if count < 1:
        raise ValueError("The local surface scale requires two distinct sampling sites")
    distance = cKDTree(sites).query(sites, k=[count + 1], workers=4)[0][:, 0]
    return (distance / np.sqrt(count))[inverse.reshape(-1)]


def adaptive_observation_mask(observation, candidate_tree, generated_spacing, residual, config):
    """2.1. Union of radius-constrained, variable-k observation-to-candidate neighbors."""
    h = surface_spacing(observation, config.observation_neighbors)
    radius = config.alpha * h + config.beta * residual
    nearest = candidate_tree.query(observation, workers=4)[1]
    # For m unique neighboring sites in a disk of radius D_m, h_g = D_m / sqrt(m).
    rho = 1.0 / (np.pi * generated_spacing[nearest] ** 2)
    expected = np.pi * radius**2 * rho
    k = np.minimum(np.clip(np.ceil(expected), config.k_min, config.k_max), candidate_tree.n).astype(np.intp)
    mask = np.zeros(candidate_tree.n, dtype=bool)
    ranks = np.arange(1, int(k.max()) + 1)
    for start in range(0, len(observation), 2048):
        block = slice(start, start + 2048)
        distances, indices = candidate_tree.query(observation[block], k=ranks, workers=4)
        valid = (ranks <= k[block, None]) & (distances <= radius[block, None])
        mask[indices[valid]] = True
    return dict(observation_mask=mask, observation_local_spacing=h, observation_radius=radius,
                generated_area_density=rho, adaptive_neighbor_count=k)


def geometric_consensus(candidates, references, generated_spacing, residual, config):
    """2.2. Query each complete registered reference independently in native length units."""
    sigma_q = np.hypot(generated_spacing, residual)
    distances = np.column_stack([cKDTree(ref).query(candidates, workers=4)[0] for ref in references])
    support = np.exp(-0.5 * (distances / sigma_q[:, None]) ** 2)
    mean = support.mean(axis=1)
    dispersion = support.std(axis=1, ddof=0)
    consensus = np.maximum(0, mean - config.consensus_lambda * dispersion)
    return dict(sigma_q=sigma_q, reference_distances=distances, reference_support=support,
                mean_support=mean, support_std=dispersion, consensus=consensus)


def density_gate(observation_mask, density_advantage, consensus, config):
    """2.3. Strict threshold. Zero support has log probability -infinity for gamma > 0."""
    score = density_advantage.copy()
    if config.gamma > 0:
        score += config.gamma * np.log(np.maximum(consensus, config.log_floor))
        score[consensus == 0] = -np.inf
    accepted = ~observation_mask & (score > config.tau)
    return score, accepted


def select_candidates(observation, candidates, references, density_advantage, config, residual=None):
    observation = xyz(observation, "observation")
    candidates = xyz(candidates, "candidates")
    references = [xyz(cloud, f"reference {seed}") for seed, cloud in zip(REFERENCE_SEEDS, references, strict=True)]
    density_advantage = np.asarray(density_advantage, dtype=np.float64)
    if density_advantage.shape != (len(candidates),) or not np.isfinite(density_advantage).all():
        raise ValueError("Each candidate requires a finite log-density difference")
    tree = cKDTree(candidates)
    if residual is None:
        residual = float(np.median(tree.query(observation, workers=4)[0]))
    if not np.isfinite(residual) or residual < 0:
        raise ValueError("Registration residual must be finite and nonnegative")
    spacing = surface_spacing(candidates, config.surface_neighbors)
    fields = adaptive_observation_mask(observation, tree, spacing, residual, config)
    fields.update(geometric_consensus(candidates, references, spacing, residual, config))
    score, accepted = density_gate(fields["observation_mask"], density_advantage, fields["consensus"], config)
    fields.update(epsilon_reg=residual, generated_local_spacing=spacing, density_log_advantage=density_advantage,
                  consensus_density_score=score, accepted_mask=accepted)
    return fields

def _extend(observation, candidates, selected, eligible, weight, radius):
    keep = selected.copy()
    occupied = np.vstack((observation, candidates[keep]))
    ids = np.flatnonzero(eligible & ~keep)
    if not ids.size:
        return keep
    distance = cKDTree(occupied).query(candidates[ids], distance_upper_bound=radius)[0]
    ids = ids[distance >= radius]
    if not ids.size:
        return keep
    ids = ids[np.argsort(-weight[ids], kind="stable")]
    points = candidates[ids]
    tree = cKDTree(points)
    excluded = np.zeros(len(points), dtype=bool)
    for i, index in enumerate(ids):
        if not excluded[i]:
            keep[index] = True
            excluded[tree.query_ball_point(points[i], radius)] = True
    return keep


def select_points(observation, candidates, fields):
    """Return (strong, supplemental) as disjoint masks. Keep the full input scan."""
    obs = np.ascontiguousarray(observation, dtype=np.float64)
    q = np.ascontiguousarray(candidates, dtype=np.float64)
    for x in (obs, q):
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite nonempty point arrays with three columns")
    log_ratio = fields["density_log_advantage"]
    mask = fields["observation_mask"]
    c = fields["consensus"]
    mean_support = fields["mean_support"]
    sigma = fields["sigma_q"]
    distance = fields["reference_distances"]
    if (any(x.shape != (len(q),) for x in (mask, log_ratio, c, mean_support, sigma))
            or distance.shape != (len(q), 3) or mask.dtype != np.bool_
            or not np.all(sigma > 0) or not np.isfinite(distance).all()):
        raise ValueError("Incompatible frozen fields")
    h = np.linalg.norm(np.ptp(np.vstack((obs, q)), axis=0)) / np.sqrt(16384)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Degenerate bounding box")
    pool = (log_ratio > 0) & ~mask
    core = pool & (c > 0) & (log_ratio + .25 * np.log(np.maximum(c, 1e-12)) > 0)
    if not np.array_equal(core, fields["accepted_mask"]):
        raise ValueError("Use source-aligned fields from the default consensus filter")
    extra = pool & ~core & (distance.min(axis=1) / sigma <= 2.0)
    strong = _extend(obs, q, np.zeros(len(q), dtype=bool), core, c, .8 * h)
    final = _extend(obs, q, strong, extra, mean_support, h)
    return strong, final & ~strong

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
    core,extra=select_points(obs,qs[0],f)
    return h,core,extra

def assemble(reference_samples,obs,reg,qs,f):
    with threadpool_limits(limits=1):
        h,core,extra=summarize_source(None,obs,qs,f)
        cfg=FusionConfig()
        trees=[cKDTree(q) for q in qs]
        unique=[np.unique(q,axis=0) for q in qs]
        samples=[u[np.random.default_rng(42+j).choice(len(u),4096,replace=False)] for j,u in enumerate(unique)]
        np.testing.assert_array_equal(np.concatenate(samples[1:]),reference_samples)
        # All alternate points must be far enough from the primary strong set and scan.
        existing=cKDTree(np.vstack([obs,qs[0][core]]))
        z={'obs':obs,'q':qs[0],'h':h,'core':core,'extra':extra,'default':f['accepted_mask'],
           'density':f['density_log_advantage']>0,'admissible':(f['density_log_advantage']>0)&~f['observation_mask']}
        for j in [1,2,3]:
            same=[a for a in range(4) if a!=j]
            assert len(same)==3 and j not in same
            q=qs[j]
            ho=surface_spacing(q,16)
            res=float(np.median(trees[j].query(obs)[0]))
            mask=adaptive_observation_mask(obs,trees[j],ho,res,cfg)['observation_mask']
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

def extension_pool(z):
    """Reuse only masked-outside, positive-density proposals from the held-out fits."""
    h = float(z['h'])
    batches = []
    for role in (43, 44, 45):
        tag = f's{role}_'
        ratio, consensus = z[tag+'ratio'], z[tag+'c']
        dd = z[tag+'d'] / h
        ds = np.sort(dd, axis=1)
        accept = (consensus > 0) & (ratio + .25*np.log(np.maximum(consensus, 1e-12)) > 0)
        accept &= (ds[:, 1] < 1.4) & (dd[:, 0] > .76)
        rank = consensus + np.exp(-.6*np.square(ds[:, 0]) - .35*np.square(ds[:, 1]))
        batches.append((np.full(accept.sum(), role), z[tag+'idx'][accept], rank[accept]))
    return tuple(np.concatenate(v) for v in zip(*batches))


def gather(qs, roles, indices):
    pts = np.empty((len(roles), 3))
    assert np.isin(roles, [42, 43, 44, 45]).all()
    for r, q in enumerate(qs, 42):
        choose = roles == r
        pts[choose] = q[indices[choose]]
    return pts


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def load_scan(path):
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as a:return xyz(a['obs'],'raw scan')
    if path.suffix.lower()=='.npy':
        return xyz(np.load(path,allow_pickle=False),'raw scan')
    if path.suffix.lower()!='.ply':
        raise ValueError("Use .npy, .npz with obs, or the original .ply")
    with path.open('rb') as stream:
        hdr=[]
        for line in stream:
            hdr.append(line.decode('ascii').strip())
            if hdr[-1]=='end_header':break
        if not hdr or hdr[-1]!='end_header':raise ValueError('Invalid PLY')
        start=next(i for i,v in enumerate(hdr) if v.startswith('element vertex '))
        n=int(hdr[start].split()[-1])
        types={'double':'f8','float':'f4','uchar':'u1','uint8':'u1','float32':'f4','float64':'f8','int':'i4','short':'i2','ushort':'u2'}
        props=[]
        for line in hdr[start+1:]:
            if not line.startswith('property '):break
            _,typ,field=line.split()
            props.append((field,typ))
        names=[p[0] for p in props]
        if 'format ascii 1.0' in hdr:
            values=np.loadtxt(stream,dtype='f8',usecols=tuple(names.index(k)for k in 'xyz'),max_rows=n,ndmin=2)
        elif 'format binary_little_endian 1.0' in hdr:
            values=np.fromfile(stream,dtype=[(k,'<'+types[t])for k,t in props],count=n)
            values=np.column_stack([values[k]for k in 'xyz'])
        else:raise ValueError("Only ASCII or little-endian binary PLY is supported")
        if len(values)!=n:raise ValueError('Incomplete PLY')
        return xyz(values,'raw scan')


def load_inputs(scan_path,cloud_path,reg_path=None):
    obs=load_scan(scan_path)
    src=[];qs=[]
    reg_source="raw_scan"
    if cloud_path.is_dir():
        for role in ['source','43','44','45']:
            f=cloud_path/f'registration_{role}'/'aligned.npz'
            with np.load(f,allow_pickle=False) as a:
                qs.append(xyz(a['target_pcd_xyz'],f))
                src.append(xyz(a['source_pcd_xyz'],f))
        reg_source="registration_source/aligned.npz"
    else:
        with np.load(cloud_path,allow_pickle=False)as a:
            qs=[xyz(a[str(i)],str(i)) for i in range(42,46)]
            if 'source_pcd_xyz' in a:
                src.append(xyz(a['source_pcd_xyz'],'source_pcd_xyz'))
                reg_source="source_pcd_xyz"
            elif 'obs' in a:
                src.append(xyz(a['obs'],'registration_source observation'))
                reg_source="bundle.obs"
    if reg_path:
        src.insert(0,xyz(np.load(reg_path,allow_pickle=False),'registered observation'))
        reg_source="--reg"
    if len({digest(q)for q in qs})!=4:
        raise ValueError('Repeated candidate coordinates')
    for q in qs:
        if len(q)!=163840:raise ValueError(f'Expected 163840 rows per registered candidate, got {len(q)}')
    if not src:src=[obs]
    for reg in src:
        np.testing.assert_allclose(reg,src[0],rtol=0.,atol=1.e-6)
        if reg.shape!=obs.shape:raise ValueError("Registered observation count differs from scan")
        if not np.allclose(reg,obs,rtol=0.,atol=1.e-6):
            d,j=cKDTree(reg).query(obs)
            if d.max()>1.e-6 or len(np.unique(j))!=len(j):raise ValueError('Inconsistent scan and registration')
    return obs,src[0],qs,reg_source


def build(obs,reg,qs,archived=None):
    with threadpool_limits(limits=1):
        samples=[]
        for i,q in enumerate(qs[1:],43):
            u=np.unique(q,axis=0)
            if len(u)<4096:raise ValueError(f'Not enough distinct points for seed {i}')
            samples.append(u[np.random.default_rng(i).choice(len(u),4096,replace=False)])
        ensemble=np.concatenate(samples)
        if archived is None:
            model=refit_sample(samples,reg)
            # The official 163840-point source uses 40 contiguous 4096-point chunks.
            ratio=density(qs[0],model)
            primary_fit=[int(g.n_iter_)for g in model[2:]]
        else:
            # Diagnostic only. Use a verified original fit for this exact scan/registration only.
            with np.load(archived/'spatial_models.npz',allow_pickle=False) as m:
                np.testing.assert_array_equal(ensemble,m['reference_samples'])
                arrays=dict(m)
            with np.load(archived/'gate_fields.npz',allow_pickle=False)as z:
                ratio=z['ratio']
                np.testing.assert_array_equal(z['mask'],ratio>0)
            from scipy.special import logsumexp
            def score(q,pre):
                ll=[]
                for wt,mu,ch in zip(arrays[pre+'_weights_'],arrays[pre+'_means_'],arrays[pre+'_precisions_cholesky_'],strict=True):
                    a=q@ch-mu@ch
                    ll.append(np.log(wt)+np.log(np.diag(ch)).sum()-1.5*np.log(2*np.pi)-.5*np.square(a).sum(axis=1))
                return logsumexp(np.column_stack(ll),axis=1)
            q=(qs[0]-arrays['center'])/arrays['scale']
            for i in range(0,len(q),4096):
                t=q[i:i+4096]
                np.testing.assert_allclose(score(t,'shape')-score(t,'observed'),ratio[i:i+4096],atol=1.e-7,rtol=1.e-9)
            primary_fit='archived'
        f=select_candidates(obs,qs[0],qs[1:],ratio,FusionConfig())
        z=assemble(ensemble,obs,reg,qs,f)
        pts,roles,idx=select(z)
        pl_roles,pl_idx,pl_rank=extension_pool(z)
        np.testing.assert_array_equal(gather(qs,roles,idx),pts)
        result={str(i):v for i,v in enumerate(qs,42)}
        result.update(obs=obs,h=z['h'],base_roles=roles,base_ids=idx,pool_roles=pl_roles,pool_indices=pl_idx,pool_rank=pl_rank)
        meta=dict(primary_fit=primary_fit,others_fit=[z[f's{i}_models'].tolist()for i in range(43,46)],
                  masked=int(f['observation_mask'].sum()),accepted=int(f['accepted_mask'].sum()),
                  positive_density=int((ratio>0).sum()),base_n=len(idx),base_cross=int((roles!=42).sum()),
                  pool_n=len(pl_rank),h=float(z['h']),raw_obs_n=len(obs),reg_xyz_sha256=digest(reg),
                  xyz_sha256={k:digest(v)for k,v in result.items()})
        return result,meta


def main():
    t=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan',type=Path,help='Frozen .npz with obs, observation .npy or original ASCII/little-endian .ply')
    p.add_argument('clouds',type=Path,help='NPZ with 42,43,44,45 and optional source_pcd_xyz or obs, or directory containing registration_{source,43,44,45}/aligned.npz')
    p.add_argument('output',type=Path,help='New .npz path for code/rebuild.py')
    p.add_argument('--reg',type=Path,help='Optional .npy of registration_source source_pcd_xyz for the GMM')
    p.add_argument('--archive-check',type=Path,help='Replay archived source GMM and ratio for diagnostic parity only')
    args=p.parse_args()
    sidecar=args.output.with_suffix('.json')
    if args.output.suffix.lower()!='.npz':p.error('Output must be an .npz')
    if args.output.exists() or sidecar.exists():raise FileExistsError('Choose a new output path')
    obs,reg,qs,reg_source=load_inputs(args.scan,args.clouds,args.reg)
    if reg_source=='raw_scan':print('No registered observation supplied. Fitting with original observation coordinates.',flush=True)
    res,meta=build(obs,reg,qs,args.archive_check)
    meta.update(reg_source=reg_source,seconds=time.monotonic()-t,numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        tmp=Path(scratch)/'result.npz'
        np.savez_compressed(tmp,**res)
        with np.load(tmp,allow_pickle=False)as data:
            assert set(data.files)==set(res)
            for k,v in res.items():np.testing.assert_array_equal(v,data[k])
        os.link(tmp,args.output)
    with sidecar.open('x',encoding='utf-8')as f:json.dump(meta,f,indent=2)
    print(json.dumps({k:v for k,v in meta.items() if k!='xyz_sha256'},indent=2))
    print('ADAPTER_COMPLETE',args.output,flush=True)

if __name__=='__main__':main()
