"""Symmetric extension of a partial observation.

Inputs: observation, registered candidates (metric XYZ), existing native reconstruction.
No full reference or score tables. All distances below use h from the frozen input.
"""
from pathlib import Path
import argparse,sys,os,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.spatial import cKDTree as T
from sampling import fps
from surface import cap, dot
from continuity import move_samples,smooth
from rebuild import write

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def ply(p):
    header,data=p.read_bytes().split(b'end_header\n',1)
    if b'format binary_little_endian 1.0' not in header:raise ValueError('Use native output of rebuild.py')
    a=np.frombuffer(data,dtype=[('xyz','<f8',3),('rgb','u1',3)])['xyz'].copy()
    if not np.isfinite(a).all():raise ValueError('Non-finite coordinate')
    return a

def norms(x,k=18):
    q=x[T(x).query(x,k=k)[1]];dh=q-q.mean(1,keepdims=True)
    val,v=np.linalg.eigh(dh.transpose(0,2,1)@dh/k)
    return v[:,:,0], np.clip(1.-val[:,0]/(.25*val[:,1]).clip(min=1e-12),.05,1)

def flip(x,n,c):
    return x-2*(x@n-c)[:,None]*n

def linear(x,n,c,v,y,goal,w,prior=None):
    """IRLS update for two tangent components of the plane normal and an offset."""
    a=x@n-c
    A=-2*((x-n*c)*(v@n)[:,None]+a[:,None]*v)
    perp=np.linalg.qr(n[:,None],mode='complete')[0][:,1:]
    J=np.column_stack([A@perp,2*(v@n)])
    lhs=(J.T*w)@J;rhs=(J.T*w)@dot(goal-y,v)
    if prior is not None:
        n0,c0=prior
        reg=np.diag(np.array([25.,25.,1.])**2)
        lhs+=reg
        rhs+=reg@np.r_[(n0-n)@perp,c0-c]
    step=np.linalg.solve(lhs+1.e-10*np.eye(3),rhs)
    n=n+perp@step[:2];n/=np.linalg.norm(n)
    return n,c+step[2]

def symmetry_planes(q):
    """Refine all three principal axis initializations. Scores use clipped RMS."""
    x=q[fps(q,24000)];tr=T(x);nx,conf=norms(x)
    center=x.mean(0)
    modes=[]
    for n in np.linalg.eigh(np.cov(x.T))[1].T:
        c=n@center
        for sig in [4,3,2,1.5,1.25,1.25]:
            y=flip(x,n,c);d,j=tr.query(y)
            v=nx[j]
            agreement=abs(dot(v,flip(nx,n,0)))
            w=conf[j]*conf*agreement**2/(1.+(d/sig)**2)
            n,c=linear(x,n,c,v,y,x[j],w)
        d=tr.query(flip(x,n,c))[0]
        modes.append((n,c,np.sqrt(np.mean(np.minimum(d,4)**2))))
    modes.sort(key=lambda m:m[2])
    return modes

def refine_minority(o,t,n_obs,conf,n,c):
    """Only samples on the sparsely observed side can usefully query the dense side."""
    n0=n.copy();c0=c
    side=o@n-c
    use=side<-2.
    if use.sum()<24:return n,c
    x=o[use]
    leverage=np.clip((-side[use]-2.)/7.,0,1)**2
    for _ in range(10):
        y=flip(x,n,c);d,j=t.query(y)
        v=n_obs[j];e=dot(v,o[j]-y)
        w=leverage*conf[j]/np.sqrt(1+(e/.5)**2)/(1+(d/3)**2)
        n,c=linear(x,n,c,v,y,o[j],w,prior=(n0,c0))
    return n,c

def infer(o,qs,report):
    t=T(o);no,conf=norms(o)
    estimates=[];report['fits']=[]
    for i,q in enumerate(qs):
        modes=symmetry_planes(q)
        n,c,err=modes[0]
        if np.median(o@n-c)<0:n=-n;c=-c
        majority=float(np.mean(o@n>c))
        cost=float(np.sqrt(np.mean(np.minimum(T(q).query(o)[0],4)**2)))
        fair=bool(err<1.25 and err<modes[1][2]*.75 and majority>.8)
        row=dict(seed=i+42,plane=[*n,c],mirror_error=err,alternate_error=modes[1][2],majority=majority,scan_rms=cost,valid=fair)
        report['fits'].append(row)
        if not fair:continue
        n1,c1=refine_minority(o,t,no,conf,n,c)
        row.update(refined=[*n1,c1])
        if n1@n>=np.cos(np.deg2rad(12.)) and abs(c1-c)<4.:
            estimates.append((n1,c1,cost,n,c,row))
    if len(estimates)<3:return None,'no consistent one-sided evidence'
    normals=np.array([e[0] for e in estimates])
    if np.min(normals@normals.T)<np.cos(np.deg2rad(12.)):return None,'inconsistent planes'
    start=np.mean([e[3] for e in estimates],axis=0);start/=np.linalg.norm(start)
    minority=o@start<np.median([e[4] for e in estimates])-4.
    report['far_side_samples']=int(minority.sum())
    if minority.sum()<24:return None,'insufficient opposite samples'
    ranking=[]
    for n,c,cost,_,_,row in estimates:
        d=t.query(flip(o[minority],n,c))[0]
        err=float(np.sqrt(np.mean(np.minimum(d,3.)**2)))
        row.update(opposite_rms=err)
        ranking.append((cost+err,row['seed'],n,c))
    best=sorted(ranking)[:2]
    n=np.mean([e[2] for e in best],axis=0);n/=np.linalg.norm(n)
    c=np.mean([e[3] for e in best])
    report.update(plane=[*n,c],contributing_seeds=[e[1] for e in best])
    if np.median(t.query(flip(o[minority],n,c))[0])>2.:return None,'poor paired alignment'
    # Keep novel portions of the mirrored observation that fall near at least two
    # hypotheses. Sparse scan fragments do not make dense reflected sheets.
    mirror=flip(o,n,c)
    clear=t.query(mirror)[0]>1.05
    dense=t.query(o,k=[9])[0][:,0]<2.
    ids=np.flatnonzero(clear&dense&(o@n>c))
    distances=np.stack([T(q).query(mirror[ids],distance_upper_bound=7.)[0] for q in qs],axis=1)
    ids=ids[(distances<7.).sum(1)>=2]
    if len(ids)<.22*len(o):return None,'insufficient new sheet'
    return (mirror[ids],ids),'applied'

def combine(o,g,m):
    """Replace supported opposite patches, blending displacements at their edges."""
    tree=T(m);n,conf=norms(m,22)
    d,ii=tree.query(g,k=12)
    j=ii[:,0]
    offset=m[j]-g
    e=dot(offset,n[j]);u=np.linalg.norm(offset-e[:,None]*n[j],axis=1)
    far=T(o).query(g)[0]
    # Warp the surviving sheet into the mirror boundary with a regularized displacement field.
    anchor=(d[:,0]<6.)&(u<1.3)&(far>1.)
    trust=np.clip((6.-d[:,0])/1.5,0,1)*np.clip((1.6-u)/.8,0,1)*(.35+.65*conf[j])
    lock=np.clip((1.9-far)/.9,0,1)
    delta=cap(n[j]*e[:,None],5.)
    dist,nei=T(g).query(g,k=26)
    w=np.exp(-.5*(dist/1.2)**2)
    w/=w.sum(1,keepdims=True)
    field=trust[:,None]*delta
    for _ in range(10):
        average=(field[nei]*w[:,:,None]).sum(1)
        field=(trust[:,None]*delta+average)/(1.+trust[:,None]+2*lock[:,None]+.04)
    moved=g+field
    omit=anchor|(tree.query(moved)[0]<.56)
    keep=moved[~omit]
    # Uniformly resample local edges of each remaining surface. No new long bridges.
    pool=np.vstack([m,keep]);which=np.arange(len(pool))<len(m)
    d,ng=T(pool).query(pool,k=8)
    i,j=np.nonzero((ng>np.arange(len(pool))[:,None])&(d<1.60))
    l=ng[i,j]
    candidates=np.vstack([pool,(pool[i]+pool[l])*.5]);labels=np.r_[which,which[i]&which[l]]
    ok=T(o).query(candidates)[0]>.46
    candidates=candidates[ok];labels=labels[ok]
    selection=fps(candidates,32768)
    z=candidates[selection]
    for _ in range(3):z=move_samples(z)
    z=smooth(z,3)
    return z,labels[selection],int(omit.sum())

def work(data,old):
    h=float(data['h']);obs=data['obs']
    np.testing.assert_array_equal(old[:len(obs)],obs)
    assert len(old)==32768+len(obs)
    o=obs/h
    qs=[data[str(s)]/h for s in range(42,46)]
    report=dict(scale=h)
    proposal,why=infer(o,qs,report)
    report.update(status=why,triggered=bool(proposal))
    if proposal is None:
        return old,np.zeros(len(old),bool),np.empty(0,dtype=int),report
    m,ids=proposal
    gen,src,removed=combine(o,old[len(obs):]/h,m)
    report.update(proposed=len(m),displaced=removed,mirror_origin_count=int(src.sum()))
    return np.vstack([obs,gen*h]),np.r_[np.zeros(len(obs),bool),src],ids,report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('inputs',type=Path)
    parser.add_argument('prior',type=Path,help='native.ply of the same view')
    parser.add_argument('out',type=Path,help='new destination clouds directory')
    args=parser.parse_args()
    with np.load(args.inputs,allow_pickle=False) as a:data=dict(a)
    out=args.out/args.inputs.stem
    if out.exists():raise FileExistsError(out)
    old=ply(args.prior)
    native,src,ids,log=work(data,old)
    idx=fps(native,16384)
    obs=data['obs']
    assert len(native)==len(obs)+32768 and len(np.unique(native[idx],axis=0))==16384
    np.testing.assert_array_equal(native[:len(obs)],obs)
    out.mkdir(parents=True)
    write(out/'native.ply',native,np.arange(len(native))>=len(obs))
    write(out/'eval16384.ply',native[idx],idx>=len(obs))
    np.savez(out/'origin.npz',mixed_indices=idx,n_scan=len(obs),proposed_scan_ids=ids,source_reflected=src,h=data['h'])
    log.update(key=args.inputs.stem,scan=len(obs),native=len(native),added_eval=int((idx>=len(obs)).sum()),
        reflected_eval=int(src[idx].sum()),input_sha256=sha(args.inputs),prior_sha256=sha(args.prior),
        code_sha256=sha(Path(__file__)),sha256={p.name:sha(p) for p in out.iterdir()})
    print(args.inputs.stem,log['status'],log.get('plane'),log.get('proposed'),log['reflected_eval'],flush=True)
    (out/'record.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':main()
