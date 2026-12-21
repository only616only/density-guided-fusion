"""Additional two-view experiment. No GT or metric tables are read.

A connected hypothesis is deformed toward the scan and the reconstruction
from its own view. The eight hypotheses come from the same raw observation.
"""
from pathlib import Path
import os,json,argparse,sys,hashlib
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.spatial import cKDTree as T
from scipy.sparse import csr_matrix
P=Path(__file__).resolve().parents[1]
PRE=P.parent/'曲面补全验证_20261215'
BASE=P.parent/'点云质量优化_20261215'
sys.path.insert(0,str(PRE/'code'))
from surface import unit,dot,cap
from continuity import boundary,move_samples,refine,smooth,attached,edge_points
from rebuild import write,sha
from sampling import fps

def read(path):
    head,x=path.read_bytes().split(b'end_header\n',1)
    assert b'property double x' in head
    y=np.frombuffer(x,dtype=[('xyz','<f8',3),('rgb','u1',3)])['xyz'].copy()
    assert len(y)==int(head.split(b'element vertex ')[1].splitlines()[0])
    return y

def choose(o,q):
    # Equal weight to scan points and to occupied voxels, including sparse extremities.
    _,inv,counts=np.unique(np.floor(o/1.5).astype('i4'),axis=0,return_counts=True,return_inverse=True)
    wt=1./counts[inv.reshape(-1)]
    wt=.5*(wt/wt.sum()+1./len(o))
    errors=[]
    for p in q:
        d=T(p).query(o)[0]
        errors.append(float(np.sqrt(wt@np.minimum(d,6.)**2)))
    return int(np.argmin(errors)),errors

def transfer(src,dst,sigma,confidence):
    # Project offsets on the scaffold, then interpolate using neighbors on that surface.
    d,i=T(src).query(dst)
    wt=confidence*np.exp(-.5*(d/sigma)**2)
    a=np.bincount(i,weights=wt,minlength=len(src))
    off=np.column_stack([np.bincount(i,weights=wt*x,minlength=len(src)) for x in (dst-src[i]).T])
    return a,off

def laplace(q):
    d,j=T(q).query(q,k=18)
    w=np.exp(-.5*(d/1.1)**2)
    # Down-weight edges that run through a thin part.
    loc=q[j]-q[:,None]
    ev,e=np.linalg.eigh(loc.transpose(0,2,1)@loc)
    n=e[:,:,0]
    off=dot(unit(loc),n[:,None])
    w*=np.exp(-3.5*off**2)
    w/=w.sum(1,keepdims=True)
    return csr_matrix((w.ravel(),(np.repeat(np.arange(len(q)),w.shape[1]),j.ravel())),shape=(len(q),len(q)))

def deformation(q,o,g):
    warp=q.copy()
    L=laplace(q)
    # Softly pull the mesh toward scan-supported surfaces; protect its geometry at distance.
    for sigma,steps,limit in [(3.2,30,2.4),(1.6,15,1.3),(.95,6,.68)]:
        a,U=transfer(warp,o,sigma,1.)
        b,V=transfer(warp,g,sigma*.85,.105)
        strength=a+b
        delta=np.zeros_like(warp)
        for _ in range(steps):
            delta=(U+V+1.2*(L@delta))/(strength+1.208)[:,None]
        warp=warp+cap(L@delta,limit)
    return warp

def polish(x,o):
    # Normal adjustment just inside the boundary of the observed portion.
    d,i=T(o).query(x,k=16)
    a=np.flatnonzero((d[:,0]<3.)&(d[:,-1]<4.))
    neb=o[i[a]]
    center=neb.mean(1)
    u=neb-center[:,None]
    ev,E=np.linalg.eigh(u.transpose(0,2,1)@u)
    normal=E[:,:,0]
    height=dot(normal,center-x[a])
    weight=(ev[:,0]<ev[:,1]*.19)*np.clip((3.-d[a,0])/1.8,0,1)
    x=x.copy()
    x[a]+=normal*(weight*np.clip(height,-.86,.86)*.87)[:,None]
    return x

def density(z):
    # Make the same 32,768 generated point budget available to all objects.
    if len(z)<32768:
        k=T(z).query(z,k=5)[1]
        z=np.concatenate((z,*(.5*(z+z[k[:,j]]) for j in [1,2,3,4])))
    a=z[fps(z,32768)]
    for _ in range(4):a=move_samples(a)
    return smooth(a,3)

def assemble(obs,raw,anchors):
    h=float(np.linalg.norm(np.ptp(obs,axis=0))/128)
    o=obs/h
    qs=[v/h for v in raw]
    guide,err=choose(o,qs)
    g=anchors[guide//4]/h
    q=qs[guide]
    q=q[fps(q,75000)]
    match=deformation(q,o,g)
    d=T(o).query(match)[0]
    # Require a second hypothesis, a point retained after the dual GMM pass, or scan support.
    ds=np.min([T(x).query(match,distance_upper_bound=5.)[0] for i,x in enumerate(qs) if i!=guide],axis=0)
    dg=T(g).query(match,distance_upper_bound=6.)[0]
    keep=(d>.94)&((d<2.8)|(dg<3.2)|(ds<3.4))
    z=polish(match[keep],o)
    z=z[attached(o,z,1.68)]
    for _ in range(2):z=refine(z,18,.73)
    z=polish(z,o)
    # Only bridge short spans along the local surface tangent, never connect
    # a free-standing structure to another when the scan has no nearby support.
    dd,ii=T(o).query(z,k=6)
    a=np.flatnonzero((dd[:,0]>1.24)&(dd[:,0]<2.38)&(dd[:,-1]<3.2))
    nbr=z[T(z).query(z[a],k=16)[1]]
    ctr=nbr.mean(1)
    U=nbr-ctr[:,None]
    n=np.linalg.eigh(U.transpose(0,2,1)@U)[1][:,:,0]
    off=o[ii[a]].mean(1)-z[a]
    ok=(np.abs(dot(unit(off),n))<.55)&(dot(unit(off),z[a]-ctr)>.08)
    mid=z[a[ok]]+.49*off[ok]
    mid=mid[T(z).query(mid)[0]>.46]
    gen=density(np.vstack([z,mid]))
    native=np.vstack([obs,gen*h])
    idx=fps(native,16384)
    rec=dict(common_scale=h,anchor_group=guide//4,guide_seed=42+guide%4,scan_fit=err,
        guide_points=len(q),interior=len(z),bridges=len(mid),gap=boundary(native[idx]/h))
    return native,idx,rec

def trial(tag,out):
    base=P/tag
    key=next((base/'inputs').glob('*.npz')).stem
    folder=out/tag/'clouds'/key
    if folder.exists():raise FileExistsError(folder)
    q=[];anchors=[];files=[]
    for unit,anchor in ((BASE,PRE),(base,base)):
        f=unit/'inputs'/(key+'.npz')
        source=anchor/'clouds'/key/'native.ply'
        files.extend([f,source])
        with np.load(f) as z:
            if len(q)==0:obs=z['obs']
            np.testing.assert_array_equal(z['obs'],obs)
            q.extend([z[str(i)]for i in range(42,46)])
        v=read(source)
        np.testing.assert_array_equal(v[:len(obs)],obs)
        anchors.append(v[len(obs):])
    native,idx,rec=assemble(obs,q,anchors)
    assert len(native)==len(obs)+32768 and np.isfinite(native).all()
    np.testing.assert_array_equal(native[:len(obs)],obs)
    assert len(np.unique(native[idx],axis=0))==16384
    folder.mkdir(exist_ok=False,parents=True)
    write(folder/'native.ply',native,np.arange(len(native))>=len(obs))
    write(folder/'eval16384.ply',native[idx],idx>=len(obs))
    np.savez(folder/'origin.npz',mixed_indices=idx,n_scan=len(obs))
    rec.update(key=key,tag=tag,native=len(native),added_eval=int((idx>=len(obs)).sum()),
        sources={str(x.relative_to(P.parent)):sha(x) for x in files},
        sha256={f.name:sha(f) for f in folder.iterdir()},code_sha256=sha(Path(__file__)))
    (folder/'record.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False))
    print(tag,rec['anchor_group'],rec['guide_seed'],rec['gap'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tags',nargs='+')
    ap.add_argument('--out',type=Path,default=P/'two_view')
    a=ap.parse_args()
    for tag in a.tags:trial(tag,a.out)

