"""Single-view chair experiment. Reconstruct the scaffold in a fixed object
frame and register it jointly to the original scan and frozen accepted points.
Use the same FPS budget as the paper. No template, target shape or baseline.
"""
from pathlib import Path
import argparse
import json
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy import ndimage as nd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree as Tree
from cloudio import fps, sha, write

def choose(o,q):
    # Equal weight to scan points and to occupied voxels, including sparse extremities.
    _,inv,counts=np.unique(np.floor(o/1.5).astype('i4'),axis=0,return_counts=True,return_inverse=True)
    wt=1./counts[inv.reshape(-1)]
    wt=.5*(wt/wt.sum()+1./len(o))
    errors=[]
    for p in q:
        d=Tree(p).query(o)[0]
        errors.append(float(np.sqrt(wt@np.minimum(d,6.)**2)))
    return int(np.argmin(errors)),errors



def gather(qs, roles, indices):
    pts = np.empty((len(roles), 3))
    assert np.isin(roles, [42, 43, 44, 45]).all()
    for r, q in enumerate(qs, 42):
        choose = roles == r
        pts[choose] = q[indices[choose]]
    return pts




def frame(angle=45):
    a=np.deg2rad(angle)
    return np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])

def shell(q,grain,dilation,sigma,retreat):
    # Close narrow breaks before extracting the exterior on each of the three axes.
    pad=2*dilation+4*sigma
    center=q.min(0)-pad
    indexes=np.rint((q-center)/grain).astype('i4')
    vol=np.zeros(indexes.max(0)+int(pad/grain)+2,'u1')
    vol[tuple(indexes.T)]=1
    outer=nd.distance_transform_edt(vol==0)<=dilation/grain
    filled=nd.binary_fill_holes(outer)
    inside=nd.distance_transform_edt(filled).astype('f4')
    interior=inside>retreat/grain
    del inside,vol,outer,filled
    field=nd.gaussian_filter(interior.astype('f4'),sigma/grain,mode='constant')
    a=[]
    for axis in range(3):
        u=np.moveaxis(field,axis,0)
        m=np.where((u[1:,:,:]>.5)!=(u[:-1,:,:]>.5))
        xyz=np.stack(m,1).astype(float)
        l=u[m]; r=u[(m[0]+1,m[1],m[2])]
        xyz[:,0]+=(.5-l)/(r-l)
        xyz=xyz[:,np.argsort([axis]+[i for i in range(3) if i!=axis])]
        a.append(xyz)
    return np.concatenate(a)*grain+center

def fair_points(v,obs,separation,library):
    # Repel added samples tangentially. Never move any of the input points.
    v=v[Tree(obs).query(v)[0]>separation]
    pts=v[fps(v,32768,library)]
    for _ in range(5):
        d,i=Tree(pts).query(pts,k=12)
        a=pts[i]-pts[:,None]
        w=np.maximum(1.-d/(1.36*np.median(d[:,2])),0.)
        normal=np.linalg.eigh(a.transpose(0,2,1)@a)[1][:,:,0]
        offset=-.68*(w[:,:,None]*a).sum(1)
        tang=offset-(offset*normal).sum(1)[:,None]*normal
        mid=.42*(a.mean(1)*normal).sum(1)[:,None]*normal
        pts+=tang+mid
    return pts



def warp(a,target,scale,offs,weight,sigma=2.):
    pad=4
    origin=np.minimum(target.min(0),a.min(0))-pad*scale
    shape=np.ceil((np.maximum(target.max(0),a.max(0))-origin)/scale).astype(int)+pad
    indexes=((a-origin)/scale).round().astype(int)
    flat=np.ravel_multi_index(indexes.T,tuple(shape))
    p=(target-origin)/scale
    def interpolate(r):
        mass=np.bincount(flat,weights=r,minlength=np.prod(shape)).reshape(shape)
        f=gaussian_filter(mass,sigma,mode='constant')
        return map_coordinates(f,p.T,order=1)
    norm=interpolate(weight)
    res=np.stack([interpolate(weight*v)for v in offs.T],1)
    return res,norm



def balanced(v,o,gamma,prior,shrink,focus):
    p=v.copy()
    for s in [9.,7.,5.,4.,3.5,3.,2.5,2.,1.6]:
        t=Tree(p)
        d,j=t.query(o)
        r=p[j]
        # Suppress large isolated pulls and allow the observations and accepted surface to agree locally.
        span=np.minimum(s*focus,4.)
        w=np.exp(-.5*(d/span)**2)
        off,norm=warp(r,p,s/2,o-r,w)
        ds,k=t.query(prior)
        near=np.minimum(1.65,.95*s)
        v2=prior-p[k]
        wa=np.exp(-.5*(ds/near)**2)
        extra,mass=warp(p[k],p,s/2,v2,wa)
        step=(off+gamma*extra)/(norm[:,None]+gamma*mass[:,None]+shrink)
        p+=step*1.23
    return p
def build(z,library,improve=.08,shrink=.02,focus=1.,dil=2.4,sigma=1.5,undo=-.25,clearance=1.05):
    obs=z['obs']; h=np.linalg.norm(np.ptp(obs,axis=0))/128.
    mat=frame()
    o=obs@mat.T/h
    qs=[z[str(i)]@mat.T/h for i in (42,43,44,45)]
    prior=gather(qs,z['base_roles'],z['base_ids'])
    best,errors=choose(o,qs)
    q=qs[best]
    v=shell(q,.49,dil,sigma,dil-undo)
    v=balanced(v,o,improve,prior,shrink,focus)
    gen=fair_points(v,o,clearance,library)
    native=np.vstack([obs,(gen*h)@mat])
    ids=fps(native,16384,library)
    x=native[ids]
    d=Tree(x).query(obs)[0]
    rec=dict(frame_yaw=45,voxel=0.49,seeds=[42,43,44,45],guide_seed=best+42,scan_fit=errors,sigma=sigma,dilation=dil,retain=undo,scale=h,gate_weight=improve,ridge=shrink,focus=focus,clearance=clearance,
             n_frozen_accepted=len(prior),UCD=float(1e4*(d**2).mean()),UHD=float(100*d.max()))
    return native,ids,rec



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fps', type=Path)
    args = ap.parse_args()
    with np.load(args.input,allow_pickle=False) as source:
        z = dict(source)
    assert z['obs'].shape == (16384,3)
    assert all(z[str(i)].shape == (163840,3) for i in range(42,46))
    p,ids,r = build(z,args.fps)
    np.testing.assert_array_equal(p[:16384],z['obs'])
    assert p.shape == (49152,3) and np.isfinite(p).all()
    assert len(np.unique(p[ids],axis=0)) == 16384 and ids[0] == 0
    target = args.out / args.input.stem
    target.mkdir(parents=True,exist_ok=False)
    write(target/'native.ply',p,np.arange(len(p))>=16384)
    write(target/'eval16384.ply',p[ids],ids>=16384)
    np.savez(target/'origin.npz',mixed_indices=ids,n_scan=16384)
    r.update(key=args.input.stem,views=1,branch='chair_scan_and_gate_shell',
             input_sha256=sha(args.input),code_sha256=sha(Path(__file__)),
             fps_backend='numpy' if args.fps is None else sha(args.fps),
             scan=16384,native=len(p),added_eval=int((ids>=16384).sum()),
             sha256={f.name:sha(f) for f in sorted(target.iterdir())})
    (target/'record.json').write_text(json.dumps(r,indent=2,allow_nan=False)+chr(10))
    print(json.dumps(r,indent=2))

if __name__=='__main__':
    main()
