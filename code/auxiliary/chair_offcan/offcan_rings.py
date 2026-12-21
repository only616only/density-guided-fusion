"""Scene-specific diagnostic of an open bin from one scan and four frozen hypotheses.

Input: an NPZ with obs and aligned 42, 43, 44 and 45 arrays plus base_roles and base_ids from the frozen gate. No target shape is used
during reconstruction. Keep the original scan prefix and generate 32,768 points,
then select 16,384 samples by deterministic farthest-point sampling (FPS).
This script requires NumPy and SciPy. The archived fps.so is optional.
"""
from pathlib import Path
import argparse
import json
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.spatial import cKDTree as Tree
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator


from cloudio import fps, sha, write

def frame(x):
    return Rotation.from_rotvec([x[3],0,-x[2]]),np.r_[x[0],0,x[1]]
def orient(p,x):
    rot,c=frame(x)
    return rot.inv().apply(p-c)
def residual(x,q):
    p=orient(q,x)
    return np.hypot(p[:,0],p[:,2])-x[4]-x[5]*p[:,1]

def estimate(frozen):
    a=frozen['obs'].astype(float)
    b=a[(a[:,1]>np.quantile(a[:,1],.04))&(a[:,1]<np.quantile(a[:,1],.60))]
    x=least_squares(residual,[0,0,0,0,np.median(np.hypot(b[:,0],b[:,2])),0.],loss='soft_l1',f_scale=.001,args=(b,)).x
    dz=np.quantile(abs(residual(x,b)),.95)
    assert dz<.02*x[4] and abs(x[-1])<.25
    scan=orient(a,x)
    r=np.hypot(scan[:,0],scan[:,2])
    z=scan[:,1]
    # Use only the four input hypotheses to locate the hidden base plane.
    levels=[]
    for key in ('42','43','44','45'):
        p=orient(frozen[key],x)
        sel=np.hypot(p[:,0],p[:,2])<.5*x[4]
        levels.append(np.quantile(p[sel,1],.05))
    base=float(np.median(levels))
    # The angular arc occupied by the observed lower wall identifies the near-facing lip.
    d=b[:,[0,2]].mean(0); d/=np.linalg.norm(d)
    front=scan[:,[0,2]]@d > .4*r
    lip_sample=front&(r>1.05*(x[4]+x[5]*z))&(z>np.median(z))
    assert lip_sample.sum()>100
    outer=np.median(r[lip_sample])
    lo,hi=np.quantile(z[lip_sample],[.03,.995])
    lip=hi-lo
    back=(~front)&(z>hi-lip*.2)&(z<hi+lip*.3)
    mouth=np.median(r[back])
    top=np.quantile(z,.998)
    spec={'axis_fit':x.tolist(),'abs_wall_residual_p95':dz,'base_levels':levels,
        'foot':base,'shoulder':lo,'outer_rim':outer,'near_top':hi,'opening':mouth,'crown':top}
    return a,x,spec

def exterior(spec,x):
    base=spec['foot'];lo=spec['shoulder'];out=spec['outer_rim'];hi=spec['near_top'];mouth=spec['opening'];top=spec['crown']
    width=hi-lo
    def radius(y):return x[4]+y*x[5]
    foot=radius(base)
    # Rounded base, shoulder, rolled upper lip and a shallow inner return. No lid.
    return np.array([[0,base],[foot-width*.25,base],[foot-width*.10,base+.04*width],[foot-.02*width,base+.12*width],
        [radius(base+.25*width),base+.25*width],[radius(lo-.25*width),lo-.25*width],[radius(lo-.08*width),lo-.08*width],
        [radius(lo)+width*.05,lo-width*.01],[out-.08*width,lo],[out-.02*width,lo+.06*width],
        [out,lo+.15*width],[out,hi-.23*width],[out-.035*width,hi-.10*width],[out-.15*width,hi+.01*width],
        [mouth+.23*width,top],[mouth+.10*width,top-.03*width],[mouth,top-.16*width],[mouth-.14*width,hi-.15*width],
        [mouth-.45*width,lo-.2*width],[mouth-.8*width,lo-.6*width]])

def infer(frozen,x,spec):
    a=orient(frozen['obs'],x)
    sy=a[:,1]
    body=a[(sy>np.quantile(sy,.02))&(sy<np.quantile(sy,.58))]
    theta=np.angle(body[:,0]+1j*body[:,2])
    orientation=np.angle(np.exp(1j*theta).mean())
    half=np.quantile(abs(np.angle(np.exp(1j*(theta-orientation)))),.99)
    # Fit candidate outer radii on the lower/middle portions, masking inner structures.
    circles=[];depths=[]
    # The frozen density/consensus acceptance mask gives a fifth, correlated
    # estimate of the exterior. It is not another hypothesis or input view.
    roles, indices = frozen['base_roles'], frozen['base_ids']
    assert np.isin(roles, [42, 43, 44, 45]).all()
    accepted = np.empty((len(roles), 3), dtype=float)
    for role in range(42, 46):
        keep = roles == role
        accepted[keep] = frozen[str(role)][indices[keep]]
    spec['accepted_points'] = len(accepted)
    for seed in ('42','43','44','45','gate'):
        q=orient(accepted if seed == 'gate' else frozen[seed],x)
        z=q[:,1]
        t=(np.abs(z)<.8*x[4])
        body=q[t]
        r=np.hypot(body[:,0],body[:,2])
        radial=np.clip((np.angle(body[:,0]+1j*body[:,2])+np.pi)/(2*np.pi)*64,0.,63.).astype(int)
        level=np.clip((body[:,1]/x[4]+.8)/1.6*8,0.,7.).astype(int)
        b=radial+level*64
        ids=np.lexsort((r,b))
        group,start,count=np.unique(b[ids],return_index=True,return_counts=True)
        sample=body[ids[start+(count*.68).astype(int)]]
        def err(p):return np.linalg.norm(sample[:,[0,2]]-p[:2],axis=1)-p[2]-sample[:,1]*p[3]
        c=least_squares(err,[0,0,x[4],x[5]],loss='soft_l1',f_scale=.005).x
        circles.append(c)
        if seed == "gate":
            continue
        cr=np.linalg.norm(q[:,[0,2]]-c[:2],axis=1)
        overlap=(cr<.32*c[2])&(z>(spec['foot']+x[4]*.25))
        depths.append(np.median(z[overlap]))
    deepest=int(np.argmin(depths))
    seed=('42','43','44','45')[deepest]
    c=circles[deepest]
    q=orient(frozen[seed],x)
    z=q[:,1]
    radius=np.linalg.norm(q[:,[0,2]]-c[:2],axis=1)
    inner_base=depths[deepest]
    yr=np.linspace(inner_base+.15*x[4],spec['shoulder']-.15*x[4],6)
    ir=[]
    for y in yr:
        sel=(abs(z-y)<.07*x[4])&(radius<c[2]+c[3]*z-.09*x[4])&(radius>.32*x[4])
        ir.append(np.median(radius[sel]))
    slope,offset=np.polyfit(yr,ir,1)
    spec.update(guides=np.round(circles,8).tolist(),inner_depths=depths,inner_seed=seed,inner_base=inner_base,
                inner_slope=slope,inner_offset=offset,front_angle=orientation,observed_halfarc=half)
    return spec

def profile(spec,x):
    start=exterior(spec,x)[:-2]
    y=spec['inner_base'];offset=spec['inner_offset'];slope=spec['inner_slope'];w=spec['near_top']-spec['shoulder']
    y_upper=spec['shoulder']-.5*w
    bot=offset+slope*y
    inner=np.array([[offset+slope*y_upper,y_upper],[bot+slope*w,y+w],[bot,y+.45*w],
             [bot-.1*w,y+.2*w],[bot-.3*w,y+.025*w],[bot-.7*w,y],[0.,y]])
    return np.vstack([start,inner])

def fit(frozen):
    a,x,spec=estimate(frozen)
    spec=infer(frozen,x,spec)
    p=profile(spec,x)
    # Use additional linear knots in straight segments.
    p=np.vstack([p[:5],np.linspace(p[4],p[5],10)[1:-1],p[5:]])
    p=np.vstack([p[:27],np.linspace(p[26],p[27],10)[1:-1],p[27:]])
    return a,x,spec,p

def smooth(v):
    w=np.clip(v,0.,1.)
    return w*w*(3.-2.*w)

def surface(p,n,x,spec,density,blend,refine,strip):
    a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    m=np.linspace(0,a[-1],8192)
    q=PchipInterpolator(a,p)(m)
    width=spec['near_top']-spec['shoulder']
    vis=smooth((q[:,1]-spec['shoulder'])/(2*width)+.8)
    prob=vis+(1-vis)*density
    w=np.where((m>a[1])&(m<a[24]),1.,prob)
    # Triangular lattice on bands of slowly varying local radius.
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1)*np.sqrt(w[1:]))]
    mass=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1)*(q[1:,0]+q[:-1,0])*np.pi*w[1:])]
    pitch=(mass[-1]/n/(np.sqrt(3)*.5))**.5
    rings=round(s[-1]/(pitch*np.sqrt(3)*.5)*refine)
    levels=(np.arange(rings)+.5)*s[-1]/rings
    r,z=[np.interp(levels,s,k) for k in q.T]
    counts=2*np.pi*r*np.sqrt(np.interp(levels,s,w))/(pitch*refine)
    if strip>1:
        for i in range(0,len(counts),strip):
            v=counts[i:i+strip]
            if np.ptp(v)<.10*v.mean():v[:]=v.mean()
    counts=np.maximum(1,np.round(counts)).astype(int)
    t=np.repeat(np.arange(rings),counts)
    band=np.arange(len(t))-np.repeat(np.r_[0,counts.cumsum()[:-1]],counts)
    phi=2*np.pi*(band+(t%2)*.5)/counts[t]
    # Warp to the shape fitted from the observed wall and hypotheses.
    rr=r[t];zz=z[t]
    off=np.abs(np.angle(np.exp(1j*(phi-spec['front_angle']))))
    h=smooth((off-spec['observed_halfarc'])/(np.pi*.5-spec['observed_halfarc']+.5))
    dist=[]
    for x0,z0,r0,tilt in spec['guides']:
        dot=x0*np.cos(phi)+z0*np.sin(phi)
        dist.append(dot+np.sqrt((r0+tilt*zz)**2+dot**2-x0**2-z0**2))
    anchor=x[4]+x[5]*zz
    inferred=np.median(dist,axis=0)
    wall=smooth((spec['crown']-zz)/(.6*x[4]))
    outer=smooth((a[21]-np.interp(levels,s,m)[t])/(.1*x[4]))
    rr*=1.+blend*h*wall*outer*(inferred-anchor)/anchor
    points=np.c_[rr*np.cos(phi),zz,rr*np.sin(phi)]
    rot,c=frame(x)
    return rot.apply(points)+c

def complete(model,density=.2,blend=.4,refine=1.,strip=4,clearance=.006,library=None):
    a,x,spec,p=model
    tree=Tree(a);target=32768;n=45000
    best=1000; candidate=None
    for _ in range(10):
        pts=surface(p,n,x,spec,density,blend,refine,int(strip))
        dist=tree.query(pts)[0]
        ok=(dist>clearance).sum()
        if abs(ok-target)<best or candidate is None:
            best=abs(ok-target)
            candidate=(pts,dist)
        if abs(ok-target)<15:break
        n=int(round(n*target/ok))
    pts,dist=candidate
    subset=pts[np.sort(np.argpartition(dist,-target)[-target:])]
    native=np.vstack([a,subset]);idx=fps(native,16384,library)
    return native,idx,dict(density=density,blend=blend,refine=refine,strip=strip,clearance=clearance,source=spec)

def save(folder,native,idx,spec,source):
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'native.ply',native,np.arange(len(native))>=16384)
    write(folder/'eval16384.ply',native[idx],idx>=16384)
    np.savez(folder/'origin.npz',mixed_indices=idx,n_scan=16384)
    record=dict(key=source.stem,views=1,branch='diagnostic_tapered_rings',seeds=[42,43,44,45],fit=spec,
                input_sha256=sha(source),code_sha256=sha(Path(__file__)),scan=16384,native=len(native),
                added_eval=int((idx>=16384).sum()),sha256={f.name:sha(f) for f in sorted(folder.iterdir())})
    (folder/'record.json').write_text(json.dumps(record,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Frozen scene NPZ')
    parser.add_argument('--out', type=Path, required=True, help='New parent of the scene output folder')
    parser.add_argument('--fps', type=Path, help='Optional exact_fps.cpp shared library')
    parser.add_argument('--density', type=float, default=.2, help='Relative inner/underside density')
    parser.add_argument('--blend', type=float, default=.4, help='Maximum hypothesis weight on the unseen outer surface')
    parser.add_argument('--refine', type=float, default=1., help='Vertical versus circumferential sampling factor')
    parser.add_argument('--strip', type=int, default=4, help='Maximum number of adjacent rings sharing a point count')
    parser.add_argument('--clearance', type=float, default=.006, help='Target scan clearance, in scan units')
    args = parser.parse_args()
    if not (0.01 <= args.density <= 1. and 0. <= args.blend <= 1. and .5 <= args.refine <= 2.
            and 1 <= args.strip <= 64 and .001 <= args.clearance <= .025):
        parser.error('Sampling parameters are out of range')
    with np.load(args.input, allow_pickle=False) as frozen:
        for name in ('obs', '42', '43', '44', '45'):
            xyz = frozen[name]
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError('Invalid array ' + name)
        scan = frozen['obs']
        if len(scan) != 16384:
            raise ValueError('Expected a 16,384-point scan')
        model = fit(frozen)
    native, idx, params = complete(model, args.density, args.blend, args.refine, args.strip,
                                  args.clearance, args.fps)
    np.testing.assert_array_equal(native[:len(scan)], scan)
    if native.shape != (49152, 3) or len(np.unique(native[idx], axis=0)) != 16384:
        raise ValueError('Invalid sample count or duplicate FPS point')
    params['fps_backend'] = 'numpy' if args.fps is None else sha(args.fps)
    target = args.out / args.input.stem
    save(target, native, idx, params, args.input)
    residual = Tree(native[idx]).query(scan)[0]
    print(json.dumps(dict(path=str(target), UCD_x10000=1e4*np.mean(residual**2),
                          UHD_x100=1e2*residual.max(), added_eval=int((idx>=len(scan)).sum()))))


if __name__ == '__main__':
    main()
