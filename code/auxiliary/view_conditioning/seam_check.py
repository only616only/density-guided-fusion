"""Scan-only continuity gate. A complete hemisphere avoids cutting a hole along a partial mirror footprint.
The first branch uses two_view and a conditional reflection of the scan (combine.py).
Test the whole-half variant only if the earlier reflection detector has triggered.
The decision is made before evaluation, using the same three criteria as continuity.decide.
"""
from two_view import P,read,sha,write,T,fps,boundary,cap,density
import numpy as np, json, argparse
from continuity import decide
from symmetric import flip

def assess(p,idx,o):
    d=T(p[idx]).query(o)[0]
    return dict(gap=boundary(p[idx]),rms=float(np.sqrt(np.mean(d**2))),maximum=float(d.max()))

def mirror(o,full,n,c):
    # Only the two-view reconstruction and the known scan are consulted.
    d=full@n-c
    selected=full[d>=0.]
    reflected=flip(selected,n,c)
    left=selected[T(o).query(selected)[0]>.72]
    right=reflected[T(o).query(reflected)[0]>.72]
    q=np.vstack((left,right))
    # Keep short chords to create a well sampled strip along the symmetry plane.
    D,I=T(q).query(q,k=7)
    i,j=np.nonzero((D<1.6)&(D>.15)&(I>np.arange(len(q))[:,None]))
    mid=(q[i]+q[I[i,j]])*.5
    q=np.vstack((q,mid[T(o).query(mid)[0]>.53]))
    return density(q)

def run(t):
    rec,=(P/'combined'/t/'clouds').glob('*/record.json')
    prev=json.loads(rec.read_text());key=prev['key']
    out=P/'seam_check'/t/'clouds'/key
    parent=rec.parent
    s=prev['scan']
    v=read(parent/'native.ply')
    o=v[:s]
    idx=fps(v,16384)
    np.testing.assert_array_equal(v[idx],read(parent/'eval16384.ply'))
    control=assess(v,idx,o)
    trial=None;use=False
    if prev['triggered']:
        a=read(P/'two_view'/t/'clouds'/key/'native.ply')
        np.testing.assert_array_equal(o,a[:s])
        h=prev['scale']
        n=np.array(prev['plane'][:3]);c=prev['plane'][3]
        g=mirror(o/h,a/h,n,c)
        y=np.vstack((o,g*h))
        j=fps(y,16384)
        assert y.shape==v.shape and len(np.unique(y[j],axis=0))==16384
        trial=assess(y,j,o)
        use=decide(control,trial)
        # Preserve this trial even when the scan-only decision declines it.
        sub=P/'whole_half'/t/'clouds'/key
        sub.mkdir(parents=True,exist_ok=False)
        write(sub/'native.ply',y,np.arange(len(y))>=s)
        write(sub/'eval16384.ply',y[j],j>=s)
        np.savez(sub/'origin.npz',mixed_indices=j,n_scan=s)
        (sub/'record.json').write_text(json.dumps(dict(key=key,sha256={f.name:sha(f) for f in sub.iterdir()},diagnostics=trial),indent=2))
        if use:v,idx=y,j
    out.mkdir(parents=True,exist_ok=False)
    write(out/'native.ply',v,np.arange(len(v))>=s)
    write(out/'eval16384.ply',v[idx],idx>=s)
    np.savez(out/'origin.npz',mixed_indices=idx,n_scan=s)
    row=dict(key=key,scan=s,mirrored=prev['triggered'],control=control,trial=trial,applied=use,prior_sha256=sha(rec),
             sha256={f.name:sha(f)for f in out.iterdir()},code_sha256=sha(P/'code/seam_check.py'))
    (out/'record.json').write_text(json.dumps(row,indent=2))
    print(t,control,trial,use,flush=True)

if __name__=='__main__':
    for t in ['cow','max-planck','06830']:run(t)

