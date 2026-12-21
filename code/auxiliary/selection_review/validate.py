"""Verify reconstructed coordinates and canonical FPS. Export colour-coded clouds with original coordinates."""
import json,os,time,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fpsample import fps_sampling
from prepare import X,TMP,OUT,CACHE,read,KEYS,ROLES,ROUTES,fu
from compare import EVAL,FIXED,ground,score,fps
from patches import select
def canonical(pts,n):
    a=fps_sampling(np.ascontiguousarray(pts,dtype=np.float32),n,start_idx=0)
    assert len(np.unique(a))==n and a[0]==0
    np.testing.assert_array_equal(fps(pts,n),a)
    return a
def colored(filepath,xyz,role):
    rgb=np.tile(np.array([233.,132.,45.]),(len(xyz),1))
    rgb[role==0]=[31.,134.,202.]
    fu.write_cloud(filepath,xyz,rgb/255.)
    np.testing.assert_array_equal(fu.read_scan(filepath),xyz)
def verify(job):
    key,alt=job
    name=key.split('_',1)[1]
    source=TMP/'alternate'/name if alt else ROUTES[name]
    group='extra' if alt else 'main'
    pred=TMP/'patches'/group/key
    data=dict(np.load(pred/'patch.npz'))
    z=dict(np.load((TMP/'alternate' if alt else CACHE)/(key+'.npz')))
    obs=z['obs'];h=float(z['h'])
    # Recover every output point from its source file, including alternate proposals.
    pts,roles,ids=select(z)
    np.testing.assert_array_equal(roles,data['roles'])
    np.testing.assert_array_equal(ids,data['ids'])
    assert len(pts)==int((z['core']|z['extra']).sum())
    assert len(roles)==len(set(zip(roles,ids)))
    assert set(roles.tolist()).issubset({42,43,44,45})
    hashes={}
    for j,role in enumerate(ROLES):
        src=source/f'registration_{role}'/'aligned.npz'
        if key=='synthetic_ogre':src=source/('source.npz' if j==0 else f'ref_{role}.npz')
        hashes[role]=fu.sha256(src)
        use=roles==42+j
        q=np.load(src)['target_pcd_xyz']
        np.testing.assert_array_equal(q[ids[use]],pts[use])
        if j:
            sk='s'+str(42+j)
            assert j not in z[sk+'_refs'].tolist()
            assert np.max(z[sk+'_models'])<=150
            loc=np.searchsorted(z[sk+'_idx'],ids[use])
            np.testing.assert_array_equal(z[sk+'_idx'][loc],ids[use])
            d=z[sk+'_d'][loc]
            assert (d[:,0]>h).all() and (d[:,1:]<=h).all()
    raw=np.vstack((obs,pts))
    native_roles=np.r_[np.zeros(len(obs),dtype=np.int32),roles].astype(np.int32)
    sampled=canonical(raw,EVAL)
    np.testing.assert_array_equal(raw[sampled],data['ev'])
    np.testing.assert_array_equal(native_roles[sampled]!=0,data['is_new'])
    fixo=canonical(obs,EVAL-FIXED)
    fixa=canonical(pts,FIXED)
    chosen=np.r_[fixo,fixa+len(obs)]
    ref=ground(key,obs)
    scores=read(pred/'scores.json')
    for protocol,idx in [('mixed',sampled),('fixed',chosen)]:
        result=score(obs,raw[idx],raw[idx[idx>=len(obs)]],ref)
        old=next(a for a in scores if a['protocol']==protocol)
        for m in result:np.testing.assert_allclose(result[m],old[m],rtol=1e-11)
    if not alt:
        dest=OUT/'clouds'/key
        dest.mkdir(parents=True,exist_ok=True)
        colored(dest/'eval16384.ply',raw[sampled],native_roles[sampled])
        colored(dest/'native.ply',raw,native_roles)
        np.savez_compressed(dest/'origin.npz',added_roles=roles,added_source_indices=ids,mixed_indices=sampled,fixed_indices=chosen)
        (dest/'sources.json').write_text(json.dumps(dict(key=key,scan_count=len(obs),original_sha256=hashes,
            number_added_by_cloud={str(j):int((roles==j).sum()) for j in (42,43,44,45)},
            membership='native = input scan then added points, 42 denotes the main cloud',spacing=h),indent=2))
    print('VERIFIED',group,key,'native',len(raw),'mixed 16384 fixed 16384',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as p:
        list(p.map(verify,[(key,False) for key in KEYS]+[('synthetic_'+name,True) for name in ('horse','max-planck','teapot','homer','stanford-bunny') if (TMP/'alternate'/name/'scores.json').exists()]))
