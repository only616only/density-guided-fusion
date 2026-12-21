"""Read-only, post-hoc coverage audit of registered candidates, native clouds and mixed FPS.

Run from the point-cloud project root. No generation or parameter selection is performed.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, re
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.spatial import cKDTree as Tree

def check(ok, message):
    if not ok: raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verified(path,digest):
    check(sha(path)==digest, 'Checksum mismatch: '+str(path))

def load_ply(path, n):
    """The binary XYZ + RGB format written by rebuild.py."""
    b=path.read_bytes()
    h,xyz=b.split(b'end_header\n',1)
    check(h.decode().splitlines()==[
        'ply','format binary_little_endian 1.0',f'element vertex {n}',
        'property double x','property double y','property double z',
        'property uchar red','property uchar green','property uchar blue'],str(path))
    x=np.frombuffer(xyz,dtype=[('xyz','<f8',3),('rgb','u1',3)])['xyz'].copy()
    check(x.shape==(n,3) and np.isfinite(x).all(),str(path))
    return x

def regions(gt,scan,key):
    """Recreate the frozen region masks independently from the GT and observations."""
    tol=.01*np.linalg.norm(np.ptp(gt,axis=0))
    sites=np.unique(scan,axis=0)
    st=Tree(sites)
    d,idx=st.query(gt)
    noise95=np.quantile(Tree(gt).query(scan)[0],.95)
    local=3*st.query(sites,k=[9])[0][:,0]/np.sqrt(8)
    margin=d-np.maximum(noise95,local)[idx]
    masks={'seam':(margin>0)&(margin<=tol),'missing':margin>tol}
    # This is a fixed spatial band, not a semantic part annotation.
    if key=='redwood_06830':
        masks['top_quarter_missing']=masks['missing']&(gt[:,1]>gt[:,1].max()-.25*np.ptp(gt[:,1]))
    check(all(np.any(v) for v in masks.values()),'Empty zone')
    return tol,masks,d<=tol

def audit(tag,base,old,new):
    check(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*',tag) is not None,tag)
    folder=new/tag
    done=json.loads((folder/'finished.json').read_text())
    key=done['key']
    check(done['tag']==tag and done['check_fps'],tag+' not complete')
    meta=json.loads((base/'reference/index.json').read_text())[key]
    ref=base/'reference'/(key+'.npz')
    verified(ref,meta['reference_sha256'])
    with np.load(ref,allow_pickle=False) as z:
        gt,scan,compc=z['gt'],z['scan'],z['ComPC']
    tol,masks,scan_hit=regions(gt,scan,key)
    def hit(x):
        return Tree(x).query(gt)[0]<=tol
    compc_hit=hit(compc)
    with (folder/'metrics.csv').open(encoding='utf-8-sig') as f:
        scores={r['variant']:r for r in csv.DictReader(f)}
    with (folder/'regions.csv').open(encoding='utf-8-sig') as f:
        regions_saved={(r['zone'],r['method']):r for r in csv.DictReader(f)}
    stages={}
    for version,input_root,cloud_root in [('old',base,old),('new',folder,folder)]:
        path=input_root/'inputs'/(key+'.npz')
        bundle=cloud_root/'clouds'/key
        record=json.loads((bundle/'record.json').read_text())
        verified(path,record['input_sha256'])
        if version=='old':
            check(record['input_sha256']==meta['frozen_sha256'],key)
        for part in ('origin.npz','native.ply','eval16384.ply'):
            verified(bundle/part,record['sha256'][part])
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['obs'],scan)
            clouds=[z[str(s)] for s in range(42,46)]
            check(all(q.shape==(163840,3) and np.isfinite(q).all() for q in clouds),str(path))
            role,idx=z['base_roles'],z['base_ids']
            check(np.isin(role,range(42,46)).all() and (idx>=0).all(),str(path))
            selected=np.vstack([q[idx[role==s]] for s,q in enumerate(clouds,42)])
        support=np.sum([hit(q) for q in clouds],axis=0)
        raw_hit=support>0
        base_hit=hit(selected)
        check(not np.any(base_hit & ~raw_hit),'Selection does not match registered data')
        native=load_ply(bundle/'native.ply',len(scan)+32768)
        final=load_ply(bundle/'eval16384.ply',16384)
        np.testing.assert_array_equal(native[:len(scan)],scan)
        with np.load(bundle/'origin.npz',allow_pickle=False) as z:
            idx=z['mixed_indices']
            check(idx.shape==(16384,) and len(np.unique(idx))==16384 and idx.min()>=0 and idx.max()<len(native),'Invalid sample')
            np.testing.assert_array_equal(native[idx],final)
        native_hit,final_hit=hit(native),hit(final)
        check(not np.any(final_hit & ~native_hit) and not np.any(scan_hit & ~native_hit),'Inconsistent subsets')
        stages[version]=dict(raw=raw_hit,raw2=support>=2,base=base_hit,raw_scan=raw_hit|scan_hit,
                             base_scan=base_hit|scan_hit,native=native_hit,final=final_hit)
    stages['both']=dict(raw=stages['old']['raw']|stages['new']['raw'])
    # Cross-check fixed evaluation and region counts. Never use any scores for choosing a cloud.
    for name,x in [('Previous',stages['old']['final']),('New',stages['new']['final']),('ComPC',compc_hit)]:
        for zone,field in [('missing','recall'),('seam','seam')]:
            np.testing.assert_allclose(100*x[masks[zone]].mean(),float(scores[name][field]),atol=1.e-10,rtol=0.)
    for (zone,method),row in regions_saved.items():
        flags={'raw_union':stages['new']['raw'],'Previous':stages['old']['final'],'New':stages['new']['final'],'ComPC':compc_hit}[method]
        check(int(masks[zone].sum())==int(row['reference']) and np.sum(flags&masks[zone])==int(row['hit10']),str(row))
    coverage=[];losses=[];overlap=[]
    for zone,mask in masks.items():
        n=int(mask.sum())
        def count(x):return int(np.count_nonzero(mask&x))
        info=dict(tag=tag,key=key,zone=zone,reference=n,tol=tol)
        cov={**info}
        for name,x in [('scan',scan_hit),('compc',compc_hit)]+[(s+'_'+k,x) for s,v in stages.items() for k,x in v.items()]:
            cov[name+'_hits']=count(x)
            cov[name+'_pct']=100*count(x)/n
        coverage.append(cov)
        for step in ('raw','native','final'):
            a,b=stages['old'][step],stages['new'][step]
            overlap.append(dict(**info,stage=step,old_only=count(a&~b),new_only=count(b&~a),shared=count(a&b),
                                neither=count(~(a|b)),union=count(a|b),new_only_pct=100*count(b&~a)/n,
                                old_only_pct=100*count(a&~b)/n,union_pct=100*count(a|b)/n))
        for version in ('old','new'):
            v=stages[version]
            a,b,c=v['raw_scan'],v['native'],v['final']
            # Disjoint breakdown of final misses; no assumption native is a subset of raw.
            outside=count(~a&~b)
            dropped=count(a&~b)
            fps=count(b&~c)
            missed=count(~c)
            check(outside+dropped+fps==missed,'Miss categories do not sum')
            losses.append(dict(**info,version=version,final_missed=missed,no_raw_or_native=outside,
                               raw_to_native_lost=dropped,native_to_fps_lost=fps,
                               native_new_hits=count(~a&b),stage_check=missed==outside+dropped+fps))
        print('%s %s n=%d  raw old %.2f%% new %.2f%% union %.2f%%  native old %.2f%% new %.2f%%  FPS old %.2f%% new %.2f%%  new missed %d = %d + %d + %d' %
              (tag,zone,n,*(cov[k+'_pct'] for k in ('old_raw','new_raw','both_raw','old_native','new_native','old_final','new_final')),
               missed,outside,dropped,fps))
    return coverage,losses,overlap

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags',nargs='*',help='Omit to process every completed case.')
    parser.add_argument('--root',default=Path.cwd(),type=Path)
    parser.add_argument('--out',default=Path(__file__).parent/'results',type=Path)
    args=parser.parse_args()
    o=args.root/'output'
    base=o/'点云质量优化_20261215';old=o/'曲面补全验证_20261215';new=o/'新视角补全实验_20261215'
    tags=list(dict.fromkeys(args.tags)) or sorted(p.parent.name for p in new.glob('*/finished.json'))
    check(tags,'No completed cases')
    data=[audit(t,base,old,new) for t in tags]
    args.out.mkdir(parents=True,exist_ok=True)
    for i,name in enumerate(('coverage','misses','overlap')):
        rows=[r for block in data for r in block[i]]
        with (args.out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
