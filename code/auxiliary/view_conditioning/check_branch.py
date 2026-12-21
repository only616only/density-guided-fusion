"""Independent fixed-budget scoring of additional geometry branches."""
from pathlib import Path
import json,argparse,os,sys,hashlib
import numpy as np
from scipy.spatial import cKDTree as T
from scipy.sparse import csr_matrix
from evaluate_run import PRE,D,P,rc,measure,fps

def score(folder,key):
    p=folder/'clouds'/key
    r=rc.points(p/'eval16384.ply',expected=16384)
    v=rc.points(p/'native.ply')
    meta=json.loads((D/'reference/index.json').read_text())[key]
    with np.load(D/'reference'/(key+'.npz')) as z:
        o=z['scan'];gt=z['gt']
    np.testing.assert_array_equal(v[:len(o)],o)
    assert len(v)==len(o)+32768 and len(np.unique(r,axis=0))==len(r)
    idx=fps(v,16384)
    np.testing.assert_array_equal(v[idx],r)
    with np.load(p/'origin.npz')as z:np.testing.assert_array_equal(z['mixed_indices'],idx)
    record=rc.scene((key,p/'eval16384.ply',meta))[-1]
    tol=np.linalg.norm(np.ptp(gt,axis=0))*.01
    u,w,d=measure.edges(gt,tol)
    G=csr_matrix((np.ones(len(u),np.uint8),(u,w)),shape=(len(gt),len(gt)))
    ref=[r for r in rc.read_csv(PRE/'metrics/scenes.csv') if r['key']==key][0]
    for metric in ('UCD','UHD'):
        record['best_other_'+metric]=min(float(ref[m+'_'+metric])for m in ('PoinTr','GenPC','ComPC'))
    record['beats_3']=all(record[m]<record['best_other_'+m]-1.e-10 for m in ['UCD','UHD'])
    cover=T(r).query(gt)[0]<=tol
    masks=measure.masks(gt,o,tol)
    for name,m in masks.items():
        record[name+'_largest_pct']=measure.component_stats(G,m&~cover,int(m.sum()))[1]
    if key=='redwood_06830':
        zone=masks['missing']&(gt[:,1]>gt[:,1].max()-.25*np.ptp(gt[:,1]))
        print('Upper-band hits',sum(cover&zone),'of',sum(zone))
    record['variant']=folder.parent.name
    rc.write_csv(folder/'metrics.csv',[record])
    check={'tag':folder.name,'key':key,'variant':record['variant'],'strict_both_win':bool(record['beats_3']),'check_fps':True,'eval_sha256':rc.sha(p/'eval16384.ply'),'native_sha256':rc.sha(p/'native.ply')}
    (folder/'finished.json').write_text(json.dumps(check,indent=2))
    print(folder.name,record['variant'],record['beats_3'],*[k+'=%.5f'%record[k] for k in ('UCD','UHD','seam','seam_largest_pct','F1','recall','missing_largest_pct','plane_rms_155','sparse_pct_155')])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tags',nargs='+')
    ap.add_argument('--root',type=Path,default=P/'two_view')
    a=ap.parse_args()
    for tag in a.tags:
        p=a.root/tag
        key=next((p/'clouds').glob('*/eval16384.ply')).parent.name
        score(p,key)

