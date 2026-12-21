"""Recheck 3 common trials and the two manual Tricycle controls without selecting by score."""
from pathlib import Path
import re,json,hashlib,csv
import numpy as np
from scipy.spatial import cKDTree as Tree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from evaluate_run import P,PRE,D,rc,measure,fps
from continuity import boundary

tags=['cow','max-planck','06830']
methods=['ComPC','Previous','Single','TwoView','Symmetry','Combined','Ours']
M=P/'metrics'
fields=['UCD','UHD','F1','seam','missing_largest_pct','seam_largest_pct','plane_rms_155','sparse_pct_155','recall','precision','support3_pct_100','spacing','spacing95','plane_p95_155','p95_error','bad2','rough','rough95']
reference={r['key']:r for r in rc.read_csv(M/'verification/scenes.csv')}
catalog=json.loads((D/'reference/index.json').read_text())
def read(p):return json.loads(p.read_text())
def check_files():
    for file in ['main_hashes.txt','rgb_hashes.txt']:
        for h,f in re.findall(r'^([a-f0-9]{64})  (\S+)$',(P/'provenance'/file).read_text(),flags=re.M):
            assert rc.sha(P/('registered' if f.endswith('.npz') else 'conditions')/f)==h,f
    status=[read(P/'provenance'/x)for x in ['status.json','rgb_status.json']]
    assert all(s['completed']==s['total'] and s['state']=='registered' and not s.get('failed') for s in status)
    for t in tags+['06830_prior','06830_rgb1']:
        p=P/t
        info=read(p/'finished.json')
        x=P/'registered'/(t+'.npz')
        assert rc.sha(x)==info['raw_sha']
        spec=read(P/'conditions'/(t+'.json'))
        assert not spec['GT_used_for_computation'] and spec['manual_exploratory_prompt']==(t not in tags)
        for xname,target in [('img.png',t+'.png'),('depth.png',t+'_depth.png')]:
            assert rc.sha(P/'conditions'/target)==spec['files'][xname]
        shapes=read(P/'conditions'/(t+'_generation.json'))['candidates']
        assert [z['seed'] for z in shapes]==[42,43,44,45]
        role=info['key']
        with np.load(x) as a,np.load(p/'inputs'/(role+'.npz'))as b:
            for k in range(42,46):
                np.testing.assert_array_equal(a[str(k)],b[str(k)])
                assert b[str(k)].shape==(163840,3) and np.isfinite(b[str(k)]).all()
            np.testing.assert_allclose(a['obs'],b['obs'],atol=1.e-6,rtol=0)
    assert len({read(P/'conditions'/(t+'.json'))['raw_scan_sha256'] for t in ['06830','06830_prior','06830_rgb1']})==1

def regions(gt,obs):
    # Region definitions are held fixed while the matching radius varies.
    scale=np.linalg.norm(np.ptp(gt,axis=0))/100
    gt_masks=measure.masks(gt,obs,scale)
    y,i=np.unique(obs,axis=0,return_index=True)
    ot=Tree(y)
    band=np.maximum(3*ot.query(y,k=[9])[0][:,0]/np.sqrt(8),np.quantile(Tree(gt).query(obs)[0],.95))
    def partition(x):
        d,j=ot.query(x)
        return (d>band[j]+scale)
    np.testing.assert_array_equal(partition(gt),gt_masks['missing'])
    u,v,d=measure.edges(gt,scale)
    G=csr_matrix((np.ones(len(u),np.uint8),(u,v)),shape=(len(gt),len(gt)))
    return gt_masks,scale,partition,G

def stats(x,k,name,z,gt,obs,zone,tol,far,G):
    assert x.shape==(16384,3) and len(np.unique(x,axis=0))==16384 and np.isfinite(x).all()
    tree=Tree(x);e=tree.query(obs)[0]
    np.testing.assert_allclose([np.mean(e**2)*1e4,e.max()*1e2],[float(z['UCD']),float(z['UHD'])],atol=1.e-10,rtol=0)
    pred=x[far(x)]
    d=tree.query(gt)[0]/tol
    dp=Tree(gt[zone['missing']]).query(pred)[0]/tol
    for factor in [.5,.8,1.,1.2,1.5]:
        recall=100*np.mean(d[zone['missing']]<=factor)
        precision=100*np.mean(dp<=factor)
        seam=100*np.mean(d[zone['seam']]<=factor)
        f1=2*recall*precision/max(1.e-12,recall+precision)
        row=dict(key=k,method=name,match_radius_pct_D=factor,precision=precision,recall=recall,F1=f1,seam=seam)
        for r,m in zone.items():
            cnt,pct,_,_=measure.component_stats(G,m&(d>factor),m.sum())
            row[r+'_largest_n']=cnt;row[r+'_largest_pct']=pct
        if factor==1.:
            for c in ['precision','recall','F1','seam','missing_largest_pct','seam_largest_pct']:
                np.testing.assert_allclose(row[c],float(z[c]),atol=1.e-10,rtol=0.)
        sensitivity.append(row)
    gap=boundary(x)*100
    for ratio in [1.,1.25,1.5]:
        ed=tree.query_pairs(ratio*tol,output_type='ndarray')
        graph=csr_matrix((np.ones(len(ed),np.uint8),ed.T),shape=(len(x),len(x)))
        n,lab=connected_components(graph,directed=False)
        counts=np.bincount(lab)
        connectivity.append(dict(key=k,method=name,radius_pct_D=ratio,components=n,
             outside_largest_n=len(x)-max(counts),components_ge_20=int((counts>=20).sum()),
             one_sided_neighborhood_pct=gap))
    if k=='redwood_06830':
        mask=zone['missing']&(gt[:,1]>gt[:,1].max()-.25*np.ptp(gt[:,1]))
        high.append(dict(key=k,method=name,reference=int(mask.sum()),n=len(x),ymax=x[:,1].max(),
                  hit05=int(np.sum(d[mask]<=.5)),hit10=int(np.sum(d[mask]<=1)),hit15=int(np.sum(d[mask]<=1.5))))
    return gap

check_files()
quality=[];sensitivity=[];connectivity=[];high=[];summary=[];audits=[]
for t in tags:
    k=read(P/t/'finished.json')['key']
    meta=catalog[k]
    oldref=reference[k]
    with np.load(D/'reference'/(k+'.npz'))as f:
        obs=f['scan'];gt=f['gt'];comp=f['ComPC']
    zone,tol,far,G=regions(gt,obs)
    a=rc.read_csv(P/t/'metrics.csv')
    inputs=[('ComPC',a[0],None),('Previous',a[1],PRE),('Single',a[2],P/t)]
    for name,folder in [('TwoView','two_view'),('Symmetry','symmetry'),('Combined','combined'),('Ours','seam_check')]:
        p=P/folder/t
        inputs.append((name,rc.read_csv(p/'metrics.csv')[0],p))
    if t=='06830':
        for label,tag in [('Manual prompt','06830_prior'),('Manual RGB','06830_rgb1')]:
            inputs.append((label,rc.read_csv(P/tag/'metrics.csv')[-1],P/tag))
        p=P/'manual_fit'/'06830_rgb1'
        inputs.append(('Manual RGB + tilt',rc.read_csv(p/'metrics.csv')[0],p))
        p=P/'two_rails'/'06830_rgb1'
        inputs.append(('Manual two rails',rc.read_csv(p/'metrics.csv')[0],p))
    if t=='max-planck':
        p=P/'old_symmetry'/t
        inputs.append(('Original view + symmetry',rc.read_csv(p/'metrics.csv')[0],p))
    for name,z,p in inputs:
        assert z['key']==k
        if p is None:x=comp
        else:
            b=p/'clouds'/k
            record=read(b/'record.json')
            for f,h in record['sha256'].items():assert rc.sha(b/f)==h
            native=rc.points(b/'native.ply')
            np.testing.assert_array_equal(obs,native[:len(obs)])
            assert native.shape==(len(obs)+32768,3)
            idx=fps(native,16384)
            x=rc.points(b/'eval16384.ply')
            np.testing.assert_array_equal(native[idx],x)
            with np.load(b/'origin.npz')as z0:np.testing.assert_array_equal(idx,z0['mixed_indices'])
            if name=='Ours':
                for file in ('origin.npz','eval16384.ply','native.ply','record.json'):
                    assert rc.sha(b/file)==rc.sha(P/'point_clouds'/k/file)
                for c in ['UCD','UHD','F1','seam']:
                    np.testing.assert_allclose(float(oldref['New_'+c]),float(z[c]),atol=1e-10,rtol=0)
            audits.append(dict(key=k,method=name,scan=len(obs),native=len(native),unique_eval=len(np.unique(x,axis=0)),fps_exact=True,native_prefix_exact=True,eval_sha256=rc.sha(b/'eval16384.ply')))
        sector=stats(x,k,name,z,gt,obs,zone,tol,far,G)
        row=dict(dataset=meta['dataset'],scene=meta['scene'],key=k,method=name,manual=name.startswith('Manual'))
        row.update({c:float(z[c]) for c in fields})
        row['one_sided_neighborhood_pct']=sector
        row['beats_3']=all(row[c]<min(float(oldref[m+'_'+c])for m in ['PoinTr','GenPC','ComPC'])-1.e-10 for c in ('UCD','UHD'))
        quality.append(row)
    row=dict(dataset=meta['dataset'],scene=meta['scene'],key=k)
    sets={x['method']:x for x in quality if x['key']==k}
    for c in fields+['one_sided_neighborhood_pct']:
        if c in ['UCD','UHD']:
            for m in ['PoinTr','GenPC']:row[m+'_'+c]=float(oldref[m+'_'+c])
        for m in ['ComPC','Previous','Ours']:row[m+'_'+c]=sets[m][c]
    row['both_strict']=sets['Ours']['beats_3']
    summary.append(row)
    print(k, 'beats three',row['both_strict'],'F1',row['Ours_F1'],'vs',row['ComPC_F1'],'boundary %',row['Ours_one_sided_neighborhood_pct'],'vs',row['ComPC_one_sided_neighborhood_pct'])
for name,rows in [('scenes',summary),('variants',quality),('sensitivity',sensitivity),('connectivity',connectivity),('upper_band',high),('audit',audits)]:
    rc.write_csv(M/(name+'.csv'),rows)
a=dict(groups=5,registered_clouds=20,common_scenes=3,variants_with_checked_scan_and_FPS=len(audits),common_double_wins=sum(r['both_strict']for r in summary),
       common_F1_wins=sum(r['Ours_F1']>r['ComPC_F1']for r in summary),
       macro={m:{c:np.mean([r[m+'_'+c]for r in summary]) for c in fields+['one_sided_neighborhood_pct']} for m in ['ComPC','Previous','Ours']})
(M/'summary.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
print('All checks passed',len(audits))
