"""Evaluate the saved 16K outputs, the previous release and three baselines offline."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree as Tree
from scipy.sparse import csr_matrix
from evaluate import Evaluator, ply
from cloudio import fps, sha
from local_metrics import masks, edges, component_stats, neighbor_stats
from eval_chair import assess
from touch import assess_path

O=Path(__file__).resolve().parents[1]
C=O/'comparison'
SELECTION={'redwood_09639':'Exe-Chair','redwood_07306':'Off-Can'}
def write_csv(p,rows):
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fps',type=Path)
    ap.add_argument('--clouds',default=O/'clouds',type=Path)
    ap.add_argument('--out',default=O/'diagnostics',type=Path)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows=[];projection=[];connected=[]; checks=[]
    for key,name in SELECTION.items():
        folder=args.clouds/key
        meta=json.loads((folder/'record.json').read_text())
        src=O/'inputs'/(key+'.npz')
        assert sha(src)==meta['input_sha256']
        for file,checksum in meta['sha256'].items():
            assert sha(folder/file)==checksum
        ref=np.load(C/(key+'.npz'))
        gt,obs=ref['gt'],ref['scan']
        np.testing.assert_array_equal(obs,np.load(src)['obs'])
        full=ply(folder/'native.ply')
        eval16=ply(folder/'eval16384.ply')
        np.testing.assert_array_equal(full[:len(obs)],obs)
        assert full.shape==(49152,3) and eval16.shape==(16384,3)
        idx=fps(full,16384,args.fps)
        np.testing.assert_array_equal(idx,np.load(folder/'origin.npz')['mixed_indices'])
        np.testing.assert_array_equal(full[idx],eval16)
        ev=Evaluator(obs,gt)
        zones=masks(gt,obs,ev.tol)
        i,j,d=edges(gt,ev.tol)
        graph=csr_matrix((np.ones(len(i),dtype='u1'),(i,j)),shape=(len(gt),len(gt)))
        clouds={k:ref[k] for k in ('PoinTr','GenPC','ComPC')}
        clouds['Previous']=ply(C/(key+'_previous.ply'))
        clouds['Revised']=eval16
        for method,x in clouds.items():
            assert len(x)==16384 and len(np.unique(x,axis=0))==16384
            t=Tree(x);v=ev.score(x)
            far=x[ev.margin(x)>ev.tol]
            local=neighbor_stats(x,t,far,ev.tol)
            residual=t.query(gt)[0]
            gaps={}
            for label,zone in zones.items():
                n,val,_,_=component_stats(graph,zone&(residual>ev.tol),zone.sum())
                gaps[label+'_largest_pct']=val
            q=x[t.query(x,k=16)[1]]
            eig=np.linalg.svd(q-q.mean(1,keepdims=True),compute_uv=False)
            plane=eig[:,-1]/4/ev.tol
            row=dict(key=key,scene=name,method=method,n=len(x),
                UCD_x10000=v['UCD'],UHD_x100=v['UHD'],missing_F1_pct=v['F1'],missing_recall_pct=v['recall'],
                missing_precision_pct=v['precision'],seam_coverage_pct=v['seam'],
                **gaps,missing_plane_median_pctD=local['plane_rms_155'],
                missing_plane_p95_pctD=local['plane_p95_155'],missing_sparse_pct=local['sparse_pct_155'],
                all_16nn_median_pctD=np.median(plane),all_16nn_p95_pctD=np.quantile(plane,.95),
                coverage_pct=100*np.mean(residual<=ev.tol),spacing95_pctD=v['spacing95'])
            rows.append(row)
            print(name,method,*[round(float(val),5) for val in list(row.values())[4:]])
        if name=='Exe-Chair':
            diag={'Reference':gt,'ComPC':ref['ComPC'],'Previous':clouds['Previous'],
                  'Previous_native':ply(C/(key+'_previous_native.ply')),'Proposal':ply(C/(key+'_proposal.ply')),
                  'Revised_native':full,'Revised':eval16}
            for label,x in diag.items():
                projection.append(assess(label,x))
                if len(x)==16384:connected.append(assess_path(label,x))
        checks.append(dict(key=key,input_scan_exact=True,mixed_fps_equal=True,eval_unique=16384,
                       n_from_scan=int((idx<len(obs)).sum()),n_generated=int((idx>=len(obs)).sum()),
                       eval_sha256=sha(folder/'eval16384.ply')))
    write_csv(args.out/'results.csv',rows)
    write_csv(args.out/'projection.csv',projection)
    write_csv(args.out/'connectivity.csv',connected)
    write_csv(args.out/'integrity.csv',checks)
    def load(p):
        with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
    for row in rows:
        strict=next(r for r in load(O/'metrics/scenes.csv')if r['key']==row['key'])
        tag=row['method']
        if tag=='Revised':tag='New'
        if tag!='Previous':
            for k in ('UCD','UHD'):
                np.testing.assert_allclose(row[k+('_x10000' if k=='UCD' else '_x100')],float(strict[tag+'_'+k]),atol=1e-10,rtol=0)
        if tag in ('New','ComPC'):
            for k in ('missing_largest_pct','seam_largest_pct'):
                rec=next(r for r in load(O/'gaps/gaps.csv')if r['key']==row['key'] and r['variant']==tag)
                np.testing.assert_allclose(row[k],float(rec[k]),atol=1e-10,rtol=0)
    print('POINT_CLOUD_CHECKS_PASSED')
if __name__=='__main__':main()
