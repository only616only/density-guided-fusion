"""Independent audit of structure coverage at fixed coordinates. Never imported during completion."""
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree as Tree
import sys,csv,argparse,json
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--new',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.base/'code'))
    from evaluate import Evaluator,ply
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    regions=[]
    for k in ['synthetic_teapot','redwood_06830','synthetic_max-planck','synthetic_cow','synthetic_bimba','redwood_05117','redwood_06188']:
        with np.load(args.base/'inputs'/(k+'.npz'))as d: q=np.vstack([d[str(i)] for i in range(42,46)])
        with np.load(args.base/'reference'/(k+'.npz'))as f:gt=f['gt'];compc=f['ComPC'];ev=Evaluator(f['scan'],gt)
        current=ply(args.base/'clouds'/k/'eval16384.ply')
        new=ply(args.new/k/'eval16384.ply')
        pool={'raw_union':q,'Current':current,'New':new,'ComPC':compc}
        zones={'missing':ev.missing}
        if k=='synthetic_teapot':
            zones['outer_missing']=ev.missing[ev.missing[:,0]<-.4]
            zones['outer_all']=gt[gt[:,0]<-.4]
            zones['bottom_missing']=ev.missing[ev.missing[:,1]<gt[:,1].min()+.25*np.ptp(gt[:,1])]
            with np.load(args.new/k/'origin.npz')as ref:
                mask=ref['eval_arch'];h=float(ref['h'])
            arc=new[mask]/h
            if len(arc):
                a=Tree(arc).query_pairs(1.4,output_type='ndarray')
                cc=connected_components(coo_matrix((np.ones(len(a)),a.T),shape=(len(arc),len(arc))),directed=False)[1]
                roots=Tree(new[~mask]/h).query(arc)[0]<1.4
                print('arch points',len(arc),'components at 1.4h',np.bincount(cc),'contacts upper/lower',sum(roots&(arc[:,1]>np.median(arc[:,1]))),sum(roots&(arc[:,1]<=np.median(arc[:,1]))))
        elif k=='redwood_06830':
            zones['top_quarter_missing']=ev.missing[ev.missing[:,1]>gt[:,1].max()-.25*np.ptp(gt[:,1])]
        for z,pts in zones.items():
            for name,x in pool.items():
                dist=Tree(x).query(pts)[0]
                r=dict(key=k,zone=z,method=name,n=len(x),reference=len(pts),
                       hits_005=int(np.sum(dist<=.5*ev.tol)),hits_010=int(np.sum(dist<=ev.tol)),hits_015=int(np.sum(dist<=1.5*ev.tol)))
                regions.append(r)
    with args.out.open('w',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=list(regions[0]));writer.writeheader();writer.writerows(regions)
if __name__=='__main__':main()
