"""Recheck published baseline values against local evaluation archives, in original coordinates."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
from scipy.spatial import cKDTree as Tree
from sampling import fps
from recheck import points,sha,read_csv,write_csv

root=Path(__file__).resolve().parents[1]
src=root.parents[1]/'实验代码备份/论文图相关/点云/评估归档'
base=root.parent/'点云质量优化_20261215'
rows=read_csv(root.parent/'曲面补全验证_20261215/metrics/baselines_dec14.csv')
def main():
    found=[]
    for row in rows:
        k=row['样本编号']
        if not k:continue
        with np.load(base/'reference'/(k+'.npz'))as r:
            scan=r['scan'];gt=r['gt'];compc=r['ComPC']
        arrays={'scan':scan,'gt':gt}
        for alg in ['PoinTr','GenPC','ComPC']:
            parent=src/alg/row['数据集']
            f,=parent.glob('*_'+k[-5:]+'.ply' if k.startswith('redwood_') else row['场景']+'.ply')
            x=points(f)
            y=x[fps(x,16384)] if len(x)>16384 else x
            arrays[alg]=y
            d=Tree(y).query(scan)[0]
            a,b=np.mean(d*d)*10000,np.max(d)*100
            u,v=[float(row[alg+' '+j])for j in ('UCD ×10000','UHD ×100')]
            print(k,alg,len(x),len(y),round(a-u,9),round(b-v,9),flush=True)
            found.append(dict(key=k,method=alg,member=str(f.relative_to(src)),sha256=sha(f),n_archive=len(x),n_eval=len(y),
                       UCD=a,UHD=b,delta_UCD=a-u,delta_UHD=b-v))
        np.testing.assert_array_equal(compc,arrays['ComPC'])
        dest=root/'comparators'
        dest.mkdir(exist_ok=True)
        np.savez(dest/(k+'.npz'),**arrays)
    write_csv(root/'baseline_check.csv',found)
if __name__=='__main__':main()
