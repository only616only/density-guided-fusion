"""Independent evaluation. No function in the completion stage imports this module."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree as Tree

def ply(p):
    with Path(p).open('rb') as f:
        hdr=[]
        while True:
            line=f.readline()
            if not line: raise ValueError(p)
            line=line.decode().strip();hdr.append(line)
            if line=='end_header':break
        n=int(next(t.split()[-1] for t in hdr if t.startswith("element vertex ")))
        if "format ascii 1.0" in hdr:
            a=np.loadtxt(f, usecols=(0,1,2),max_rows=n)
        else:
            assert 'format binary_little_endian 1.0' in hdr
            dtype=[('xyz','<f8' if 'property double x' in hdr else '<f4',(3,))]
            if 'property uchar blue' in hdr:dtype.append(('color','u1',(3,)))
            a=np.fromfile(f,dtype=dtype,count=n)['xyz'].astype(float)
        assert a.shape==(n,3) and np.isfinite(a).all()
        return a

class Evaluator:
    def __init__(self,obs,gt):
        self.obs=obs
        self.tg=Tree(gt)
        self.tol=.01*np.linalg.norm(np.ptp(gt,axis=0))
        sites=np.unique(obs,axis=0)
        self.to=Tree(sites)
        radius=3*self.to.query(sites,k=[9])[0][:,0]/np.sqrt(8)
        self.radius=np.maximum(radius,np.quantile(self.tg.query(obs)[0],.95))
        m=self.margin(gt)
        self.missing=gt[m>self.tol]
        self.seam=gt[(m>0)&(m<=self.tol)]
        self.tm=Tree(self.missing)
        assert len(self.missing)>0 and len(self.seam)>0
    def margin(self,p):
        d,j=self.to.query(p)
        return d-self.radius[j]
    def score(self,x):
        assert np.isfinite(x).all() and len(x)>=16384
        t=Tree(x);tol=self.tol
        d=t.query(self.obs)[0]
        dm=t.query(self.missing)[0]/tol
        ds=t.query(self.seam)[0]/tol
        a=self.margin(x);far=x[a>tol]; assert len(far)
        df=self.tg.query(far)[0]/tol;dp=self.tm.query(far)[0]/tol
        r,nn=t.query(far,k=12)
        xx=x[nn];dx=xx-xx.mean(1,keepdims=True)
        l=np.maximum(0,np.linalg.eigvalsh(dx.transpose(0,2,1)@dx/12))
        plane=np.sqrt(l[:,0])/tol
        bend=l[:,0]/np.maximum(l.sum(1),1e-24)
        rec=100*np.mean(dm<=1);pre=100*np.mean(dp<=1)
        return dict(n=len(x),far=len(far),seam_n=np.sum((a>0)&(a<=tol)),missing_n=len(dm),
                    UCD=1e4*np.mean(d*d),UHD=1e2*d.max(),
                    recall=rec,precision=pre,F1=2*pre*rec/max(pre+rec,1e-20),
                    recall05=100*np.mean(dm<=.5),recall2=100*np.mean(dm<=2),seam=100*np.mean(ds<=1),
                    hit=100*np.mean(df<=1),bad2=100*np.mean(df>2),p95_error=np.quantile(df,.95),
                    spacing=np.median(r[:,6])/tol,spacing95=np.quantile(r[:,6],.95)/tol,
                    rough=np.median(plane),rough95=np.quantile(plane,.95),
                    variation=100*np.median(bend),uneven=100*np.mean(bend>.08))
