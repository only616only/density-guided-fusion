"""Two reconstructions from the frozen dual-GMM and consensus stage. No reference data is used."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree as Tree
from surface import cap, dot, unit
from sampling import fps

def clusters(x,r=1.65,n=10):
    if len(x)<n:return
    ij=Tree(x).query_pairs(r,output_type='ndarray')
    graph=coo_matrix((np.ones(len(ij),dtype='u1'),ij.T),shape=(len(x),len(x)))
    count,labels=connected_components(graph,directed=False)
    sizes=np.bincount(labels)
    for k in np.argsort(-sizes):
        if sizes[k]<n:break
        yield np.flatnonzero(labels==k)


def voxel(p,s=.54):
    a=np.floor(p/s).astype(np.int32)
    a-=a.min(axis=0)
    key=(a[:,0]*2048+a[:,1])*2048+a[:,2]
    return np.unique(key,return_index=True)[1]


def components(q,backbone,cut=2.25):
    ids=voxel(q);x=q[ids]
    d,ii=backbone.query(x,distance_upper_bound=12)
    far=np.flatnonzero(d>cut)
    for jj in clusters(x[far],1.45,80):
        j=far[jj]
        if d[j].max()<cut+2: continue
        p=x[j]
        b=p[d[j]<cut+1.12]
        bs=[b[idx] for idx in clusters(b,1.8,6)]
        yield ids[j],p,bs,d[j]


def norm(x):
    return np.linalg.norm(x,axis=-1)


def find_bridges(data,native):
    """Extract narrow, doubly attached components corroborated by another hypothesis."""
    h=float(data['h'])
    q=[data[str(i)]/h for i in [42,43,44,45]]
    t=Tree(native/h)
    trees={}
    for idx,xyz in enumerate(q):
        for ids,p,b,di in components(xyz,t):
            if len(b)<2 or len(b[1])<.035*len(p) or sum(map(len,b))>.4*len(p):continue
            if len(b)>2 and len(b[2])>.25*len(b[1]):continue
            if np.quantile(di,.8)<5:continue
            ends=np.array([j.mean(0) for j in b[:2]])
            chord=ends[0]-ends[1]
            length=norm(chord)
            if length<12.0:continue
            sv=np.linalg.svd(p-p.mean(0),compute_uv=False)/len(p)**.5
            if sv[1]>.5*sv[0] or sv[2]<.45 or sv[0]<5:continue
            if max(norm(np.std(j,axis=0))for j in b[:2])>.27*length:continue
            axis=unit(chord);center=ends.mean(0)
            deep=p[di>=np.quantile(di,.65)]
            off=deep.mean(0)-center
            radial=unit(off-axis*(off@axis))
            if (off@radial)<.16*length:continue
            support=np.zeros(4)
            for j,other in enumerate(q):
                if j==idx:continue
                if j not in trees:trees[j]=Tree(other)
                dr,ix=trees[j].query(deep)
                support[j]=np.mean((dr<4.8)&(t.query(other[ix])[0]>1.8))
            if support.max()<.48:continue
            # Extend the two feet to their respective attachment surfaces only.
            a=Tree(p).query(xyz,distance_upper_bound=2.55)[0]<2.55
            ii=np.flatnonzero(a)
            dd=t.query(xyz[ii])[0]
            ii=ii[(dd>.6)&((dd<=2.25)|(Tree(p).query(xyz[ii])[0]<1.05))]
            pts=xyz[ii]
            # Estimate available clearance from attachment centers to the outer arc.
            dep,ip=t.query(np.vstack(b[:2]))
            roots=np.stack([t.data[t.query(j)[1]].mean(0) for j in b[:2]])
            amplitude=max(0,min(length*.34,.5*length-((deep.mean(0)-roots.mean(0))@radial)))
            yield dict(seed=42+idx,ids=ii,xyz=pts,dist=t.query(pts)[0],
                       length=length,axis=axis,center=center,radial=radial,
                       amp=amplitude, support=support,ends=ends,roots=roots)


def reform_arch(patch,data,sagitta=.75,exponent=2.5,roundness=.4):
    """Deform one tube in its own attachment frame. Maintain angular point identity."""
    xyz=patch['xyz']
    c=patch['roots'].mean(0)
    u=patch['axis'];v=patch['radial'];w=np.cross(u,v)
    p=xyz-c
    x=p@v; y=p@u; z=p@w
    half=.5*patch['length']
    theta=np.arctan2(y,x)
    r=np.hypot(x,y)
    s=np.linspace(-np.pi/2,np.pi/2,31)
    li=[];hi=[]
    for a in s:
        seen=np.abs(theta-a)<.135
        if np.sum(seen)<12:return xyz
        low,high=np.percentile(r[seen],[3,97]);li.append(low);hi.append(high)
    from scipy.ndimage import gaussian_filter1d
    lo,hi=(np.interp(theta,s,gaussian_filter1d(a,1.5))for a in (li,hi))
    # Bound the section aspect ratio by drawing it toward a round section.
    thick=np.median((hi-lo)*.5)
    width=.5*np.diff(np.quantile(z,[.03,.97])).item()
    mass=np.sqrt(width*thick)
    target_width=(1-roundness)*width+roundness*mass
    target_thick=(1-roundness)*thick+roundness*mass
    er=(r-(hi+lo)*.5)/np.maximum(.5*(hi-lo),.5)
    ez=(z-np.median(z))/max(.5,width)
    arg=np.arctan2(ez,er)
    # Arc length is regularized by the dimensions of the end chord.
    ca,sa=np.cos(theta),np.sin(theta)
    span=(np.abs(ca/(2*sagitta))**exponent+np.abs(sa)**exponent)**(-1/exponent)
    rr=half*span
    r1=rr+target_thick*np.cos(arg)
    # Interpolate the depth of the attachments toward the estimated center of the object.
    z0=(np.median(data['42'],axis=0)/float(data['h'])-c)@w
    z1=target_width*np.sin(arg)+np.clip(z0,-.5*width,.5*width)
    ww=np.clip(x/3,0,1)
    z1=ww*z1+(1-ww)*z
    p1=r1[:,None]*(ca[:,None]*v+sa[:,None]*u)+z1[:,None]*w
    return xyz+ww[:,None]*(p1-p)


def pre(data):
    h=float(data['h'])
    o=data['obs']/h
    qs=[data[str(i)]/h for i in range(42,46)]
    E=np.array([Tree(q).query(o)[0] for q in qs])
    fit=np.sqrt((np.minimum(E,4)**2).mean(1))
    return o,qs,fit


def edge_points(o):
    # Locally one-sided neighborhoods, ignoring unreliable normal estimates.
    d,ii=Tree(o).query(o,k=26)
    q=o[ii];c=q.mean(1);x=q-c[:,None]
    lam,e=np.linalg.eigh(x.transpose(0,2,1)@x)
    n=e[:,:,0]
    u=o-c
    t=u-dot(u,n)[:,None]*n
    hit=(lam[:,0]<.25*lam[:,1])&(np.linalg.norm(t,axis=1)>.218*d[:,-1])&(d[:,-1]<3.8)
    return o[hit],n[hit],unit(t[hit])


def extension(o,g,qs):
    a,n,u=edge_points(o)
    v=np.cross(n,u)
    # Propose narrow fans outward in the scan tangent plane.
    shift=np.array([(x,y) for x in (.72,1.22,1.74,2.3,2.88,3.45,4.05) for y in (-.48,0,.48)])
    p=a[:,None]+u[:,None]*shift[None,:,0:1]+v[:,None]*shift[None,:,1:2]
    p=p.reshape(-1,3)
    ids=np.repeat(np.arange(len(a)),len(shift))
    d,i=Tree(o).query(p)
    # Each proposal has to remain on the open side of the rim.
    ok=(d>.53)&(d>.62*np.linalg.norm(p-a[ids],axis=1))
    p=p[ok];ids=ids[ok]; d=d[ok]
    r,j=Tree(g).query(p)
    dist=np.sort([Tree(q).query(p)[0] for q in qs],axis=0)
    toward=dot(g[j]-a[ids],u[ids])
    support=(dist[0]<1.65)|((dist[1]<3)&(dist[0]<2.25))|((r<1.75)&(toward>.4))
    ok=support&(r>.44)
    return p[ok],d[ok],r[ok],n[ids[ok]]


def refine(x,neigh=18,scale=1.):
    d,ii=Tree(x).query(x,k=neigh)
    q=x[ii]
    c=q.mean(1); dg=q-c[:,None]
    _,e=np.linalg.eigh(dg.transpose(0,2,1)@dg)
    n=e[:,:,0]
    step=n*dot(n,c-x)[:,None]
    return x+scale*step


def holes(o,g,q):
    # Transfer observed and accepted point support to candidate surface. Only
    # grow where a continuous sheet would pass through a bounded gap.
    ref=np.vstack([o,g])
    tree=Tree(ref)
    q=q[fps(q,43500)]
    tq=Tree(q)
    da,ia=tq.query(ref)
    near=da<2.35
    ca=np.bincount(ia[near],minlength=len(q))
    offset=np.stack([np.bincount(ia[near],v,minlength=len(q)) for v in (ref[near]-q[ia[near]]).T],axis=1)/np.maximum(ca,1)[:,None]
    valid=ca>0
    z=q[valid];k=Tree(z)
    a=np.flatnonzero((ca==0)&(tree.query(q)[0]>.62))
    d,i=k.query(q[a],k=32)
    w=np.exp(-.5*(d/2.1)**2);w/=w.sum(1,keepdims=True).clip(min=1e-10)
    delta=z[i]-q[a,None]
    single=np.linalg.norm((w[:,:,None]*unit(delta)).sum(1),axis=1)
    move=(w[:,:,None]*offset[valid][i]).sum(1)
    y=q[a]+move
    near_o=Tree(o).query(y)[0]
    dd,j=tree.query(y)
    ok=(near_o>.76)&(dd>.68)&(d[:,0]<4.4)&(single<.75)
    return y[ok],near_o[ok],dd[ok],single[ok]


def compact(o,g,qs,fit):
    # Soft pull toward scan-supported sheet; strong only if scan alignment improves.
    j=int(np.argmin(fit)); q=qs[j]
    d,i=Tree(q).query(g)
    surf=q[i]
    ng=Tree(g).query(g,k=20)[1]
    xyz=g[ng];c=xyz.mean(1);xx=xyz-c[:,None]
    lam,e=np.linalg.eigh(xx.transpose(0,2,1)@xx)
    n=e[:,:,0]
    v=surf-g
    near=Tree(o).query(g)[0]
    w=np.clip((near-1.)/2.8,0,1)*np.clip((5.5-d)/2.,0,1)
    proj=.25*v+.75*dot(v,n)[:,None]*n
    step=w[:,None]*cap(proj,2.)
    return (step[ng].mean(1)*.65+step*.35)


def prepare(data,native,do_arch=True):
    patches=list(find_bridges(data,native)) if do_arch else []
    h=float(data['h']);o,qs,fit=pre(data);g=native[len(o):]/h
    x,d,r,n=extension(o,g,qs)
    q=qs[int(fit.argmin())]
    v,a,b,f=holes(o,g,q)
    delta=compact(o,g,qs,fit)
    added=[]
    t=Tree(native/h)
    for p in patches:
        ext=reform_arch(p,data,.75,2.,.5)
        keep=t.query(ext)[0]>.62
        if np.mean(keep)>.75:added.append(ext[keep])
    return (o,g,fit,x,d,r,v,a,b,f,delta,added)


def attached(o,g,radius=1.42):
    # Test connectivity to an observed sheet or substantial independent surface.
    links=Tree(g).query_pairs(radius,output_type="ndarray").T
    graph=coo_matrix((np.ones(links.shape[1],dtype=np.uint8),links),shape=(len(g),len(g)))
    _,labels=connected_components(graph, directed=False)
    contacts=Tree(o).query(g,distance_upper_bound=radius)[0]<radius
    supported=np.bincount(labels,weights=contacts)>0
    return supported[labels] | (np.bincount(labels)[labels]>len(g)*.016)


def move_samples(z):
    d,i=Tree(z).query(z,k=9);q=z[i[:,1:]]
    c=q.mean(1);xy=q-c[:,None]
    n=np.linalg.eigh(xy.transpose(0,2,1)@xy)[1][:,:,0]
    target=.87*np.median(d[:,4])
    step=(unit(z[:,None]-q)*np.clip(1-d[:,1:]/target,0,1)[:,:,None]).sum(1)*target*.31
    return z+step-n*dot(step,n)[:,None]+.64*n*dot(c-z,n)[:,None]


def detail_g(g,h,log):
    q=log['smooth'][log['kept']]/h
    p=log['aligned'][log['kept']]/h
    d,i=Tree(q).query(g,k=10)
    offset=(p-q)[i]
    w=np.exp(-.5*(d/.85)**2)
    residual=(w[:,:,None]*offset).sum(1)/(w.sum(1,keepdims=True)+.12)
    return cap(residual,1.30)


def spine(data,native):
    h=float(data['h']);o,qs,fit=pre(data);g=native[len(o):]/h
    j=int(np.argmin(fit))
    q=qs[j]
    q=q[fps(q,54000)]
    tq=Tree(q)
    base=np.vstack([o,g])
    # Warp guide using Gaussian-smoothed displacements of scan and gate correspondences.
    d,ii=tq.query(base)
    weight=np.exp(-.5*(d/2.25)**2)
    weight[len(o):]*=.29
    v=np.bincount(ii,weight,minlength=len(q))
    u=np.stack([np.bincount(ii,z*weight,minlength=len(q))for z in (base-q[ii]).T],axis=1)
    d,ix=tq.query(q,k=36)
    w=np.exp(-.5*(d/1.53)**2)
    step=(w[:,:,None]*u[ix]).sum(1)/((w*v[ix]).sum(1,keepdims=True)+.38)
    g0=q+cap(step,2.15)
    obs=Tree(o)
    ds=obs.query(g0)[0]
    keep=ds>1.18
    a=g0[keep]
    dist=Tree(g).query(a,distance_upper_bound=10)[0]
    d2=obs.query(a)[0]
    near_g=Tree(a).query(g)[0]
    agree=np.sort([Tree(p).query(a,distance_upper_bound=10)[0] for p in qs],axis=0)[1]
    # Full surface samples whose projection disagrees with the dual-gmm support and
    # with all other registered samples are low confidence.
    take=(dist<4.)|(agree<5.)|(d2<2.2)
    p=refine(a,28)
    p=refine(p,35)
    p=refine(p,40)
    x,d,r,_=extension(o,p,qs)
    collar=x[(d<2.05)&(r>.77)]
    return o,qs,g,fit,p,take,dist,agree,near_g,d2,collar


def boundary(g):
    # Fraction of points with an empty sector >= 160 degrees on a local tangent plane
    d,i=Tree(g).query(g,k=18)
    a=g[i]-g[:,None]
    w=np.linalg.eigh(a.transpose(0,2,1)@a)[1]
    p=a[:,1:]@w[:,:,1:]
    ang=np.sort(np.arctan2(p[:,:,0],p[:,:,1]))
    gap=np.diff(np.c_[ang,ang[:,0]+2*np.pi],axis=1).max(-1)
    return float(np.mean(gap>2.80))


def smooth(pts,passes=3):
    # Adaptive anti-shrinkage update. Preserve low-curvature and near-planar patches.
    z=pts.copy()
    for step in range(passes):
        d,i=Tree(z).query(z,k=42)
        a=z[i]-z[:,None]
        w=np.exp(-.5*(d/1.5)**2);w/=w.sum(1,keepdims=True)
        mu=(a*w[:,:,None]).sum(1)
        v=a-mu[:,None]
        lam,e=np.linalg.eigh(v.transpose(0,2,1)@(w[:,:,None]*v))
        n=e[:,:,0]
        adj=dot(a+mu[i],n[i])[:,:,None]*n[i]
        shift=.55*dot(mu,n)[:,None]*n+.45*(adj*w[:,:,None]).sum(1)
        shift-=.72*(shift[i]*w[:,:,None]).sum(1)
        gain=np.clip((np.sqrt(lam[:,0])-.07)/.16,.10,1.)
        z=pts+cap(z-pts+gain[:,None]*cap(shift,.55),1.05)
    return z


def local_surface(data,pack,dr):
    o,g,fit,x,d,r,v,a,b,f,delta,arches=pack
    factor=np.clip((1-fit.min()/fit[0])/.12,0,1)*np.clip((1.25-fit.min())/.38,0,1)
    y=g+factor*delta+.64*dr
    keep=(d<1.95)&(r>.70)
    extra=(f<.44)&(b>.88)&(a>1.25)
    z=np.vstack([y,x[keep],v[extra]])
    proj=refine(z,24)
    z[:len(y)]+=np.clip((3.6-Tree(o).query(y)[0])/1.5,.2,1.)[:,None]*(proj[:len(y)]-y)
    z[len(y):]=proj[len(y):]
    sel=attached(o,z,1.41)
    if sel.sum()>=32768:z=z[sel]
    before=len(z)
    z=np.vstack([z,*arches])
    ids=fps(z,32768)
    return z[ids],ids>=before,dict(rim=int(keep.sum()),interior=int(extra.sum()))


def guided_surface(data,native,arches):
    o,qs,g,fit,p,take,dist,agree,near_g,d2,collar=spine(data,native)
    mask=(dist<3.20)|(d2<2.)|(agree<2.4)
    z=p[mask]
    di,j=Tree(g).query(z)
    z=z+.18*np.clip((4.-di)/2.5,0,1)[:,None]*(g[j]-z)
    z=np.vstack((z,collar))
    for it in range(2):z=refine(z,35)
    z=z[attached(o,z,1.5)]
    if len(z)<32768:
        ii=Tree(z).query(z,k=4)[1]
        z=np.vstack([z,.5*(z+z[ii[:,-1]]),.5*(z+z[ii[:,1]])])
    before=len(z)
    z=np.vstack([z,*arches])
    ids=fps(z,32768)
    return z[ids],ids>=before,dict(rim=len(collar),interior=int(mask.sum()))


def sample(data,source,iters=3):
    pts,part,info=source
    for _ in range(3):pts=move_samples(pts)
    if iters:pts=smooth(pts,iters)
    o=data['obs'];p=np.vstack((o,pts*float(data['h'])))
    idx=fps(p,16384)
    x=p[idx]
    gap=boundary(x)
    d=Tree(x).query(o)[0]
    info.update(gap=gap,rms=float(np.sqrt(np.mean(d*d))),maximum=float(d.max()))
    return p,idx,np.r_[np.zeros(len(o),bool),part],info


def alternatives(data,native,log):
    pack=prepare(data,native)
    dr=detail_g(pack[1],float(data['h']),log)
    a=local_surface(data,pack,dr)
    b=guided_surface(data,native,pack[-1])
    return a,b


def decide(local,guide):
    # 5% less one-sided boundary, with similar RMS and worst scan deviation.
    return (guide['gap']<.95*local['gap'] and guide['rms']<=1.02*local['rms'] and guide['maximum']<=1.02*local['maximum'])


