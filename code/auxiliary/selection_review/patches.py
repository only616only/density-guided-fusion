"""Reallocate only locally redundant sites to connected, corroborated patches."""
from collections import deque
from compare import (np,Path,read,os,sys,ProcessPoolExecutor,time,json,cKDTree,STATS,
                     TMP,CACHE,KEYS,fps,_extend,pool,samples,ground,score,EVAL,FIXED)
from surface import sparse
DEST=TMP/'patches'
DEST.mkdir(exist_ok=True)

def redundant(obs,b,h,budget):
    # Check all affected sites, including the input. Protect existing sparse regions.
    xyz=np.vstack([b,obs])
    tree=cKDTree(xyz)
    near=tree.query_ball_point(b,1.5*h)
    count=tree.query_ball_point(xyz,1.5*h,return_length=True)-1
    order=np.argsort(-count[:len(b)],kind='stable')
    removed=np.zeros(len(b),bool)
    ids=[]
    for j in order:
        if len(ids)>=budget:break
        if count[j]<6:continue
        row=np.asarray(near[j])
        row=row[row!=j]
        row=row[(row>=len(b))|(~removed[np.minimum(row,len(b)-1)])]
        if (count[row]<4).any():continue
        # The site has to lie inside a dense neighbourhood rather than on its rim.
        if np.linalg.norm(xyz[row].mean(axis=0)-b[j])>.5*h:continue
        ids.append(j)
        count[row]-=1
        removed[j]=True
    return np.asarray(ids,dtype=np.intp)

def anchored(x,base,rank,h,budget):
    if not len(x) or not budget:return np.empty(0,dtype=np.intp)
    cs=cKDTree(x).query_ball_point(x,1.5*h)
    links=cKDTree(base).query_ball_point(x,1.5*h,return_length=True)
    # Explore connected sites from the retained surface in order of local support.
    import heapq
    pending=[(-rank[i],int(i)) for i in np.flatnonzero(links)]
    heapq.heapify(pending)
    live=np.zeros(len(x),bool)
    n=0
    while pending and n<budget:
        _,j=heapq.heappop(pending)
        if live[j] or links[j]+len(cs[j])-1<3:continue
        live[j]=True
        n+=1
        for k in cs[j]:
            if not live[k]:heapq.heappush(pending,(-rank[k],k))
    # Iteratively remove isolated points and check that all patches still attach.
    degree=np.array([links[j]+np.sum(live[r])-1 for j,r in enumerate(cs)])
    queue=deque(np.flatnonzero(live&(degree<3)))
    while queue:
        j=queue.popleft()
        if not live[j]:continue
        live[j]=False
        for k in cs[j]:
            if live[k]:
                degree[k]-=1
                if degree[k]<3:queue.append(k)
    attached=live&(links>0)
    queue=deque(np.flatnonzero(attached))
    while queue:
        j=queue.popleft()
        for k in cs[j]:
            if live[k] and not attached[k]:
                attached[k]=True
                queue.append(k)
    return np.flatnonzero(attached)

def select(z):
    obs=z['obs'];q=z['q']
    main=np.flatnonzero(z['core']|z['extra'])
    b=q[main]; h=float(z['h']); full=np.vstack((obs,b))
    p=pool(z); c=p['c']; r=p['ratio']
    # The source cloud is the first of the three held-out references for each alternate.
    source_dist=np.concatenate([z[f's{s}_d'][:,0] for s in (43,44,45)])
    qualified=(source_dist>h)&(p['dist'][:,1]<=h)&(p['other'][:,1]<=2)&(c>0)&(r+.25*np.log(np.maximum(c,1e-12))>0)
    qualified &= cKDTree(obs).query(p['points'],distance_upper_bound=2*h)[0]>=2*h
    added=np.flatnonzero(_extend(full,p['points'],np.zeros(len(c),bool),qualified,c,.8*h))
    # Limit the exchange to the size of the original secondary set.
    elim=redundant(obs,b,h,int(z['extra'].sum()))
    retain=np.ones(len(b),bool)
    retain[elim]=False
    take=added[anchored(p['points'][added],b[retain],c[added],h,len(elim))]
    retain[elim[len(take):]]=True
    preserved=b[retain]
    pts=np.vstack((preserved,p['points'][take]))
    assert len(pts)==len(b)
    if len(take):
        deg=cKDTree(pts).query_ball_point(p['points'][take],1.5*h,return_length=True)-1
        assert np.min(deg)>=3
    roles=np.r_[np.full(len(preserved),42),p['role'][take]]
    indices=np.r_[main[retain],p['index'][take]]
    return pts,roles,indices

def test(key,alternative=False):
    z=dict(np.load((TMP/'alternate' if alternative else CACHE)/(key+'.npz')))
    obs=z['obs']
    cloud,roles,ids=select(z)
    ref=ground(key,obs)
    lock=obs[fps(obs,EVAL-FIXED)]
    lock2=obs[fps(obs,EVAL-min(int(z['core'].sum()),10240))]
    store=[];store_dir=DEST/('extra' if alternative else 'main')/key;store_dir.mkdir(exist_ok=True,parents=True)
    for protocol,locked in [('mixed',None),('fixed',lock),('paired',lock2)]:
        if alternative and protocol=='paired':continue
        ev,new=samples(obs,cloud,locked,protocol);yes=int(new.sum())
        if locked is not None:np.testing.assert_array_equal(ev[~new],locked)
        row=dict(key=key,method='patch',protocol=protocol,observed_fps=EVAL-yes,added_fps=yes,before_fps=len(cloud),
                 scan_to_gt_p95_pct=ref[3]/ref[2],missing_count=len(ref[4]),**score(obs,ev,ev[new],ref))
        if protocol=='mixed':
            np.savez(store_dir/'patch.npz',ev=ev,is_new=new,roles=roles,ids=ids)
        store.append(row)
    (store_dir/'scores.json').write_text(json.dumps(store,indent=2))
    print(key,'alternate' if alternative else 'main',int((roles!=42).sum()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as executor:
        list(executor.map(test,KEYS))
        keys=['synthetic_'+name for name in ['teapot','max-planck','homer','stanford-bunny']]
        list(executor.map(test,keys,[True]*4))
