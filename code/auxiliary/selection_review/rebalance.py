"""Resample candidate unions at the frozen single-source count, never using GT for selection."""
from compare import (np,Path,read,os,sys,ProcessPoolExecutor,time,json,cKDTree,STATS,
                     TMP,CACHE,KEYS,fps,_extend,pool,samples,ground,score,EVAL,FIXED)
DEST=TMP/'rebalance'
DEST.mkdir(exist_ok=True)
def rebalance(z):
    obs=z['obs'];q=z['q']; core=z['core']; extra=z['extra']
    keep=core|extra; h=float(z['h']); selector=np.flatnonzero(keep)
    b=q[keep]; n=len(b)
    occupied=np.vstack((obs,b))
    p=pool(z)
    d2=p['dist'][:,1]
    d0=np.concatenate([z[f's{s}_d'][:,0] for s in (43,44,45)])
    c=p['c'];ratio=p['ratio']
    agree=(c>0)&(ratio+.25*np.log(np.maximum(c,1e-12))>0)&(p['other'][:,1]<=2)
    modes={'broad':agree, 'close':agree&(d2<=h),
           'novel':agree&(d0>h)&(d2<=h), 'precise':agree&(d2<=h*.5)}
    results={}
    for name,pool_mask in modes.items():
        ids=np.flatnonzero(_extend(occupied,p['points'],np.zeros(len(c),bool),pool_mask,c,h))
        alt=p['points'][ids]
        combined=np.vstack((b,alt))
        item=np.concatenate([np.full(len(b),42),p['role'][ids]])
        index=np.concatenate([selector,p['index'][ids]])
        allids=np.sort(fps(combined,n)).astype(np.intp)
        # Compare spreading all points vs keeping the primary high-confidence surface intact.
        subset=np.r_[np.flatnonzero(extra[keep]),np.arange(n,n+len(alt),dtype=np.intp)]
        take=subset[fps(combined[subset],int(extra.sum()))]
        coreids=np.sort(np.r_[np.flatnonzero(core[keep]),take])
        for kind,idx in [('redistribute',allids),('protect',coreids)]:
            assert len(np.unique(idx))==n
            results[kind+'_'+name]=(combined[idx],item[idx],index[idx])
    return results
def test(key):
    start=time.time()
    z=dict(np.load(CACHE/(key+'.npz')))
    obs=z['obs'];options=rebalance(z)
    lock=obs[fps(obs,EVAL-FIXED)]
    lock2=obs[fps(obs,EVAL-min(int(z['core'].sum()),10240))]
    ref=ground(key,obs)
    store=[];store_dir=DEST/key;store_dir.mkdir(exist_ok=True)
    for name,(cloud,roles,ids) in options.items():
        for protocol,locked in [('mixed',None),('fixed',lock),('paired',lock2)]:
            ev,new=samples(obs,cloud,locked,protocol)
            yes=int(new.sum())
            if locked is not None:np.testing.assert_array_equal(ev[~new],locked)
            row=dict(key=key,method=name,protocol=protocol,observed_fps=EVAL-yes,added_fps=yes,before_fps=len(cloud),
                     scan_to_gt_p95_pct=ref[3]/ref[2],missing_count=len(ref[4]),**score(obs,ev,ev[new],ref))
            if protocol=='mixed':
                np.savez(store_dir/(name+'.npz'),ev=ev,is_new=new,roles=roles,ids=ids)
            store.append(row)
    other=read(STATS/key/'scores.json')
    for protocol in ('mixed','fixed','paired'):
        r=next(s for s in store if s['protocol']==protocol and s['method']=='protect_broad')
        s=next(s for s in other if s['protocol']==protocol and s['method']=='swap_strict')
        for metric in ('coverage','UCD_x10000','UHD_x100','inlier'):
            assert r[metric]==s[metric]
    (store_dir/'scores.json').write_text(json.dumps(store,indent=2))
    print(key,'validated',len(store),'rows',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(test,sys.argv[1:] or KEYS))
