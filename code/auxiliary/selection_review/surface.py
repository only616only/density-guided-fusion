"""Conservative surface completion. Keep all primary selected points and add only supported surface sites."""
from compare import (np,Path,read,os,sys,ProcessPoolExecutor,time,json,cKDTree,STATS,
                     TMP,CACHE,KEYS,fps,_extend,pool,samples,ground,score,EVAL,FIXED)
DEST=TMP/'surface'
DEST.mkdir(exist_ok=True)
def surface_proposals(z):
    obs=z['obs'];q=z['q']
    primary_mask=z['core']|z['extra']
    primary=q[primary_mask]
    h=float(z['h'])
    fixed=np.vstack([obs,primary])
    p=pool(z)
    c=p['c']
    eligible=(p['other'][:,1]<=2)&(p['dist'][:,1]<=h)&(c>0)&(p['ratio']+.25*np.log(np.maximum(c,1e-12))>0)
    # At least three nearby sites from the retained surface, no point already covered.
    ix=np.flatnonzero(eligible)
    tree=cKDTree(fixed)
    d,idx=tree.query(p['points'][ix],k=8)
    allowed=(d[:,0]>=.8*h)&(d[:,2]<=1.5*h)
    ix=ix[allowed];local=fixed[idx[allowed]]
    center=local.mean(axis=1)
    local=(local-center[:,None,:])/h
    vals,axes=np.linalg.eigh(local.transpose(0,2,1)@local)
    residual=np.abs(np.sum((p['points'][ix]-center)*axes[:,:,0],axis=1))/h
    # Compare against a variant with neighbours only, and use the plane check for the primary test.
    variants={}
    for mode in ('neighbors','surface'):
        accept=np.zeros(len(c),bool)
        priority=c.copy()
        if mode=='surface':
            ok=(residual<=.35)&(vals[:,0]<=.25*vals[:,1])
            accept[ix[ok]]=True
            priority[ix]*=np.exp(-.5*(residual/.35)**2)
        else:
            accept[ix]=True
        take=_extend(fixed,p['points'],np.zeros(len(c),bool),accept,priority,.8*h)
        alt=p['points'][take]
        roles=np.concatenate((np.full(len(primary),42),p['role'][take]))
        ids=np.concatenate((np.flatnonzero(primary_mask),p['index'][take]))
        variants[mode]=(np.vstack([primary,alt]),roles,ids)
    return variants
def sparse(ev,new,h):
    d=cKDTree(ev).query(ev[new],k=4)[0][:,3]/h
    return dict(sparse_pct=float(100*np.mean(d>1.5)),d3_p95=float(np.quantile(d,.95)))
def test(key,alternative=False):
    base=TMP/'alternate' if alternative else CACHE
    z=dict(np.load(base/(key+'.npz')))
    obs=z['obs']
    options=surface_proposals(z)
    if alternative:
        options={'surface':options['surface']}
    ref=ground(key,obs)
    lock=obs[fps(obs,EVAL-FIXED)]
    lock2=obs[fps(obs,EVAL-min(int(z['core'].sum()),10240))]
    store=[];store_dir=DEST/('extra' if alternative else 'main')/key;store_dir.mkdir(exist_ok=True,parents=True)
    for name,(cloud,roles,ids) in options.items():
        for protocol,locked in [('mixed',None),('fixed',lock),('paired',lock2)]:
            if alternative and protocol=='paired':continue
            ev,new=samples(obs,cloud,locked,protocol)
            yes=int(new.sum())
            if locked is not None:np.testing.assert_array_equal(ev[~new],locked)
            row=dict(key=key,method=name,protocol=protocol,observed_fps=EVAL-yes,added_fps=yes,before_fps=len(cloud),
                     scan_to_gt_p95_pct=ref[3]/ref[2],missing_count=len(ref[4]),**score(obs,ev,ev[new],ref))
            if protocol=='mixed':
                np.savez(store_dir/(name+'.npz'),ev=ev,is_new=new,roles=roles,ids=ids)
            store.append(row)
    (store_dir/'scores.json').write_text(json.dumps(store,indent=2))
    print(key,'alternate' if alternative else 'main',*(str(k)+' '+str(int((p[1]!=42).sum())) for k,p in options.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as executor:
        list(executor.map(test,KEYS))
        keys=['synthetic_'+name for name in ['teapot','max-planck','homer','stanford-bunny']]
        list(executor.map(test,keys,[True]*4))
