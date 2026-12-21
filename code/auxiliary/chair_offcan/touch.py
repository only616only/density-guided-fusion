"""Assess 3D front-surface continuity; no projected or reference masks used.

A path goes from lower back (high y) to seat (large w) in overlapping lateral
slices. Report the minimum possible largest spacing along any such path.
A lower value means more continuous at the same number of points, not accuracy.
"""
from eval_chair import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
def minimax(X):
    start=np.where((X[:,1]>-.014)&(X[:,2]<-.014))[0]
    end=np.where((X[:,2]>.038)&(X[:,1]<-.025))[0]
    if not len(start) or not len(end):return np.inf
    # Add virtual source and terminal, connected only to candidate surface endpoints.
    from scipy.spatial.distance import pdist,squareform
    dm=squareform(pdist(X))
    n=len(X)
    mat=np.zeros((n+2,n+2));mat[:-2,:-2]=dm
    mat[start,n]=1e-6;mat[end,n+1]=1e-6
    tr=minimum_spanning_tree(csr_matrix(mat)).tocoo()
    near=[[]for i in range(n+2)]
    for a,b,d in zip(tr.row,tr.col,tr.data):
        near[a].append((b,d));near[b].append((a,d))
    to_visit=[(n,0)];seen=set()
    while to_visit:
        a,r=to_visit.pop()
        if a==n+1:return r
        seen.add(a)
        for b,d in near[a]:
            if b not in seen:to_visit.append((b,max(r,d)))
    return np.inf
def assess_path(name,x):
    y=x[:,1]
    u=(x[:,0]-x[:,2])/np.sqrt(2)
    w=(x[:,0]+x[:,2])/np.sqrt(2)
    # The rear face (w<-.11) and underside (y<-.105) cannot be used as shortcuts.
    mask=(w>-.11)&(w<.069)&(y>-.105)&(y<.012)
    q=np.column_stack((u,y,w))
    vals=np.array([minimax(q[mask & (np.abs(u-center)<.02)]) for center in np.arange(-.16,.161,.02)])
    return dict(name=name,n=len(x),bridged_1D=int(np.sum(vals<=DIAG*.01)),bridged_125D=int(np.sum(vals<=DIAG*.0125)),
          bridged_150D=int(np.sum(vals<=DIAG*.015)),max_pctD=round(100*float(vals.max())/DIAG,2),mean_pctD=round(100*float(vals.mean())/DIAG,2),
          values_pctD=' '.join(str(v) for v in (vals*100/DIAG).round(2)))
def run():
    rows=[assess_path(k,REF[k])for k in ['gt','ComPC']]
    rows.append(assess_path('old',read(BASE/(KEY+'_previous.ply'))))
    rows.append(assess_path('proposal',read(BASE/(KEY+'_proposal.ply'))))
    for arg in sys.argv[1:]:
        path=Path(arg)
        if path.is_dir():path=path/'eval16384.ply'
        rows.append(assess_path(str(path),read(path)))
    out=csv.DictWriter(sys.stdout,list(rows[0]),lineterminator='\n')
    out.writeheader();out.writerows(rows)
if __name__=='__main__':run()
