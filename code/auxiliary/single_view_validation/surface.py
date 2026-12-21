"""Surface refinement after the previous dual-GMM and consensus patch stage.

All thresholds use h = diagonal(obs union primary) / 128.
Inputs are observations, four registered hypotheses and frozen gate fields only.
No scene name, reference object, evaluation score or competing output is consulted.
"""
import numpy as np
from scipy.spatial import cKDTree as Tree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sampling import fps


def dot(x, y):
    return np.einsum('...i,...i->...', x, y)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cap(x, m):
    return x / np.maximum(1, np.linalg.norm(x, axis=-1, keepdims=True) / m)


def extension_pool(z):
    """Reuse only masked-outside, positive-density proposals from the held-out fits."""
    h = float(z['h'])
    batches = []
    for role in (43, 44, 45):
        tag = f's{role}_'
        ratio, consensus = z[tag+'ratio'], z[tag+'c']
        dd = z[tag+'d'] / h
        ds = np.sort(dd, axis=1)
        accept = (consensus > 0) & (ratio + .25*np.log(np.maximum(consensus, 1e-12)) > 0)
        accept &= (ds[:, 1] < 1.4) & (dd[:, 0] > .76)
        rank = consensus + np.exp(-.6*np.square(ds[:, 0]) - .35*np.square(ds[:, 1]))
        batches.append((np.full(accept.sum(), role), z[tag+'idx'][accept], rank[accept]))
    return tuple(np.concatenate(v) for v in zip(*batches))


def gather(qs, roles, indices):
    pts = np.empty((len(roles), 3))
    assert np.isin(roles, [42, 43, 44, 45]).all()
    for r, q in enumerate(qs, 42):
        choose = roles == r
        pts[choose] = q[indices[choose]]
    return pts


def expand(base, obs, qs, roles, ids, rank):
    """Greedy suppression in confidence order, with no object-specific quota."""
    x = gather(qs, roles, ids)
    dist = Tree(np.vstack((base, obs))).query(x, distance_upper_bound=1.3)[0]
    a = np.flatnonzero(dist > 1.04)
    u = x[a]
    tree = Tree(u)
    used = np.zeros(len(a), bool)
    keep = []
    for i in np.argsort(-rank[a], kind='stable'):
        if used[i]:
            continue
        keep.append(i)
        used[tree.query_ball_point(u[i], .88)] = True
    return a[np.asarray(keep, dtype=int)]


def scan_conflict(obs, p, centers):
    """Approximate the observed side only where the four viewing estimates agree."""
    v = unit(obs.mean(0) - centers)
    d, ii = Tree(obs).query(p, k=24)
    q = obs[ii]
    c = q.mean(1)
    s = q - c[:, None]
    lam, e = np.linalg.eigh(s.transpose(0, 2, 1) @ s / 24)
    n = e[:, :, 0]
    n *= np.sign(n @ v.mean(0))[:, None]
    reliable = ((n @ v.T).min(1) > .32) & (lam[:, 0] < .15*lam[:, 1])
    off = p-c
    depth = dot(off, n)
    r = np.sqrt(np.maximum(0, dot(off, off) - depth*depth))
    inside = r < np.minimum(np.linalg.norm(s, axis=2).max(1)*.50, .8)
    front = inside & reliable & (depth > .18) & (depth < 5.)
    duplicate = (d[:, 0] < .85) | (inside & (np.abs(depth) < 1.08) & (d[:, 0] < 1.4))
    return front | duplicate


def anchors(obs, qs, centers, data):
    base_roles, base_ids = data['base_roles'], data['base_ids']
    base = gather(qs, base_roles, base_ids)
    roles, ids = data['pool_roles'], data['pool_indices']
    more = expand(base, obs, qs, roles, ids, data['pool_rank'])
    roles = np.r_[base_roles, roles[more]]
    ids = np.r_[base_ids, ids[more]]
    p = gather(qs, roles, ids)
    a = np.flatnonzero(~scan_conflict(obs, p, centers))
    t = Tree(np.vstack((p[a], obs)))
    degree = t.query_ball_point(p[a], 1.77, return_length=True) - 1
    a = a[degree >= 3]
    # Allow extra patches primarily at a frontier or where scan seams need support.
    old = a < len(base)
    dist = Tree(p[a[old]]).query(p[a], k=[1, 4, 10])[0]
    dscan = Tree(obs).query(p[a], distance_upper_bound=6)[0]
    a = a[old | (dist[:, 0] > 1.8) | (dscan < 3.2) | (dist[:, 1] > 1.95)]
    return p[a], roles[a], ids[a], a >= len(base)


def guide(obs, qs, p):
    trees = [Tree(q) for q in qs]
    error = np.asarray([t.query(obs)[0] for t in trees])
    risk = np.sqrt((np.minimum(error, 4)**2).mean(1))
    best = int(risk.argmin())
    dist, ids = trees[best].query(p)
    shift = (qs[best][ids]-p) * np.clip((4.2-dist)/2, 0, 1)[:, None]
    gain = np.clip((1-risk[best]/max(risk[0], 1e-15))/.15, 0, 1)
    return p+.72*shift*gain, risk, best+42


def regularize(points):
    """Five bounded local plane iterations followed by low-frequency shrinkage correction."""
    src = points.copy()
    p = points
    for _ in range(5):
        d, ix = Tree(p).query(p, k=24)
        g = p[ix] - p[:, None]
        w = np.exp(-.5*(d/1.43)**2)
        w /= w.sum(1, keepdims=True)
        u = (g*w[:, :, None]).sum(1)
        a = g-u[:, None]
        _, v = np.linalg.eigh(a.transpose(0, 2, 1) @ (a*w[:, :, None]))
        n = v[:, :, 0]
        normals = n[ix]
        t = g+u[ix]
        relax = (w[:, :, None]*normals*dot(t, normals)[:, :, None]).sum(1)
        step = .52*relax+.48*n*dot(u, n)[:, None]
        step -= .85*(step[ix]*w[:, :, None]).sum(1)
        p = src+cap(p-src+.89*cap(step, .63), 1.28)
    d, ix = Tree(p).query(p, k=35)
    w = np.exp(-.5*(d/1.45)**2)
    w /= w.sum(1, keepdims=True)
    return p+(w[:, :, None]*(src-p)[ix]).sum(1)


def keep_components(obs, points):
    ids = np.flatnonzero(Tree(obs).query(points, distance_upper_bound=1.6)[0] >= 1.6)
    g = points[ids]
    ids = ids[Tree(g).query_ball_point(g, 1.9, return_length=True) >= 4]
    g = points[ids]
    u, v = Tree(g).query_pairs(2.25, output_type='ndarray').T
    graph = coo_matrix((np.ones(len(u), dtype='u1'), (u, v)), shape=(len(g), len(g)))
    _, label = connected_components(graph, directed=False)
    close = Tree(obs).query(g, distance_upper_bound=2.25)[0] <= 2.25
    anchored = np.bincount(label, weights=close) > 0
    return ids[(np.bincount(label)[label] >= 24) | anchored[label]]


def densify(g, obs):
    """Interpolate short edges, add local tangent seam samples, project once."""
    d, js = Tree(g).query(g, k=13)
    ii, jj = np.nonzero((np.arange(len(g))[:, None] < js) & (d <= 2.25) & (d > .09))
    kk = js[ii, jj]
    x = np.vstack([g, (g[ii]+g[kk])/2])
    if len(x) < 36000:
        x = np.vstack([x, .75*g[ii]+.25*g[kk], .25*g[ii]+.75*g[kk]])
    t = Tree(obs)
    r, i = t.query(g, k=8, distance_upper_bound=2.5)
    ids = np.flatnonzero(r[:, -1] < 2.5)
    a, b = g[ids], obs[i[ids]].mean(1)
    neighbors = Tree(g).query(a, k=12)[1]
    delta = g[neighbors]-a[:, None]
    _, e = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta / 12)
    u = unit(b-a)
    valid = (np.abs(dot(u, e[:, :, 0])) < .48) & (dot(delta.mean(1), u) < -.08)
    x = np.vstack((x, (a[valid]+b[valid])/2))
    x = x[t.query(x, distance_upper_bound=.54)[0] > .54]
    indices = fps(x, min(len(x), 32768))
    x = x[indices]
    hood = x[Tree(x).query(x, k=16)[1]]
    center = hood.mean(1)
    offset = hood-center[:, None]
    normal = np.linalg.eigh(offset.transpose(0, 2, 1) @ offset)[1][:, :, 0]
    step = dot(center-x, normal)[:, None]*normal
    return x+step*.75, indices


def complete(data):
    obs, h = data['obs'], float(data['h'])
    raw = [data[str(s)] for s in (42, 43, 44, 45)]
    if not all(len(x) >= 35 and x.shape[1:] == (3,) and np.isfinite(x).all()
               for x in [obs]+raw) or not np.isfinite(h) or h <= 0:
        raise ValueError('Expected finite registered XYZ inputs and a positive geometric scale')
    centers = np.stack([x.mean(0) for x in raw])/h
    qs, o = [x/h for x in raw], obs/h
    p, roles, ids, extra = anchors(o, qs, centers, data)
    if len(p) < 35:
        raise ValueError('Insufficient supported anchors for the local surface fit')
    aligned, risk, best = guide(o, qs, p)
    q = regularize(aligned)
    kept = keep_components(o, q)
    if len(kept) < 35:
        raise ValueError('Too few supported sites for densification')
    dense, selected = densify(q[kept], o)
    # Freeze the pre-stitch coordinates in length units before the final boundary pass.
    joined, seam_ids, bridge_count = join_boundary(o, dense*h/h)
    native = np.vstack([obs, joined*h])
    idx = fps(native, 16384)
    log = dict(roles=roles, indices=ids, extension=extra, h=h, risk=risk, guide=best,
               original=p*h, aligned=aligned*h, smooth=q*h, kept=kept,
               dense_indices=selected, seam_indices=seam_ids, seam_pool_n=bridge_count, mixed_indices=idx, n_scan=len(obs))
    return native, idx, log


def join_boundary(obs, dense):
    """Taper generated points toward the scan plane and bridge supported boundary gaps."""
    tree = Tree(obs)
    r, i = tree.query(dense, k=18, distance_upper_bound=2.85+.64)
    selected = np.flatnonzero((r[:, 0] < 2.85) & np.isfinite(r[:, -1]))
    a = dense[selected]
    neighbors = obs[i[selected]]
    center = neighbors.mean(1)
    dv = neighbors - center[:, None]
    lam, e = np.linalg.eigh(dv.transpose(0, 2, 1) @ dv)
    n = e[:, :, 0]
    diff = a-center
    depth = dot(diff, n)
    tangent = np.sqrt(np.maximum(0, dot(diff, diff)-depth**2))
    valid = (lam[:, 0] < .24*lam[:, 1]) & ((tangent > .42) | (np.abs(depth) < 1.65))
    off = cap(depth[:, None]*n, 1.35)*np.clip((2.85-r[selected, 0])/(2.85-1.28), 0, 1)[:, None]
    b = a-.7*off*valid[:, None]
    g = dense.copy()
    g[selected] = b
    _, ii = tree.query(b, k=6)
    goal = obs[ii].mean(1)
    delta = goal-b
    length = np.linalg.norm(delta, axis=1)
    take = (length >= 1.1) & (length <= 2.85) & (np.abs(dot(unit(delta), n)) < .80) & valid
    mid = (b[take]+goal[take])*.5
    ok = (Tree(g).query(mid)[0] > .42) & (tree.query(mid)[0] > .42)
    joined = np.vstack([g, mid[ok]])
    ids = fps(joined, 32768) if len(joined) > 32768 else np.arange(len(joined))
    return joined[ids], ids, int(ok.sum())
