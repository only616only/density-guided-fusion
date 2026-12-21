from scipy.spatial import cKDTree as Tree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np
LINKS=(1.5,1.2)
PLANE_RADII=(1.25,1.55,1.85)
def masks(gt, scan, scale):
    # Match the physical scan band and missing region used by the release.
    distinct = np.unique(scan, axis=0)
    obs = Tree(distinct)
    distance, nearest = obs.query(gt)
    local = obs.query(distinct, k=[9])[0].ravel()
    cutoff = np.quantile(Tree(gt).query(scan)[0], .95)
    band = np.maximum(cutoff, 3*local/np.sqrt(8))[nearest]
    return {'seam': (distance > band) & (distance <= band + scale),
            'missing': distance > band + scale}


def edges(gt, scale):
    # 12 mutually nearest reference neighbors, with a physical distance cap.
    dist, idx = Tree(gt).query(gt, k=13)
    if np.min(dist[:, 1]) <= 0:
        raise ValueError('Duplicate reference points')
    i = np.repeat(np.arange(len(gt)), 12)
    j = idx[:, 1:].ravel()
    d = dist[:, 1:].ravel()
    use = (i < j) & (d <= dist[j, -1]) & (d <= max(LINKS)*scale)
    i, j, d = i[use], j[use], d[use]
    # Avoid edges transverse to either reliable local tangent.
    q = gt[idx]
    q = q - q.mean(axis=1, keepdims=True)
    eig, vec = np.linalg.eigh(q.transpose(0,2,1) @ q)
    reliable = (eig[:,0] < .15*eig[:,1])
    normals = vec[:,:,0]
    delta = (gt[j] - gt[i])/d[:,None]
    keep = np.ones(len(i), dtype=bool)
    for v in (i, j):
        projection = np.abs(np.einsum('ij,ij->i',delta,normals[v]))
        keep &= ~reliable[v] | (projection <= .6)
    return i[keep], j[keep], d[keep]/scale


def component_stats(graph, missed, region_n):
    ids = np.flatnonzero(missed)
    if not len(ids):
        return 0, 0., 0., 0
    n, labels = connected_components(graph[ids][:,ids], directed=False)
    counts = np.bincount(labels)
    largest = int(counts.max())
    return largest, 100*largest/region_n, float(100*counts[counts>=10].sum()/region_n), n


def neighbor_stats(x, pred, centers, scale):
    """Use ALL predicted points within each physical ball, including the center.

    Grouping by count enables batched SVD on unpadded data. Empty or small
    neighborhoods do not contribute a zero to RMS. Their fraction is separate.
    """
    result = {}
    for factor in PLANE_RADII:
        label = str(round(factor * 100))
        groups = pred.query_ball_point(centers, r=factor*scale, return_sorted=False)
        sizes = np.fromiter(map(len, groups), dtype=np.int64, count=len(centers))
        assert sizes.min() >= 1
        eligible = sizes >= 6
        if not eligible.any():
            raise ArithmeticError('No six-point neighborhoods')
        rms = np.full(len(centers), np.nan)
        for count in np.unique(sizes[eligible]):
            ii = np.flatnonzero(sizes == count)
            data = x[np.array(groups[ii].tolist(), dtype=np.intp)]
            local = data - data.mean(axis=1, keepdims=True)
            # The minimum singular value divided by sqrt(n) is the
            # orthogonal RMS residual about the PCA least-squares plane.
            rms[ii] = np.linalg.svd(local, compute_uv=False)[:, -1] / np.sqrt(count) / scale
        assert np.array_equal(np.isfinite(rms), eligible)
        result['plane_valid_n_'+label] = int(eligible.sum())
        result['plane_rms_'+label] = float(np.median(rms[eligible]))
        result['plane_p95_'+label] = float(np.quantile(rms[eligible], .95))
        result['sparse_n_'+label] = int((~eligible).sum())
        result['sparse_pct_'+label] = float(100*np.mean(~eligible))
        # Direct radius and covariance cross-check for selected centers.
        for i in np.linspace(0,len(centers)-1,7,dtype=int):
            neighbors = x[np.linalg.norm(x-centers[i],axis=1) <= factor*scale]
            assert len(neighbors)==sizes[i]
            if eligible[i]:
                centered = neighbors - neighbors.mean(axis=0)
                first = np.linalg.eigvalsh(centered.T@centered/len(neighbors))[0]
                np.testing.assert_allclose(rms[i], np.sqrt(max(first,0))/scale, rtol=1e-8, atol=1e-8)
    return result


