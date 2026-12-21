"""Diagnostic of contiguous uncovered reference samples after fixed-budget evaluation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree as Tree

BASE = Path(__file__).resolve().parents[2]/'output'/'点云质量优化_20261215'
METHODS = ('ComPC', 'Current', 'New')
TOLS = (1.0, 1.25)
LINKS = (1.5, 1.2)
ZONES = ('seam', 'missing')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ply(path):
    head, body = re.split(br'end_header\r?\n', path.read_bytes(), maxsplit=1)
    header = head.decode('ascii').replace('\r', '')
    n = int(re.search(r'element vertex (\d+)', header)[1])
    props = re.findall(r'property (\w+) (\w+)', header.split('element vertex ')[1].split('element ')[0])
    if n != 16384:
        raise ValueError(f'{path} has {n} points, expected 16384')
    if 'format ascii 1.0' in header:
        names = [k for _, k in props]
        return np.loadtxt(io.BytesIO(body), dtype='f8', max_rows=n, usecols=[names.index(c) for c in 'xyz'])
    if 'format binary_little_endian 1.0' not in header:
        raise ValueError(f'{path} requires ASCII or little-endian binary PLY')
    types = {'double':'<f8','float':'<f4','uchar':'u1','int':'<i4','uint':'<u4','float32':'<f4','float64':'<f8','uint8':'u1'}
    a = np.frombuffer(body, dtype=[(k, types[t]) for t, k in props], count=n)
    return np.column_stack([a[c] for c in 'xyz']).astype('f8')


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


def scene(base, new, key, record, check):
    file = base/'reference'/(key+'.npz')
    if sha(file) != record['reference_sha256']:
        raise ValueError('Reference checksum differs for '+key)
    with np.load(file, allow_pickle=False) as z:
        gt, scan, compc = z['gt'], z['scan'], z['ComPC']
    scale = float(np.linalg.norm(np.ptp(gt, axis=0)) / 100)
    zones = masks(gt, scan, scale)
    if not all(zone.any() for zone in zones.values()):
        raise ValueError('Empty zone for '+key)
    i,j,d = edges(gt,scale)
    graphs = {}
    for cap in LINKS:
        chosen = (d <= cap)
        graphs[cap] = csr_matrix((np.ones(chosen.sum(),dtype='u1'),(i[chosen], j[chosen])),
                                 shape=(len(gt), len(gt)))
    out = []
    for method, cloud in zip(METHODS, (compc, ply(base/'clouds'/key/'eval16384.ply'), ply(new/key/'eval16384.ply'))):
        if (cloud.shape != (16384,3) or not np.isfinite(cloud).all()
                or len(np.unique(cloud, axis=0)) != 16384):
            raise ValueError(f'{key} {method} requires 16,384 distinct finite XYZ points')
        residual = Tree(cloud).query(gt)[0]/scale
        if check and method in ('Current','ComPC'):
            row = check[(key, 'New' if method=='Current' else 'ComPC')]
            for zone, expected in (('seam','seam'),('missing','recall')):
                found = 100*np.mean(residual[zones[zone]]<=1.)
                np.testing.assert_allclose(found, float(row[expected]), rtol=0, atol=1e-10)
        for tol in TOLS:
            for cap in LINKS:
                row = dict(key=key, dataset=record['dataset'], scene=record['scene'], variant=method,
                           threshold_pct_D=tol, edge_cap_pct_D=cap)
                for label, mask in zones.items():
                    count = int(mask.sum())
                    missed = mask & (residual > tol)
                    largest, frac, clusters, n = component_stats(graphs[cap], missed, count)
                    vals = dict(ref_n=count, missed_n=int(missed.sum()), missed_pct=100*missed.sum()/count,
                                largest_n=largest, largest_pct=frac, cluster10_pct=clusters,
                                components=n, distance95_pct_D=np.quantile(residual[mask], .95))
                    row.update({label+'_'+k:v for k,v in vals.items()})
                out.append(row)
    return out


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    means, wins = [], []
    for data in ('All','Redwood','Synthetic'):
        for tol in TOLS:
            for cap in LINKS:
                selected = [r for r in rows if (data=='All' or r['dataset']==data)
                            and r['threshold_pct_D']==tol and r['edge_cap_pct_D']==cap]
                if not selected:
                    continue
                lookup = {}
                for method in METHODS:
                    records = [r for r in selected if r['variant']==method]
                    lookup[method] = {r['key']:r for r in records}
                    row = dict(dataset=data, variant=method, scenes=len(records), threshold_pct_D=tol, edge_cap_pct_D=cap)
                    row.update({k:float(np.mean([r[k] for r in records])) for k in list(records[0])[6:]})
                    means.append(row)
                for other in METHODS[:2]:
                    for label in ZONES:
                        for name in ('missed_pct','largest_pct','cluster10_pct','distance95_pct_D'):
                            metric = label+'_'+name
                            delta = np.array([r[metric] - lookup[other][k][metric] for k,r in lookup['New'].items()])
                            wins.append(dict(dataset=data, baseline=other, metric=metric, threshold_pct_D=tol, edge_cap_pct_D=cap,
                                             mean_delta=delta.mean(), wins=int((delta < -1e-10).sum()),
                                             ties=int((np.abs(delta)<=1e-10).sum()), losses=int((delta>1e-10).sum())))
    return means, wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--keys', nargs='+', help='Select a subset explicitly. All scenes by default.')
    args = parser.parse_args()
    catalog = json.loads((args.base/'reference/index.json').read_text())
    with (args.base/'metrics/metrics.csv').open(encoding='utf-8-sig') as f:
        check = {(r['key'],r['variant']):r for r in csv.DictReader(f)}
    keys = list(dict.fromkeys(args.keys or catalog.keys()))
    rows = []
    for key in keys:
        rows.extend(scene(args.base, args.new, key, catalog[key], check))
    means, wins = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in [('gaps',rows),('means',means),('wins',wins)]:
        main_rows = [r for r in table if r['threshold_pct_D']==TOLS[0] and r['edge_cap_pct_D']==LINKS[0]]
        save(args.out/(name+'.csv'), main_rows)
        save(args.out/(name+'_sensitivity.csv'), table)
        if name=='means':
            print('dataset variant scenes seam_missed_pct seam_largest_pct missing_missed_pct missing_largest_pct')
            for r in main_rows:
                print(r['dataset'],r['variant'],r['scenes'],*[round(r[c],3) for c in
                      ('seam_missed_pct','seam_largest_pct','missing_missed_pct','missing_largest_pct')])


if __name__ == '__main__':
    main()
