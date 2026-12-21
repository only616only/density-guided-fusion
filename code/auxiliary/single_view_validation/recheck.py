"""Portable verification of three methods at 16,384 points, independent of generation."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT/'reference'
VARIANTS = ('ComPC', 'Previous', 'New')
PLANE_RADII = (1.25, 1.55, 1.85)  # percent of GT bounding-box diagonal
SUPPORT_RADII = (0.8, 1.0, 1.2)
MAIN_COLS = ('n','far','seam_n','missing_n','UCD','UHD','recall','precision','F1',
             'recall05','recall2','seam','hit','bad2','p95_error','spacing','spacing95',
             'rough','rough95','variation','uneven')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def points(path, *, ascii_required=False, expected=None):
    if path.suffix == '.npy' and not ascii_required:
        a = np.load(path, allow_pickle=False)
    else:
        header, raw = re.split(br'end_header\r?\n', path.read_bytes(), maxsplit=1)
        header = header.decode('ascii').replace('\r', '')
        n = int(re.search(r'element vertex (\d+)', header)[1])
        props = re.findall(r'property (\w+) (\w+)', header.split('element vertex ')[1].split('element ')[0])
        names = [col for _, col in props]
        if 'format ascii 1.0' in header:
            # Read the textual coordinates directly as doubles despite a float PLY header.
            a = np.loadtxt(io.BytesIO(raw), dtype=np.float64, max_rows=n,
                           usecols=tuple(names.index(c) for c in 'xyz'))
        else:
            assert not ascii_required and 'format binary_little_endian 1.0' in header
            types = {'double':'<f8', 'float':'<f4', 'uchar':'u1', 'int':'<i4', 'uint':'<u4'}
            vertex = np.frombuffer(raw, dtype=[(name, types[t]) for t, name in props], count=n)
            a = np.column_stack([vertex[name] for name in 'xyz'])
        assert len(a) == n
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or (expected and len(a) != expected):
        raise ValueError(f'{path}: invalid coordinates or shape {a.shape}')
    return np.ascontiguousarray(a, dtype=np.float64)


def path_for(new, key):
    if '{key}' in new:
        return Path(new.replace('{key}', key))
    paths = [Path(new) / key / 'eval16384.ply', Path(new) / (key + '.npy')]
    matches = [p for p in paths if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected exactly one output for {key}, checked {paths}')
    return matches[0]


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


def scene(job):
    key, new_path, record = job
    path = WORK/(key+'.npz')
    assert sha(path)==record['reference_sha256']
    with np.load(path) as data:
        gt = data['gt']
        scan = data['scan']
        variants = [data['ComPC'],data['Previous'],points(new_path,expected=16384)]
    assert all(a.shape == (16384,3) and np.isfinite(a).all() for a in variants)
    scale = float(np.linalg.norm(gt.max(axis=0)-gt.min(axis=0)) / 100)
    distinct = np.unique(scan, axis=0)
    obs = cKDTree(distinct)
    complete = cKDTree(gt)
    local = obs.query(distinct, k=9)[0][:,-1]
    cutoff = np.quantile(complete.query(scan)[0], .95)
    radius = np.maximum(3*local/np.sqrt(8), cutoff)

    def partition(a):
        dist, site = obs.query(a)
        far = dist > radius[site]+scale
        seam = (dist > radius[site]) & ~far
        np.testing.assert_array_equal(far, (dist-radius[site])>scale)
        return far, seam

    missing_mask, seam_mask = partition(gt)
    missing = gt[missing_mask]
    missing_tree = cKDTree(missing)
    assert len(missing) and seam_mask.any()
    result = []
    for label, x in zip(VARIANTS, variants):
        pred = cKDTree(x)
        residual = pred.query(scan)[0]
        far_mask, near_mask = partition(x)
        far = x[far_mask]
        assert len(far)
        distances = pred.query(missing,k=[1,3])[0]/scale
        query_to_pred = distances[:,0]
        d3 = distances[:,1]
        pred_to_missing = missing_tree.query(far)[0]/scale
        pred_to_gt = complete.query(far)[0]/scale
        recall = 100*np.mean(query_to_pred <= 1)
        precision = 100*np.mean(pred_to_missing <= 1)
        seam_cov = 100*np.mean(pred.query(gt[seam_mask])[0] <= scale)
        knn, indices = pred.query(far,k=12)
        patches = x[indices]
        singular = np.linalg.svd(patches-patches.mean(axis=1,keepdims=True),compute_uv=False)
        residual12 = singular[:,-1] / np.sqrt(12) / scale
        variation = singular[:,-1]**2 / np.maximum(np.sum(singular**2,axis=1),1.2e-23)
        spacing = knn[:,6] / scale
        row = dict(key=key, dataset=record['dataset'], scene=record['scene'], variant=label, n=len(x),
                   unique_n=len(np.unique(x,axis=0)), far=len(far), seam_n=int(near_mask.sum()), missing_n=len(missing),
                   UCD=1e4*np.mean(residual**2), UHD=100*residual.max(), recall=recall, precision=precision,
                   F1=2*recall*precision/max(precision+recall,1e-20),
                   recall05=100*np.mean(query_to_pred <= .5),recall2=100*np.mean(query_to_pred <= 2),
                   seam=seam_cov, hit=100*np.mean(pred_to_gt <= 1), bad2=100*np.mean(pred_to_gt > 2),
                   p95_error=np.quantile(pred_to_gt,.95), spacing=np.median(spacing), spacing95=np.quantile(spacing,.95),
                   rough=np.median(residual12), rough95=np.quantile(residual12,.95),
                   variation=100*np.median(variation), uneven=100*np.mean(variation>.08))
        for factor in SUPPORT_RADII:
            tag = str(round(factor*100))
            counts = pred.query_ball_point(missing,r=scale*factor,return_length=True)
            np.testing.assert_array_equal(counts>=3,d3<=factor)
            row['support3_n_'+tag] = int((counts>=3).sum())
            row['support3_pct_'+tag] = 100*np.mean(counts>=3)
        row.update(neighbor_stats(x,pred,far,scale))
        result.append(row)
    return result
def aggregate(rows):
    groups = []
    comparisons = []
    low = ['UCD','UHD','rough','rough95','spacing','spacing95','bad2','p95_error','uneven','variation']
    high = ['F1','recall','precision','recall05','recall2','seam','hit']
    for f in PLANE_RADII:
        low.extend([tag+str(round(f*100)) for tag in ('plane_rms_','plane_p95_','sparse_pct_')])
    high.extend('support3_pct_'+str(round(f*100)) for f in SUPPORT_RADII)
    for data in ('Synthetic','Redwood','All'):
        subset=[r for r in rows if data=='All' or r['dataset']==data]
        lookup={}
        for variant in VARIANTS:
            records=[r for r in subset if r['variant']==variant]
            lookup[variant]={r['key']:r for r in records}
            assert len(records)==len(lookup[variant])=={'Synthetic':10,'Redwood':8,'All':18}[data]
            groups.append(dict(dataset=data,variant=variant,scenes=len(records),
                               **{field:float(np.mean([r[field] for r in records]))
                                  for field in list(records[0])[4:]}))
        for other in VARIANTS[:-1]:
            for column in low+high:
                delta=np.array([a[column]-lookup[other][key][column] for key,a in lookup['New'].items()])
                change=delta if column in high else -delta
                comparisons.append(dict(dataset=data,baseline=other,metric=column,
                                        better='higher' if column in high else 'lower',
                                        mean_delta_new_minus_baseline=delta.mean(),
                                        new_wins=int((change>1e-10).sum()),
                                        ties=int((np.abs(change)<=1e-10).sum()),
                                        new_losses=int((change< -1e-10).sum())))
    return groups,comparisons



if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--new',default=str(ROOT/'clouds'))
    ap.add_argument('--out',type=Path,default=ROOT/'recheck')
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    lookup=json.loads((WORK/'index.json').read_text())
    jobs=[(k,path_for(args.new,k),record) for k,record in lookup.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=sum(pool.map(scene,jobs),[])
    assert len(rows)==54 and all(r['unique_n']==16384 for r in rows)
    means,wins=aggregate(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'metrics.csv',rows)
    write_csv(args.out/'means.csv',means)
    write_csv(args.out/'wins.csv',wins)
    ref=read_csv(ROOT/'metrics/metrics.csv')
    assert len(ref)==len(rows)
    for a,b in zip(rows,ref):
        for field in list(a)[:4]:
            assert a[field]==b[field]
    errors={field:max(abs(float(a[field])-float(b[field])) for a,b in zip(rows,ref)) for field in list(rows[0])[4:]}
    (args.out/'max_errors.json').write_text(json.dumps(errors,indent=2))
    print('Verified',len(rows),'point clouds. Max absolute differences vs stored metrics:')
    print(json.dumps(errors,indent=2))
