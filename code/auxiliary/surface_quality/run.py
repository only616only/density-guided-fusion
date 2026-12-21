"""Rebuild mixed-FPS clouds from the frozen four registered hypotheses. No reference needed."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from surface import complete
from sampling import fps


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, xyz, generated):
    rec = np.empty(len(xyz), dtype=[('xyz', '<f8', 3), ('rgb', 'u1', 3)])
    rec['xyz'] = xyz
    rec['rgb'] = np.where(generated[:,None], [235, 125, 42], [50, 136, 191])
    head = ['ply','format binary_little_endian 1.0',f'element vertex {len(xyz)}',
            'property double x','property double y','property double z',
            'property uchar red','property uchar green','property uchar blue','end_header']
    with path.open('wb') as stream:
        stream.write(('\n'.join(head)+'\n').encode())
        rec.tofile(stream)


def process(pair):
    path, out = pair
    dest = out/path.stem
    if dest.exists():
        raise FileExistsError(f'Choose a fresh output directory. Already exists: {dest}')
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    native, idx, log = complete(data)
    scan = data['obs']
    np.testing.assert_array_equal(native[:len(scan)], scan)
    assert np.isfinite(native).all() and len(np.unique(native[idx], axis=0)) == 16384
    dest.mkdir(parents=True)
    write(dest/'native.ply', native, np.arange(len(native)) >= len(scan))
    write(dest/'eval16384.ply', native[idx], idx >= len(scan))
    np.savez(dest/'origin.npz', **log)
    record = dict(scene=path.stem, obs_n=len(scan), previous_additions=len(data['base_ids']),
                  guide=int(log['guide']), anchors=len(log['roles']), kept=len(log['kept']),
                  new_native=len(native)-len(scan), new_evaluation=int((idx >= len(scan)).sum()),
                  seam_proposals=log['seam_pool_n'], input_sha256=sha(path),
                  sha256={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/'record.json').write_text(json.dumps(record,indent=2))
    print(path.stem,record['new_native'],record['new_evaluation'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('inputs',type=Path,help='Input .npz, or directory of frozen inputs')
    ap.add_argument('output',type=Path)
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    paths=sorted(args.inputs.glob('*.npz')) if args.inputs.is_dir() else [args.inputs]
    if not paths: raise FileNotFoundError(args.inputs)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(process, [(p,args.output) for p in paths]))
