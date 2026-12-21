"""Shared PLY output, deterministic mixed FPS and hashes."""
from pathlib import Path
import ctypes, hashlib
import numpy as np

def fps(points, n, library=None):
    """Start at index zero, use float32 and break exact ties in favor of the largest index."""
    p = np.ascontiguousarray(points, dtype=np.float32)
    if not 0 < n <= len(p) or p.shape != (len(p), 3) or not np.isfinite(p).all():
        raise ValueError("Invalid FPS input")
    ids = np.empty(n, dtype=np.intp)
    if library is not None:
        call = ctypes.CDLL(str(Path(library).resolve())).fps3
        call.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        call.restype = ctypes.c_int
        if call(p.ctypes.data, len(p), n, ids.ctypes.data):
            raise RuntimeError("Native FPS failed")
    else:
        # Bitwise equivalent to exact_fps.cpp compiled with -ffp-contract=off.
        xyz = np.ascontiguousarray(p.T)
        ids[0] = 0
        nearest = np.full(len(p), np.inf, dtype=np.float32)
        for i in range(1, n):
            d = xyz - xyz[:, ids[i - 1], None]
            np.square(d, out=d)
            np.minimum(nearest, d[0] + d[1] + d[2], out=nearest)
            ids[i] = len(p) - 1 - np.argmax(nearest[::-1])
    return ids


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,xyz,generated):
    rec=np.empty(len(xyz),dtype=[('xyz','<f8',3),('rgb','u1',3)])
    rec['xyz']=xyz
    rec['rgb']=np.where(generated[:,None],[235,125,42],[50,136,191])
    hd=['ply','format binary_little_endian 1.0',f'element vertex {len(xyz)}',
        'property double x','property double y','property double z',
        'property uchar red','property uchar green','property uchar blue','end_header']
    with path.open('xb')as f:
        f.write(('\n'.join(hd)+'\n').encode())
        rec.tofile(f)

