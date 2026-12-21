"""Adapter for the canonical three-coordinate, start-index-0 FPS protocol.

Build the library once in the run directory with:
    c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC exact_fps.cpp -o fps.so
"""
import ctypes
from pathlib import Path

import numpy as np
from fpsample import fps_sampling


def load_fps(library_path):
    library = ctypes.CDLL(str(Path(library_path).resolve()))
    call = library.fps3
    call.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
        ctypes.c_size_t,
        ctypes.c_size_t,
        np.ctypeslib.ndpointer(dtype=np.uintp, ndim=1, flags="C_CONTIGUOUS"),
    ]
    call.restype = ctypes.c_int

    def sample(points, count):
        points = np.ascontiguousarray(points, dtype=np.float32)
        if (points.ndim != 2 or points.shape[1] != 3 or not 1 <= count <= len(points)
                or not np.isfinite(points).all()):
            raise ValueError("Require finite N x 3 float32 coordinates and 1 <= count <= N")
        indices = np.empty(count, dtype=np.uintp)
        result = call(points, len(points), count, indices)
        if result:
            raise RuntimeError(f"Accelerated FPS returned {result}")
        return indices

    return sample


def verified_sampler(library_path, validation_clouds, count=16384):
    """Check every supplied cloud against this installation's fpsample."""
    sample = load_fps(library_path)
    for name, points in validation_clouds:
        expected = fps_sampling(points, count, start_idx=0)
        np.testing.assert_array_equal(sample(points, count), expected, err_msg=name)
    return sample
