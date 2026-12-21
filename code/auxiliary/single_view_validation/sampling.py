from pathlib import Path
import ctypes
import numpy as np

def fps(x,n):
    if not (0<n<=len(x)): raise ValueError('Invalid FPS count')
    p=np.ascontiguousarray(x,dtype=np.float32)
    if not np.isfinite(p).all() or p.shape!=(len(x),3):raise ValueError('Invalid points')
    if not hasattr(fps,'call'):
        lib=Path(__file__).with_name('fps.so')
        if not lib.exists():
            from fpsample import fps_sampling
            return fps_sampling(p,n,start_idx=0).astype(np.intp)
        call=ctypes.CDLL(str(lib)).fps3
        call.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p]
        call.restype=ctypes.c_int
        fps.call=call
    idx=np.empty(n,dtype=np.intp)
    if fps.call(p.ctypes.data,len(x),n,idx.ctypes.data)!=0:
        raise RuntimeError('FPS failed')
    return idx

