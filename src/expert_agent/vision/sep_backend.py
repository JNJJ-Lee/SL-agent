"""Explicit SEP extraction boundary; legacy default, isolated stable pilot.

Only the child process resets the Windows CRT RNG. A single worker serializes
all its calls. Parent Python/NumPy/native RNG state and installed SEP stay intact.
No result cache, masks, thresholds or deblending parameters are changed.
"""
from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from threading import Lock

_pool = None
_pool_lock = Lock()


def _worker_extract(data, threshold, args, kwargs, sub_limit, pixstack):
    import sep
    sep.set_sub_object_limit(sub_limit)
    sep.set_extract_pixstack(pixstack)
    if os.name == 'nt':
        import ctypes
        crt = ctypes.CDLL('ucrtbase.dll')
        crt.srand.argtypes = [ctypes.c_uint]
        crt.srand.restype = None
        crt.srand(1)
    return sep.extract(data, threshold, *args, **kwargs)


def shutdown_isolated_sep():
    """Join only this module's worker; safe to call again after a new run."""
    global _pool
    with _pool_lock:
        current, _pool = _pool, None
    if current is not None:
        current.shutdown(wait=True, cancel_futures=False)


atexit.register(shutdown_isolated_sep)


def extract(data, threshold, *args, config, **kwargs):
    import sep
    backend = config.sep_extraction_backend
    if backend == 'legacy':
        return sep.extract(data, threshold, *args, **kwargs)
    if backend != 'isolated_seeded':
        raise ValueError('Unknown SEP extraction backend: ' + str(backend))
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=1,
                mp_context=multiprocessing.get_context('spawn'))
        future = _pool.submit(_worker_extract, data, threshold, args, kwargs,
                              sep.get_sub_object_limit(), sep.get_extract_pixstack())
    # Propagate errors, never silently fall back to nondeterministic extraction.
    return future.result()
