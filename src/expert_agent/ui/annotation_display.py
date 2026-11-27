"""Display-only intensity transforms; never used for fitting or annotations."""
import numpy as np


def stretched_image(data, stretch='linear', percentiles=(1, 99.7)):
    values=np.asarray(data,dtype=np.float64)
    finite=values[np.isfinite(values)]
    low,high=np.percentile(finite,percentiles) if finite.size else (0.,1.)
    span=float(high-low)
    if not span>0:
        span=1.
    normalized=np.clip((np.nan_to_num(values,nan=low,posinf=high,neginf=low)-low)/span,0,1)
    if stretch=='asinh':
        normalized=np.arcsinh(20*normalized)/np.arcsinh(20.)
    elif stretch=='log':
        normalized=np.log1p(100*normalized)/np.log1p(100.)
    elif stretch=='sqrt':
        normalized=np.sqrt(normalized)
    elif stretch!='linear':
        raise ValueError(stretch)
    return np.ascontiguousarray(normalized,dtype=np.float32)
