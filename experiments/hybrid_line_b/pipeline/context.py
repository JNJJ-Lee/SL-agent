"""Compact task context; full receipts stay on disk and are not conversation memory."""
import numpy as np

PRIVATE={'sample_id','case_id','ranking_score','mean_fragment_score','minimum_fragment_score',
         'provenance','mask_path','mask_file_sha256','atom_mask_hashes','content_sha256','sha256',
         'images_path','png_path','path','private_error_detail','atom_scores','links','features','feature_names'}


def compact(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):
        return {k:compact(v) for k,v in value.items() if k not in PRIVATE and not k.endswith('_path')}
    if isinstance(value,(list,tuple)):return [compact(x) for x in value[:16]]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value
