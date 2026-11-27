"""Default local-relative edge with frozen parameters and source-bound outputs.

The original pixel model remains the support generator. Skeleton/path pixels
preserve geometry only; they are not affirmative signal or lens evidence.
"""
from pathlib import Path
import hashlib
import heapq
import json
import numpy as np
from scipy import ndimage as ndi
import skimage
from skimage.morphology import skeletonize
from .relative_structure_boundaries import relative_boundaries
from .structure_support import array_sha, mask_sha

POLICY_PATH=Path(__file__).resolve().parents[1]/'models/structure_boundary.json'
CONNECTIVITY=np.ones((3,3),np.uint8)
NEIGHBOURS=tuple((dy,dx,np.hypot(dy,dx)) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx)


def _binary_support(value):
    raw=np.asarray(value)
    if raw.ndim!=2 or not np.isin(raw,(0,1)).all():raise ValueError('A binary 2-D support is required')
    return raw.astype(bool)


def load_policy(path=None):
    payload=Path(path or POLICY_PATH).read_bytes();policy=json.loads(payload)
    expected=dict(schema='local_relative_boundary_policy_v1',default_method='local_relative',
        relative_fraction=.5,inner_band_px=1,fixed_threshold=.9533292055130005,connectivity=8,
        preserve_original_skeleton=True,fixed_runs_by_default=False,reads_human_masks=False,
        physical_identity_established=False)
    if policy!=expected:raise ValueError('Unknown or changed boundary policy; explicit version required')
    return policy,hashlib.sha256(payload).hexdigest()


def _connected_subset(score,support,threshold):
    """Reproduce the accepted skeleton plus fixed weighted-path algorithm."""
    score=np.asarray(score);support=_binary_support(support)
    if score.ndim!=2 or score.shape!=support.shape or not np.isfinite(score[support]).all():
        raise ValueError('Matching masks and finite selected scores required')
    if np.any((score[support]<0)|(score[support]>1)) or not 0<=threshold<=1:
        raise ValueError('Boundary scores and threshold must lie in [0,1]')
    skeleton=skeletonize(np.ascontiguousarray(support))
    if ndi.label(skeleton,CONNECTIVITY)[1]!=ndi.label(support,CONNECTIVITY)[1]:
        raise ValueError('Skeleton did not preserve original connectivity')
    h,w=support.shape;distance=np.full(support.shape,np.inf)
    parent=np.full(support.size,-1,np.int32);queue=[]
    for y,x in zip(*np.where(skeleton)):
        distance[y,x]=0.;heapq.heappush(queue,(0.,int(y),int(x)))
    while queue:
        d,y,x=heapq.heappop(queue)
        if d!=distance[y,x]:continue
        for dy,dx,length in NEIGHBOURS:
            yy,xx=y+dy,x+dx
            if not (0<=yy<h and 0<=xx<w and support[yy,xx]):continue
            new=d+length*(.25+4*(1-float(score[yy,xx])))
            if new<distance[yy,xx]:
                distance[yy,xx]=new;parent[yy*w+xx]=y*w+x
                heapq.heappush(queue,(new,yy,xx))
    selected=support & (score>=threshold);mask=skeleton.copy();flat=mask.ravel()
    for start in np.flatnonzero(selected):
        index=int(start)
        while index>=0 and not flat[index]:
            flat[index]=True;index=int(parent[index])
    return mask,mask&~selected


def local_relative_boundary(residual,rms,support,psf_fwhm,*,policy=None):
    policy=policy or load_policy()[0];support=_binary_support(support)
    measured=relative_boundaries(residual,rms,support,psf_fwhm,(policy['relative_fraction'],))
    strength=np.zeros(support.shape,float);available=0
    for peak in measured['peaks']:
        b,p=peak['background']['median'],peak['peak_reference'];selected=measured['basins']==peak['label']
        if b is not None and p>b:
            strength[selected]=np.clip((measured['signal'][selected]-b)/(p-b),0,1);available+=1
    core=ndi.binary_erosion(support,CONNECTIVITY,iterations=policy['inner_band_px'])
    locked=strength.copy();locked[core]=1.
    mask,_=_connected_subset(locked,support,policy['relative_fraction'])
    retained=mask&~(support&(strength>=policy['relative_fraction']))
    return dict(mask=mask,retained=retained,core=core,basins=measured['basins'],signal=measured['signal'],
                metadata=dict(relative_fraction=policy['relative_fraction'],inner_band_px=policy['inner_band_px'],
                    contrast_available_peak_regions=available,peak_regions=len(measured['peaks']),
                    smoothing_sigma_px=measured['smoothing_sigma_px'],
                    source_support_sha256=mask_sha(support),measurement_mask_sha256=mask_sha(mask)))


def fixed_boundary(score,support):
    policy,digest=load_policy();mask,retained=_connected_subset(score,support,policy['fixed_threshold'])
    return dict(mask=mask,retained=retained,metadata=dict(method='fixed_score_guarded',
        threshold=policy['fixed_threshold'],policy_sha256=digest,source_support_sha256=mask_sha(support),
        measurement_mask_sha256=mask_sha(mask),score_array_sha256=array_sha(score)))


def attach_local_boundary(document,arrays,policy_path=None):
    policy,digest=load_policy(policy_path)
    from .structure_measurement import _psf_width
    width=_psf_width(arrays['psf']) if 'psf' in arrays else 3.
    original=_binary_support(arrays['structure_pixel_mask'])
    result=local_relative_boundary(arrays['residual'],arrays['rms'],original,width,policy=policy)
    updated=dict(arrays)
    updated.update(structure_original_pixel_mask=original.astype(np.uint8),
        structure_pixel_mask=result['mask'].astype(np.uint8),
        structure_boundary_retained_mask=result['retained'].astype(np.uint8),
        structure_boundary_core_mask=result['core'].astype(np.uint8),
        structure_boundary_basin_labels=result['basins'].astype(np.int32),
        structure_boundary_signal_coordinate=result['signal'])
    doc=document.model_copy(deep=True)
    diagnostic=dict(schema='structure_boundary_v1',method='local_relative_guarded',parameters=policy,
        policy_sha256=digest,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        contrast_operator_sha256=hashlib.sha256(Path(__file__).with_name('relative_structure_boundaries.py').read_bytes()).hexdigest(),
        skeleton_library_version=skimage.__version__,original_mask_key='structure_original_pixel_mask',
        measurement_mask_key='structure_pixel_mask',retained_mask_key='structure_boundary_retained_mask',
        original_pixels=int(original.sum()),selected_pixels=int(result['mask'].sum()),
        constraint_retained_pixels=int(result['retained'].sum()),fixed_fallback_executed=False,
        inference_reads_human_masks=False,physical_identity_established=False,
        input_array_hashes={k:array_sha(arrays[k]) for k in ('data','rms','model','residual','psf','structure_pixel_probability') if k in arrays},
        **result['metadata'],limits=['Boundary tightening cannot recover support omitted by the original pixel model.',
            'Retained core/skeleton/path pixels are geometric constraints, not positive signal evidence.',
            'Pixel connectivity is not physical source identity; foreground and noise correlations remain.',
            'Policy changes invalidate derived expression/measurement caches; old saved runs remain historical.'])
    diagnostic['derived_array_hashes']={k:array_sha(updated[k]) for k in (
        'structure_original_pixel_mask','structure_pixel_mask','structure_boundary_retained_mask',
        'structure_boundary_core_mask','structure_boundary_basin_labels','structure_boundary_signal_coordinate')}
    diagnostic['measurement_version_digest']=hashlib.sha256(json.dumps(diagnostic,sort_keys=True,allow_nan=False).encode()).hexdigest()
    doc.supplementary_diagnostics={**doc.supplementary_diagnostics,'structure_boundary':diagnostic}
    return doc,updated
