"""Experimental use of approximate, confirmed foreground annotations.

This module is opt-in. No catalogue class is an input. Visible extent guides
fit support, not the value of the light model; its edge is an uncertainty band.
The small initialization seed below is a PROGRAM-derived proxy, not a human
trusted-core annotation. Original label arrays are never modified.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, replace
from unittest.mock import patch
import numpy as np
from scipy import ndimage

from .foreground_review import ForegroundOverride


def soft_region(mask, tolerance_px=2.):
    mask=np.asarray(mask,bool)
    if not mask.any():
        return np.zeros(mask.shape,float)
    signed=ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)
    return np.clip(.5+signed/(2*max(float(tolerance_px),.5)),0.,1.)


def tolerant_overlap(machine,human,tolerance_px=2.):
    """Interior misses and exterior extras ignore the uncertain hand-drawn rim."""
    machine,human=np.asarray(machine,bool),np.asarray(human,bool)
    inner=ndimage.distance_transform_edt(human)>tolerance_px
    outer=ndimage.distance_transform_edt(~human)>tolerance_px
    union=np.count_nonzero(machine|human)
    return dict(tolerance_px=float(tolerance_px),human_pixels=int(human.sum()),
        strict_iou=float(np.count_nonzero(machine&human)/union) if union else None,
        interior_missed=int(np.count_nonzero(inner&~machine)),
        exterior_extra=int(np.count_nonzero(outer&machine)),
        ambiguous_boundary_pixels=int(np.count_nonzero(~inner&~outer)),
        raw_edge_is_not_exact_truth=True)


@dataclass
class AnnotationGuidance:
    extent: np.ndarray
    protection: np.ndarray
    ignore: np.ndarray
    seed: np.ndarray
    center_xy: tuple[float,float]
    input_sha256: str
    tolerance_px: float
    audit: dict

    def override(self):
        # Only strongly interior protected pixels are hard exclusions. The
        # ambiguous rim is represented by soft weights in the model bank.
        excluded=ndimage.distance_transform_edt(self.protection)>1.
        return ForegroundOverride(self.center_xy,self.seed.copy(),excluded,
            self.input_sha256,analysis_exclude=self.ignore.copy())

    def weights(self,prep,config):
        foreground=soft_region(self.extent,self.tolerance_px)
        protected=soft_region(self.protection,self.tolerance_px)
        yy,xx=np.indices(self.extent.shape)
        radius=np.hypot(xx-self.center_xy[0],yy-self.center_xy[1])
        sky_start=float(config.ring_outer_px)*float(config.source_boundary_sky_start_scale)
        weight=np.maximum(foreground,(radius>=sky_start).astype(float))*(1.-protected)
        weight[self.ignore]=0.
        # The generated model is evaluated on the full image by the existing
        # fitters; no light is forced to zero outside a drawn visible extent.
        return weight,dict(method='expert_approximate_visible_extent_soft_support_v1',
            boundary_detected=True,edge_tolerance_px=self.tolerance_px,
            fit_policy='soft_foreground_support_plus_distant_sky_minus_suspected_source',
            source_identity_verified=False,flux_conservation_verified=False,
            full_image_model_not_clipped=True,derived_initialization_seed_is_not_manual_truth=True,
            foreground_pixels=int(self.extent.sum()),protection_pixels=int(self.protection.sum()),
            raw_overlap_pixels=int(np.count_nonzero(self.extent&self.protection)),
            effective_nonzero_weights=int(np.count_nonzero(weight)),flags=[])


def build_guidance(data,rms,extent,protection,ignore,input_sha256,*,tolerance_px=2.):
    data,rms=np.asarray(data,float),np.asarray(rms,float)
    extent,protection,ignore=(np.asarray(x,bool).copy() for x in (extent,protection,ignore))
    if any(x.shape!=data.shape for x in (rms,extent,protection,ignore)):
        raise ValueError('Annotation/image grids differ')
    if not extent.any() or not np.all(np.isfinite(data)):
        raise ValueError('No finite, confirmed foreground extent')
    soft=soft_region(extent,tolerance_px)
    protected_inner=ndimage.distance_transform_edt(protection)>1.
    allowed=(soft>=.99)&~protected_inner&~ignore
    relaxed=False
    if np.count_nonzero(allowed)<12:
        allowed=extent&~protected_inner&~ignore
        relaxed=True
    if np.count_nonzero(allowed)<6:
        raise ValueError('Foreground/protection ambiguity leaves no usable initialization region')
    background=float(np.median(data[~extent])) if np.any(~extent) else float(np.median(data))
    signal=ndimage.gaussian_filter(np.clip(data-background,0,None),1.)
    # S/N weighting avoids a high-noise edge choosing the optical light peak.
    smoothed_rms=np.maximum(ndimage.gaussian_filter(rms,1.),np.finfo(float).eps)
    peak_score=np.where(allowed,signal/smoothed_rms,-np.inf)
    py,px=np.unravel_index(np.argmax(peak_score),data.shape)
    yy,xx=np.indices(data.shape)
    radius=np.hypot(xx-px,yy-py)
    core_radius=float(np.clip(.35*np.sqrt(extent.sum()/np.pi),3.,8.))
    seed=allowed&(radius<=core_radius)
    if seed.sum()<6:
        seed=allowed&(radius<=max(5.,core_radius))
    if seed.sum()<6:
        raise ValueError('No connected bright initialization support')
    weights=np.where(seed,np.clip(data-background,0,None),0.)
    total=float(weights.sum())
    if total<=0:
        raise ValueError('No positive optical initialization signal')
    center=(float(np.sum(weights*xx)/total),float(np.sum(weights*yy)/total))
    return AnnotationGuidance(extent,protection,ignore,seed,center,input_sha256,float(tolerance_px),
        dict(seed_origin='program_bright_inner_region_of_human_visible_extent',
            human_core_truth_used=False,core_radius_px=core_radius,seed_pixels=int(seed.sum()),
            center_origin='program_optical_centroid_within_derived_seed',center_xy=list(center),
            edge_tolerance_px=float(tolerance_px),tiny_extent_relaxation=relaxed,
            reference_grades_used=False,raw_masks_modified=False))


@contextmanager
def guided_pipeline(guidance):
    """Process-local experimental adapter. Production functions are restored."""
    from . import pipeline as pipeline_module,foreground_models as models
    original_preprocess=pipeline_module.preprocess
    def preprocess_with_guidance(image,config,*,foreground_override=None):
        prep=original_preprocess(image,config,foreground_override=guidance.override())
        source_mask=np.asarray(prep.source_mask,bool).copy()
        source_mask[guidance.protection&~guidance.ignore]=False
        selection=dict(prep.center_selection)
        selection['annotation_guidance']=dict(guidance.audit,
            source_mask_released_pixels=int(np.count_nonzero(prep.source_mask&~source_mask)))
        return replace(prep,source_mask=source_mask,center_selection=selection)
    with patch.object(models,'build_source_protection',side_effect=guidance.weights), \
         patch.object(pipeline_module,'preprocess',side_effect=preprocess_with_guidance):
        yield
