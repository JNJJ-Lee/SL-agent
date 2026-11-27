"""Raw-only experimental source exclusion and diagnostic fit support.

Neither function assigns a physical identity or changes catalogue grades.
The positive PSF is used only as a detection kernel, not as the fitter PSF.
"""
from __future__ import annotations
import numpy as np


def raw_psf_source_guard(prep, weight, config):
    from scipy import ndimage
    from scipy.signal import fftconvolve
    result = np.asarray(weight, float).copy()
    audit = dict(policy='raw_psf_asymmetry_v1', experimental=True, added_excluded_pixels=0,
        physical_identity_verified=False, flux_preservation_verified=False,
        uses_residual_or_catalogue_grade=False, nominal_sigma_excludes_covariance=True,
        limitation='symmetric sources may be missed; asymmetric foreground may be excluded')
    if 'human_foreground_override' in prep.flags:
        return result, {**audit, 'status':'bypassed_verified_manual_path'}
    if prep.image.psf is None:
        return result, {**audit, 'status':'unavailable_psf'}
    psf=np.asarray(prep.image.psf,float)
    if psf.ndim!=2 or not np.all(np.isfinite(psf)):
        return result, {**audit, 'status':'invalid_psf'}
    kernel=np.maximum(psf,0)
    if kernel.sum()<=0:
        return result, {**audit, 'status':'invalid_psf'}
    kernel/=kernel.sum()
    ky,kx=np.indices(kernel.shape); kr=np.hypot(kx-(kernel.shape[1]-1)/2,ky-(kernel.shape[0]-1)/2)
    order=np.argsort(kr.ravel()); enclosed=np.cumsum(kernel.ravel()[order])
    def rad(f): return float(kr.ravel()[order[min(np.searchsorted(enclosed,f),len(order)-1)]])
    r50,r95=rad(.5),rad(.95)
    data=np.asarray(prep.image.data,float); rms=np.asarray(prep.image.rms,float)
    valid=np.isfinite(data)&np.isfinite(rms)&(rms>0)
    light=fftconvolve(np.where(valid,data-prep.background_median,0),kernel,mode='same')
    variance=fftconvolve(np.where(valid,rms*rms,0),kernel*kernel,mode='same')
    coverage=fftconvolve(valid.astype(float),kernel,mode='same')
    center=prep.center_selection.get('selected_centroid_xy',[prep.nucleus_yx[1],prep.nucleus_yx[0]])
    cx,cy=map(float,center); yy,xx=np.indices(data.shape); radius=np.hypot(xx-cx,yy-cy)
    coordinates=[2*cy-yy,2*cx-xx]
    opposite=ndimage.map_coordinates(light,coordinates,order=1,mode='constant',cval=0)
    opposite_var=ndimage.map_coordinates(variance,coordinates,order=1,mode='constant',cval=0)
    opposite_cov=ndimage.map_coordinates(coverage,coordinates,order=1,mode='constant',cval=0)
    sigma=np.sqrt(np.maximum(variance,0)); pair_sigma=np.sqrt(np.maximum(variance+opposite_var,0))
    seed=(valid & (coverage>.999) & (opposite_cov>.999) & (radius>=max(2.,r50))
        & (radius<=float(config.ring_outer_px)) & ~prep.source_mask & (sigma>0)
        & (pair_sigma>0) & (light>=4*sigma) & (light-opposite>=4*pair_sigma))
    labels,n=ndimage.label(seed,np.ones((3,3),int))
    sizes=np.bincount(labels.ravel()); sizes[0]=0
    seed=sizes[labels]>=3
    expansion=int(np.ceil(r95))
    gy,gx=np.indices((2*expansion+1,2*expansion+1))
    disk=(gx-expansion)**2+(gy-expansion)**2<=expansion**2
    excluded=ndimage.binary_dilation(seed,structure=disk) & (radius<float(config.ring_outer_px)*float(config.source_boundary_sky_start_scale))
    added=excluded&(result>0)
    result[excluded]=0
    audit.update(status='applied' if added.any() else 'no_added_exclusion', seed_pixels=int(seed.sum()),
        connected_seed_components=int(sum(sizes[1:]>=3)), psf_positive_R50_px=r50, psf_positive_R95_px=r95,
        dilation_radius_px=expansion, added_excluded_pixels=int(added.sum()),
        core_added_excluded_pixels=int(np.sum(added&(radius<=config.near_core_radius_px))),
        difference_threshold_nominal_sigma=4., light_threshold_nominal_sigma=4.,minimum_connected_seed_pixels=3)
    return result,audit


def fit_support_audit(prep, selected, design, validation_role, core_radius=6.5):
    """Describe the ACTUAL last fitted support, never the next clipping mask.

    Singular values refer to column-normalized weighted design, not parameter
    uncertainty. Sparse-core/condition findings are diagnostics, not grade gates.
    """
    selected=np.asarray(selected,bool).reshape(prep.image.data.shape)
    yy,xx=np.indices(selected.shape)
    cx,cy=map(float,prep.center_selection.get('selected_centroid_xy',[prep.nucleus_yx[1],prep.nucleus_yx[0]]))
    radius=np.hypot(xx-cx,yy-cy)
    angles=np.floor(((np.arctan2(yy-cy,xx-cx)+2*np.pi)%(2*np.pi))/(2*np.pi)*20).astype(int)
    norms=np.linalg.norm(design,axis=0)
    normalized=np.divide(design,norms[None,:],out=np.zeros_like(design),where=norms[None,:]>0)
    singular=np.linalg.svd(normalized,compute_uv=False)
    rank=int(np.sum(singular > (singular[0]*max(normalized.shape)*np.finfo(float).eps))) if len(singular) else 0
    condition=float(singular[0]/singular[-1]) if rank==design.shape[1] and singular[-1]>0 else None
    core=selected&(radius<=core_radius)
    flags=[]
    if rank<design.shape[1]:flags.append('weighted_design_rank_deficient')
    if core.sum()<design.shape[1]:flags.append('core_pixels_fewer_than_linear_coefficients')
    return dict(actual_last_optimizer_pixels=int(selected.sum()),actual_core_fit_pixels=int(core.sum()),
        actual_core_angle_bins=int(np.unique(angles[core]).size), linear_coefficients=int(design.shape[1]),
        weighted_design_rank=rank,column_normalized_condition_number=condition,
        validation_role=validation_role, independent_final_validation=False,
        diagnostic_only_no_grade_veto=True, flags=flags)
