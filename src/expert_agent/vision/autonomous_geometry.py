"""Refine one learned foreground primary using the same machine support."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter
from .foreground_geometry import fit_refined


def protection_risk(prep,residual,config):
    data,rms=prep.image.data,prep.image.rms
    yy,xx=np.indices(data.shape);cx,cy=prep.center_selection['selected_centroid_xy']
    region=np.hypot(xx-cx,yy-cy)<=config.ring_outer_px
    valid=np.isfinite(data)&np.isfinite(rms)&(rms>0)&np.isfinite(residual)
    signal=np.divide(data,rms,out=np.zeros_like(data),where=valid)
    mask=region&valid&(prep.source_protection_weight<=0)&(gaussian_filter(signal,1)>2)
    return float(np.sum(np.maximum(-residual[mask]/rms[mask]-3,0)**2)),int(mask.sum())


def accept_warned_core_refinement(baseline, revised, old_risk, new_risk):
    """Allow a strong core improvement within explicit exterior and protection limits."""
    if (baseline.get("core_residual_unreliable") is not True
            or not baseline.get("quality_pass") or not revised.get("quality_pass")
            or new_risk is None):
        return False

    initial_core = baseline["core_dipole_scale_sigma"]
    final_core = revised["core_dipole_scale_sigma"]
    if initial_core is None or final_core is None or initial_core < 2:
        return False

    background_increase = abs(revised["background_median_sigma"]) - abs(baseline["background_median_sigma"])
    annulus_increase = abs(revised["annular_median_sigma"]) - abs(baseline["annular_median_sigma"])
    protection_ok = new_risk <= old_risk + 1e-9 or new_risk <= 8
    return bool(initial_core - final_core >= max(.75, .35 * initial_core)
                and background_increase <= .60 and annulus_increase <= .65 and protection_ok)


def refine_primary(prep,comparison,config,*, proposals=None):
    from .foreground_models import _foreground_model_quality,_model_score,promote_psf_mge_primary
    if not prep.model_success:return prep,comparison
    candidate=fit_refined(prep,config)
    if proposals is not None and candidate.success:
        proposals.append(candidate)
    quality=_foreground_model_quality(prep,candidate,config)
    before=prep.foreground_fit_candidates.get('selected_score')
    after=_model_score(prep,candidate,config)+.002*4  # Four additional geometry parameters.
    old_risk,n=protection_risk(prep,prep.residual,config)
    new_risk=protection_risk(prep,candidate.residual,config)[0] if candidate.success else None
    accepted=bool(candidate.success and quality.get('quality_pass') and before is not None
        and np.isfinite(after) and after<before and new_risk<=old_risk+1e-9)
    accepted_with_core_warning = (
        config.enable_warned_core_refinement and not accepted and candidate.success
        and before is not None and np.isfinite(after)
        and accept_warned_core_refinement(
            prep.foreground_fit_candidates.get('selected_quality') or {}, quality, old_risk, new_risk
        )
    )
    accepted = accepted or accepted_with_core_warning
    audit=dict(adopted=accepted,candidate_success=candidate.success,quality=quality,
        before_score=before,after_score=float(after) if np.isfinite(after) else None,
        before_protection_risk=old_risk,after_protection_risk=new_risk,protection_pixels=n,
        diagnostics=candidate.fit_diagnostics,human_masks_read=False,
        evaluation_center_xy=list(prep.center_selection['selected_centroid_xy']),
        source_flux_preservation_certified=False,comparison_uses_same_exposure=True)
    if config.enable_warned_core_refinement:
        audit['accepted_with_core_warning'] = accepted_with_core_warning
    from .foreground_capture import _active
    capture=_active.get()
    if capture is not None:
        capture.candidate('autonomous_geometry_refinement','foreground_refinement',candidate.model,candidate.residual,
            success=candidate.success,method=candidate.method,route=audit,
            constraint_group='fixed_learned_support',model_center_xy=candidate.fit_diagnostics.get('center_xy'))
    bank_audit=dict(prep.foreground_fit_candidates,autonomous_geometry_refinement=audit)
    if not accepted:return replace(prep,foreground_fit_candidates=bank_audit),comparison
    center=candidate.fit_diagnostics['center_xy']
    selection=dict(prep.center_selection)
    selection.update(center_before_geometry_refinement_xy=selection['selected_centroid_xy'],
        selected_centroid_xy=center,selected_xy=[int(round(x)) for x in center],
        autonomous_geometry_refinement=candidate.fit_diagnostics)
    updated=replace(prep,center_selection=selection,nucleus_yx=(int(round(center[1])),int(round(center[0]))),
        foreground_axis_ratio=1/candidate.fit_diagnostics['axis_ratio_q'],
        foreground_ellipticity=1-candidate.fit_diagnostics['axis_ratio_q'],
        foreground_position_angle_deg=candidate.fit_diagnostics['position_angle_deg'])
    chosen,previous=promote_psf_mge_primary(updated,candidate,
        ring_outer_px=config.ring_outer_px,near_core_radius_px=config.near_core_radius_px)
    previous=replace(previous,psf_applied='psf' in prep.model_method,
        selection_audit=dict(policy='same_support_previous_primary',independent_evidence=False))
    bank_audit.update(selected_method=candidate.method,selected_quality=quality,selected_score=float(after))
    flags=[f for f in chosen.flags if f not in ['foreground_core_residual_unreliable',
        'psf_mge_primary_with_isophote_sensitivity_audit']]
    flags.append('autonomous_learned_support_geometry_refinement')
    if quality.get('core_residual_unreliable'):flags.append('foreground_core_residual_unreliable')
    return replace(chosen,foreground_fit_candidates=bank_audit,flags=flags),previous
