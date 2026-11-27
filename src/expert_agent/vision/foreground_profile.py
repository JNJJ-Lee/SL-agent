"""Bounded foreground corrections checked by holding out image sectors."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares


def eligible_profile(before, after, old_risk, new_risk):
    core, outer = before
    new_core, new_outer = after
    return bool(core > 0 and outer > 0 and new_risk <= old_risk + 1e-9 and (
        (new_core <= .90 * core and new_outer <= 1.05 * outer)
        or (new_outer <= .90 * outer and new_core <= core)
    ))


def protection_energy(case, model):
    mask = case["protected"]
    signal = (model[mask] - case["data"][mask]) / case["rms"][mask]
    return float(np.square(np.maximum(signal - 3, 0)).sum())


def profile_inputs(data, model, residual, rms, fit_mask, weight, center):
    yy, xx = np.indices(data.shape, dtype=float)
    x, y = xx - center[0], yy - center[1]
    radius = np.hypot(x, y)
    sector = np.floor(np.mod(np.arctan2(y, x), 2 * np.pi) / (2 * np.pi) * 20).astype(int)
    valid = np.isfinite(data) & np.isfinite(rms) & (rms > 0)
    snr = np.divide(data, rms, out=np.zeros_like(data, dtype=float), where=valid)
    protected = valid & (radius <= 25) & (weight <= 0) & (gaussian_filter(snr, 1) > 2)
    return dict(xx=xx, yy=yy, radius=radius, sector=sector, data=data, model=model,
                residual=residual, rms=rms, weight=weight, protected=protected,
                valid=valid & ~fit_mask & (weight > 0))


def correction_basis(case, center):
    """First-order changes in light profile, center and elliptical shape at two scales."""
    x = case["xx"]-center[0]
    y = case["yy"]-center[1]
    radius = case["radius"]
    image = gaussian_filter(case["model"], .65)
    gy,gx = np.gradient(image)
    inner = np.exp(-.5*(radius/4.)**2)
    outer = np.exp(-.5*(radius/11.)**2)-inner
    radial = x*gx+y*gy
    first = x*gx-y*gy
    second = y*gx+x*gy
    # Bounded coefficients correspond to small shifts or fractional distortions.
    templates = [
        radial*inner*.24, radial*outer*.24,
        gx*inner, gy*inner, gx*outer, gy*outer,
        first*inner*.25, second*inner*.25, first*outer*.25, second*outer*.25,
    ]
    taper = np.clip((25-radius)/6,0,1)
    return np.asarray(templates)*taper


def fit_candidate(design, residual, weights, train):
    x = design[train]*weights[train,None]
    target = residual[train]*weights[train]

    def error(coef):
        return np.r_[x@coef-target, 3.*coef]

    fit = least_squares(error,np.zeros(design.shape[1]),bounds=(-1,1),loss="soft_l1",
                        f_scale=2.5,max_nfev=55)
    return fit.x if fit.success else None


def profile_candidates(case, center):
    usable = case["valid"] & (case["radius"]<=24)
    core = case["radius"][usable]<=8
    sectors = case["sector"][usable]%5
    baseline = protection_energy(case, case["model"])
    attempts = {}
    if core.sum()<30 or min(np.bincount(sectors[core],minlength=5))<4:
        return attempts, {}
    basis = correction_basis(case,center)
    noise = case["rms"][usable]
    data = case["residual"][usable]/noise
    weights = np.sqrt(case["weight"][usable])
    routes = {"profile":(0,1), "profile_and_center":tuple(range(6)),
              "profile_center_and_shape":tuple(range(10))}
    models = {}
    for name,ids in routes.items():
        templates = basis[list(ids)]
        design = templates[:,usable].T/noise[:,None]
        validation = np.empty_like(data)
        for fold in range(5):
            held = sectors==fold
            coef = fit_candidate(design,data,weights,~held)
            validation[held] = data[held] if coef is None else data[held]-design[held]@coef
        all_coef = fit_candidate(design,data,weights,np.ones(len(data),bool))
        if all_coef is None:
            continue
        model = case["model"]+np.einsum("k,kij->ij",all_coef,templates)
        after = protection_energy(case, model)
        loss = lambda v: float((np.hypot(v,2.5)-2.5).mean())
        before_core,after_core = loss(data[core]),loss(validation[core])
        before_outer,after_outer = loss(data[~core]),loss(validation[~core])
        good = eligible_profile((before_core, before_outer), (after_core, after_outer), baseline, after)
        attempts[name] = dict(held_core=[before_core, after_core], held_outer=[before_outer, after_outer],
                              protection=after, at_bound=bool(np.max(abs(all_coef)) >= .99), eligible=bool(good))
        models[name] = model
    return attempts, models


def refine_warned_profile(prep, comparison, config):
    from dataclasses import replace

    from .autonomous_geometry import protection_risk
    from .foreground_models import (
        ForegroundModelComparison, _foreground_model_quality, _model_score, promote_psf_mge_primary,
    )
    from .preprocess import robust_rms

    bank = prep.foreground_fit_candidates
    if not prep.model_success or not (bank.get("selected_quality") or {}).get("core_residual_unreliable"):
        return prep, comparison
    if prep.source_protection_weight is None:
        return prep, comparison

    case = profile_inputs(
        prep.image.data, prep.model, prep.residual, prep.image.rms, prep.fit_mask,
        prep.source_protection_weight, prep.center_selection["selected_centroid_xy"],
    )
    attempts, models = profile_candidates(case, prep.center_selection["selected_centroid_xy"])
    old_risk, _ = protection_risk(prep, prep.residual, config)
    viable = {}
    for name, model in models.items():
        residual = prep.image.data - model
        candidate = ForegroundModelComparison(
            "bounded_radially_varying_foreground", True, model=model, residual=residual,
            residual_robust_rms=float(robust_rms(residual[case["valid"]])),
            fit_diagnostics={"profile_route": name},
        )
        quality = _foreground_model_quality(prep, candidate, config)
        risk, _ = protection_risk(prep, residual, config)
        audit = attempts[name]
        audit.update(quality=quality, protection_risk=risk)
        if audit["eligible"] and quality["quality_pass"] and risk <= old_risk + 1e-9:
            core, outer = audit["held_core"], audit["held_outer"]
            improvement = max(1 - core[1] / core[0], 1 - outer[1] / outer[0])
            viable[name] = (-improvement, candidate, quality)
    winner = min(viable, key=lambda name: viable[name][0], default=None)
    bank = dict(bank, autonomous_profile_refinement={"attempts": attempts, "selected": winner})
    if winner is None:
        return replace(prep, foreground_fit_candidates=bank), comparison
    _, candidate, quality = viable[winner]
    chosen, previous = promote_psf_mge_primary(
        prep, candidate, ring_outer_px=config.ring_outer_px, near_core_radius_px=config.near_core_radius_px,
    )
    score = _model_score(prep, candidate, config)
    bank.update(selected_method=candidate.method, selected_quality=quality,
                selected_score=float(score) if np.isfinite(score) else None)
    flags = [f for f in chosen.flags if f not in (
        "foreground_core_residual_unreliable", "psf_mge_primary_with_isophote_sensitivity_audit",
    )]
    if quality["core_residual_unreliable"]:
        flags.append("foreground_core_residual_unreliable")
    return replace(chosen, foreground_fit_candidates=bank, flags=flags), previous
