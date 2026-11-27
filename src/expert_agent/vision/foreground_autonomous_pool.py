"""Compare autonomous foreground alternatives using a common residual check."""
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import least_squares

from .foreground_profile import profile_candidates, profile_inputs, protection_energy
from .preprocess import robust_rms


def rank_candidate(before, after, old_risk, new_risk):
    if new_risk > old_risk + 1e-9 or not np.all(np.isfinite(after)):
        return -np.inf
    core, outer = np.asarray(after) / np.maximum(before, 1e-12)
    if core > 1.02 or outer > 1.08 or min(core, outer) > .96:
        return -np.inf
    return (1 - core) + .25 * (1 - outer)


def center_only(case):
    spline = spline_filter(case["model"], order=3, mode="nearest")
    data, rms = case["data"], case["rms"]
    yy, xx = case["yy"], case["xx"]
    usable = case["valid"] & (case["radius"] <= 8)
    if usable.sum() < 25:
        return None

    def evaluate(mask, shift):
        dx, dy = shift
        return map_coordinates(spline, [yy[mask]-dy, xx[mask]-dx], order=3,
                               mode="nearest", prefilter=False)

    def fit(mask):
        def residual(shift):
            return (data[mask]-evaluate(mask,shift))/rms[mask]
        return least_squares(residual, [0.,0.], bounds=(-.75,.75), loss="soft_l1",
                             f_scale=2.5)

    before_parts, after_parts = [], []
    for fold in range(5):
        held = usable & (case["sector"]%5 == fold)
        if not held.any():
            return None
        trial = fit(usable & ~held)
        if not trial.success:
            return None
        before_parts.append(np.abs(case["residual"][held]/rms[held]))
        after_parts.append(np.abs((data[held]-evaluate(held,trial.x))/rms[held]))
    fitted = fit(usable)
    if not fitted.success:
        return None
    dx, dy = fitted.x
    shifted = map_coordinates(spline, [yy-dy, xx-dx], order=3, mode="nearest", prefilter=False)
    before, after = [float(np.concatenate(parts).mean()) for parts in (before_parts,after_parts)]
    return shifted, [float(dx),float(dy)], before, after


OFFSETS = tuple(product((0., -.5, .5, -1., 1., -1.5, 1.5), repeat=2))
SHAPES = tuple(product((0., -.04, .04, -.08, .08), repeat=2))
ROUTES = {
    "center": np.asarray([(*xy, 0., 0.) for xy in OFFSETS]),
    "shape": np.asarray([(0., 0., *shape) for shape in SHAPES]),
    "combined": np.asarray([(*xy, *shape) for xy in OFFSETS for shape in SHAPES]),
}


def predictions(spline, x, y, center, parameters):
    """Apply an elliptical distortion to the same foreground image, preserving area."""
    cx,cy = center
    dx,dy,axis,shear = parameters.T[:, :, None]
    ox,oy = x-cx-dx, y-cy-dy
    scale = np.sqrt(1-axis**2-shear**2)
    xx = cx + ((1-axis)*ox-shear*oy)/scale
    yy = cy + ((1+axis)*oy-shear*ox)/scale
    return map_coordinates(spline,[yy,xx],order=3,mode="nearest",prefilter=False)



def geometry_grid(case, center):
    valid = case["valid"] & (case["radius"] <= 12)
    sectors = case["sector"][valid] % 5
    if min(np.bincount(sectors, minlength=5)) < 5:
        return
    spline = spline_filter(case["model"], order=3, mode="nearest")
    xx, yy = case["xx"], case["yy"]
    old_risk = protection_energy(case, case["model"])
    for name, grid in ROUTES.items():
        fitted = predictions(spline, xx[valid], yy[valid], center, grid)
        residual = (case["data"][valid] - fitted) / case["rms"][valid]
        cost = np.hypot(residual, 2.5) - 2.5
        indices = [np.argmin(cost[:, sectors != i].mean(axis=1)) for i in range(5)]
        held_loss = np.concatenate([cost[j, sectors == i] for i, j in enumerate(indices)]).mean()
        if held_loss > .96 * cost[0].mean():
            continue
        params = grid[np.argmin(cost.mean(axis=1))]
        model = predictions(spline, xx.ravel(), yy.ravel(), center, params[None]).reshape(xx.shape)
        if protection_energy(case, model) <= old_risk + 1e-9:
            yield name, model, params


def select_foreground(prep, comparison, config, proposals, bank_primary):
    from .foreground_models import ForegroundModelComparison, _foreground_model_quality, promote_psf_mge_primary

    bank = prep.foreground_fit_candidates
    if not prep.model_success or not (bank.get("selected_quality") or {}).get("core_residual_unreliable"):
        return prep, comparison
    if prep.source_protection_weight is None:
        return prep, comparison
    center = prep.center_selection["selected_centroid_xy"]
    args = (prep.image.rms, prep.fit_mask, prep.source_protection_weight, center)
    data = prep.image.data
    case = profile_inputs(data, prep.model, prep.residual, *args)
    radius = case["radius"]
    core = case["valid"] & (radius <= 8)
    outer = case["valid"] & (radius > 8) & (radius <= 25)
    if min(core.sum(), outer.sum()) < 20:
        return prep, comparison

    def loss(residual):
        return tuple(float(np.mean(np.hypot(residual[m] / case["rms"][m], 2.5) - 2.5))
                     for m in (core, outer))

    options = [(f"fit:{i}:{c.method}", c, {}) for i, c in enumerate(proposals)]

    def add(name, method, model, audit, **diagnostics):
        residual = data - model
        candidate = ForegroundModelComparison(
            method, True, model=model, residual=residual,
            residual_robust_rms=robust_rms(residual[outer]), fit_diagnostics=diagnostics,
        )
        options.append((name, candidate, audit))

    sources = [("current", prep.model, center)]
    if not np.array_equal(prep.model, bank_primary.model):
        sources.append(("bank", bank_primary.model, bank_primary.center_selection["selected_centroid_xy"]))
    for c in proposals:
        if c.method == "bounded_center_shape_psf_mge_v1" and all(
            not np.array_equal(c.model, model) for _, model, _ in sources
        ):
            sources.append(("geometry", c.model, c.fit_diagnostics["center_xy"]))
    for prefix, model, source_center in sources:
        inputs = profile_inputs(data, model, data-model, *args[:-1], source_center)
        attempts, models = profile_candidates(inputs, source_center)
        for name, corrected in models.items():
            add(f"{prefix}:{name}", "bounded_radially_varying_foreground", corrected, attempts[name],
                center_xy=source_center)
    shift = center_only(case)
    if shift is not None and shift[2] > 0:
        add("translation", "subpixel_translated_foreground", shift[0], {"held_core": list(shift[2:])},
            center_xy=(np.asarray(center) + shift[1]).tolist())
    for name, model, params in geometry_grid(case, center):
        add(f"grid:{name}", "translated_and_elliptically_distorted_foreground", model, {},
            center_xy=(np.asarray(center) + params[:2]).tolist(), shape_parameters=params[2:].tolist())

    old_risk = protection_energy(case, prep.model)
    before = loss(prep.residual)
    audit = {}
    eligible = {}
    winner, best, best_quality, best_score = None, None, None, 0.
    for name, candidate, evidence in options:
        if not np.all(np.isfinite(candidate.residual)):
            continue
        quality = _foreground_model_quality(prep, candidate, config)
        risk = protection_energy(case, candidate.model)
        after = loss(candidate.residual)
        score = rank_candidate(before, after, old_risk, risk)
        if "held_outer" in evidence:
            held_core = evidence["held_core"]
            held_outer = evidence["held_outer"]
            score = rank_candidate(
                (held_core[0], held_outer[0]), (held_core[1], held_outer[1]), old_risk, risk,
            )
            if name.startswith(("geometry:", "bank:")):
                score = min(score + .5 * max(0., rank_candidate(before, after, old_risk, risk)), 1.)
        elif name == "translation" and risk <= old_risk + 1e-9:
            held_before, held_after = evidence["held_core"]
            if held_after < .96 * held_before and after[1] <= 1.08 * before[1]:
                score = max(score, 1 - held_after / held_before)
        audit[name] = dict(method=candidate.method, core=after[0], outer=after[1], protection=risk, quality=quality,
                           score=float(score) if np.isfinite(score) else None, evidence=evidence)
        from .foreground_capture import _active
        capture = _active.get()
        if capture is not None:
            capture.candidate(f"autonomous_pool_{len(audit)}", "autonomous_pool", candidate.model,
                              candidate.residual, route=name, method=candidate.method)
        if quality["quality_pass"] and score > best_score:
            winner, best, best_quality, best_score = name, candidate, quality, score
        if quality["quality_pass"] and risk <= max(old_risk, 8.):
            eligible[name] = (candidate, quality)
    if config.foreground_preference_model_path and eligible:
        from .foreground_preference import feature, score_preferences, spatial_features

        features = np.asarray([
            np.r_[feature(name, audit[name], before),
                  spatial_features(data, prep.model, candidate.model, case["rms"], radius, case["weight"])]
            for name, (candidate, _) in eligible.items()
        ])
        names = list(eligible)
        finite = np.all(np.isfinite(features), axis=1)
        if finite.any():
            scores = score_preferences(config.foreground_preference_model_path, features[finite])
            scores_by_name = dict(zip(np.asarray(names)[finite], map(float, scores)))
            for name, score in scores_by_name.items():
                audit[name]["preference_score"] = score
            winner = max(scores_by_name, key=scores_by_name.get)
            best, best_quality = eligible[winner]
    bank = dict(bank, autonomous_candidate_pool=dict(candidates=audit, selected=winner, baseline=before))
    if best is None:
        return replace(prep, foreground_fit_candidates=bank), comparison
    chosen_center = best.fit_diagnostics.get("center_xy", center)
    selection = dict(prep.center_selection, selected_centroid_xy=chosen_center,
                     selected_xy=[int(round(x)) for x in chosen_center])
    updated = replace(prep, center_selection=selection, nucleus_yx=tuple(round(x) for x in reversed(chosen_center)))
    if "axis_ratio_q" in best.fit_diagnostics:
        ratio = best.fit_diagnostics["axis_ratio_q"]
        updated = replace(updated, foreground_axis_ratio=1/ratio, foreground_ellipticity=1-ratio,
                          foreground_position_angle_deg=best.fit_diagnostics["position_angle_deg"])
    elif "shape_parameters" in best.fit_diagnostics and prep.foreground_axis_ratio is not None:
        axis, shear = best.fit_diagnostics["shape_parameters"]
        angle = np.radians(prep.foreground_position_angle_deg or 0.)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        transform = np.array([[1-axis, -shear], [-shear, 1+axis]])
        ellipse = rotation @ np.diag([1., prep.foreground_axis_ratio**2]) @ rotation.T
        values, vectors = np.linalg.eigh(transform.T @ ellipse @ transform)
        ratio = float(np.sqrt(values[1] / values[0]))
        updated = replace(updated, foreground_axis_ratio=ratio, foreground_ellipticity=1-1/ratio,
                          foreground_position_angle_deg=float(np.degrees(np.arctan2(*vectors[::-1, 0])) % 180))
    chosen, previous = promote_psf_mge_primary(
        updated, best, ring_outer_px=config.ring_outer_px, near_core_radius_px=config.near_core_radius_px,
    )
    previous = replace(previous, psf_applied="psf" in prep.model_method)
    from .foreground_models import _model_score
    total_score = _model_score(prep, best, config)
    bank.update(selected_method=best.method, selected_quality=best_quality,
                selected_score=float(total_score) if np.isfinite(total_score) else None)
    flags = [f for f in chosen.flags if f not in (
        "foreground_core_residual_unreliable", "psf_mge_primary_with_isophote_sensitivity_audit",
    )]
    if best_quality["core_residual_unreliable"]:
        flags.append("foreground_core_residual_unreliable")
    return replace(chosen, foreground_fit_candidates=bank, flags=flags), previous

