"""Opt-in research helpers; never imported by the default vision pipeline.

Predictors are pre-fit numeric routing measurements only. Catalogue grades,
object IDs, paths, residuals and human masks are deliberately not predictors.
JSON bundles, not executable pickles, hold the fitted linear models.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

CANDIDATE_FEATURES = (
    "log_offset", "axis_ratio", "log_area", "log_flux",
    "angular_coverage", "multiplicity", "annular_contrast",
)
RISK_FEATURES = (*CANDIDATE_FEATURES, "distance_to_nearest", "routing_margin")


def candidate_features(candidate: dict) -> np.ndarray:
    def finite(key):
        value = float(candidate[key])
        if not np.isfinite(value):
            raise ValueError(f"Non-finite routing feature: {key}")
        return value
    a, b = finite("a_px"), finite("b_px")
    if a <= 0 or b <= 0 or finite("offset_px") < 0:
        raise ValueError("Invalid candidate geometry")
    return np.array([
        np.log1p(finite("offset_px")), np.clip(b / a, 0., 1.),
        np.log1p(a * b), np.log1p(abs(finite("flux"))),
        finite("angular_coverage"), finite("multiplicity"),
        finite("annular_contrast"),
    ])


def selected_risk_features(selection: dict) -> np.ndarray:
    candidates = selection["candidates"]
    chosen = next(c for c in candidates if c["sep_label"] == selection["selected_sep_label"])
    others = [float(c["routing_score"]) for c in candidates if c is not chosen]
    return np.r_[candidate_features(chosen),
                 float(chosen["offset_px"]) - min(float(c["offset_px"]) for c in candidates),
                 float(chosen["routing_score"]) - max(others, default=float(chosen["routing_score"]))]


def _standardize(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite training rows")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.)
    return (x - mean) / scale, mean, scale


def _bundle(result, mean, scale, features, intercept, alpha, training_groups):
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Linear learner did not converge: {result.message}")
    return {"schema": "foreground_linear_research_v1", "features": list(features),
            "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": result.x[:len(mean)].tolist(),
            "intercept": float(result.x[-1]) if intercept else 0.,
            "alpha": float(alpha), "training_groups": sorted(set(training_groups)),
            "deployment": "shadow_only", "solver": "scipy_L-BFGS-B",
            "optimizer_success": True, "score_is_calibrated_probability": False}


def fit_risk(x, y, groups, alpha=1.):
    """Class-balanced L2 logistic risk; scaling fitted on this training fold."""
    z, mean, scale = _standardize(x)
    y = np.asarray(y, float)
    if len(y) != len(z) or set(y) != {0., 1.} or len(groups) != len(y):
        raise ValueError("Risk training requires both human-labelled classes")
    weights = np.array([len(y) / (2 * np.count_nonzero(y == label)) for label in y])
    def objective(w):
        logits = z @ w[:-1] + w[-1]
        delta = weights * (expit(logits) - y)
        value = np.sum(weights * (np.logaddexp(0., logits) - y * logits)) + .5 * alpha * (w[:-1] @ w[:-1])
        return value, np.r_[z.T @ delta + alpha * w[:-1], delta.sum()]
    result = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B")
    return _bundle(result, mean, scale, RISK_FEATURES, True, alpha, groups)


def fit_ranker(items, alpha=1.):
    """Pairwise logistic ranking, one total loss weight per input object.

    Each item supplies its candidate matrix and one verified target index.
    A correct target missing from the candidate pool cannot be trained here.
    """
    eligible = [i for i in items if i["target_index"] is not None and len(i["x"]) >= 2]
    if len(eligible) < 2:
        raise ValueError("Need at least two representable target groups")
    z, mean, scale = _standardize(np.vstack([i["x"] for i in eligible]))
    differences, weights, start = [], [], 0
    for item in eligible:
        count, target = len(item["x"]), int(item["target_index"])
        local = z[start:start + count]; start += count
        for other in range(count):
            if other != target:
                differences.append(local[target] - local[other]); weights.append(1. / (count - 1))
    d, a = np.asarray(differences), np.asarray(weights)
    def objective(w):
        logits = d @ w
        value = np.sum(a * np.logaddexp(0., -logits)) + .5 * alpha * (w @ w)
        return value, d.T @ (a * (expit(logits) - 1.)) + alpha * w
    result = minimize(objective, np.zeros(d.shape[1]), jac=True, method="L-BFGS-B")
    return _bundle(result, mean, scale, CANDIDATE_FEATURES, False, alpha,
                   [i["group"] for i in eligible])


def linear_scores(model, x):
    x = np.asarray(x, float)
    mean, scale, weights = [np.asarray(model[k], float) for k in ("mean", "scale", "weights")]
    if x.shape[-1] != len(mean) or not np.isfinite(x).all() or np.any(scale <= 0):
        raise ValueError("Invalid prediction inputs or bundle scale")
    return ((x - mean) / scale) @ weights + float(model["intercept"])


def risk_score(model, x):
    return expit(linear_scores(model, x))


def local_seed_qc(seed, center_xy, radius_px=8.):
    """Derived audit only: never silently erase detached human annotation."""
    from scipy import ndimage
    seed = np.asarray(seed, bool)
    yy, xx = np.indices(seed.shape)
    radius = np.hypot(xx - float(center_xy[0]), yy - float(center_xy[1]))
    labels, count = ndimage.label(seed)
    components = [{"pixels": int(np.count_nonzero(labels == label)),
                   "min_center_distance_px": float(radius[labels == label].min())}
                  for label in range(1, count + 1)]
    remote = int(np.count_nonzero(seed & (radius > radius_px)))
    return {"seed_pixels": int(seed.sum()), "local_pixels": int(np.count_nonzero(seed & (radius <= radius_px))),
            "outside_local_radius_pixels": remote, "local_radius_px": float(radius_px),
            "components": components, "original_mask_modified": False,
            "pixel_training_release": False,
            "reason": "binary core is not foreground flux truth; detached components need review"}


def residual_qc(residual, rms, center_xy, source_mask, inner_px=6.5, outer_px=25.):
    """All analysable annular pixels, including excluded fit pixels.

    Descriptive signed residuals, not a learned success label or grade veto.
    """
    from scipy import ndimage
    residual, rms = np.asarray(residual, float), np.asarray(rms, float)
    yy, xx = np.indices(residual.shape)
    radius = np.hypot(xx - float(center_xy[0]), yy - float(center_xy[1]))
    valid = (radius > inner_px) & (radius <= outer_px) & ~np.asarray(source_mask, bool)
    valid &= np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
    values = residual[valid] / rms[valid]
    result = {"pixels": int(valid.sum()), "includes_fit_excluded_pixels": True,
              "median_input_rms": float(np.median(values)) if len(values) else None,
              "negative_residual_is_not_pixel_truth": True}
    for threshold in (1, 2, 3):
        mask = np.zeros(residual.shape, bool)
        mask[valid] = values < -threshold
        labels, count = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())[1:]
        result[f"negative_below_{threshold}_rms"] = int(mask.sum())
        result[f"largest_negative_{threshold}_rms_component"] = int(sizes.max()) if count else 0
    result["positive_above_3_rms"] = int(np.count_nonzero(values > 3.))
    return result
