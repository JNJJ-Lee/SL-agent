"""Features and inference for the optional foreground preference model."""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def feature(name, row, baseline):
    evidence = row["evidence"]
    quality = row["quality"]
    gain = 1 - np.array([row["core"], row["outer"]]) / np.maximum(baseline, 1e-12)
    held = []
    for key in ("held_core", "held_outer"):
        values = evidence.get(key)
        held.append(1 - values[1] / max(values[0], 1e-12) if values else 0.)
    method = row["method"]
    flags = [method == value for value in (
        "bounded_center_shape_psf_mge_v1", "bounded_radially_varying_foreground",
        "subpixel_translated_foreground", "translated_and_elliptically_distorted_foreground",
    )]
    return np.r_[np.clip(gain, -4., 1.), held, np.log1p(row["protection"]),
                 quality["core_residual_unreliable"], quality["core_dipole_scale_sigma"] or 0.,
                 quality["core_positive_3sigma_fraction"], quality["core_negative_3sigma_fraction"],
                 flags, name.startswith("current:"), name.startswith("geometry:"),
                 name.startswith("bank:"), evidence.get("at_bound", False),
                 name.endswith("profile_and_center"), name.endswith("profile_center_and_shape")]


def spatial_features(data, baseline, candidate, noise, radius, weight):
    """Measure changes at several scales and on automatically protected positive light."""
    old, new = ((data - model) / noise for model in (baseline, candidate))
    values = []
    for scale in (.8, 1.6):
        smoothed_old, smoothed_new = (gaussian_filter(z, scale) for z in (old, new))
        for low, high in ((0, 5), (5, 9), (9, 20)):
            region = (radius >= low) & (radius < high)
            for sign in (-1, 1):
                before = np.mean(np.maximum(sign * smoothed_old[region], 0.) ** 2)
                after = np.mean(np.maximum(sign * smoothed_new[region], 0.) ** 2)
                values.append(np.clip((before - after) / max(before, .2), -3., 1.))
        protected = (radius >= 7) & (radius <= 25) & (weight < .5) & (smoothed_old > 1.5)
        lost = np.maximum(smoothed_old[protected] - smoothed_new[protected], 0.)
        values.append(lost.sum() / max(smoothed_old[protected].sum(), 1.))
    for low, high in ((0, 3), (3, 6), (6, 10), (10, 16), (16, 25)):
        mask = (radius >= low) & (radius < high)
        for z in (old, new):
            inner = z[mask]
            values.extend((float(np.median(inner)), float(np.mean(np.abs(inner) >= 3.))))
    return values


def design(features, scale, quadratic):
    values = np.clip(features / scale, -5, 5)
    if not quadratic:
        return values
    left, right = np.asarray(list(combinations(range(len(scale)), 2))).T
    return np.column_stack((values, .3 * values[:, left] * values[:, right]))


@lru_cache(maxsize=4)
def _load(path, last_modified):
    return json.loads(Path(path).read_text(encoding="utf8"))


def score_preferences(path, features):
    model = _load(str(path), Path(path).stat().st_mtime_ns)
    return design(features, np.asarray(model["scale"]), model["quadratic"]) @ model["coefficients"]

