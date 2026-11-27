"""Union-level measurement semantics; never reads labels or assigns a grade."""
from __future__ import annotations

import hashlib
import numpy as np

from ..core.config import ReasoningConfig
from .structure_measurement import inherited_flags


def control_quality(coverage, contrast=None, positive_fraction=None, config=None):
    cfg = config or ReasoningConfig()
    if coverage is None or coverage <= 0 or contrast is None or positive_fraction is None:
        return "control_unavailable"
    if coverage < cfg.observability_min_control_coverage:
        return "control_low_coverage"
    return "control_valid"


def chain_evidence(document, chain, arrays=None, mask=None):
    """Use the union's measured curvature and routes, not member warnings.

    The 2 / .67 definition is the existing measured-chain acceptance policy.
    It is not a new ABC boundary. Route agreement is recorded separately;
    a supported curved union does not magically prove multiple imaging.
    """
    cfg = ReasoningConfig()
    own_geometry_available = chain.local_tangential_fraction is not None and chain.local_shape_count > 0
    supported = own_geometry_available and chain.local_shape_count >= 2 and chain.local_tangential_fraction >= .67
    quality = control_quality(chain.input_radial_control_coverage, chain.input_radial_contrast_snr, chain.input_radial_positive_fraction, cfg)
    relations = []
    if mask is not None:
        ys, xs = np.where(mask)
        for route in document.geometric_paths:
            # Same ellipse convention as detectors.path_pixel_consistency.
            angle = np.radians(route.position_angle_deg)
            dx, dy = xs-route.center_xy[0], ys-route.center_xy[1]
            xp = dx*np.cos(angle)+dy*np.sin(angle)
            yp = -dx*np.sin(angle)+dy*np.cos(angle)
            deviation = np.abs(np.hypot(xp, yp/route.axis_ratio)-route.semi_major_radius_px)
            median = float(np.median(deviation))
            member_ids = set(chain.source_candidate_ids)
            independent = sorted(member_ids.intersection(set(route.linked_candidate_ids)|set(route.recovered_candidate_ids))-set(route.seed_candidate_ids))
            relations.append({"route_id": route.id, "median_deviation_px": median, "half_width_px": route.half_width_px,
                              "overlap_fraction": float(np.mean(deviation <= route.half_width_px)),
                              "consistent": median <= route.half_width_px,
                              "on_minus_off_path_snr": route.on_minus_off_path_snr,
                              "independent_member_candidate_ids": independent,
                              "independent_route_support": bool(median <= route.half_width_px and route.on_minus_off_path_snr > 0 and independent),
                              "measurement_ref": f"geometric_paths.{route.id}"})
    route_state = "supported" if any(r["independent_route_support"] for r in relations) else "unsupported" if relations else "unavailable"
    cautions = {cid: list(inherited_flags(document, [cid])) for cid in sorted(chain.source_candidate_ids)}
    return cautions, {"policy": "union_geometry_separate_from_member_provenance_v1",
                      "measurement_mode": "exact_union_pixels" if mask is not None else "saved_union_measurements_no_pixel_refresh",
                      "union_mask_sha256": hashlib.sha256(np.asarray(mask,dtype=np.uint8).tobytes()).hexdigest() if mask is not None else None,
                      "chain_level_geometry_support": "supported" if supported else "unsupported" if own_geometry_available else "unavailable",
                      "member_warning_is_automatic_contradiction": False,
                      "route_support": route_state, "route_relations": relations,
                      "local_shape_count": chain.local_shape_count, "local_tangential_fraction": chain.local_tangential_fraction,
                      "control_quality": quality, "comparison_integrated_snr": chain.comparison_integrated_snr,
                      "comparison_occupancy": chain.foreground_comparison_survival_fraction,
                      "measurement_refs": [f"arc_chains.{chain.id}"],
                      "limits": ["Curvature and route reuse detection pixels and are correlated.", "Union geometry does not establish a same-source family or physical lens truth."]}


def local_geometry_supported(structure):
    if "observed_pixel_union_no_gap_filling" in structure.flags:
        return structure.chain_level_evidence.get("chain_level_geometry_support") == "supported"
    return "geometry_route_support_absent" not in structure.flags
