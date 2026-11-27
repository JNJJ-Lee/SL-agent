"""Explicit, label-blind configurations for legacy shadow and formal V2 evidence.

Every candidate is retained. Ordering is for display only and is never used to
choose a grade. Local evidence is rebuilt from member measurements, rather than
filtering a global decision's totals or colour cap.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json

import numpy as np

from ..core.config import ReasoningConfig
from .physical_image_groups import build_physical_image_groups, cross_quad_is_supported

POLICY = "configuration_local_shadow_v1"


@dataclass(frozen=True)
class LensConfigurationCandidate:
    configuration_id: str
    configuration_type: str
    member_structure_ids: list[str]
    member_candidate_ids: list[str]
    physical_image_groups: list[dict]
    same_source_hypothesis: bool
    geometry_evidence: dict
    observability_evidence: dict
    colour_evidence: dict
    identity_evidence: dict
    comparison_evidence: dict
    missing_evidence: list[str]
    contradictions: list[dict]
    quality_flags: list[str]
    observation_refs: list[str]

    def to_dict(self):
        return asdict(self)


def _key(kind, ids):
    digest = hashlib.sha256(json.dumps([kind, sorted(ids)]).encode()).hexdigest()[:16]
    return f"K_{kind}_{digest}"


def _distance(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def _span(items):
    angles = sorted(s.position_angle_deg for s in items)
    return 360. - max(b - a for a, b in zip(angles, angles[1:] + [angles[0] + 360.]))


def _radius_compatible(items, cfg):
    radii = [s.median_radius_px for s in items]
    return min(radii) > 0 and max(radii) / min(radii) <= cfg.configuration_max_radius_ratio


def _curved(s, cfg):
    return (s.angular_occupied_deg is not None and s.angular_occupied_deg >= cfg.curved_min_coverage_deg
            and s.radial_fractional_width is not None and s.radial_fractional_width <= cfg.curved_radial_width_max
            and s.local_shape_count >= 3 and s.local_tangential_fraction is not None
            and s.local_tangential_fraction >= cfg.curved_local_alignment_min
            and s.subtraction_core_overlap_fraction != 1.)


def _disc(s, cfg):
    return (s.subtraction_core_overlap_fraction is not None and s.subtraction_core_overlap_fraction >= cfg.foreground_disc_core_overlap_min
            and s.radial_fractional_width is not None and s.radial_fractional_width >= cfg.foreground_disc_radial_width_min
            and s.local_tangential_fraction is not None and s.local_tangential_fraction <= cfg.foreground_disc_local_tangential_max)


def _tangential(s, cfg):
    return not _disc(s, cfg) and (_curved(s, cfg) or (
        s.tangential_misalignment_deg is not None and s.tangential_misalignment_deg <= cfg.tangential_compatible_max_deg
        and s.axis_ratio is not None and s.axis_ratio >= cfg.morphology_min_axis_ratio
        and s.angular_extent_deg >= cfg.short_arc_min_extent_deg))


def _local(document, kind, members, cfg, v2_semantics=False):
    """Only member facts enter this record. Even physical grouping is local."""
    members = sorted(members, key=lambda s: s.id)
    ids = [s.id for s in members]
    cids = sorted({c for s in members for c in s.source_candidate_ids})
    local_doc = document.model_copy(update={"structures": members})
    groups = build_physical_image_groups(local_doc, cfg)
    group_records = []
    for group in groups:
        record = group.to_trace()
        record["id"] = _key("physical", group.structure_ids)
        if v2_semantics:
            record["member_candidate_ids"] = sorted({cid for s in group.members for cid in s.source_candidate_ids})
        group_records.append(record)
    group_by_structure = {sid: group["id"] for group in group_records for sid in group["structure_ids"]}
    same_source = kind in {"fold", "cusp", "opposed_double", "distributed", "radial_tangential", "compact_multiple", "cross_quad"}
    radii = np.array([s.median_radius_px for s in members])
    bins_available = all(s.occupied_angle_bins_5deg is not None for s in members)
    bins = sorted(set().union(*(s.occupied_angle_bins_5deg or [] for s in members)))
    geometry = {
        "member_count": len(members), "coverage_deg": 5. * len(bins) if bins_available else None,
        "radius_cv": float(radii.std() / radii.mean()) if radii.mean() > 0 else None,
        "tangential_member_count": sum(_tangential(s, cfg) for s in members),
        "members": [{"structure_id": s.id, "integrated_snr": s.integrated_snr,
                     "threshold_survival_fraction": s.threshold_survival_fraction,
                     "angular_extent_deg": s.angular_extent_deg, "angular_occupied_deg": s.angular_occupied_deg,
                     "median_radius_px": s.median_radius_px, "tangential_misalignment_deg": s.tangential_misalignment_deg,
                     "local_shape_count": s.local_shape_count, "local_tangential_fraction": s.local_tangential_fraction,
                     "radial_fractional_width": s.radial_fractional_width,
                     "radial_width_px": s.radial_width_px, "radial_width_psf": s.radial_width_psf} for s in members],
    }
    if v2_semantics:
        geometry["chain_level_evidence"] = []
        for s in members:
            if not s.chain_level_evidence:
                continue
            # Raw route-search diagnostics may span other candidates. They
            # cannot become local support or opposition for this union.
            local_relations = []
            for r in s.chain_level_evidence.get("route_relations", []):
                independent = sorted(set(r.get("independent_member_candidate_ids", [])).intersection(s.source_candidate_ids))
                if not independent:
                    continue
                local_relations.append({k:r.get(k) for k in ("route_id","median_deviation_px","half_width_px","overlap_fraction","consistent","measurement_ref")})
                local_relations[-1]["independent_member_candidate_ids"] = independent
            scoped = {k:v for k,v in s.chain_level_evidence.items() if k not in {"route_relations","route_support","limits"}}
            scoped.update(structure_id=s.id,route_relations=local_relations,
                route_support="supported" if any(r['consistent'] for r in local_relations) else "unsupported" if local_relations else "unavailable",
                route_evidence_scope="union_pixel_consistency_and_independent_members_only_not_global_path_SNR")
            from ..vision.structure_semantics import control_quality
            scoped["control_quality"] = control_quality(s.input_radial_control_coverage,
                s.input_radial_contrast_snr,s.input_radial_positive_fraction,cfg)
            geometry["chain_level_evidence"].append(scoped)
        geometry["member_provenance_cautions"] = {s.id:s.member_provenance_cautions for s in members if s.member_provenance_cautions}
    observable = []
    for s in members:
        if (s.input_radial_control_coverage is None or s.input_radial_control_coverage < cfg.observability_min_control_coverage
                or s.input_radial_contrast_snr is None or s.input_radial_positive_fraction is None):
            status = "control_limited_or_unavailable"
        elif (s.input_radial_contrast_snr >= cfg.observability_visible_min_contrast_snr
              and s.input_radial_positive_fraction >= cfg.observability_visible_min_positive_fraction):
            status = ("input_visible_but_broad_relative_to_psf" if s.radial_width_psf is not None
                      and s.radial_width_psf >= cfg.observability_broad_min_width_psf else "input_visible")
        elif s.input_radial_contrast_snr < 0 or s.input_radial_positive_fraction < .30:
            status = "residual_only_or_input_negative"
        else:
            status = "marginal_input_visibility"
        observable.append({"structure_id": s.id, "status": status, "contrast_snr": s.input_radial_contrast_snr,
                           "positive_fraction": s.input_radial_positive_fraction,
                           "control_coverage": s.input_radial_control_coverage, "width_psf": s.radial_width_psf})
        if v2_semantics:
            from ..vision.structure_semantics import control_quality
            observable[-1]["control_quality"] = control_quality(s.input_radial_control_coverage,
                s.input_radial_contrast_snr,s.input_radial_positive_fraction,cfg)
    observability = {"members": observable, "visible_count": sum(i["status"] in {"input_visible", "input_visible_but_broad_relative_to_psf"} for i in observable),
                     "broad_count": sum(i["status"] == "input_visible_but_broad_relative_to_psf" for i in observable),
                     "measured_count": sum(i["contrast_snr"] is not None for i in observable)}
    identity_pairs = []
    for a, b in combinations(members, 2):
        if not (_tangential(a, cfg) and _tangential(b, cfg)):
            continue
        abins = a.occupied_angle_bins_5deg or [int(a.position_angle_deg // 5)]
        bbins = b.occupied_angle_bins_5deg or [int(b.position_angle_deg // 5)]
        gap = 5. * min(min(abs(x - y), 72 - abs(x - y)) for x in abins for y in bbins)
        ratio = max(a.median_radius_px, b.median_radius_px) / min(a.median_radius_px, b.median_radius_px) if min(a.median_radius_px, b.median_radius_px) > 0 else None
        same_group = group_by_structure[a.id] == group_by_structure[b.id]
        relation = ("same_physical_image_fragments" if same_group else "fragment_or_merging_images_ambiguous"
                    if gap <= cfg.identity_ambiguous_max_angular_gap_deg and ratio is not None and ratio <= cfg.identity_ambiguous_max_radius_ratio
                    else "spatially_separated_candidate_images" if gap >= cfg.identity_separated_min_angular_gap_deg
                    else "physical_image_identity_unresolved")
        identity_pairs.append({"first": a.id, "second": b.id, "relation": relation,
                               "angular_footprint_gap_deg": gap, "radius_ratio": ratio})
    identity = {"pairs": identity_pairs, "physical_image_group_count": len(groups),
                "ambiguity_count": sum(p["relation"] in {"fragment_or_merging_images_ambiguous", "physical_image_identity_unresolved"} for p in identity_pairs),
                "chain_structure_ids": [s.id for s in members if "observed_pixel_union_no_gap_filling" in s.flags]}
    mb = document.supplementary_diagnostics.get("multiband", {})
    relationship = mb.get("relationship_audit", {})
    pair_records = {tuple(sorted((r.get("first"), r.get("second")))): r for r in relationship.get("component_pairs", [])
                    if r.get("first") and r.get("second")}
    eligible_pairs = set()
    for a, b in combinations(members, 2):
        if not same_source or group_by_structure[a.id] == group_by_structure[b.id]:
            continue
        if v2_semantics:
            # K already explicitly proposes a common source. Route/provenance
            # caution is not permission to erase a reliable test of that
            # hypothesis. Distinct physical groups and measured colour quality
            # determine eligibility; geometry support is separate evidence.
            supported_pair = True
        else:
            supported_pair = "geometry_route_support_absent" not in a.flags and "geometry_route_support_absent" not in b.flags
        if (not supported_pair or set(a.source_candidate_ids).intersection(b.source_candidate_ids)):
            continue
        eligible_pairs.update(tuple(sorted((x, y))) for x in a.source_candidate_ids for y in b.source_candidate_ids if x != y)
    colour_pairs = []
    for pair in sorted(eligible_pairs):
        r = pair_records.get(pair, {}) if mb.get("status") == "measured" else {}
        colour_pairs.append({"first": pair[0], "second": pair[1], "status": r.get("status", "unknown"),
                             "evidence_tier": r.get("evidence_tier"), "reliable_common_band_count": r.get("reliable_common_band_count"),
                             "maximum_color_departure_mag": r.get("maximum_color_departure_mag"),
                             "maximum_departure_sigma": r.get("maximum_departure_sigma"),
                             "observation_ref": "supplementary_diagnostics.multiband.relationship_audit.component_pairs"})
    conflicts = [p for p in colour_pairs if p["status"] == "strongly_inconsistent" and p["evidence_tier"] == "high_confidence"]
    colour = {"available": mb.get("status") == "measured", "eligible_pair_count": len(eligible_pairs),
              "pairs": colour_pairs, "reliable_pair_count": sum(p["evidence_tier"] == "high_confidence" for p in colour_pairs),
              "reliable_consistent_pair_count": sum(p["status"] == "consistent_with_achromatic_scaling" and p["evidence_tier"] == "high_confidence" for p in colour_pairs),
              "local_colour_caps_A": bool(conflicts),
              "candidate_vs_foreground": [{k: r.get(k) for k in ("candidate", "status", "evidence_tier")}
                                           for r in relationship.get("candidate_vs_foreground", []) if r.get("candidate") in cids]}
    comp_available = document.foreground_model_comparison is not None and document.foreground_model_comparison.comparison_success
    comp_values = [{"structure_id": s.id, "comparison_integrated_snr": s.comparison_integrated_snr,
                    "threshold_occupancy": s.foreground_comparison_survival_fraction} for s in members]
    comparison = {"available": comp_available, "members": comp_values,
                  "positive_member_count": sum(comp_available and s.comparison_integrated_snr is not None and s.comparison_integrated_snr >= cfg.candidate_grade_min_snr for s in members),
                  "all_members_signed_conflict": bool(comp_available and all(s.comparison_integrated_snr is not None and s.comparison_integrated_snr <= -cfg.candidate_grade_min_snr for s in members))}
    missing = []
    if not bins_available:
        missing.append("occupied_angle_bins")
    missing += [f"input_visibility:{o['structure_id']}" for o in observable if o["status"] == "control_limited_or_unavailable"]
    missing += [f"colour:{p['first']}:{p['second']}" for p in colour_pairs if p["status"] == "unknown"]
    if same_source and not eligible_pairs:
        missing.append("testable_independent_same_source_colour_pair")
    if not comp_available or any(s.comparison_integrated_snr is None for s in members):
        missing.append("comparison_model_response")
    contradictions = [{"reason": "reliable_same_source_colour_conflict", "pair": [p["first"], p["second"]]} for p in conflicts]
    if comparison["all_members_signed_conflict"]:
        contradictions.append({"reason": "signed_foreground_model_conflict", "structure_ids": ids})
    return LensConfigurationCandidate(_key(kind, ids), kind, ids, cids, group_records, same_source, geometry,
                                      observability, colour, identity, comparison, missing, contradictions,
                                      sorted({f for s in members for f in s.flags}), [f"structures.{sid}" for sid in ids])


def build_configuration_local_evidence(document, config=None, *, v2_semantics=False):
    cfg = config or ReasoningConfig()
    structures = sorted(document.structures, key=lambda s: s.id)
    proposals = {}

    def add(kind, members):
        ids = tuple(sorted(s.id for s in members))
        proposals[(kind, ids)] = _local(document, kind, members, cfg, v2_semantics).to_dict()

    tangential = [s for s in structures if _tangential(s, cfg)]
    radial = [s for s in structures if not _disc(s, cfg) and s.tangential_misalignment_deg is not None
              and s.tangential_misalignment_deg >= cfg.radial_alignment_min_deg
              and s.axis_ratio is not None and s.axis_ratio >= cfg.morphology_min_axis_ratio]
    for s in structures:
        add("tangential_arc" if s in tangential else "single_image", [s])
        if _curved(s, cfg):
            add("annular_or_partial_ring", [s])
    for pair in combinations(tangential, 2):
        if not _radius_compatible(pair, cfg):
            continue
        distance = _distance(*(s.position_angle_deg for s in pair))
        if distance <= cfg.fold_pair_max_separation_deg:
            add("fold", pair)
        if distance >= cfg.a_shadow_double_min_separation_deg:
            add("opposed_double", pair)
    for group in combinations(tangential, 3):
        if not _radius_compatible(group, cfg):
            continue
        if _span(group) <= cfg.cusp_group_max_span_deg:
            add("cusp", group)
        if (_span(group) >= cfg.a_shadow_distributed_min_span_deg and
                min(_distance(a.position_angle_deg, b.position_angle_deg) for a, b in combinations(group, 2)) >= cfg.a_shadow_distributed_min_pair_separation_deg):
            add("distributed", group)
    for r in radial:
        for t in tangential:
            add("radial_tangential", [r, t])
    width = document.supplementary_diagnostics.get("psf_fwhm_px")
    compact = [s for s in structures if width is not None and width > 0 and s.angular_extent_deg <= cfg.compact_image_max_extent_deg
               and s.axis_ratio is not None and s.axis_ratio <= cfg.morphology_min_axis_ratio and s.pixel_count <= np.pi * width**2]
    for group in combinations(compact, 4):
        if _radius_compatible(group, cfg) and _span(group) >= 180.:
            add("compact_multiple", group)
    physical = build_physical_image_groups(document, cfg)
    for group in combinations([g for g in physical if g.psf_scale_eligible], 4):
        if cross_quad_is_supported(list(group), cfg):
            add("cross_quad", [s for g in group for s in g.members])
    ordered = [proposals[k] for k in sorted(proposals)]
    if v2_semantics:
        for k in ordered:
            k["source_relationship"] = {"status":"proposed_common_source" if k["same_source_hypothesis"] else "not_claimed",
                "source_family_id":_key("source", k["member_structure_ids"]) if k["same_source_hypothesis"] else None,
                "authority":"automatic_configuration_hypothesis_not_human_annotation_or_target"}
    # External structures are separate relations and cannot enter a K's local totals.
    outside = [{"configuration_id": k["configuration_id"], "unexplained_structure_ids": sorted(set(s.id for s in structures) - set(k["member_structure_ids"])),
                "competing_structure_ids": [], "competition_status": "not_established"} for k in ordered]
    return {"policy": POLICY, "used_for_grading": False, "configurations": ordered, "external_structure_relations": outside,
            "generation_policy": "all_single_members_and_existing_geometric_pair_triple_four_image_templates_no_label_or_grade_selection",
            "ordering_policy": "configuration_type_then_lexicographic_member_ids_display_only_no_primary_selection",
            "selected_configuration_id": None, "parameters": asdict(cfg),
            "limitations": ["Geometric proposals do not establish source identity.", "Compact/cross templates enumerate four-image subsets; higher multiplicity is not exhaustively enumerated.",
                            "Legacy shadow remains separate from the formal V2 local evidence workflow."]}
