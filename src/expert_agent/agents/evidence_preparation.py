"""Deterministic measurement union BEFORE the sole interpretation pass.

Never reads labels or casts a vote. Original Observation is never modified.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
import numpy as np

from ..schemas.observation import SceneGeometryObservation

POLICY = "deterministic_evidence_union_v2"


def prepare_evidence(source, config):
    document = source.model_copy(deep=True)
    trace = {"policy": POLICY, "parameters": asdict(config), "items": [],
             "limitations": ["Heuristic morphology is not a calibrated human visual judgement.",
                             "Nominal SNR excludes search trials, covariance and foreground-fit uncertainty."],
             "source_observation_sha256": hashlib.sha256(
                 json.dumps(source.model_dump(mode="json"), sort_keys=True, ensure_ascii=False).encode()).hexdigest()}
    if source.supplementary_diagnostics.get('structure_boundary',{}).get('method')=='local_relative_guarded':
        from ..vision.structure_boundary_observations import verify_boundary_observations
        contract=verify_boundary_observations(source)
        trace.update(policy='current_local_relative_boundary_observations_v1',current_boundary_consumed=True,
            legacy_handoff_consumed=False,measurement_version_digest=contract['boundary_measurement_version_digest'],
            canonical_structure_ids=[s.id for s in document.structures],
            items=contract['items'],sampling_supports_are_physical_images=False)
        trace['limitations'].append('Pixel support connectivity does not establish physical image identity; ABC mapping remains uncalibrated.')
        return document,trace
    review = source.candidate_handoff_review
    if review is None:
        trace["limitations"].append("Legacy Observation has no complete pixel handoff; missing measurements are not reconstructed.")
        return document, trace
    if len({e.candidate_id for e in review.entries}) != len(review.entries):
        raise ValueError("duplicate candidate handoff IDs")
    cids = {e.candidate_id for e in review.entries}
    from ..vision.structure_support import records as support_records
    roles=support_records(source)
    audits_by_candidate = {
        candidate_id: [
            audit for audit in source.candidate_structure_audits
            if audit.candidate_id == candidate_id
        ]
        for candidate_id in cids
    }
    # Keep only historical structures not represented by the complete handoff.
    structures = [s for s in document.structures if not cids.intersection(s.source_candidate_ids)]
    seen_masks = {}
    for entry in sorted(review.entries, key=lambda e: e.candidate_id):
        item = entry.measurement
        reasons = []
        role=roles.get(entry.candidate_id)
        if role and role['role']=='foreground' and item is not None:
            if role['measurement_mask_sha256']!=entry.mask_sha256:
                raise ValueError('Observed role measurement binding mismatch')
            reasons.append('observed_role_foreground')
        if item is None:
            reasons.append("measurement_unavailable")
        else:
            if not np.isfinite(item.integrated_snr) or not np.isfinite(item.integrated_flux):
                reasons.append("nonfinite_signal")
            if item.pixel_count < config.candidate_grade_min_pixels:
                reasons.append("pixel_count_below_measurement_policy")
            if item.integrated_snr < config.candidate_grade_min_snr or item.integrated_flux <= 0:
                reasons.append("nominal_signal_below_measurement_policy")
        if entry.mask_sha256 and entry.mask_sha256 in seen_masks:
            reasons.append("duplicate_pixel_mask:" + seen_masks[entry.mask_sha256])
        elif entry.mask_sha256:
            seen_masks[entry.mask_sha256] = entry.candidate_id
        # Legacy route/isolation/occupancy warnings remain provenance. The
        # shared observed role is consumed here once for every candidate.
        target_id = entry.formal_structure_id or f"REVIEW_{entry.candidate_id}"
        trace["items"].append({
            "candidate_id": entry.candidate_id, "included": not reasons,
            "structure_id": target_id if not reasons else None,
            "source_ref": f"candidate_handoff_review.entries.{entry.candidate_id}",
            "mask_key": entry.mask_key, "mask_sha256": entry.mask_sha256,
            "reasons": reasons or ["measurable_positive_signal_not_lens_proof"],
            "measurements": item.model_dump(mode="json") if item is not None else None,
        })
        if not reasons:
            # Pixel remeasurement must not erase discovery provenance.  The
            # audit flags are cautions rather than vetoes, but downstream
            # high-confidence geometry and same-source colour pairing need to
            # know whether a structure was a route-supported primary candidate
            # or an off-route recovery candidate.
            flags = list(item.flags)
            if entry.legacy_handoff_class:
                flags.append(f"handoff_class:{entry.legacy_handoff_class}")
            for audit in audits_by_candidate[entry.candidate_id]:
                flags.append(f"handoff_class:{audit.handoff_class}")
                if audit.discovery_context:
                    flags.append(
                        f"audit_discovery_context:{audit.discovery_context}"
                    )
                flags.extend(audit.caution_flags)
            structures.append(item.model_copy(update={
                "id": target_id,
                "flags": list(dict.fromkeys(flags)),
            }))
    # Replace fragments only with a measured union, never with a filled route.
    for chain in document.arc_chains:
        members = set(chain.source_candidate_ids)
        if any(roles.get(cid,{}).get('role')=='foreground' for cid in members):
            continue
        if roles:
            entries_by_id={e.candidate_id:e for e in review.entries}
            valid=all(cid in entries_by_id and entries_by_id[cid].measurement is not None
                and entries_by_id[cid].mask_sha256==roles.get(cid,{}).get('measurement_mask_sha256') for cid in members)
            bindings={cid:entries_by_id[cid].mask_sha256 for cid in members} if valid else {}
            if not valid or chain.chain_level_evidence.get('member_mask_sha256')!=bindings:
                trace.setdefault('arc_chain_invalidations',[]).append(dict(id=chain.id,reason='member_measurement_or_aperture_binding_unavailable'))
                continue
        if chain.integrated_flux <= 0 or chain.integrated_snr < config.candidate_grade_min_snr:
            continue
        if not members.issubset(cids):
            raise ValueError("arc chain references missing candidates")
        # Legacy saved chains also inherit the flags of the canonical members
        # they replace. Live remeasurement alone cannot fix an old JSON cache.
        replaced = [s for s in structures if members.intersection(s.source_candidate_ids)]
        flags = list(chain.flags)
        for s in replaced:
            flags.extend(s.flags)
        for candidate_id in sorted(members):
            for audit in audits_by_candidate[candidate_id]:
                flags.append(f"handoff_class:{audit.handoff_class}")
                if audit.discovery_context:
                    flags.append(f"audit_discovery_context:{audit.discovery_context}")
                flags.extend(audit.caution_flags)
        inherited = chain.model_copy(update={"flags": list(dict.fromkeys(flags))})
        from ..vision.structure_semantics import chain_evidence
        if not inherited.chain_level_evidence:
            inherited.member_provenance_cautions, inherited.chain_level_evidence = chain_evidence(source, inherited)
        structures = [s for s in structures if not members.intersection(s.source_candidate_ids)]
        structures.append(inherited)
        trace.setdefault("arc_chain_replacements", []).append({"id": chain.id, "members": sorted(members), "no_gap_filling": True,
            "inherited_member_flags": sorted(set(flags) - set(chain.flags))})
    if len({s.id for s in structures}) != len(structures):
        raise ValueError("duplicate canonical structure IDs")
    document.structures = sorted(structures, key=lambda s: s.id)
    # Old scene statistics refer to old masks; do not reuse or sum arc extents.
    if structures and all(s.occupied_angle_bins_5deg is not None for s in structures):
        radii = np.array([s.median_radius_px for s in structures])
        angles = [s.tangential_misalignment_deg for s in structures if s.tangential_misalignment_deg is not None]
        bins = set().union(*(s.occupied_angle_bins_5deg for s in structures))
        document.scene_geometry = SceneGeometryObservation(
            structure_count=len(structures), common_radius_cv=float(radii.std()/radii.mean()) if radii.mean() > 0 else None,
            total_angular_coverage_deg=5.0 * len(bins),
            mean_tangential_misalignment_deg=float(np.mean(angles)) if angles else None,
            tangential_alignment_fraction=float(np.mean(np.array(angles) <= config.tangential_misalignment_max_deg)) if angles else None,
        )
    else:
        document.scene_geometry = None
        trace["limitations"].append("Union scene geometry unavailable without occupied pixel-angle bins for every structure.")
    trace["canonical_structure_ids"] = [s.id for s in document.structures]
    return document, trace
