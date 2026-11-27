"""Anonymous measurements and real program configurations; no legacy grade."""
import hashlib
import json
import re

from ..agents.configuration_local import build_configuration_local_evidence
from ..agents.evidence_preparation import prepare_evidence
from .config import ReasoningConfig


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def anonymous(value, identifiers=()):
    if isinstance(value, dict):
        return {k: anonymous(v, identifiers) for k, v in value.items()
                if k not in {"object_id", "input_path", "reference_grade", "expert_score", "catalogue_grade", "artifacts", "provenance", "centroid_ra_deg", "centroid_dec_deg", "published_grade", "vote_category"}
                and not k.endswith(("_path", "_file"))}
    if isinstance(value, list):
        return [anonymous(v, identifiers) for v in value]
    if isinstance(value, str):
        for identity in sorted((str(x) for x in identifiers if x), key=len, reverse=True):
            value = value.replace(identity, "[hidden]")
        return re.sub(r"[A-Za-z]:[\\/][^\s;]+", "[hidden-path]", value)
    return value


def prepare_llm_evidence(source, config=None):
    cfg = config or ReasoningConfig()
    canonical, _ = prepare_evidence(source, cfg)
    raw = canonical.model_dump(mode="json")
    selected = {k: raw[k] for k in ("schema_version", "band", "image_shape", "nucleus_xy", "data_quality", "foreground_galaxy", "scene_geometry", "alternative_indicators", "foreground_model_comparison", "limitations") if k in raw}
    selected["structures"] = {s.id: s.model_dump(mode="json") for s in canonical.structures}
    selected["canonical_structure_count"] = len(canonical.structures)
    needed = set()
    for section in (canonical.data_quality, canonical.foreground_galaxy, canonical.scene_geometry, canonical.alternative_indicators, canonical.foreground_model_comparison):
        needed.update(getattr(section, "measurement_ids", []) or [])
    for structure in canonical.structures:
        needed.update(structure.measurement_ids)
    selected["measurements"] = {m.id: m.value for m in canonical.measurements if m.id in needed}
    selected["measurement_context"] = {m.id: {k: getattr(m, k) for k in ("kind", "unit", "reliability", "method", "correlation_group", "flags")} for m in canonical.measurements if m.id in needed}
    multiband = canonical.supplementary_diagnostics.get("multiband") or {}
    selected["multiband"] = {k: multiband[k] for k in ("status", "bands", "apertures", "colours", "decontaminated_apertures", "limitations", "psf_matching") if k in multiband}
    relationships = multiband.get("relationship_audit") or {}
    selected["relationships"] = {k: relationships[k] for k in ("component_pairs", "candidate_vs_foreground", "limitations") if k in relationships}
    # Repeated failed/suggestive fitting attempts are process diagnostics, not
    # independent colour observations. Preserve final status, quality and flux
    # diagnostics here; full attempts remain accessible through colour_relation.
    for section in ("component_pairs", "candidate_vs_foreground"):
        selected["relationships"][section] = [
            {**{key: value for key, value in record.items() if key != "suggestive_attempts"},
             "detailed_attempts_available_via_colour_relation": bool(record.get("suggestive_attempts"))}
            for record in relationships.get(section, [])]
    local = build_configuration_local_evidence(canonical, cfg, v2_semantics=True)
    compact = {}
    for candidate in local["configurations"]:
        candidate = dict(candidate)
        geometry = dict(candidate["geometry_evidence"])
        for repeated in ("members", "chain_level_evidence", "member_provenance_cautions"):
            geometry.pop(repeated, None)
        candidate["geometry_evidence"] = geometry
        candidate["full_local_details_available_via_configuration_detail"] = True
        compact[candidate["configuration_id"]] = candidate
    selected["configuration_candidates"] = compact
    selected["configuration_generation_policy"] = local["generation_policy"]
    selected["supplemental_measurements"] = {}
    selected["input_contract"] = "numeric_only_no_images_no_target_labels_no_rule_grade"
    clean = anonymous(selected, (source.object_id, source.input_path))
    return canonical, clean
