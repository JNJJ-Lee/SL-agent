"""Freeze grades independently from local catalogue evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile


GRADES = ("A", "B", "C", "X")
STATUSES = ("graded", "unknown", "failed", "interrupted", "bounded_stop", "not_run")
ORIGINS = ("provider", "local_pipeline", "fixture", "none")
PREDICTION_FIELDS = {"sample_id", "status", "origin", "grade"}
REPORT_CATEGORIES = (*GRADES, *STATUSES[1:], "fixture")
FORMAT = "lensagent_grade_predictions_v1"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_identifier(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def _publish(path, value):
    """Publish atomically and exclusively, including when two writers race."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _normalized(version, cohort_ids, rows, provenance):
    if not _is_identifier(version):
        raise ValueError("A prediction version is required")
    if not cohort_ids or not all(_is_identifier(sample_id) for sample_id in cohort_ids):
        raise ValueError("The cohort must contain nonempty sample IDs")
    cohort = set(cohort_ids)
    if len(cohort) != len(cohort_ids):
        raise ValueError("Duplicate cohort sample ID")
    if not isinstance(provenance, dict) or any(not _is_identifier(path) or not _is_hash(sha) for path, sha in provenance.items()):
        raise ValueError("Provenance must map source paths to SHA-256 digests")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != PREDICTION_FIELDS:
            raise ValueError("Unexpected prediction fields")
        sample_id, status, origin, grade = (row[key] for key in ("sample_id", "status", "origin", "grade"))
        if not _is_identifier(sample_id) or sample_id not in cohort or sample_id in by_id:
            raise ValueError("Prediction has an unknown or duplicate sample ID")
        if status not in STATUSES or origin not in ORIGINS or (status == "not_run") != (origin == "none"):
            raise ValueError("Invalid prediction status or origin")
        if (status == "graded" and grade not in GRADES) or (status != "graded" and grade is not None):
            raise ValueError("Only a completed grade may contain A, B, C or X")
        by_id[sample_id] = row
    ids = sorted(cohort)
    return {
        "schema": FORMAT,
        "version": version,
        "cohort_sha256": _digest(ids),
        "provenance": dict(sorted(provenance.items())),
        "rows": [by_id.get(sample_id, {"sample_id": sample_id, "status": "not_run", "origin": "none", "grade": None}) for sample_id in ids],
    }


def freeze_predictions(path, version, cohort_ids, rows, *, provenance=None):
    """Publish one immutable, label-blind row per cohort member."""
    body = _normalized(version, list(cohort_ids), rows, provenance if provenance is not None else {})
    document = {**body, "sha256": _digest(body)}
    _publish(path, document)
    return document


def load_frozen_predictions(path):
    """Verify both the integrity and the schema of an immutable prediction set."""
    document = json.loads(Path(path).read_bytes())
    if not isinstance(document, dict):
        raise ValueError("Expected frozen prediction manifest")
    body = {key: value for key, value in document.items() if key != "sha256"}
    if document.get("sha256") != _digest(body):
        raise ValueError("Frozen prediction digest mismatch")
    rows = body.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Invalid frozen prediction rows")
    if body != _normalized(body.get("version"), [row.get("sample_id") for row in rows], rows, body.get("provenance")):
        raise ValueError("Invalid frozen prediction manifest")
    return document


def _read_catalogue(raw):
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if not reader.fieldnames or not {"id_str", "grade"}.issubset(reader.fieldnames):
        raise ValueError("Catalogue must include id_str and grade columns")
    catalogue = {}
    for row in reader:
        sample_id = row["id_str"]
        grade = row["grade"]
        if not _is_identifier(sample_id) or sample_id in catalogue:
            raise ValueError("Invalid or duplicate catalogue sample ID")
        catalogue[sample_id] = grade if grade in GRADES else None
    return catalogue


def _category(row):
    if row["origin"] == "fixture":
        return "fixture"
    return row["grade"] if row["status"] == "graded" else row["status"]


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(rows):
    confusion = {grade: dict.fromkeys(REPORT_CATEGORIES, 0) for grade in GRADES}
    prediction_counts = Counter(row["outcome"] for row in rows)
    for row in rows:
        if row["reference_grade"] in GRADES:
            confusion[row["reference_grade"]][row["outcome"]] += 1
    per_grade = {}
    for grade in GRADES:
        support = sum(confusion[grade].values())
        predicted = sum(values[grade] for values in confusion.values())
        correct = confusion[grade][grade]
        per_grade[grade] = {"reference_count": support, "predicted_count": predicted, "precision": _ratio(correct, predicted), "recall": _ratio(correct, support)}
    reference_size = sum(score["reference_count"] for score in per_grade.values())
    graded_size = sum(score["predicted_count"] for score in per_grade.values())
    correct = sum(confusion[grade][grade] for grade in GRADES)
    recalls = [score["recall"] for score in per_grade.values() if score["recall"] is not None]
    return {
        "cohort_size": len(rows),
        "reference_size": reference_size,
        "graded_reference_size": graded_size,
        "coverage": _ratio(graded_size, reference_size),
        "correct": correct,
        "accuracy_on_graded": _ratio(correct, graded_size),
        "correct_over_reference": _ratio(correct, reference_size) if graded_size else None,
        "balanced_accuracy": _ratio(sum(recalls), len(recalls)) if graded_size else None,
        "prediction_counts": {category: prediction_counts[category] for category in REPORT_CATEGORIES},
        "confusion": confusion,
        "per_grade": per_grade,
    }


def _compare(rows, baseline):
    old = {row["sample_id"]: row["outcome"] for row in baseline}
    groups = {name: [] for name in ("newly_graded", "no_longer_graded", "corrected", "regressed", "changed_incorrect")}
    n = correct_before = correct_after = 0
    for row in rows:
        sample_id, after, reference = row["sample_id"], row["outcome"], row["reference_grade"]
        if reference not in GRADES:
            continue
        before = old[sample_id]
        if before in GRADES and after in GRADES:
            n += 1
            correct_before += before == reference
            correct_after += after == reference
            if before != after:
                name = "corrected" if after == reference else "regressed" if before == reference else "changed_incorrect"
                groups[name].append(sample_id)
        elif after in GRADES:
            groups["newly_graded"].append(sample_id)
        elif before in GRADES:
            groups["no_longer_graded"].append(sample_id)
    return {"scored_in_both": n, "baseline_accuracy": _ratio(correct_before, n), "current_accuracy": _ratio(correct_after, n), **groups}


def _join(document, catalogue):
    return [{**row, "reference_grade": catalogue.get(row["sample_id"]), "outcome": _category(row)} for row in document["rows"]]


def evaluate_predictions(frozen_path, catalogue_path, output_path, *, baseline_path=None):
    """Verify predictions first, then join the exact catalogue IDs locally."""
    predictions = load_frozen_predictions(frozen_path)
    baseline = load_frozen_predictions(baseline_path) if baseline_path is not None else None
    if baseline is not None and baseline["cohort_sha256"] != predictions["cohort_sha256"]:
        raise ValueError("Paired prediction versions must use the same cohort")
    raw_catalogue = Path(catalogue_path).read_bytes()
    catalogue = _read_catalogue(raw_catalogue)
    rows = _join(predictions, catalogue)
    result = {
        "schema": "lensagent_local_grade_evaluation_v1",
        "version": predictions["version"],
        "prediction_sha256": predictions["sha256"],
        "catalogue_sha256": _sha(raw_catalogue),
        "cohort_sha256": predictions["cohort_sha256"],
        "unmatched_ids": [row["sample_id"] for row in rows if row["sample_id"] not in catalogue],
        "matched_ungraded_ids": [row["sample_id"] for row in rows if row["sample_id"] in catalogue and row["reference_grade"] is None],
        "metrics": _metrics(rows),
        "rows": rows,
    }
    if baseline is not None:
        baseline_rows = _join(baseline, catalogue)
        result["baseline"] = {"version": baseline["version"], "prediction_sha256": baseline["sha256"], "metrics": _metrics(baseline_rows)}
        result["paired_comparison"] = _compare(rows, baseline_rows)
    _publish(output_path, result)
    return result


def _has_provider_receipt(metadata):
    return _is_hash(metadata.get("request_sha256")) and bool(metadata.get("model")) and metadata.get("finish_reason") in {"stop", "tool_calls"}


def _archived_run_status(state, origin):
    metadata = [event.get("metadata", {}) for event in state.get("events", [])]
    has_provider_receipt = any(_has_provider_receipt(event) for event in metadata)
    has_fixture_reply = any(event.get("network_requests") == 0 or event.get("model", "").startswith("LOCAL_FIXTURE") for event in metadata)
    if has_fixture_reply and origin != "fixture":
        raise ValueError("The recorded replies are from a local fixture")
    if has_provider_receipt and origin != "provider":
        raise ValueError("The archived run contains provider receipts")
    status = state.get("status")
    if status == "completed":
        if origin == "provider" and not has_provider_receipt:
            raise ValueError("Completed provider analysis lacks provider receipts")
        return "unknown"
    if status == "bounded_stop":
        return "bounded_stop"
    if state.get("api_failure"):
        return "failed"
    if status == "running" or state.get("api_pending"):
        return "interrupted"
    return "failed"


def scan_autonomous_v2_run(run, *, origin):
    """Read engineering run receipts. V2 has no grade output contract."""
    if origin not in {"provider", "local_pipeline", "fixture"}:
        raise ValueError("Specify the execution origin of the archived run")
    run = Path(run)
    sources = {}

    def bound_json(path):
        raw = path.read_bytes()
        sources[path.relative_to(run).as_posix()] = _sha(raw)
        return json.loads(raw)

    rows = []
    if (run / "source_manifest.json").is_file():
        bound_json(run / "source_manifest.json")
    for bundle in sorted((run / "cases").glob("*/evidence/bundle.json")):
        evidence = bound_json(bundle)
        sample_id = evidence["sample_id"]
        analysis = bundle.parents[1] / "analysis/analysis.json"
        if analysis.is_file():
            state = bound_json(analysis)
            binding = state.get("binding", {})
            if binding.get("sample_id") != sample_id:
                raise ValueError("Analysis sample does not match its bundle")
            if "bundle_sha256" in binding:
                digest = _sha(json.dumps(evidence, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8"))
                if binding["bundle_sha256"] != digest:
                    raise ValueError("Analysis bundle digest mismatch")
            status, row_origin = _archived_run_status(state, origin), origin
        else:
            status, row_origin = "not_run", "none"
        rows.append({"sample_id": sample_id, "status": status, "origin": row_origin, "grade": None})
    if not rows:
        raise ValueError("No case evidence bundles in the specified V2 run")
    return rows, sources


def compare_image_members(atoms, reference_images, excluded_atoms):
    """Compare an exact image proposal against the known part of a reference."""
    if atoms & excluded_atoms:
        return "contains_explicitly_excluded_atom"
    shared = [group for group in reference_images.values() if group & atoms]
    if len(shared) > 1:
        return "joins_known_separate_groups"
    if not shared:
        return "unassessed"
    group = shared[0]
    if group == atoms:
        return "exact_known_group"
    if group < atoms:
        return "exact_known_group_with_unassessed_atoms"
    return "part_of_known_group"


def compare_system_members(image_atoms, reference_images, accepted_systems):
    """Compare complete member sets; a proper accepted subset remains compatible."""
    if not accepted_systems:
        return "no_accepted_system_reference"
    ids_by_group = {frozenset(atoms): image_id for image_id, atoms in reference_images.items()}
    mapped = {ids_by_group.get(frozenset(atoms)) for atoms in image_atoms}
    if mapped and None not in mapped and len(mapped) == len(image_atoms):
        if mapped in accepted_systems:
            return "exact_accepted_system"
        if any(mapped < accepted for accepted in accepted_systems):
            return "compatible_subset_of_accepted_system"
    return "unresolved_against_available_system_reference"
