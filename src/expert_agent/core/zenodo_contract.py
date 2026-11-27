"""Versioned Zenodo targets. This module is never imported by vision/evidence."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path


@dataclass(frozen=True)
class ZenodoGradeContract:
    record_url: str = "https://zenodo.org/records/15025832"
    version: str = "v0.0.3"
    published_catalogue_md5: str = "21f9540189a8ea11a9165a80c341858b"
    metadata_mapping_version: str = "15025832_metadata_A_gt2_B_gt1"
    empirical_mapping_version: str = "15025832_csv_empirical_A_gt2_B_gt1p5"

    def score_to_grade(self, score: float, *, mapping_version: str) -> str:
        if not math.isfinite(score):
            raise ValueError("expert score must be finite; no clipping is allowed")
        if mapping_version == self.metadata_mapping_version:
            b_boundary = 1.
        elif mapping_version == self.empirical_mapping_version:
            b_boundary = 1.5
        else:
            raise ValueError("A declared grade mapping/version is required")
        return "A" if score > 2. else "B" if score > b_boundary else "C"

    def load_targets(self, path: str | Path, *, verify_current: bool = True) -> dict[str, dict]:
        path = Path(path)
        if verify_current and hashlib.md5(path.read_bytes()).hexdigest() != self.published_catalogue_md5:
            raise ValueError("Local primary catalogue does not match current Zenodo published checksum")
        result = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"id_str", "expert_score", "grade", "expert_total_votes", "subset"}.issubset(reader.fieldnames or []):
                raise ValueError("Required Zenodo target columns are missing")
            for row in reader:
                key = row["id_str"]
                if not key or key in result:
                    raise ValueError("Missing or duplicated catalogue id_str")
                score = float(row["expert_score"])
                if row["grade"] not in {"A", "B", "C"}:
                    raise ValueError("This contract has no supplied labelled X samples")
                result[key] = {**row, "expert_score": score, "catalogue_grade": row["grade"],
                    "metadata_rule_grade": self.score_to_grade(score, mapping_version=self.metadata_mapping_version),
                    "catalogue_empirical_rule_grade": self.score_to_grade(score, mapping_version=self.empirical_mapping_version)}
        return result

    def descriptor(self):
        return {"record_url": self.record_url, "version": self.version,
                "supervision": "catalogue_grade_and_expert_score_preserved",
                "metadata_mapping_version": self.metadata_mapping_version,
                "empirical_mapping_version": self.empirical_mapping_version,
                "X_evaluation": "unavailable because no labelled X samples were supplied.",
                "UNKNOWN_is_X": False}
