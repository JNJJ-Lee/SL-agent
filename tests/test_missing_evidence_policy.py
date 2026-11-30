"""Current defaults, independently of the explicit historical fixture helper."""
from copy import deepcopy
import pytest

from expert_agent.core.config import ReasoningConfig
from expert_agent.core.state import ExpertState
from expert_agent.core.workflow import ExpertWorkflow
from tests.test_reasoning import make_observation


def fold():
    doc = make_observation(structure_count=2)
    for structure, angle in zip(doc.structures, (10.0, 40.0)):
        structure.position_angle_deg = angle
        structure.angular_extent_deg = 30.0
        structure.source_candidate_ids = [f"C{structure.id[1:]}"]
    return doc


def assess(doc, config=None):
    state = ExpertWorkflow(config).run(ExpertState(observation_document=deepcopy(doc)))
    boundary = next(e["content"]["geometry_boundary_shadow"] for e in state.reasoning_trace
                    if e["action"] == "decision_conditions")
    assert state.decision_audit.audit_passed
    return state, boundary


def test_missing_visibility_needs_positive_corroboration_or_explicit_historical_mode():
    doc = fold()
    state, boundary = assess(doc)
    assert state.expert_assessment.vote_category == "B"
    assert boundary["a_eligible"]
    assert not boundary["legacy_geometry_only_A_used"]
    assert boundary["confidence_blocking_reasons"] == ["no_measured_high_confidence_corroboration"]
    historical, boundary = assess(doc, ReasoningConfig(legacy_geometry_only_A_compatibility=True))
    assert historical.expert_assessment.vote_category == "A"
    assert boundary["legacy_geometry_only_A_used"]
    assert "historical geometry-only compatibility" in historical.expert_assessment.assessment_rationale


def test_deleting_weak_visibility_does_not_create_an_A():
    doc = fold()
    for structure in doc.structures:
        structure.input_radial_contrast_snr = 1.0
        structure.input_radial_positive_fraction = 0.8
        structure.input_radial_control_coverage = 1.0
        structure.radial_width_psf = 1.0
    assert assess(doc)[0].expert_assessment.vote_category == "B"
    for structure in doc.structures:
        structure.input_radial_contrast_snr = None
        structure.input_radial_positive_fraction = None
        structure.input_radial_control_coverage = None
    assert assess(doc)[0].expert_assessment.vote_category == "B"


def test_real_colour_can_corroborate_A_without_visibility_measurements():
    doc = fold()
    doc.supplementary_diagnostics["multiband"] = {
        "status": "measured", "decontaminated_apertures": {"C1": {}, "C2": {}},
        "relationship_audit": {"component_pairs": [{
            "first": "C1", "second": "C2", "status": "consistent_with_achromatic_scaling",
        }], "candidate_vs_foreground": []},
    }
    state, boundary = assess(doc)
    assert state.expert_assessment.vote_category == "A"
    assert boundary["strong_colour_corroboration"]
    assert not boundary["observability_measured"]
    assert not boundary["legacy_geometry_only_A_used"]


def test_real_input_visibility_can_corroborate_A_without_colour():
    doc = fold()
    for structure in doc.structures:
        structure.input_radial_contrast_snr = 10.0
        structure.input_radial_positive_fraction = 0.8
        structure.input_radial_control_coverage = 1.0
        structure.radial_width_psf = 1.0
    state, boundary = assess(doc)
    assert state.expert_assessment.vote_category == "A"
    assert boundary["clean_specific_geometry_corroboration"]
    assert not boundary["legacy_geometry_only_A_used"]


def test_reliable_configuration_colour_conflict_still_caps_current_default_A():
    doc = fold()
    for structure in doc.structures:
        structure.input_radial_contrast_snr = 10.0
        structure.input_radial_positive_fraction = 0.8
        structure.input_radial_control_coverage = 1.0
        structure.radial_width_psf = 1.0
    assert assess(doc)[0].expert_assessment.vote_category == "A"
    doc.supplementary_diagnostics["multiband"] = {
        "status": "measured", "decontaminated_apertures": {"C1": {}, "C2": {}},
        "relationship_audit": {"component_pairs": [{
            "first": "C1", "second": "C2", "status": "strongly_inconsistent",
            "evidence_tier": "high_confidence",
        }], "candidate_vs_foreground": []},
    }
    state, _ = assess(doc)
    assert state.expert_assessment.vote_category == "B"
    assert any(c.id == "PC-colour-A-cap" for c in state.evidence_dossier.processing_cautions)
    doc.supplementary_diagnostics["multiband"]["relationship_audit"]["component_pairs"][0]["status"] = "unknown"
    assert assess(doc)[0].expert_assessment.vote_category == "A"


@pytest.mark.parametrize('comparison_state', ['missing', 'failed', 'no_positive_support'])
def test_foreground_comparison_is_not_a_mandatory_A_gate(comparison_state):
    doc = fold()
    for structure in doc.structures:
        structure.input_radial_contrast_snr = 10.0
        structure.input_radial_positive_fraction = 0.8
        structure.input_radial_control_coverage = 1.0
        structure.radial_width_psf = 1.0
        structure.comparison_integrated_snr = None
        structure.foreground_comparison_survival_fraction = None
    if comparison_state == 'missing':
        doc.foreground_model_comparison = None
    elif comparison_state == 'failed':
        doc.foreground_model_comparison.comparison_success = False
    before = doc.model_dump(mode='json')
    state, boundary = assess(doc)
    assert state.expert_assessment.vote_category == 'A'
    assert 'no_independent_model_positive_support' not in boundary['blocking_reasons']
    assert boundary['foreground_comparison_required_for_A'] is False
    assert doc.model_dump(mode='json') == before


def test_missing_comparison_does_not_replace_other_A_corroboration():
    doc = fold()
    doc.foreground_model_comparison = None
    for structure in doc.structures:
        structure.comparison_integrated_snr = None
        structure.foreground_comparison_survival_fraction = None
    state, boundary = assess(doc)
    assert state.expert_assessment.vote_category == 'B'
    assert boundary['confidence_blocking_reasons'] == ['no_measured_high_confidence_corroboration']


def test_measured_opposite_signed_conflict_still_blocks_A():
    doc = fold()
    for structure in doc.structures:
        structure.input_radial_contrast_snr = 10.0
        structure.input_radial_positive_fraction = 0.8
        structure.input_radial_control_coverage = 1.0
        structure.radial_width_psf = 1.0
        structure.comparison_integrated_snr = -20.0
    state, boundary = assess(doc)
    assert state.expert_assessment.vote_category != 'A'
    assert 'signed_foreground_model_conflict' in boundary['blocking_reasons']
