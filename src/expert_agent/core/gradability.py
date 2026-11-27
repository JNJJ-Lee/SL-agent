"""Label-blind sufficiency contract, separate from grade confidence."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class GradabilityResult:
    state: str
    gradable: bool
    first_blocking_stage: str | None
    reason_codes: list[str]
    missing_evidence: list[str]
    provenance_cautions: list[str]
    contract_version: str = 'visual_gradability_v1'

    def to_dict(self):return asdict(self)


class GradabilityContract:
    """Optional colour/control/PSF fields never independently force UNKNOWN.

    Failed foreground alone is not sufficient to reject measured evidence.
    However zero structures caused by skipped detection cannot be rescued by
    renaming the failure, nor does a finite fallback establish reliable data.
    """
    def __init__(self,config=None):
        from .config import ReasoningConfig
        self.config=config or ReasoningConfig()

    def evaluate(self, document, evidence_path):
        minimum_control=self.config.observability_min_control_coverage
        d=document.model_dump(mode='json') if hasattr(document,'model_dump') else document
        quality=d['data_quality'];fg=d.get('foreground_galaxy') or {};missing=[];cautions=list(quality.get('flags',[]))
        def blocked(stage,reason):return GradabilityResult('INSUFFICIENT_FOR_GRADING',False,stage,[reason],missing,cautions)
        shape=d.get('image_shape');fraction=quality.get('finite_fraction')
        if not shape or len(shape)!=2 or min(shape)<=0 or fraction is None or not math.isfinite(fraction) or fraction<=0:
            return blocked('INPUT','no_finite_visual_input')
        center=d.get('nucleus_xy')
        if not center or not all(math.isfinite(v) for v in center) or not (0<=center[0]<shape[1] and 0<=center[1]<shape[0]):
            return blocked('CENTRE','analysis_center_invalid_or_outside_input')
        if fg.get('center_selection',{}).get('status') in {'ambiguous','failed','unavailable'}:
            return blocked('CENTRE','analysis_center_unresolved')
        supp=d.get('supplementary_diagnostics',{})
        if supp.get('psf_fwhm_px') is None:missing.append('psf_normalized_measurement_unavailable')
        if supp.get('multiband',{}).get('status')!='measured':missing.append('colour_unavailable')
        measured=[s for s in d.get('structures',[]) if s.get('pixel_count',0)>0 and math.isfinite(s.get('integrated_snr',float('nan'))) and s['integrated_snr']>0]
        if not measured:
            if not quality.get('model_success'):
                bank=supp.get('foreground_fit_bank',{})
                return blocked('PRIMARY_STATE' if bank.get('recovery_status') else 'FOREGROUND',
                    'failed_primary_recovery_requires_explicit_pilot' if bank.get('recovery_status') else 'foreground_quality_failed_no_measured_structure')
            return blocked('CANONICAL','no_positive_measured_canonical_structure')
        for s in measured:
            if s.get('input_radial_control_coverage') is None or s['input_radial_control_coverage']<minimum_control:missing.append('control_limited:'+s['id'])
        if not quality.get('model_success'):cautions.append('foreground_failed_but_measured_structure_requires_provenance_review')
        if not evidence_path.get('configurations'):missing.append('configuration_hypothesis_unavailable')
        if not quality.get('usable'):cautions.append('legacy_usable_false_not_an_automatic_grade_veto')
        return GradabilityResult('GRADABLE_WITH_MISSING_EVIDENCE' if missing or cautions else 'GRADABLE',True,None,
                                ['positive_measured_structure_and_valid_visual_input'],sorted(set(missing)),sorted(set(cautions)))
