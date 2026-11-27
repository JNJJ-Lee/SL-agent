"""Bind frozen numerical observations independently of evolving hypotheses.

The public view is an explicit scalar/position whitelist. Dense retained numeric
payloads remain private; the original facts are bound in a canonical snapshot.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import re

from .numeric_scene_contract import assert_blind, leaf
from .scientific_rule_registry import catalog_digest


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _facts(scene):
    return {k: v for k, v in scene.items() if k != 'backend'}


VECTOR_FIELDS = {'relative_xy': 2, 'processing_mask_centroid_relative_xy': 2,
    'direction_xy': 2, 'valid_analysis_domain_relative_xyxy': 4}
STRING_LIST_FIELDS = {'measurement_ids', 'uncertainty_ids', 'available', 'interpretation_limits'}
NUMBER_FIELDS = {'psf_fwhm_px', 'processing_footprint_pixels', 'processing_support_pixels',
    'retained_local_measurements', 'raw_contrast', 'foreground_contrast', 'residual_contrast',
    'nominal_diagonal_noise', 'nominal_residual_snr', 'control_pixels', 'control_retained_fraction',
    'aperture_sigma_px', 'raw_observed_width_px', 'residual_observed_width_px',
    'alternate_background_residual_width_px', 'raw_local_colour_mag', 'band_contrast',
    'band_nominal_noise', 'vis_contrast', 'vis_nominal_noise', 'maximum_requests_per_round',
    'maximum_rounds', 'maximum_relative_radius_px', 'maximum_path_vertices', 'radius_px',
    'x', 'y', 'measured_samples', 'total_samples', 'independent_evidence_count', 'aggregate_snr'}
FALSE_FIELDS = {'processing_footprint_is_source_boundary', 'unit_count_is_image_count',
    'intrinsic_source_width_established', 'boundary_established', 'source_physical_identities_validated',
    'source_truth_established', 'path_is_detected_curve', 'mask_changed', 'source_mask_modified',
    'foreground_modified', 'independent_evidence', 'models_are_independent', 'calibrated_error_or_probability',
    'source_only_flux', 'new_photometry', 'source_colour_established'}
BOOLEAN_FIELDS = FALSE_FIELDS | {'not_negative_evidence', 'full_cached_colour_retrievable',
    'global_pass', 'core_residual_unreliable', 'source_preservation_validated',
    'source_recall_established', 'pool_exterior_signals_established', 'absence_outside_pool_is_negative_evidence',
    'sky_orientation_established', 'discovery_recall_validated', 'cached_values_are_historical',
    'foreground_sensitivity_available', 'selected_primary', 'global_quality_pass', 'pixel_covariance_included'}
APERTURE_FIELDS = ('status', 'reason', 'raw_contrast', 'foreground_contrast', 'residual_contrast',
    'nominal_diagonal_noise', 'nominal_residual_snr', 'control_pixels', 'control_retained_fraction',
    'aperture_sigma_px', 'not_negative_evidence', 'physical_identity', 'source_only_flux',
    'foreground_systematic_error', 'pixel_covariance_included', 'weight_definition')
COLOUR_FIELDS = ('status', 'reason', 'raw_local_colour_mag', 'band_contrast', 'band_nominal_noise',
    'vis_contrast', 'vis_nominal_noise', 'source_colour_established', 'matching', 'control_pixels', 'limitation')


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _pick(value, fields):
    """Project known fields AND enforce their leaf/vector types recursively."""
    result = {}
    for key in fields:
        if key not in value:
            continue
        item = value[key]
        if key in VECTOR_FIELDS:
            if item is not None and (not isinstance(item, list) or len(item) != VECTOR_FIELDS[key] or not all(_number(v) for v in item)):
                raise ValueError('Invalid fixed coordinate vector: '+key)
        elif key in STRING_LIST_FIELDS:
            if not isinstance(item, list) or not all(isinstance(v, str) for v in item):
                raise ValueError('Invalid identifier/text list: '+key)
        elif key in NUMBER_FIELDS:
            if item is not None and not _number(item):
                raise ValueError('Numeric scalar required: '+key)
        elif key in BOOLEAN_FIELDS:
            if type(item) is not bool or (key in FALSE_FIELDS and item is not False):
                raise ValueError('Invalid frozen applicability/physical flag: '+key)
        elif not isinstance(item, str) and item is not None:
            raise ValueError('Scalar text field required: '+key)
        if key in ('physical_identity', 'physical_source_identity', 'physical_connection') and item != 'unresolved':
            raise ValueError('Unvalidated physical identity or connection')
        if key == 'independent_evidence_count' and item not in (None, 0):
            raise ValueError('Same exposure cannot add independent votes')
        if key == 'aggregate_snr' and item is not None:
            raise ValueError('No independent aggregate SNR')
        result[key] = item
    return result


def _public_probe(probe, exposure):
    if probe.get('correlation_group') != exposure:
        raise ValueError('Probe exposure drift')
    public = _pick(probe, ('tool', 'question', 'uncertainty_id', 'source_mask_modified',
        'foreground_modified', 'independent_evidence'))
    public['correlation_group'] = 'EXPOSURE_1'
    tool, args, answer = probe['tool'], probe['arguments'], probe['answer']
    public['arguments'] = _pick(args, ('relative_xy', 'direction_xy', 'measurement_id', 'radius_px'))
    if 'vertices' in args:
        if not isinstance(args['vertices'], list) or len(args['vertices']) > 64:
            raise ValueError('Invalid bounded path')
        public['arguments']['vertices'] = [_pick(v, ('x', 'y')) for v in args['vertices']]
    result = _pick(answer, ('status', 'reason', 'measured_samples', 'total_samples',
        'physical_connection', 'path_is_detected_curve', 'path_definition', 'independent_evidence_count',
        'aggregate_snr', 'mask_changed', 'limits', 'new_photometry', 'source_colour_established',
        'interpretation', 'models_are_independent', 'calibrated_error_or_probability', 'source_truth_established'))
    if tool == 'measure_path':
        result['samples'] = []
        for row in answer.get('samples', []):
            item = _pick(row, ('relative_xy', 'status', 'reason', 'mask_changed'))
            item['measurement'] = _pick(row.get('measurement', {}), APERTURE_FIELDS)
            result['samples'].append(item)
    elif tool == 'foreground_sensitivity':
        result['models'] = []
        for row in answer.get('models', []):
            item = _pick(row, ('candidate_id', 'selected_primary', 'global_quality_pass', 'core_residual_unreliable'))
            item['aperture'] = _pick(row.get('aperture', {}), APERTURE_FIELDS)
            result['models'].append(item)
    elif tool == 'cached_colour':
        result['bands'] = {band: _pick(v, COLOUR_FIELDS) for band, v in answer.get('bands', {}).items()}
    else:
        raise ValueError('Unsupported saved probe tool in frozen v1 fact adapter')
    public['answer'] = result
    return public


@dataclass(frozen=True)
class NumericFactContext:
    scene_id: str
    source_digest: str
    catalog_digest: str
    _canonical_source: str
    _canonical_public: str

    def public_scene(self) -> dict:
        return json.loads(self._canonical_public)

    def resolve(self, reference: str):
        return leaf({'scenes': {self.scene_id: self.public_scene()}}, reference, self.scene_id)

    def verify_source(self, scene: dict) -> None:
        if _canonical(_facts(scene)) != self._canonical_source:
            raise ValueError('Frozen numeric source drift')


def bind_numeric_facts(scene: dict, scene_id: str, catalog: dict) -> NumericFactContext:
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', scene_id):
        raise ValueError('Invalid anonymous scene ID')
    assert_blind(scene)
    if scene.get('schema') != 'backend_observation_v1':
        raise ValueError('Unsupported frozen observation schema')
    psf = scene['psf_fwhm_px']
    if isinstance(psf, bool) or not isinstance(psf, (int, float)) or not math.isfinite(psf) or psf <= 0:
        raise ValueError('Positive finite PSF required')
    if scene['source_contract']['policy'] != 'frozen_all100_BWT':
        raise ValueError('Wrong observation policy')
    roles = {'observed_body': 'B', 'weak_proposal': 'W', 'uncertain_support': 'T'}
    seen = []
    for uid, unit in scene['units'].items():
        if unit['node_role'] not in roles or unit['physical_identity'] != 'unresolved':
            raise ValueError('Processing observation cannot assert physical identity')
        for mid in unit['measurement_ids']:
            if mid not in scene['measurements'] or scene['measurements'][mid]['unit_id'] != uid:
                raise ValueError('Broken observation/measurement parent')
            seen.append(mid)
    if len(seen) != len(set(seen)) or set(seen) != set(scene['measurements']):
        raise ValueError('Lost or duplicate measurements')
    if scene['coverage']['retained_local_measurements'] != len(seen):
        raise ValueError('Measurement coverage mismatch')
    source = _canonical(_facts(scene))
    public = _pick(scene, ('schema', 'psf_fwhm_px', 'interpretation_limits'))
    public['relations'] = {key: _pick(v, ('a', 'b', 'kind', 'physical_connection')) for key, v in scene['relations'].items()}
    public['uncertainties'] = {key: _pick(v, ('kind', 'unit_id', 'status', 'reason')) for key, v in scene['uncertainties'].items()}
    public['coverage'] = _pick(scene['coverage'], ('processing_support_pixels', 'retained_local_measurements',
        'pool_exterior_signals_established', 'source_recall_established', 'absence_outside_pool_is_negative_evidence'))
    public['foreground_context'] = _pick(scene['foreground_context'],
        ('global_pass', 'core_residual_unreliable', 'source_preservation_validated'))
    public['tools'] = _pick(scene['tools'], ('available', 'maximum_requests_per_round', 'maximum_rounds',
        'maximum_relative_radius_px', 'maximum_path_vertices', 'query_domain_definition', 'foreground_sensitivity_available'))
    public['probes'] = {key: _public_probe(v, scene['source_contract']['exposure_group']) for key, v in scene['probes'].items()}
    public['source_contract'] = _pick(scene['source_contract'], ('policy', 'coordinates',
        'sky_orientation_established', 'discovery_recall_validated', 'cached_values_are_historical',
        'source_physical_identities_validated', 'valid_analysis_domain_relative_xyxy'))
    public['source_contract']['exposure_group'] = 'EXPOSURE_1'
    public['units'] = {}
    for uid, unit in scene['units'].items():
        entry = _pick(unit, ('node_role', 'processing_footprint_pixels', 'processing_mask_centroid_relative_xy',
            'measurement_ids', 'uncertainty_ids', 'physical_identity', 'processing_footprint_is_source_boundary',
            'unit_count_is_image_count'))
        entry['observation_class'] = roles[unit['node_role']]
        public['units'][uid] = entry
    public['measurements'] = {}
    profile_fields = ('status', 'reason', 'direction_xy', 'measurement_plane', 'raw_observed_width_px',
        'residual_observed_width_px', 'raw_width_reason', 'residual_width_reason',
        'alternate_background_residual_width_px', 'intrinsic_source_width_established', 'boundary_established')
    for mid, m in scene['measurements'].items():
        xy = m['relative_xy']
        if not isinstance(xy, list) or len(xy) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in xy):
            raise ValueError('Invalid measurement position')
        public['measurements'][mid] = dict(**_pick(m, ('unit_id', 'relative_xy', 'physical_source_identity', 'full_cached_colour_retrievable')),
            aperture=_pick(m['aperture'], APERTURE_FIELDS),
            normal=_pick(m['normal'], profile_fields), tangent=_pick(m['tangent'], profile_fields),
            colour={b: _pick(v, COLOUR_FIELDS) for b, v in m['colour'].items()})
    public['measurement_definitions'] = dict(
        relative_xy='native pixels relative to fixed foreground light reference; not validated mass centre',
        contrast='signed contrast in stored native image units; do not infer ADU, absolute flux or source isolation',
        nominal_noise='stored diagonal-noise estimate; no calibrated covariance or foreground-model error',
        observed_width='native pixels, endpoint-baseline profile along cached local Hessian axes; not intrinsic source width or centre-tangency',
        colour='magnitude of foreground-mixed local contrasts where available; applicability flags required',
        correlation='all original/model/residual/overlapping probes share EXPOSURE_1; no independent votes',
        physical_mapping='further physical confirmation; its absence does not impose a visual grade veto')
    assert_blind(public)
    return NumericFactContext(scene_id, _digest(source), catalog_digest(catalog), source, _canonical(public))
