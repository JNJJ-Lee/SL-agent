"""Exact fresh-observation bridge for main-node read-only native queries.

No old region ID is implicitly paired with a new mask. Callers explicitly bind
freshly measured scene units to hash-verified expression subregions first.
"""
from copy import deepcopy
import json
import hashlib
import re
from pathlib import Path
import numpy as np

from ..core.measurement_cache import digest
from ..core.numeric_scene_contract import assert_blind
from ..vision.structure_support import array_sha, mask_sha
from ..vision.structure_measurement import _psf_width
from ..vision.numeric_scene_measurements import _validate, execute_request
from ..vision.visual_observation_record import array_hash, context_digest, measure_request
from .backend_scene_tools import BOUNDARY_KEYS, _boundary_bindings, _boundary_comparison
from .integrated_scene_broker import public_answer

NATIVE_TOOLS = ('boundary_comparison', 'aperture_contrast', 'local_profile', 'measure_path')


class NativeBoundaryContext:
    def __init__(self, document, arrays):
        self.document = deepcopy(document)
        self.arrays = arrays
        self.center = list(document['nucleus_xy'])
        self.psf = _psf_width(arrays['psf'])
        self.regions = {}
        diagnostic = document['supplementary_diagnostics']
        boundary, expression = diagnostic['structure_boundary'], diagnostic['structure_expression']
        if boundary.get('schema') != 'structure_boundary_v1' or boundary.get('method') != 'local_relative_guarded':
            raise ValueError('Native query context requires a captured default boundary version')
        from ..vision.structure_boundary import load_policy
        policy, policy_sha = load_policy()
        if boundary.get('parameters') != policy or boundary.get('policy_sha256') != policy_sha:
            raise ValueError('Unsupported captured boundary policy/fingerprint')
        if any(not isinstance(boundary.get(k),str) or not re.fullmatch('[0-9a-f]{64}',boundary[k])
               for k in ('source_sha256','contrast_operator_sha256')) or not boundary.get('skeleton_library_version'):
            raise ValueError('Explicit captured boundary operator/library version required')
        captured = {k:v for k,v in boundary.items() if k!='measurement_version_digest'}
        version = hashlib.sha256(json.dumps(captured,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if boundary.get('measurement_version_digest') != version or expression.get('measurement_version_digest') != version or expression.get('boundary_source_sha256') != boundary['source_sha256'] or expression.get('config_sha256') != policy_sha:
            raise ValueError('Captured boundary/expression version integrity mismatch')
        shape = tuple(document['image_shape'])
        if arrays['data'].shape != shape or not np.array_equal(arrays['nucleus_yx'], np.asarray(self.center)[::-1]):
            raise ValueError('Native frame/center mismatch')
        self.science = tuple(arrays[k] for k in ('data','rms','model','residual')) + (arrays['structure_original_pixel_mask'].astype(bool),)
        _validate(*self.science[:4], self.psf)
        self.boundary_arrays = {k:arrays[k] for k in BOUNDARY_KEYS}
        if 'structure_boundary_retained_mask' in arrays:
            self.boundary_arrays['structure_boundary_retained_mask'] = arrays['structure_boundary_retained_mask']
        _boundary_bindings(self.boundary_arrays, shape)
        required = ('data','rms','model','residual','psf','structure_pixel_probability')
        if any(boundary.get('input_array_hashes', {}).get(k) != array_sha(arrays[k]) for k in required):
            raise ValueError('Native science/model/score input provenance mismatch')
        if any(k not in arrays or array_sha(arrays[k])!=expected for k,expected in boundary.get('derived_array_hashes',{}).items()):
            raise ValueError('Captured derived boundary array provenance mismatch')
        if boundary['source_support_sha256'] != mask_sha(arrays['structure_original_pixel_mask']) or boundary['measurement_mask_sha256'] != mask_sha(arrays['structure_pixel_mask']) or expression['measurement_mask_sha256'] != boundary['measurement_mask_sha256']:
            raise ValueError('Native boundary provenance mismatch')
        union = np.zeros(shape, bool)
        for part in expression['parts']:
            mask = arrays[part['mask_key']] == part['label']
            if mask.shape != shape or not mask.any() or int(mask.sum()) != part['pixels'] or mask_sha(mask) != part['mask_sha256'] or np.any(mask & union) or np.any(mask & ~arrays['structure_pixel_mask'].astype(bool)):
                raise ValueError('Native region footprint provenance mismatch')
            if not np.isclose(part['psf_fwhm_px'], self.psf, rtol=1e-10, atol=1e-12):
                raise ValueError('Native region PSF provenance mismatch')
            yy,xx=np.nonzero(mask);weights=np.maximum(arrays['residual'][mask],0)
            if not weights.sum()>0:weights=np.ones(len(xx))
            centroid=np.average(np.column_stack((xx,yy)),axis=0,weights=weights)
            if not np.allclose(part['centroid_xy'],centroid,rtol=0,atol=1e-10):
                raise ValueError('Native region centroid does not match its actual pixel measurement')
            if part['id'] in self.regions:
                raise ValueError('Repeated native region')
            self.regions[part['id']] = dict(footprint_sha256=part['mask_sha256'],
                centroid_relative_xy=(np.asarray(part['centroid_xy']) - self.center).tolist(), pixels=part['pixels'])
            union |= mask
        if not np.array_equal(union, arrays['structure_pixel_mask'].astype(bool)):
            raise ValueError('Native regions do not partition current default boundary')
        self.binding = self._binding()
        self.context_digest = digest(self.binding)
        self.cache = {}
        self.domain = np.ones(shape, bool)
        self.native_arrays = dict(raw=self.science[0], rms=self.science[1], model=self.science[2], residual=self.science[3],
            legacy_pool=self.science[4], domain=self.domain)
        self.record = dict(center_xy=self.center, shape=list(shape), psf_fwhm_px=self.psf,
            coordinate_context=dict(full_science_offset_xy=[0,0], origin='lower'),
            units={}, alternative_foreground_keys=[])
        self.record['binding'] = {k:array_hash(v) for k,v in self.native_arrays.items()}
        self.record['context_sha256'] = context_digest(self.record)

    @classmethod
    def load(cls, observation_path, arrays_path):
        document = json.loads(Path(observation_path).read_text(encoding='utf8'))
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {key:archive[key].copy() for key in archive.files}
        return cls(document, arrays)

    def _binding(self):
        keys = set(self.boundary_arrays) | {'data','rms','model','residual','psf','nucleus_yx'}
        keys |= {p['mask_key'] for p in self.document['supplementary_diagnostics']['structure_expression']['parts']}
        keys |= set(self.document['supplementary_diagnostics']['structure_boundary'].get('derived_array_hashes',{}))
        return dict(arrays={k:array_sha(self.arrays[k]) for k in sorted(keys)},
            execution_science=[array_sha(v) for v in self.science],
            execution_boundary=_boundary_bindings(self.boundary_arrays,self.arrays['data'].shape),
            center=list(self.center), psf=self.psf, regions=deepcopy(self.regions),
            document_sha256=digest(self.document))

    def verify(self):
        if self._binding() != self.binding or digest(self.binding) != self.context_digest:
            raise ValueError('Native boundary context drift')
        # These references are also used by the existing path measurement API.
        from ..vision.visual_observation_record import verify_binding
        verify_binding(self.record, self.native_arrays)

    def bind_scene(self, scene, mapping):
        """Annotate an already measured scene only after exact correspondence."""
        result = deepcopy(scene)
        result['native_boundary_context_digest'] = self.context_digest
        if not mapping or not set(mapping) <= {u['id'] for u in result['units']}:
            raise ValueError('Explicit known fresh-region correspondence required')
        for unit in result['units']:
            if unit['id'] in mapping:
                unit['native_boundary_region_id'] = mapping[unit['id']]
        self.validate_scene(result)
        return result

    def validate_scene(self, scene):
        self.verify()
        if scene.get('native_boundary_context_digest') != self.context_digest or not np.isclose(scene['psf_width_px'], self.psf, rtol=1e-10, atol=1e-12):
            raise ValueError('Scene does not declare this native exposure/version/PSF')
        bound = {};used=set()
        for unit in scene['units']:
            rid = unit.get('native_boundary_region_id')
            if rid is None:
                continue
            if rid not in self.regions:
                raise ValueError('Unknown native expression region')
            if rid in used:raise ValueError('One native region cannot become duplicate scene units')
            used.add(rid)
            region = self.regions[rid]
            if unit.get('footprint_sha256') != region['footprint_sha256'] or not np.array_equal(unit['centroid_relative_xy'], region['centroid_relative_xy']):
                raise ValueError('Old or mismatched region cannot use fresh native masks')
            bound[unit['id']] = region
        if not bound:
            raise ValueError('No exact fresh native scene-region correspondence')
        return bound

    def validate_request(self, scene, request):
        bound = self.validate_scene(scene)
        members = request['members']
        if not set(members) <= set(bound):
            return False
        from ..core.integrated_investigation import validate_query
        packet = dict(scenarios=[dict(id='HN', members=members)],
            measurements={mid:dict(relative_xy=bound[mid]['centroid_relative_xy']) for mid in members},
            reference_context=dict(psf_fwhm_px=self.psf))
        query = dict(id='QNative', tool=request['tool'], arguments=request['arguments'], question=request['question'],
            hypothesis_id='HN', target_members=members, discriminates='Bound native read-only supplemental question')
        validate_query(query, packet, NATIVE_TOOLS)
        return True

    def execute(self, scene, request):
        if not self.validate_request(scene, request):
            return dict(answer=dict(status='unavailable', reason='requested_members_have_no_exact_native_binding', not_negative_evidence=True),
                cache_hit=False, new_pixel_measurements=0, independent_evidence_added=0, origin='bound_native_readonly_tool')
        members = request['members']
        key = digest(dict(context=self.context_digest, tool=request['tool'], arguments=request['arguments'], members=sorted(members)))
        hit = key in self.cache
        if not hit:
            if request['tool'] == 'boundary_comparison':
                full = _boundary_comparison(request['arguments'], self.science, self.center, self.boundary_arrays, self.domain)
            elif request['tool'] == 'measure_path':
                full = measure_request(self.record, self.native_arrays, dict(tool='measure_path',
                    relative_vertices_xy=[[p['x'],p['y']] for p in request['arguments']['vertices']]))
            else:
                full = execute_request(dict(tool=request['tool'], arguments=request['arguments']), *self.science, self.center, self.psf)
            self.cache[key] = deepcopy(full)
        full = self.cache[key]
        count = (full.get('measured_samples', 0) if request['tool'] == 'measure_path' else int(full.get('status') == 'measured')) if not hit else 0
        answer = dict(answer=public_answer(full, request['tool']), cache_hit=hit, cache_key=key,
            new_pixel_measurements=count, independent_evidence_added=0, origin='bound_native_readonly_tool')
        assert_blind(answer)
        return answer
