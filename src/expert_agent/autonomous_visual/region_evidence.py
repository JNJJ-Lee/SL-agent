"""Label-free measurements from the exact supports and consumed native results."""

import json
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import label

from ..visual_workflow.evidence import load_observations
from .algorithms import mask_sha as candidate_mask_sha
from .evidence import load_context, mask_sha
from .foreground_dependence import measure_foreground_dependence
from .runtime import digest, sha, tool_result_status


SCHEMA = 'regional_member_evidence_v1'
ATOM_ID = re.compile(r'P\d+\.S\d+')
IMAGE_ID = re.compile(r'I_[0-9a-f]{16}')
SYSTEM_ID = re.compile(r'H_[0-9a-f]{16}')
TOOL_ID = re.compile(r'T\d+_\d+')
SHA256 = re.compile(r'[0-9a-f]{64}')
M1_VERSIONS = {'m1_core_v02_20261121', 'm1_core_v01_20261121', 'Q1_V1_fallback'}


def _hash_field(value):
    return value if isinstance(value, str) and SHA256.fullmatch(value) else None


def _bounds(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if len(x) else None


def _prepare_planes(bundle, context):
    arrays = context['arrays']
    valid = np.isfinite(arrays['data']) & np.isfinite(arrays['rms']) & (arrays['rms'] > 0)
    values = {}
    metadata = {}

    def add(name, plane, domain, unit, version, transform, **binding):
        domain = domain & np.isfinite(plane)
        count = int(domain.sum())
        values[name] = (plane, domain)
        metadata[name] = dict(status='measured' if count else 'unavailable',
                              available_pixels=count, native_bbox_xyxy=_bounds(domain),
                              unit=unit, version=version, transform=transform, **binding)

    versions = {'VIS': 'observed_VIS', 'RMS': 'observed_RMS',
                'foreground': 'saved_foreground_fit', 'residual': 'saved_VIS_minus_foreground'}
    for name, key in (('VIS', 'data'), ('RMS', 'rms'), ('foreground', 'model'), ('residual', 'residual')):
        domain = np.isfinite(arrays['rms']) & (arrays['rms'] > 0) if name == 'RMS' else valid
        add(name, arrays[key], domain, 'native_input_VIS_units', versions[name], 'native_xy_identity')

    images = {row['image_type']: row.get('metadata', {}).get('provenance', {})
              for row in bundle['images'] if row['status'] == 'available'}
    absent = np.zeros_like(arrays['data'])
    no_domain = np.zeros_like(valid)
    old = load_observations(bundle) if 'old_structure' in images else {}
    if 'structure_pixel_probability' in old and 'structure_pixel_domain' in old:
        old_values = old['structure_pixel_probability']
        old_domain = old['structure_pixel_domain'].astype(bool)
        if old_values.shape != valid.shape or not np.array_equal(old_domain, context['domain']):
            raise ValueError('Historical response is not on the atom observation grid')
    else:
        old_values, old_domain = absent, no_domain
    old_provenance = images.get('old_structure', {}).get('recorded_observation_selection', {})
    add('old_structure', old_values, old_domain, 'dimensionless_selection_response',
        'historical_cached_structure', 'native_xy_identity',
        model_sha256=_hash_field(old_provenance.get('model_sha256')))

    for channel, name in enumerate(('M1_Lens', 'M1_Source')):
        source = images.get(name, {})
        version = source.get('model_version')
        fingerprint = _hash_field(source.get('prediction_sha256'))
        path = Path(source['prediction_path']) if source.get('prediction_path') else None
        plane, domain = absent.copy(), no_domain.copy()
        if version in M1_VERSIONS and fingerprint and path and path.is_file():
            if sha(path) != fingerprint:
                raise ValueError('Stored M1 prediction hash changed')
            with np.load(path, allow_pickle=False) as prediction:
                key = 'image' if version == 'm1_core_v01_20261121' else 'prediction'
                tensor = prediction[key]
            if tensor.shape != (2, 150, 150):
                raise ValueError('Unexpected stored M1 prediction frame')
            plane[75:225, 75:225] = tensor[channel]
            domain[75:225, 75:225] = True
        add(name, plane, domain, 'asinh_light_over_training_input_RMS_divided_by_4',
            version if version in M1_VERSIONS else None, 'model_x_plus_75_model_y_plus_75',
            prediction_sha256=fingerprint, checkpoint_sha256=_hash_field(source.get('checkpoint_sha256')),
            outer_test=source.get('outer_test') is True)
    return values, metadata


def _measure_planes(mask, planes):
    support_pixels = int(mask.sum())
    result = {}
    for name, (values, domain) in planes.items():
        measured = values[mask & domain]
        count = len(measured)
        statistics = dict(mean=None, median=None, p10=None, p90=None)
        if count:
            p10, median, p90 = np.quantile(measured, (0.1, 0.5, 0.9))
            statistics = dict(mean=float(measured.mean()), median=float(median),
                              p10=float(p10), p90=float(p90))
        status = 'measured' if count == support_pixels else 'partial' if count else 'unavailable'
        result[name] = dict(status=status, covered_pixels=count, coverage_fraction=count / support_pixels,
                            **statistics)
    return result


def _region(context, mask, atom_ids, planes):
    y, x = np.nonzero(mask)
    coordinates = np.column_stack((x, y))
    centroid = coordinates.mean(axis=0)
    offsets = coordinates - context['center']
    relative_centroid = centroid - context['center']
    angle = np.sort(np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0])) % 360)
    angular_span = 360 - np.diff(np.r_[angle, angle[0] + 360]).max()
    norms = np.linalg.norm(offsets, axis=1)
    axes = np.linalg.svd(coordinates - centroid, full_matrices=False, compute_uv=False)
    axis_ratio = float(axes[1] / axes[0]) if len(axes) == 2 and axes[0] > 0 else None
    _, components = label(mask, structure=np.ones((3, 3)))
    contrast = measure_foreground_dependence(context, atom_ids, mask)
    return dict(atom_ids=list(atom_ids), support_pixels=len(x), native_bbox_xyxy=_bounds(mask),
                support_sha256=mask_sha(mask), centroid_xy=centroid.tolist(),
                geometry=dict(angular_enclosing_span_deg=float(angular_span),
                              centroid_radius_px=float(np.linalg.norm(relative_centroid)),
                              radial_p90_p10_px=float(np.diff(np.quantile(norms, (0.1, 0.9)))[0]),
                              centroid_azimuth_deg=float(np.degrees(np.arctan2(*relative_centroid[::-1])) % 360)
                              if np.linalg.norm(relative_centroid) > 0 else None,
                              connected_components=int(components), minor_major_axis_ratio=axis_ratio),
                plane_measurements=_measure_planes(mask, planes),
                same_exposure=dict(status=contrast['status'], controls=contrast['union']['controls']))


def _receipts(state, sample_id):
    accepted_names = {'query_candidates', 'candidate_detail', 'stitch_candidates', 'system_candidates',
                      'aperture_contrast', 'local_profile', 'path_sample', 'geometry_coverage',
                      'foreground_dependence', 'robustness'}
    for event in state['events']:
        for row in event['tools']:
            call = row['call']['function']
            result = row['result']
            ref = row['evidence_id']
            name = call['name']
            if row['returned_to_model'] and name in accepted_names and TOOL_ID.fullmatch(ref):
                if result.get('sample_id', sample_id) != sample_id:
                    raise ValueError('Tool receipt belongs to a different observation')
                if tool_result_status(result) in ('completed', 'measured', 'partial'):
                    yield ref, name, call, result


def _numerical(value, *, depth=0):
    if depth >= 5:
        return None
    if type(value) is bool or value is None:
        return value
    if type(value) in (int, float):
        return value if np.isfinite(value) else None
    if isinstance(value, list):
        return [_numerical(item, depth=depth + 1) for item in value[:128]]
    if isinstance(value, dict):
        return {key: _numerical(val, depth=depth + 1) for key, val in value.items()
                if key in {'raw', 'foreground', 'residual', 'nominal_noise', 'center_offset_px',
                           'peak', 'peak_value', 'width_px', 'positive_fwhm_px', 'contrast', 'fwhm_px',
                           'raw_contrast', 'foreground_contrast', 'residual_contrast',
                           'nominal_diagonal_noise', 'nominal_residual_snr', 'x', 'y', 'xy',
                           'control_pixels', 'control_retained_fraction', 'aperture_sigma_px',
                           'offsets_px', 'direction_xy', 'shape', 'samples_are_independent'}}
    return None


def _record_candidates(receipts, context):
    image_rows, system_rows, tool_rows = {}, {}, {}
    for ref, name, call, result in receipts:
        images, systems = [], []
        if name in ('query_candidates', 'stitch_candidates'):
            images = result.get('images', [])
            systems = result.get('system_candidates', [])
        if name == 'candidate_detail':
            candidate = result['candidate']
            if 'image_id' in candidate:
                images = [candidate]
            elif 'system_id' in candidate:
                systems = [candidate]
        if name == 'system_candidates':
            systems = result['candidates']
            if result.get('requested_candidate'):
                systems = [*systems, result['requested_candidate']]
        receipt = dict(tool=name, status=tool_result_status(result))
        atom_ids = result.get('atom_ids', [])
        if atom_ids and set(atom_ids) <= set(context['masks']):
            receipt['atom_ids'] = sorted(set(atom_ids))
        if name in ('aperture_contrast', 'local_profile', 'path_sample'):
            args = json.loads(call.get('arguments', '{}'))
            for key in ('x', 'y', 'angle_deg', 'points_xy'):
                if key in args:
                    receipt[key] = _numerical(args[key])
            if name == 'path_sample':
                receipt['measurement'] = dict(samples=_numerical(result['samples']),
                                              measured_samples=result['measured_samples'],
                                              total_samples=result['total_samples'])
            else:
                receipt['measurement'] = _numerical(result['measurement'])
        tool_rows[ref] = receipt
        for image in images:
            image_id = image.get('image_id', '')
            members = image.get('atoms', [])
            if IMAGE_ID.fullmatch(image_id) and members and len(members) == len(set(members)) and set(members) <= set(context['masks']):
                atom_ids = tuple(sorted(members))
                mask = np.logical_or.reduce([context['masks'][atom_id] for atom_id in atom_ids])
                if candidate_mask_sha(mask) != image.get('content_sha256'):
                    continue
                row = image_rows.setdefault(image_id, dict(atom_ids=atom_ids, mask=mask, refs=set()))
                if row['atom_ids'] != atom_ids:
                    raise ValueError('Conflicting registrations for an image candidate')
                row['refs'].add(ref)
        for system in systems:
            system_id = system.get('system_id', '')
            if SYSTEM_ID.fullmatch(system_id):
                row = system_rows.setdefault(system_id, dict(row=system, refs=set()))
                identity = ('image_ids', 'image_atoms')
                if any(row['row'][key] != system[key] for key in identity):
                    raise ValueError('Conflicting registrations for a system candidate')
                row['refs'].add(ref)
    return image_rows, system_rows, tool_rows


def _bound_systems(system_rows, images, psf):
    systems = {}
    for system_id, entry in system_rows.items():
        row = entry['row']
        image_ids = row['image_ids']
        if not image_ids or len(set(image_ids)) != len(image_ids) or not set(image_ids) <= set(images):
            continue
        image_groups = [images[image_id]['atom_ids'] for image_id in image_ids]
        known_groups = {tuple(sorted(group)) for group in row['image_atoms']}
        atoms = [atom for group in image_groups for atom in group]
        if len(set(atoms)) != len(atoms) or {tuple(group) for group in image_groups} != known_groups:
            continue
        xy = np.asarray([images[image_id]['centroid_xy'] for image_id in image_ids])
        pairwise = np.linalg.norm(xy[:, None] - xy[None, :], axis=2) / psf
        distances = pairwise[np.triu_indices(len(image_ids), k=1)]
        systems[system_id] = dict(image_ids=image_ids, image_atom_groups=image_groups, atom_ids=sorted(atoms),
                                  tool_evidence_ids=sorted(entry['refs']),
                                  layout=dict(centroid_separations_psf=distances.tolist(),
                                              member_count=len(image_ids)))
    return systems


def build_region_packet(bundle, state):
    """Bind one case's numerical facts and candidates without replaying model prose."""
    sample_id = bundle['sample_id']
    binding = state['binding']
    bundle_hash = digest(bundle)
    if binding['sample_id'] != sample_id or binding['bundle_sha256'] != bundle_hash:
        raise ValueError('Analysis belongs to a different evidence bundle')
    if bundle['private_cache']['arrays_sha256'] != bundle['atom_bindings']['arrays_sha256']:
        raise ValueError('Region and full observation arrays differ')
    context = load_context(bundle)
    if not all(ATOM_ID.fullmatch(atom) for atom in context['masks']):
        raise ValueError('Unknown atom identifier format')
    planes, plane_metadata = _prepare_planes(bundle, context)
    image_rows, system_rows, tools = _record_candidates(_receipts(state, sample_id), context)
    atoms = {atom: _region(context, mask, [atom], planes) for atom, mask in context['masks'].items()}
    images = {}
    for image_id, row in image_rows.items():
        members = row['atom_ids']
        region = atoms[members[0]] if len(members) == 1 else _region(context, row['mask'], members, planes)
        images[image_id] = dict(region, tool_evidence_ids=sorted(row['refs']))
    bindings = {key: _hash_field(bundle['atom_bindings'].get(key))
                for key in ('observation_sha256', 'arrays_sha256', 'boundary_digest')}
    return dict(schema=SCHEMA, bindings=dict(bundle_sha256=bundle_hash, **bindings),
                coordinate_system='native zero-based xy with origin at lower left',
                foreground_center_xy=context['center'].tolist(), psf_fwhm_px=context['psf'],
                planes=plane_metadata, atoms=atoms, image_candidates=images, consumed_tools=tools,
                system_candidates=_bound_systems(system_rows, images, context['psf']),
                interpretation_limits=['All planes share a VIS exposure.',
                                       'RMS measures noise; prediction values do not determine identities.',
                                       'Region contrast uses matched input pixels and nearby controls.',
                                       'Geometric relations describe candidate supports; source correspondence is unresolved.'])
