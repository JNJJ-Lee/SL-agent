"""Current exact-mask observable supports; legacy candidates stay audit-only.

Connected pixel supports are measurement apertures, not confirmed physical
images. This adapter does not merge peak sampling regions or assign ABC.
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy import ndimage as ndi
from .structure_measurement import contexts_from_document,measure_structure
from .structure_support import mask_sha,array_sha
from ..schemas.observation import SceneGeometryObservation,AlternativeIndicators


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def attach_boundary_observations(document,arrays):
    boundary=document.supplementary_diagnostics['structure_boundary']
    mask=np.asarray(arrays['structure_pixel_mask'],bool)
    if mask_sha(mask)!=boundary['measurement_mask_sha256']:raise ValueError('Current boundary hash mismatch')
    for key,digest in boundary['input_array_hashes'].items():
        if array_sha(arrays[key])!=digest:raise ValueError('Current boundary science binding mismatch')
    labels,count=ndi.label(mask,np.ones((3,3)));structures=[];items=[]
    paired = document.supplementary_diagnostics.get("foreground_paired_subtraction", {}).get(
        "comparison_role"
    ) == "previous_primary_same_exposure"
    for number in range(1,count+1):
        selected=labels==number;identifier=f'BND{number:03d}'
        image,context=contexts_from_document(document,arrays,structure_id=identifier)
        # The foreground pilot retains its previous primary as a paired residual.
        # Measure that residual on the current boundary, never on the old aperture.
        comparison_available = image.comparison_success and paired
        image=replace(image,comparison_success=False)
        context=replace(context,control_exclusion=np.asarray(arrays['structure_original_pixel_mask'],bool),
                        threshold_levels=None,legacy_persistence=None,sep_survival=None,
                        flags=('current_local_relative_boundary','physical_image_identity_unresolved',
                               'retained_geometry_not_positive_signal_evidence'))
        measured,noise,_,_,_=measure_structure(selected,image,context)
        measured=measured.model_copy(update={'flags':[f for f in measured.flags
            if f not in ('eligible_for_integrated_grading','complete_review_measurement')]})
        structures.append(measured)
        items.append(dict(id=identifier,structure_id=identifier,included=True,label=number,mask_key='structure_boundary_observation_labels',
            mask_sha256=mask_sha(selected),measurement=measured.model_dump(mode='json'),
            nominal_diagonal_noise=noise,
            constraint_retained_pixels=int((selected&np.asarray(arrays['structure_boundary_retained_mask'],bool)).sum()),
            physical_identity='unresolved',connected_support_is_not_physical_image=True))
        if paired:
            comparison = np.asarray(arrays.get("comparison_psf_mge_residual", []), dtype=float)
            available = (comparison_available and comparison.shape == selected.shape
                         and np.isfinite(comparison[selected]).all())
            items[-1]["foreground_sensitivity"] = dict(
                primary_flux=measured.integrated_flux,
                comparison_flux=float(comparison[selected].sum()) if available else None,
                comparison_is_independent=False,
            )
    doc=document.model_copy(deep=True)
    fields=('structures','arc_chains','scene_geometry','alternative_indicators','foreground_model_comparison',
            'ring_candidates','geometric_paths','model_candidates','candidate_systems',
            'candidate_structure_audits','candidate_handoff_review','measurements')
    def plain(value):
        if hasattr(value,'model_dump'):return value.model_dump(mode='json')
        if isinstance(value,list):return [plain(v) for v in value]
        return value
    previous={k:v for k,v in doc.supplementary_diagnostics.items() if k not in (
        'structure_pixel_selection','structure_boundary','structure_expression',
        'structure_boundary_observations','legacy_boundary_audit')}
    legacy=doc.supplementary_diagnostics.get('legacy_boundary_audit') or dict(
        **{k:plain(getattr(doc,k)) for k in fields},supplementary_diagnostics=previous,artifacts=dict(doc.artifacts),
        scope='Historical pre-tightening measurements only; never current-aperture corroboration')
    doc.structures=structures;doc.arc_chains=[];doc.ring_candidates=[];doc.geometric_paths=[]
    doc.model_candidates=[];doc.candidate_systems=[];doc.candidate_structure_audits=[];doc.candidate_handoff_review=None
    doc.foreground_model_comparison=None
    shared_ids=set()
    for name in ('foreground_galaxy','astrometry','data_quality'):
        shared_ids.update(getattr(getattr(doc,name,None),'measurement_ids',[]) or [])
    doc.measurements=[m for m in doc.measurements if m.id in shared_ids]
    psf=np.asarray(arrays.get('psf',[]))
    psf_available=bool(psf.ndim==2 and psf.size and np.isfinite(psf).all() and psf.sum()>0)
    doc.alternative_indicators=AlternativeIndicators(
        inner_connected_structure_count=sum(bool(s.connects_to_inner_region) for s in structures),
        multiple_core_count=None,tidal_asymmetry=None,core_residual_fraction=None,
        bad_pixel_fraction=1.-doc.data_quality.finite_fraction,psf_information_available=psf_available,
        limitations=['PSF availability is shared input context; pixel inner connections are newly measured, not a physical interaction judgement.',
                    'Previous morphology alternatives are audit-only until remeasured on the current observation.'])
    if structures:
        radii=np.asarray([s.median_radius_px for s in structures]);angles=[s.tangential_misalignment_deg for s in structures if s.tangential_misalignment_deg is not None]
        bins=set().union(*(set(s.occupied_angle_bins_5deg or []) for s in structures))
        doc.scene_geometry=SceneGeometryObservation(structure_count=len(structures),
            common_radius_cv=float(radii.std()/radii.mean()) if radii.mean()>0 else None,
            total_angular_coverage_deg=5.*len(bins),mean_tangential_misalignment_deg=float(np.mean(angles)) if angles else None)
    else:doc.scene_geometry=None
    contract=dict(schema='current_boundary_observations_v1',
        boundary_measurement_version_digest=boundary['measurement_version_digest'],
        selected_mask_sha256=boundary['measurement_mask_sha256'],items=items,
        image_shape=list(doc.image_shape),nucleus_xy=list(doc.nucleus_xy),measurement_parameters=dict(doc.provenance.parameters),
        shared_foreground_context=plain(doc.foreground_galaxy),shared_measurements=plain(doc.measurements),
        alternative_context=plain(doc.alternative_indicators),
        scene_geometry=plain(doc.scene_geometry),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        legacy_handoff_consumed=False,physical_grouping_established=False,
        measurement_scope='8-connected exact pixel supports, not physical image identities')
    contract['binding_sha256']=_digest(contract)
    doc.supplementary_diagnostics={k:v for k,v in doc.supplementary_diagnostics.items()
        if k in ('structure_pixel_selection','structure_boundary','structure_expression')}
    doc.supplementary_diagnostics.update(legacy_boundary_audit=legacy,structure_boundary_observations=contract)
    doc.limitations=list(dict.fromkeys([*doc.limitations,
        'Current boundary supports and peak subregions are observations, not certified physical arcs/images.',
        'Previous candidate/chain/colour/comparison measurements are preserved as historical audit, not current boundary evidence.']))
    updated=dict(arrays);updated['structure_boundary_observation_labels']=labels.astype(np.int32)
    return doc,updated


def verify_boundary_observations(document):
    contract=document.supplementary_diagnostics.get('structure_boundary_observations')
    if not contract:raise ValueError('Current boundary has no bound current measurement consumer')
    value={k:v for k,v in contract.items() if k!='binding_sha256'}
    if _digest(value)!=contract.get('binding_sha256'):raise ValueError('Current boundary measurement binding changed')
    boundary=document.supplementary_diagnostics['structure_boundary']
    raw_boundary={k:v for k,v in boundary.items() if k!='measurement_version_digest'}
    if hashlib.sha256(json.dumps(raw_boundary,sort_keys=True,allow_nan=False).encode()).hexdigest()!=boundary.get('measurement_version_digest'):
        raise ValueError('Current boundary provenance binding changed')
    if contract['boundary_measurement_version_digest']!=boundary['measurement_version_digest'] or contract['selected_mask_sha256']!=boundary['measurement_mask_sha256']:
        raise ValueError('Current boundary measurement version binding changed')
    if [r['measurement'] for r in contract['items']]!=[s.model_dump(mode='json') for s in document.structures]:
        raise ValueError('Current boundary observation measurements changed')
    geometry=document.scene_geometry.model_dump(mode='json') if document.scene_geometry else None
    if contract['scene_geometry']!=geometry:raise ValueError('Current boundary scene binding changed')
    if contract['image_shape']!=list(document.image_shape) or contract['nucleus_xy']!=list(document.nucleus_xy) or contract['measurement_parameters']!=document.provenance.parameters:
        raise ValueError('Current boundary frame/measurement context binding changed')
    foreground=document.foreground_galaxy.model_dump(mode='json') if document.foreground_galaxy else None
    alternatives=document.alternative_indicators.model_dump(mode='json') if document.alternative_indicators else None
    if contract['shared_foreground_context']!=foreground or contract['shared_measurements']!=[m.model_dump(mode='json') for m in document.measurements] or contract['alternative_context']!=alternatives:
        raise ValueError('Current boundary shared-input context binding changed')
    if document.arc_chains or document.model_candidates or document.candidate_handoff_review is not None:
        raise ValueError('Legacy candidate/handoff cannot enter current boundary evidence')
    return contract
