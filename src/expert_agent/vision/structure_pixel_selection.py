"""One pixel-stage output, separate from legacy candidate/arc bookkeeping."""
from pathlib import Path
import hashlib,json
import numpy as np
from .structure_pixels import FEATURE_NAMES,features,predict,crop_slices
from .structure_measurement import _psf_width
from .structure_support import array_sha,mask_sha
from .structure_pixel_prior import PRIOR_FEATURE_NAMES,extend_features,predict_prior

def load_model(path):
    payload=Path(path).read_bytes();model=json.loads(payload.decode('utf-8'))
    if model.get('schema')=='structure_pixel_ensemble_v1':
        from .structure_pixel_ensemble import validate_model
        validate_model(model)
        return model,hashlib.sha256(payload).hexdigest()
    names=PRIOR_FEATURE_NAMES if model.get('uses_legacy_pixel_prior') else FEATURE_NAMES
    if model.get('schema')!='structure_pixel_selector_v1' or tuple(model['feature_names'])!=names:raise ValueError('Pixel selection model feature contract mismatch')
    if any(model.get(k,True) for k in ['inference_reads_human_masks','reads_sep_masks','uses_arc_ids','reference_grades_read']):raise ValueError('Pixel model must not depend on annotations, SEP seeds, arc identities or grades')
    d=len(names)
    if len(model['mean'])!=d or len(model['scale'])!=d or not np.isfinite(model['mean']).all() or not np.isfinite(model['scale']).all() or np.any(np.asarray(model['scale'])<=0):raise ValueError('Invalid pixel normalization')
    if model['kind']=='linear':valid=np.asarray(model['weights']).shape==(d+1,) and np.isfinite(model['weights']).all()
    elif model['kind']=='mlp16':
        p=model['parameters'];valid=np.shape(p['a'])==(d,16) and np.shape(p['b'])==(16,) and np.shape(p['c'])==(16,) and all(np.isfinite(p[k]).all() for k in ['a','b','c','bias'])
    else:valid=False
    if not valid or model['half_width_px']!=64 or not 0<model['threshold']<1 or not model.get('optimizer_success'):raise ValueError('Invalid or unconverged pixel model')
    if model.get('feature_sha256')!=hashlib.sha256(Path(__file__).with_name('structure_pixels.py').read_bytes()).hexdigest():raise ValueError('Pixel feature source hash mismatch')
    if model.get('uses_legacy_pixel_prior') and model.get('prior_feature_sha256')!=hashlib.sha256(Path(__file__).with_name('structure_pixel_prior.py').read_bytes()).hexdigest():raise ValueError('Pixel context source hash mismatch')
    return model,hashlib.sha256(payload).hexdigest()

def select_pixels(model,arrays,center):
    if model.get('schema')=='structure_pixel_ensemble_v1':
        from .structure_pixel_ensemble import select_pixels as select_ensemble
        return select_ensemble(model,arrays,center)
    data=arrays['data'];cut=crop_slices(data.shape,center,half=model['half_width_px']);domain=np.zeros(data.shape,bool);domain[cut]=True
    width=_psf_width(arrays['psf']) if 'psf' in arrays else 3.
    x=features(data,arrays['rms'],arrays['model'],arrays['residual'],center,arrays['source_protection_weight'],psf_fwhm=width)
    probability=np.full(data.shape,np.nan,np.float32)
    if model.get('uses_legacy_pixel_prior'):
        prior=arrays.get('structure_previous_pixel_selection',np.zeros(data.shape,bool));x=extend_features(x,prior,width)
        probability[cut]=predict_prior(model,x[cut]).astype(np.float32)
    else:probability[cut]=predict(model,x[cut]).astype(np.float32)
    return probability,domain&(probability>=model['threshold']),domain

def attach_pixel_selection(document,arrays,model_path,*,boundary_policy_path=None):
    model,digest=load_model(model_path)
    if document.band!=model['band'] or document.input_format!=model['input_format']:raise ValueError('Pixel model outside validated input domain')
    updated=dict(arrays)
    if model.get('uses_legacy_pixel_prior'):
        from ..agents.evidence_preparation import prepare_evidence
        from ..core.config import ReasoningConfig
        previous,_=prepare_evidence(document,ReasoningConfig());entries={e.candidate_id:e for e in document.candidate_handoff_review.entries}
        parts=[np.asarray(arrays[entries[cid].mask_key],bool) for s in previous.structures for cid in s.source_candidate_ids]
        updated['structure_previous_pixel_selection']=(np.logical_or.reduce(parts) if parts else np.zeros(document.image_shape,bool)).astype(np.uint8)
    probability,mask,domain=select_pixels(model,updated,document.nucleus_xy)
    keys=['structure_pixel_probability','structure_pixel_mask','structure_pixel_domain']
    updated.update({keys[0]:probability,keys[1]:mask.astype(np.uint8),keys[2]:domain.astype(np.uint8)})
    result=document.model_copy(deep=True)
    complete=model.get('supervision_policy')=='complete_operational_selection_mask_v1'
    supervision_limit=('Outside the substantially complete hand mask beyond the tolerance was operational not-selected supervision, not physical background or non-lens identity.' if complete else 'Unknown real pixels were not negative labels; synthetic no-source controls approximate noise.')
    result.supplementary_diagnostics['structure_pixel_selection']=dict(policy='direct_learned_structure_pixels_v1',model_sha256=digest,threshold=model['threshold'],
        model_schema=model['schema'],context_weight=model.get('context_weight'),
        supervision_policy=model.get('supervision_policy','partial_positive_and_strict_foreground_v1'),boundary_tolerance_px=model.get('boundary_tolerance_px'),supervision_sha256=model.get('supervision_sha256'),
        probability_key=keys[0],selection_mask_key=keys[1],domain_key=keys[2],selected_pixels=int(mask.sum()),mask_sha256=mask_sha(mask),domain_sha256=mask_sha(domain),
        center_xy=list(document.nucleus_xy),half_width_px=64,scientific_input_hashes={k:array_sha(updated[k]) for k in ['data','rms','model','residual','source_protection_weight','psf','structure_previous_pixel_selection'] if k in updated},uses_previous_pixel_selection_as_context=bool(model.get('uses_legacy_pixel_prior')),
        inference_reads_human_masks=False,sep_seed_required=False,raw_pixel_snr_cut=False,arc_identity_training=False,grade_model=False,
        stage='pixel_selection_only_legacy_candidates_remain_audit',score_is_lens_probability=False,
        limits=['Hand-drawn desired support is not exact source flux or physical lens identity.',supervision_limit,'Legacy candidate/chain/grading records are not pixel truth and do not trim this mask.'])
    if boundary_policy_path is not None:
        from .structure_boundary import attach_local_boundary
        result,updated=attach_local_boundary(result,updated,boundary_policy_path)
        result.supplementary_diagnostics['structure_pixel_selection']['selection_mask_key']='structure_original_pixel_mask'
        result.supplementary_diagnostics['structure_pixel_selection']['default_measurement_mask_key']='structure_pixel_mask'
    from .structure_expression import attach_structure_expression
    result,updated=attach_structure_expression(result,updated)
    if boundary_policy_path is not None:
        from .structure_boundary_observations import attach_boundary_observations
        result,updated=attach_boundary_observations(result,updated)
    return result,updated
