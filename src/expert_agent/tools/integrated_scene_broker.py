"""Bound native read-only tools for the integrated numeric investigator.

Loads existing cached science planes, never FITS discovery or new masks. Private
arrays/full replies are retained locally; model replies are named scalar facts.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np

from ..core.integrated_numeric_facts import bind_numeric_facts
from ..core.scientific_foundation import load_foundation
from ..core.ordinary_case_selection import digest
from ..core.numeric_scene_contract import assert_blind
from ..core.integrated_investigation import validate_query
from .backend_scene_tools import (prepare_tool_context, execute_backend_request, append_measurement,
    _digest, _graph_numeric_binding, _model_bindings, _boundary_bindings, BOUNDARY_KEYS)


def public_answer(answer,tool):
    result={k:deepcopy(answer[k]) for k in ('status','reason','not_negative_evidence') if k in answer}
    if tool=='boundary_comparison':
        result.update({k:deepcopy(answer[k]) for k in ('method','radius_px','current','alternative',
            'same_image_variants_independent','source_only_flux','pixel_covariance_included',
            'foreground_systematic_error','interpretation_limit') if k in answer})
    elif tool=='measure_path':
        samples=answer.get('samples',[]);values=[s.get('measurement',{}) for s in samples]
        measured=[v for v in values if v.get('status')=='measured'];contrasts=[v['residual_contrast'] for v in measured]
        result.update(measured_samples=answer.get('measured_samples',len(measured)),total_samples=answer.get('total_samples',len(samples)),
            positive_samples=sum(v>0 for v in contrasts),nonpositive_samples=sum(v<=0 for v in contrasts),
            minimum_residual_contrast=min(contrasts) if contrasts else None,maximum_residual_contrast=max(contrasts) if contrasts else None,
            path_is_detected_curve=False,same_source_established=False,aggregate_snr=None,
            interpretation_limit='A proposed polyline samples local responses; no detected arc, physical connection or same-source confirmation.')
    elif tool=='local_profile':
        shape=answer.get('shape',{});raw=shape.get('plane_raw',{});res=shape.get('plane_residual',{})
        result.update(raw_observed_width_px=raw.get('fwhm_px'),residual_observed_width_px=res.get('fwhm_px'),
            raw_width_reason=raw.get('reason'),residual_width_reason=res.get('reason'),
            residual_peak_nominal_snr=res.get('peak_nominal_snr'),
            residual_noise_width_measurable_fraction=res.get('noise_width_measurable_fraction'),
            residual_alternate_endpoint_width_px=res.get('alternate_endpoint_fwhm_px'),
            samples_are_independent=False,
            intrinsic_source_shape_established=False,interpretation_limit='Local endpoint-baseline profile; not a source boundary or intrinsic width.')
    elif tool=='cached_colour':
        result.update(source_colour_established=False,new_photometry=False,
            interpretation_limit='Existing foreground-mixed local colours; source comparison applicability remains unestablished.')
    elif tool=='foreground_sensitivity':
        result['models']=[dict(candidate_id=m['candidate_id'],status=m['aperture'].get('status'),
            raw_contrast=m['aperture'].get('raw_contrast'),residual_contrast=m['aperture'].get('residual_contrast')) for m in answer.get('models',[])]
        result.update(models_are_independent=False,interpretation_limit='Same aperture across captured models; no source truth or calibrated posterior.')
    else:
        result.update({k:deepcopy(answer.get(k)) for k in ('raw_contrast','foreground_contrast','residual_contrast',
            'nominal_residual_snr','nominal_diagonal_noise','control_pixels','control_retained_fraction')})
        result['interpretation_limit']='Signed local response only; no isolated source flux or lens identity.'
    assert_blind(result)
    return result


class NativeInvestigationBroker:
    def __init__(self,source,sid,arrays,center,cached_scene,index,models,coordinate_context,boundary_arrays=None):
        context=bind_numeric_facts(source,sid,load_foundation());self.source=deepcopy(source);self.sid=sid
        self.source_digest=context.source_digest;self.public=context.public_scene();self.graph=deepcopy(source)
        self.arrays=arrays;self.center=list(center);self.psf=source['psf_fwhm_px'];self.cached_scene=deepcopy(cached_scene)
        self.index=deepcopy(index);self.models=models;self.cache={};self.full_replies={};self.requests={}
        self.boundary_arrays=boundary_arrays
        self.record,self.private=prepare_tool_context(arrays,center,self.psf,self.graph,coordinate_context,models,boundary_arrays)
        self.tools=['aperture_contrast','local_profile','measure_path','cached_colour']+(['foreground_sensitivity'] if models else [])
        if boundary_arrays is not None:self.tools.append('boundary_comparison')
        self.binding=digest(dict(source=self.source_digest,record=self.record['backend_context_digest']))

    def execute(self,q,packet):
        validate_query(q,packet,self.tools)
        if packet['source_digest']!=self.source_digest or packet['measurements']!=self.public['measurements'] or packet['reference_context']['psf_fwhm_px']!=self.psf:
            raise ValueError('Broker packet/source/coordinate drift')
        if q['id'] in self.requests:raise ValueError('Query IDs are append-only')
        key=digest(dict(binding=self.binding,tool=q['tool'],arguments=q['arguments']))
        hit=key in self.cache
        uncertainty='U_foreground' if q['tool']=='foreground_sensitivity' else self.graph['units'][self.graph['measurements'][q['target_members'][0]]['unit_id']]['uncertainty_ids'][1]
        native=dict(id=q['id'],tool=q['tool'],arguments=deepcopy(q['arguments']),question=q['question'],uncertainty_id=uncertainty)
        # Always verify the native context, even on cache hits, through its own binding check.
        from ..vision.visual_observation_record import verify_binding,array_hash
        verify_binding(self.record,self.private)
        bound=self.record['readonly_bindings']
        context=_digest(dict(native_context=self.record['context_sha256'],arrays=self.record['binding'],readonly=bound))
        if context!=self.record['backend_context_digest'] or digest(dict(source=self.source_digest,record=context))!=self.binding:
            raise ValueError('Native context binding drift')
        if self.center!=self.record['center_xy'] or self.psf!=self.record['psf_fwhm_px']:
            raise ValueError('Native coordinate or PSF drift')
        if bound['graph_numeric_digest']!=_graph_numeric_binding(self.graph) or bound['cached_scene_digest']!=_digest(self.cached_scene) or bound['index_digest']!=_digest(self.index) or bound['foreground_models']!=_model_bindings(self.models):
            raise ValueError('Native execution provenance drift')
        if bound.get('boundary_arrays', {}) != _boundary_bindings(self.boundary_arrays, self.arrays[0].shape):
            raise ValueError('Boundary execution provenance drift')
        for name,value in zip(('raw','rms','model','residual','legacy_pool'),self.arrays):
            if array_hash(value)!=self.record['binding'][name]:raise ValueError('Native execution array drift')
        if hit:full=deepcopy(self.cache[key])
        else:
            full=execute_backend_request(native,self.graph,self.arrays,self.center,self.psf,self.cached_scene,self.index,self.models,self.record,self.private,boundary_arrays=self.boundary_arrays)
            self.cache[key]=deepcopy(full)
        self.graph=append_measurement(self.graph,native,full)
        self.requests[q['id']]=deepcopy(q);self.full_replies[q['id']]=deepcopy(full)
        count=(full.get('measured_samples',0) if q['tool']=='measure_path' else int(full.get('status')=='measured')) if not hit and q['tool']!='cached_colour' else 0
        reply=dict(request=deepcopy(q),answer=public_answer(full,q['tool']),cache_hit=hit,
            origin='bound_native_readonly_tool',cache_key=key,independent_evidence_added=0,new_native_measurements=count)
        assert_blind(reply);return reply


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def _read(path):return json.loads(path.read_text(encoding='utf8'))


def load_frozen_broker(root,sid):
    root=Path(root).resolve();base=root/'outputs/backend_start_20261028/run03';old=root/'outputs/weak_proposals_expanded_20261027'
    meta=next(v for v in _read(base/'private/manifest.json') if v['scene_id']==sid)
    record=next(v for v in _read(old/'manifest.json') if v['scene_id']==meta['old_scene_id'])
    source=_read(base/'blind/all_scenes'/f'{sid}.json');cached_path=old/'blind/scenes'/f'{meta["old_scene_id"]}.json'
    if _sha(cached_path)!=meta['old_numeric_sha256'] or digest(source)!=meta['graph_digest']:raise ValueError('Frozen scene/cache binding drift')
    def local(s):
        parts=str(s).replace('\\','/').split('/outputs/',1)
        if len(parts)!=2:raise ValueError('Known frozen output suffix required')
        p=(root/'outputs'/parts[1]).resolve()
        if not p.is_relative_to(root/'outputs'):raise ValueError('Escaping private path')
        return p
    provenance=record['binding']['provenance'];science=local(provenance['science']);pool_file=local(provenance['pool'])
    for key,path in [('science',science),('pool',pool_file)]:
        if _sha(path)!=provenance[key+'_sha256']:raise ValueError('Native plane source drift')
    # Never pair legacy observations with boundary masks from a newer or merely
    # same-sized artifact. Optional boundaries must coexist in this exact,
    # provenance-verified native science capture; no inference or mask fallback.
    with np.load(science) as z:
        raw,rms,model,residual=[z[k].copy() for k in ('data','rms','model','residual')]
        boundary_arrays = None
        if set(BOUNDARY_KEYS) <= set(z.files):
            keys = list(BOUNDARY_KEYS) + (['structure_boundary_retained_mask'] if 'structure_boundary_retained_mask' in z.files else [])
            boundary_arrays = {key:z[key].copy() for key in keys}
    pool=np.zeros(raw.shape,bool);x,y=meta['analysis_offset_xy'];h,w=meta['analysis_shape_yx']
    with np.load(pool_file) as z:pool[y:y+h,x:x+w]=z['union_mask'].astype(bool)
    arrays=(raw,rms,model,residual,pool);models=[];model_paths={}
    model_root=root/'outputs/visual_feedback_audit_20261027';bindings_path=model_root/'model_sensitivity_bindings.json'
    captures=[v for v in _read(bindings_path)['bindings'] if v['order']==meta['order']]
    if captures:
        binding=captures[0];folder=model_root/'foreground_models'/f'{meta["order"]:03d}_{meta["review_id"]}'
        info_path=folder/'sensitivity.json';planes_path=folder/'actual_capture_arrays.npz'
        if _sha(info_path)!=binding['capture_sha256'] or _sha(planes_path)!=binding['capture_arrays_sha256']:raise ValueError('Captured model drift')
        info=_read(info_path)
        if not info['primary_reproduced'] or info['frozen_arrays_sha256']!=record['row']['arrays_sha256']:raise ValueError('Unbound captured-model exposure')
        with np.load(planes_path) as z:models=[dict(model=z[c['model_array_key']].copy(),selected_primary=c['same_as_replayed_primary'],quality=c['quality']) for c in info['candidates']]
        model_paths={str(p.relative_to(root)).replace('\\','/'):_sha(p) for p in (info_path,planes_path)}
    coords=dict(full_science_offset_xy=[0,0],analysis_offset_xy=[x,y],analysis_shape_yx=[h,w],origin='lower',sky_orientation_established=False)
    broker=NativeInvestigationBroker(source,sid,arrays,meta['center'],_read(cached_path),meta['index'],models,coords,boundary_arrays=boundary_arrays)
    mask_path=old/'private'/meta['old_scene_id']/'expression_masks.npz'
    if _sha(mask_path)!=record['files']['expression_masks.npz']:raise ValueError('Display mask binding drift')
    private=dict(order=meta['order'],sid=sid,center=meta['center'],offset=[x,y],shape=[h,w],mask_path=str(mask_path),
        input_hashes={str(p.relative_to(root)).replace('\\','/'):_sha(p) for p in (science,pool_file,cached_path,mask_path,bindings_path)}|model_paths)
    return source,broker,private
