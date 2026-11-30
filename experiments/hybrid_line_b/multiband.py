"""Calibrated original bands and version-bound reuse of the existing colour tool."""
from pathlib import Path
import hashlib,json
from copy import deepcopy
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
from expert_agent.autonomous_visual.algorithms import file_sha
from expert_agent.core.llm_client import atomic_json

BANDS=('VIS','NIR_Y','NIR_J','NIR_H')


def load_bands(path):
    result={};audit=dict(source_sha256=file_sha(path),bands={},coordinate=dict(array_index='[y,x]',origin='lower-left',size_wh=[300,300]))
    with fits.open(path,memmap=False) as hdus:
        names={h.name for h in hdus}
        ref=WCS(hdus['VIS_FLUX'].header).celestial if 'VIS_FLUX' in names else None
        yy,xx=np.meshgrid(np.linspace(0,299,5),np.linspace(0,299,5),indexing='ij')
        for band in BANDS:
            required=[band+'_'+k for k in ('FLUX','RMS','PSF')];reason=None
            if not all(n in names and hdus[n].data is not None for n in required):reason='missing_flux_rms_or_psf'
            else:
                data,rms,psf=[np.asarray(hdus[n].data,float) for n in required]
                zp=hdus[required[0]].header.get('MAGZERO');wcs=WCS(hdus[required[0]].header).celestial
                if data.shape!=(300,300) or rms.shape!=data.shape:reason='different_pixel_grid_requires_validated_reprojection'
                elif not np.isfinite(data).all() or not np.isfinite(rms).all() or not (rms>0).all():reason='invalid_pixels'
                elif zp is None or not np.isfinite(float(zp)):reason='missing_magnitude_zeropoint'
                elif ref is None or not ref.has_celestial or not wcs.has_celestial:reason='missing_celestial_wcs'
                else:
                    bx,by=wcs.world_to_pixel_values(*ref.pixel_to_world_values(xx,yy))
                    error=float(np.max(np.hypot(bx-xx,by-yy)))
                    if not np.isfinite(error) or error>.05:reason='wcs_mismatch_requires_validated_reprojection'
                # Reconstructed Euclid PSFs may have signed sidelobes. Preserve
                # them, consistently with foreground_models._normalized_psf.
                if psf.ndim!=2 or any(n%2==0 for n in psf.shape) or not np.isfinite(psf).all() or abs(psf.sum())<=1e-12:reason='invalid_psf'
            if reason:audit['bands'][band]=dict(status='unavailable',reason=reason);continue
            scale=10**(-.4*(float(zp)-25))
            result[band]=(data*scale,rms*scale,psf/psf.sum())
            audit['bands'][band]=dict(status='available',magzero=float(zp),common_zero_point=25,wcs_max_error_px=error)
    audit['status']='available' if len(result)>=2 and 'VIS' in result else 'unavailable'
    return result,audit


def render_rgb(bands,path,bounds=None,scale=2):
    channels=['NIR_H','NIR_J','VIS']
    if not set(channels)<=set(bands):return None
    bounds=bounds or [0,0,300,300];x0,y0,x1,y1=bounds
    if not 0<=x0<x1<=300 or not 0<=y0<y1<=300:raise ValueError('Invalid native RGB bounds')
    # Same flux scale/stretch for channels, no per-channel equalisation.
    planes=[v[0]-np.median(v[0]) for v in (bands[b] for b in channels)]
    intensity=np.maximum(np.mean(planes,axis=0),0)
    norm=max(float(np.percentile(intensity,99.8)),float(np.median(bands['VIS'][1])),1e-30)
    factor=np.divide(np.arcsinh(10*intensity/norm)/np.arcsinh(10),intensity,out=np.zeros_like(intensity),where=intensity>0)
    rgb=np.stack([np.clip(p*factor,0,1) for p in planes],axis=-1)
    image=Image.fromarray(np.rint(np.flipud(rgb[y0:y1,x0:x1])*255).astype('uint8'))
    image.resize(((x1-x0)*scale,(y1-y0)*scale),Image.Resampling.NEAREST).save(path)
    return dict(path=str(Path(path).resolve()),sha256=file_sha(path),bounds=bounds,scale=scale,
        channel_bands=channels,stretch='common ZP25 sky-subtracted asinh intensity; same channel scale',
        coordinate='native xy lower-left; display row=scale*(ymax-1-y)',
        meaning='Actual bands; qualitative native-PSF display, not a PSF-matched colour measurement')


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def gate_sensitivity(result):
    """Do not turn foreground-sensitive or core-contaminated colour into a veto."""
    audit=result.get('relationship_audit',{});result['ungated_relationship_audit']=deepcopy(audit)
    sensitive={}
    for row in result.get('cross_method_observability_audit',{}).get('rows',[]):
        if row.get('status') in ('foreground_method_sensitive','unmeasurable'):
            sensitive.setdefault(row.get('candidate'),set()).add(row.get('band'))
    core={r['candidate'] for r in audit.get('candidate_vs_foreground',[]) if r.get('reason')=='candidate_aperture_overlaps_foreground_core'}
    for row in audit.get('component_pairs',[])+audit.get('candidate_vs_foreground',[]):
        ids={row.get(k) for k in ('first','second','candidate')}-{None}
        bad={k:sorted(sensitive.get(k,set())&set(row.get('bands',[]))) for k in ids}
        if ids&core or any(bad.values()):
            row.update(status='unknown',reason='foreground_core_overlap_or_method_sensitivity',evidence_tier='unknown',sensitivity_bands=bad)
    result['b_colour_gate']='Foreground-sensitive bands and core-contaminated candidate relations remain unknown; ungated diagnostics retained separately.'
    return result


class ColourContext:
    def __init__(self,path,directory):
        self.path=Path(path);self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.bands,self.audit=load_bands(path);atomic_json(self.directory/'band_audit.json',self.audit)
        self.cache={};self.foreground_galaxy=None;self.protected_support=None

    def measure(self,arrays,masks,center,psf,method):
        from .existing_rule_grading import make_document
        from expert_agent.schemas.observation import CandidateHandoffEntry,CandidateHandoffReview
        from expert_agent.vision.supplementary import measure_colours
        hashed=lambda v:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        binding=dict(raw_sha256=self.audit['source_sha256'],masks={k:hashed(np.asarray(v,'uint8')) for k,v in sorted(masks.items())},center=list(map(float,center)),psf=float(psf),foreground_method=method,
            foreground_geometry=self.foreground_galaxy,model_sha256=hashed(arrays['model']),residual_sha256=hashed(arrays['residual']),
            other_support_sha256=hashed(self.protected_support) if self.protected_support is not None else None,
            neighbour_mask_sha256=hashed(arrays['source_mask']) if 'source_mask' in arrays else None)
        key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
        if key not in self.cache:
            if file_sha(self.path)!=self.audit['source_sha256']:raise ValueError('Raw multiband input changed')
            doc,_=make_document(arrays,masks,center,{k:[k] for k in masks},psf,method)
            extra=dict(arrays);entries=[]
            if self.foreground_galaxy:
                from expert_agent.schemas.observation import ForegroundGalaxyObservation
                doc.foreground_galaxy=ForegroundGalaxyObservation.model_validate(self.foreground_galaxy)
            if self.protected_support is not None:
                extra['source_mask']=np.asarray(extra.get('source_mask',np.zeros((300,300))),bool)|self.protected_support
            for row in doc.structures:
                sid=row.source_candidate_ids[0];mk='colour_'+sid;extra[mk]=masks[sid]
                entries.append(CandidateHandoffEntry(candidate_id=sid,status='measured_for_review',mask_key=mk,
                    mask_sha256=binding['masks'][sid],measurement=row,comparison_detection='unavailable',comparison_threshold_sigma=2))
            doc.candidate_handoff_review=CandidateHandoffReview(source='live_pipeline',entries=entries)
            result=gate_sensitivity(clean(measure_colours(doc,extra,self.path)))
            result.update(binding=binding,cache_key=key,measurement_reused_from='expert_agent.vision.supplementary.measure_colours',
                grade_effect='existing_quality_tier_rules_only; missing_or_sensitive_is_unknown')
            atomic_json(self.directory/(key[:20]+'.json'),result);self.cache[key]=result
        return self.cache[key]

    @staticmethod
    def brief(result):
        audit=result.get('relationship_audit',{})
        fields=('first','second','candidate','status','reason','evidence_tier','bands','maximum_color_departure_mag','maximum_departure_sigma','overlap_fraction','foreground_core_overlap_fraction')
        summary={key:[{k:v for k,v in row.items() if k in fields} for row in audit.get(key,[])][:16]
                 for key in ('component_pairs','candidate_vs_foreground')}
        return dict(status=result['status'],bands=list(result.get('bands',{})),
            psf_matching=result.get('psf_matching'),relationship_audit=summary,
            full_relationships_on_disk=True,quality_policy=audit.get('policy'),
            limitation='Same-exposure colours and foreground method sensitivity; not source identity or proof of pollution.',
            binding=result.get('binding'))
