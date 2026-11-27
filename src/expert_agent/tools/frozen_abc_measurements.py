"""Read-only whole-region measurements on the saved visual baseline."""
import hashlib
import json
from pathlib import Path
import numpy as np

from ..vision.curved_geometry import measure_curved_geometry
from ..vision.structure_measurement import ImageContext, MeasurementContext, measure_input_fields

VERSION='frozen_abc_facts_v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def _run(bins):
    if not bins:return 0
    present=np.zeros(72,bool);present[bins]=True
    if present.all():return 72
    longest=current=0
    for active in np.tile(present,2):
        current=current+1 if active else 0;longest=max(longest,current)
    return min(longest,72)


def measure_region(raw,rms,residual,mask,center_xy,psf,uid,role,exclusion):
    raw,rms,residual=[np.asarray(a,float) for a in (raw,rms,residual)]
    if mask.shape!=raw.shape or rms.shape!=raw.shape or residual.shape!=raw.shape or np.shape(exclusion)!=raw.shape:
        raise ValueError('Region/science shape mismatch')
    if not np.isin(mask,(0,1)).all() or not np.any(mask) or not np.isfinite(psf) or psf<=0:raise ValueError('Invalid mask/PSF')
    mask=np.asarray(mask,bool)
    if any(not np.isfinite(a[mask]).all() for a in (raw,rms,residual)) or not (rms[mask]>0).all():raise ValueError('Invalid science pixels/RMS')
    yy,xx=np.where(mask);dx=xx-center_xy[0];dy=yy-center_xy[1];r=np.hypot(dx,dy);median=float(np.median(r))
    centroid=[float(dx.mean()),float(dy.mean())]
    out=dict(id=uid,role=role,pixel_count=int(mask.sum()),measurement_status='measured',
        centroid_relative_xy=centroid,radius_px=median,position_angle_deg=float(np.degrees(np.arctan2(centroid[1],centroid[0]))%360),
        integrated_snr=float(residual[mask].sum()/np.sqrt(np.square(rms[mask]).sum())),
        residual_positive_fraction=float(np.mean(residual[mask]>0)),
        mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
        core_overlap_fraction=float(np.mean(r<=psf)),
        describes='observed_frozen_footprint_not_intrinsic_source_or_confirmed_image')
    if role=='T':
        out.update({k:None for k in ('occupied_deg','span_deg','longest_run_deg','coverage_fraction','length_psf','width_psf','axis_ratio','tangent_misalignment_deg','radial_fractional_width','local_tangential_fraction','raw_contrast_snr','raw_positive_fraction','control_coverage')})
        out['local_shape_count']=0;return out
    angles=np.degrees(np.arctan2(dy,dx))%360;bins=sorted(set(np.floor(angles/5).astype(int).tolist()))
    gaps=np.diff(np.r_[bins,np.array(bins[:1])+72]);span_bins=73-int(max(gaps))
    occupied=len(bins)*5.;span=min(360.,span_bins*5.)
    curved=measure_curved_geometry(mask,(center_xy[1],center_xy[0]))
    xy=np.column_stack((dx,dy));axis=None;misalignment=None
    if len(xy)>=3:
        vals,vecs=np.linalg.eigh(np.cov(xy,rowvar=False,bias=True))
        if vals[-1]>0:
            axis=float(np.sqrt(vals[-1]/max(vals[0],1e-9)))
            norm=np.linalg.norm(centroid)
            if norm>0:misalignment=float(np.degrees(np.arccos(np.clip(abs(np.dot(vecs[:,-1],np.array([-centroid[1],centroid[0]])/norm)),0,1))))
    context=ImageContext(raw.shape,tuple(center_xy),dict(data=raw,rms=rms))
    measurement=MeasurementContext(0.,0.,0.,psf,np.asarray(exclusion,bool),None,1,None)
    visible=measure_input_fields(mask,context,measurement)
    out.update(occupied_deg=occupied,span_deg=span,longest_run_deg=_run(bins)*5.,
        coverage_fraction=occupied/span if span else None,
        length_psf=float(median*np.radians(occupied)/psf),width_psf=visible['radial_width_psf'],
        axis_ratio=axis,tangent_misalignment_deg=misalignment,radial_fractional_width=curved['radial_fractional_width'],
        local_tangential_fraction=curved['local_tangential_fraction'],local_shape_count=curved['local_shape_count'],
        raw_contrast_snr=visible['input_radial_contrast_snr'],raw_positive_fraction=visible['input_radial_positive_fraction'],control_coverage=visible['input_radial_control_coverage'])
    return out


class FrozenABCSource:
    def __init__(self,root):
        self.root=Path(root).resolve();self.base=self.root/'outputs/weak_proposals_expanded_20261027'
        self.records=read(self.base/'manifest.json')
        self.mapping=read(self.root/'outputs/backend_start_20261028/run03/private/manifest.json')
        self.hashes={};self._bind(self.base/'manifest.json');self._bind(self.root/'outputs/backend_start_20261028/run03/private/manifest.json')

    def _bind(self,path,expected=None):
        path=Path(path).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Source escapes project')
        actual=sha(path)
        if expected and actual!=expected:raise ValueError('Frozen input hash mismatch: '+str(path))
        self.hashes[str(path.relative_to(self.root)).replace('\\','/')]=actual
        return path

    def _science_path(self,record):
        old=str(record['binding']['provenance']['science']).replace('\\','/')
        if '/outputs/' not in old:raise ValueError('Unknown historical source path')
        return self.root/'outputs'/old.split('/outputs/',1)[1]

    def load(self,order):
        if type(order) is not int or not 1<=order<=100:raise ValueError('Case order must be 1—100')
        meta=next(m for m in self.mapping if m['order']==order)
        record=next(r for r in self.records if r['scene_id']==meta['old_scene_id'])
        science=self._bind(self._science_path(record),record['binding']['provenance']['science_sha256'])
        mask_path=self._bind(self.base/'private'/record['scene_id']/'expression_masks.npz',record['files']['expression_masks.npz'])
        cached_path=self._bind(self.base/'blind/scenes'/f'{record["scene_id"]}.json',record['numeric_sha256'])
        cached=read(cached_path)
        with np.load(science,allow_pickle=False) as z:raw,rms,res=[z[k].copy() for k in ('data','rms','residual')]
        with np.load(mask_path,allow_pickle=False) as z:masks={k:z[k].copy() for k in ('body_labels','weak_proposal_labels','uncertain_labels')}
        exclusion=np.logical_or.reduce([a>0 for a in masks.values()]);regions=[]
        for role,key in [('B','body_labels'),('W','weak_proposal_labels'),('T','uncertain_labels')]:
            for label in sorted(int(x) for x in np.unique(masks[key]) if x):
                uid=f'{role}{label:02d}'
                if uid not in cached['units']:raise ValueError('Mask/numeric member mismatch')
                item=measure_region(raw,rms,res,masks[key]==label,meta['center'],record['binding']['psf'],uid,role,exclusion)
                if item['pixel_count']!=cached['units'][uid]['pixels']:raise ValueError('Frozen region changed')
                regions.append(item)
        if set(r['id'] for r in regions)!=set(cached['units']):raise ValueError('Lost observation')
        limits=['013原池遗漏未恢复'] if order==13 else ['071实际断口保留；无闭合推断'] if order==71 else []
        local_measurements=[]
        for uid,unit in cached['units'].items():
            for lid,sample in unit['local_samples'].items():
                aperture=sample['aperture']
                local_measurements.append(dict(id=uid+':'+lid,region_id=uid,relative_xy=sample['relative_xy'],
                    measurement_status=aperture.get('status'),raw_contrast=aperture.get('raw_contrast'),
                    residual_contrast=aperture.get('residual_contrast'),nominal_diagonal_noise=aperture.get('nominal_diagonal_noise')))
        source=dict(schema=VERSION,scene_id=meta['scene_id'],psf_fwhm_px=record['binding']['psf'],regions=regions,
            local_observation_count=len(local_measurements),local_measurements=local_measurements,
            colour_relations=[],known_limits=limits)
        private=dict(order=order,exposure_group=meta['exposure_fits_sha256'],object_id=record['object_id'],
            science_path=str(science),mask_path=str(mask_path),center=meta['center'])
        return source,private
