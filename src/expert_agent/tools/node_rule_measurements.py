"""Label-free scalar node facts derived solely from frozen numerical caches."""
import math
import numpy as np
from expert_agent.tools.measurement_bank_photometry import pair_sed_measurements
from expert_agent.tools.candidate_visibility import surface_signal_descriptor

VERSION='node_facts_same_positive_path_v1'


def path_quantities(record,center,psf,role='B'):
    if role=='T':return dict(shape_status='local_only',reason='A mixed T region is not one whole arc')
    if record.get('status')!='measured' or not record.get('path_on_positive_support'):
        return dict(shape_status='unavailable',reason='No verified same-positive-component path')
    xy=np.asarray(record.get('path_xy',[]),float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all() or not psf>0:return dict(shape_status='unavailable',reason='Invalid route/PSF')
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1);along=np.r_[0.,np.cumsum(ds)];rel=xy-np.asarray(center);r=np.linalg.norm(rel,axis=1)
    if np.any(r==0):return dict(shape_status='unavailable',reason='Polar direction undefined on reference centre')
    angles=[]
    for i,p in enumerate(xy):
        lo=max(0,int(np.searchsorted(along,along[i]-psf/2,'left')));hi=min(len(xy)-1,int(np.searchsorted(along,along[i]+psf/2,'right')))
        direction=xy[hi]-xy[lo];den=np.linalg.norm(direction)*r[i]
        if den>0:angles.append(math.degrees(math.asin(float(np.clip(abs(direction@rel[i])/den,0,1)))))
    angular=np.unwrap(np.arctan2(rel[:,1],rel[:,0]));sweep=math.degrees(float(np.ptp(angular)));coverage=min(360.,sweep)
    return dict(shape_status='measured',length_psf=float(along[-1]/psf),coverage_deg=coverage,coverage_percent=coverage/3.6,
        tangent_median_deg=float(np.median(angles)) if angles else None,elongation=record.get('elongation'),bend_psf=record.get('bend_psf'),
        curve_line_gain=record.get('circle_over_line_gain'),whole_ring_coverage_established=False,
        scope='Angular projection of THIS stored continuous positive path, percent of360deg; not total ring, full-mask occupancy, or physical image coverage. No gap filling. Tangent is median local axial deviation from the reference-centred tangent at PSF-scale baselines.')


def scene_facts(sample_id,scene,ridges,photo):
    ids=photo['region_ids'];role={o['id']:o['role'] for o in scene['observations']};units=[];vis=photo['bands'].get('VIS',{})
    for h in scene['hypotheses']:
        i=ids.index(h['id']);band_ok=vis.get('status')=='measured' and vis.get('foreground_amplitude') is not None and vis['foreground_amplitude']>0
        variance=vis['effective_covariance'][i][i] if band_ok else None;flux=vis['source_flux'][i] if band_ok else None
        q=flux/math.sqrt(variance) if variance is not None and variance>0 and flux is not None else None
        uid=h['id'];shape=path_quantities(ridges['measurements'][uid],scene['center_xy'],scene['psf_width_px'],role.get(uid,'observed_hypothesis'))
        units.append(dict(id=uid,input_members=h['input_members'],role=role.get(uid,'observed_hypothesis'),centroid_relative_xy=h['centroid_relative_xy'],
            shape=shape,conditional_snr=q,surface_signal=surface_signal_descriptor(q,h['pixels'],scene['psf_width_px']),
            native_residual_snr=h['native_residual_snr'],radius_psf=h['radius_px']/scene['psf_width_px'],observed_axis_ratio=h.get('observed_moments',{}).get('observed_axis_ratio'),
            losses=h['model_comparison'].get('held_pixel_losses',{}),model_status=h['model_comparison']['status'],
            colour_applicable=photo['colour_applicable'][i],foreground_colour=photo['foreground_colour_contrasts'][uid],
            footprint_sha256=h['mask_sha256'],identity_state='proposed_observed_unit_not_confirmed_image'))
    selected=[i for i,uid in enumerate(ids) if photo['colour_applicable'][i] and any(u['id']==uid for u in units)]
    pair_input=dict(region_ids=[ids[i] for i in selected],aperture_hashes=[photo['aperture_hashes'][i] for i in selected],bands={})
    for name,band in photo['bands'].items():
        good=band.get('status')=='measured' and band.get('foreground_amplitude') is not None and band['foreground_amplitude']>0
        valid={i:good and band['effective_covariance'][i][i] is not None and band['effective_covariance'][i][i]>0 for i in selected}
        pair_input['bands'][name]=dict(source_flux=[band['source_flux'][i] if valid[i] else None for i in selected],
            nominal_covariance=[[band['effective_covariance'][i][j] if good else None for j in selected] for i in selected],
            spatial_split_shift=[0. if valid[i] else None for i in selected])
    pairs=pair_sed_measurements(pair_input)
    for pair in pairs:
        indices=[ids.index(uid) for uid in pair['members']];precision=[]
        for name,band in photo['bands'].items():
            if name=='VIS' or band.get('status')!='measured' or band.get('foreground_amplitude') is None or band['foreground_amplitude']<=0:continue
            values=[]
            for i in indices:
                flux=band['source_flux'][i];v=band['effective_covariance'][i][i]
                if flux is None or v is None or v<=0:break
                values.append(max(0.,flux)/math.sqrt(v))
            if len(values)==2:precision.append(min(values))
        pair['colour_precision']=max(precision) if precision else None
    return dict(version=VERSION,sample_id=sample_id,cohort=scene['cohort'],psf_width_px=scene['psf_width_px'],observations=scene['observations'],
        units=units,colour_pairs=pairs,geometry_pairs=scene['original_relations']['geometry_pairs'],local_observation_count=scene['original_local_observation_count'],known_limits=scene['known_limits'],
        measurement_scope='Fixed VIS morphology and foreground alternatives; native noise plus spatial sensitivity proxy. No confirmed source-part correspondence; pixels never passed to LLM.')
