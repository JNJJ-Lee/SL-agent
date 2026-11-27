"""Experimental local transverse segments, not physical image identities.

Hessian direction is estimated in residual/RMS; widths and contrasts are
measured on native residual flux with shared-native-pixel noise weights.
The initial rejected bandpass variant is retained for diagnostic replay.
No source model, ellipse or hand annotation is used. Nominal noise excludes
foreground uncertainty and native pixel covariance.
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from scipy import ndimage as ndi
from .numeric_scene_measurements import _validate, aperture_probe
from .relative_structure_boundaries import unmerged_peak_basins, CONNECTIVITY
from .local_observation_measurements import covering_points

V1_PARAMETERS=dict(fine_sigma_psf=.5,background_sigma_psf=1.5,seed_coordinate=2.5,
                local_fraction=.45,minimum_area_psf2=.35)
PARAMETERS=dict(orientation_sigma_psf=.5,normal_extent_psf=2.,tangent_extent_psf=.75,
    tangent_sigma_psf=.4,normal_samples=17,tangent_samples=7,
    high_nominal_coordinate=3.,low_nominal_coordinate=1.5,half_height_fraction=.5,
    maximum_width_psf=2.,minimum_area_psf2=.35,
    longitudinal_saddle_fraction=.65,connection_margin_psf=.25)


def contrast_kernel(psf_fwhm):
    fine=max(.5,V1_PARAMETERS['fine_sigma_psf']*psf_fwhm/2.355)
    wide=max(1.5*fine,V1_PARAMETERS['background_sigma_psf']*psf_fwhm/2.355)
    radius=int(np.ceil(4*wide));v=np.arange(-radius,radius+1)
    yy,xx=np.meshgrid(v,v,indexing='ij')
    a=np.exp(-(xx*xx+yy*yy)/(2*fine*fine));a/=a.sum()
    b=np.exp(-(xx*xx+yy*yy)/(2*wide*wide));b/=b.sum()
    kernel=a-b
    return kernel/np.sqrt(np.square(kernel).sum()),radius


def local_band_trial_v1(raw,rms,model,residual,pool,body,psf_fwhm):
    raw,rms,model,residual=_validate(raw,rms,model,residual,psf_fwhm)
    for mask in (pool,body):
        if np.shape(mask)!=raw.shape or not np.isin(mask,(0,1)).all():
            raise ValueError('Matching binary pool and body required')
    pool=np.asarray(pool,bool);body=np.asarray(body,bool)
    if np.any(body&~pool):raise ValueError('Body outside pool')
    kernel,radius=contrast_kernel(psf_fwhm)
    # A finite interior excludes reflected edge extrema. Unsupported edges
    # remain explicitly uncertain, not negative evidence.
    valid=np.zeros_like(pool)
    if 2*radius<min(pool.shape):valid[radius:-radius,radius:-radius]=True
    field=ndi.convolve(residual/rms,kernel,mode='reflect')
    eligible=pool&valid
    basins,seeds=unmerged_peak_basins(field,eligible,psf_fwhm)
    labels=np.zeros(pool.shape,np.int32);segments=[]
    for bid,(peak,y,x) in enumerate(seeds,1):
        if peak<V1_PARAMETERS['seed_coordinate']:continue
        mask=(basins==bid)&(field>V1_PARAMETERS['local_fraction']*peak)
        components,n=ndi.label(mask,CONNECTIVITY)
        # Only the connected piece containing the actual measured peak.
        mask=components==components[y,x]
        if mask.sum()<max(1,V1_PARAMETERS['minimum_area_psf2']*psf_fwhm**2):continue
        label=len(segments)+1;labels[mask]=label
        yy,xx=np.where(mask)
        probe=aperture_probe(raw,rms,model,residual,[x,y],psf_fwhm,pool)
        segments.append(dict(id=f'S{label:02d}',label=label,pixels=int(mask.sum()),seed_xy=[x,y],
            peak_local_contrast_coordinate=peak,boundary_coordinate=V1_PARAMETERS['local_fraction']*peak,
            centroid_xy=[float(xx.mean()),float(yy.mean())],bbox_xyxy=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
            original_body_pixels=int((body&mask).sum()),aperture=probe,
            physical_identity='unresolved',physical_connection='unresolved',joint_shape_is_ring_evidence=False))
    relations=[]
    for segment in segments:
        label=segment['label'];near=ndi.binary_dilation(labels==label,structure=CONNECTIVITY)
        for other in np.unique(labels[near]):
            if other>label:
                relations.append(dict(a=segment['id'],b=f'S{int(other):02d}',kind='spatial_contact',physical_connection='unresolved'))
    uncertain=pool&(labels==0)
    np.testing.assert_array_equal((labels>0).astype(int)+uncertain,pool.astype(int))
    return dict(schema='local_band_contrast_trial_v1',parameters=dict(V1_PARAMETERS),segments=segments,relations=relations,
        physical_image_count=None,formal_models_changed=False,background_is_foreground_model=False,
        limits=['Exploratory local contrast, not calibrated source SNR or physical arc identity.',
            'No uncertainty from correlated native pixels or foreground fits is calibrated.',
            'Candidate basins remain separate; contacts do not merge physical images.',
            'Nominal zero-sum filter can reshape broad sources; unselected pool remains uncertain.',
            'This first controlled variant is isotropic; directional profile/ridge measurement remains to be tested.'],
        arrays=dict(signal_labels=labels,uncertain_mask=uncertain.astype(np.uint8),contrast_coordinate=field,
                    valid_interior=valid.astype(np.uint8)))


def _profile_operator(coords,along_weights,shape):
    """Native interpolation operator: overlapping samples share native pixels."""
    x,y=coords[...,0],coords[...,1];ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
    fx=x-ix;fy=y-iy
    weights=[(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy]
    ids=[iy*shape[1]+ix,iy*shape[1]+ix+1,(iy+1)*shape[1]+ix,(iy+1)*shape[1]+ix+1]
    unique=np.unique(np.concatenate([v.ravel() for v in ids]))
    operator=np.zeros((coords.shape[0],len(unique)))
    for weight,index in zip(weights,ids):
        for j in range(coords.shape[1]):
            np.add.at(operator,(np.arange(coords.shape[0]),np.searchsorted(unique,index[:,j])),weight[:,j]*along_weights[j])
    return unique,operator


def _longitudinal_connections(labels,score,segments,raw,rms,model,residual,pool,psf):
    peaks={s['label']:s['peak_local_contrast_coordinate'] for s in segments}
    contacts={};height,width=labels.shape
    for y,x in zip(*np.where(labels)):
        for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
            ny,nx=y+dy,x+dx
            if not (0<=ny<height and 0<=nx<width):continue
            a,b=int(labels[y,x]),int(labels[ny,nx])
            if not a or not b or a==b:continue
            a,b=sorted((a,b));item=contacts.setdefault((a,b),dict(saddle=-np.inf,points=[]))
            value=float(min(score[y,x],score[ny,nx]));item['points'].extend([(int(y),int(x)),(int(ny),int(nx))])
            if value>item['saddle']:item.update(saddle=value,xy=[int(x),int(y)])
    seam=np.zeros(labels.shape,bool);relations=[];unknown=[];masks={}
    radius=max(0,int(np.ceil(PARAMETERS['connection_margin_psf']*psf)))
    yy,xx=np.ogrid[-radius:radius+1,-radius:radius+1];disk=xx*xx+yy*yy<=radius*radius
    for (a,b),item in sorted(contacts.items()):
        ratio=item['saddle']/min(peaks[a],peaks[b]);weak=ratio<PARAMETERS['longitudinal_saddle_fraction']
        relation=dict(a=f'S{a:02d}',b=f'S{b:02d}',kind='local_longitudinal_saddle',
            saddle_coordinate=item['saddle'],saddle_to_lower_peak=ratio,
            observed_relative_dip=weak,physical_connection='unresolved')
        relations.append(relation)
        if weak:
            m=np.zeros(labels.shape,bool)
            for y,x in item['points']:m[y,x]=True
            m=ndi.binary_dilation(m,structure=disk)&((labels==a)|(labels==b));seam|=m
            points=covering_points(m,[item['xy']],psf);samples=[]
            for xy in points:
                samples.append(dict(xy=xy,aperture=aperture_probe(raw,rms,model,residual,xy,psf,pool)))
            py,px=np.where(m);positions=np.array(points);distance=np.min((px[:,None]-positions[:,0])**2+(py[:,None]-positions[:,1])**2,axis=1)
            success=np.array([s['xy'] for s in samples if s['aperture']['status']=='measured'])
            uncovered_measured=int(m.sum())
            if len(success):uncovered_measured=int(np.sum(np.min((px[:,None]-success[:,0])**2+(py[:,None]-success[:,1])**2,axis=1)>(.75*psf)**2+1e-12))
            key=f'connection_C{len(unknown)+1:02d}';masks[key]=m.astype(np.uint8)
            unknown.append(dict(id=f'C{len(unknown)+1:02d}',**relation,pixels=int(m.sum()),xy=item['xy'],mask_key=key,
                aperture_scope='one_saddle_representative_only',aperture=aperture_probe(raw,rms,model,residual,item['xy'],psf,pool),
                local_samples=samples,coverage=dict(radius_px=.75*psf,uncovered_pixels=int(np.sum(distance>(.75*psf)**2+1e-12)),
                    uncovered_by_successful_apertures_pixels=uncovered_measured),
                physical_break_established=False,retained_for_backend=True))
    return seam,relations,unknown,masks


def _finalize_segments(segments,labels,body,width):
    result=[]
    for before in segments:
        s=deepcopy(before)
        candidate={k:s.pop(k) for k in ('pixels','centroid_xy','bbox_xyxy','original_body_pixels',
                   'observed_width_median_px','peak_local_contrast_coordinate','local_transverse_profile','aperture')}
        candidate['scope']='before_connection_test';s['candidate_measurements']=candidate
        m=labels==s['label'];s['pixels']=int(m.sum());s['original_body_pixels']=int((body&m).sum())
        s['measurement_seed_scope']='candidate_before_connection_test'
        s['measurement_seed_is_in_main_mask']=bool(m[s['seed_xy'][1],s['seed_xy'][0]])
        s['empty_after_connection_test']=not bool(m.any())
        s['centroid_xy']=None;s['bbox_xyxy']=None;s['observed_width_median_px']=None
        if m.any():
            yy,xx=np.where(m);s['centroid_xy']=[float(xx.mean()),float(yy.mean())]
            s['bbox_xyxy']=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
            s['observed_width_median_px']=float(np.median(width[m]))
        result.append(s)
    return result


def local_strand_trial(raw,rms,model,residual,pool,body,psf_fwhm):
    """Select local half-height ribbons, preserving all remaining pool as unknown.

    Orientation, local peak and thresholds are estimated on the same noisy
    exposure. The native-pixel propagation below is conditional on those
    choices, not a calibrated source significance or independent confirmation.
    """
    raw,rms,model,residual=_validate(raw,rms,model,residual,psf_fwhm)
    for m in (pool,body):
        if np.shape(m)!=raw.shape or not np.isin(m,(0,1)).all():raise ValueError('Matching binary pool and body required')
    pool=np.asarray(pool,bool);body=np.asarray(body,bool)
    if np.any(body&~pool):raise ValueError('Body outside pool')
    field=residual/rms;sigma=max(.5,PARAMETERS['orientation_sigma_psf']*psf_fwhm/2.355)
    hxx=ndi.gaussian_filter(field,sigma,order=(0,2));hyy=ndi.gaussian_filter(field,sigma,order=(2,0));hxy=ndi.gaussian_filter(field,sigma,order=(1,1))
    offsets=np.linspace(-PARAMETERS['normal_extent_psf'],PARAMETERS['normal_extent_psf'],PARAMETERS['normal_samples'])*psf_fwhm
    along=np.linspace(-PARAMETERS['tangent_extent_psf'],PARAMETERS['tangent_extent_psf'],PARAMETERS['tangent_samples'])*psf_fwhm
    aw=np.exp(-.5*(along/(PARAMETERS['tangent_sigma_psf']*psf_fwhm))**2);aw/=aw.sum()
    design=np.stack([offsets,np.ones_like(offsets)],axis=1);ends=np.r_[0,1,len(offsets)-2,len(offsets)-1]
    pinv=np.linalg.pinv(design[ends]);central=np.flatnonzero(abs(offsets)<=.5*psf_fwhm+1e-10)
    middle=len(offsets)//2;score=np.zeros(pool.shape);width=np.full(pool.shape,np.nan);accepted=np.zeros(pool.shape,bool)
    valid=np.zeros(pool.shape,bool);measurements={};flat=residual.ravel();native_rms=rms.ravel()
    for y,x in zip(*np.where(pool)):
        eigen,vectors=np.linalg.eigh([[hxx[y,x],hxy[y,x]],[hxy[y,x],hyy[y,x]]])
        if eigen[0]>=0:continue
        normal=vectors[:,0];tangent=np.array([-normal[1],normal[0]])
        coords=np.array([x,y])+offsets[:,None,None]*normal+along[None,:,None]*tangent
        if (coords[...,0]<0).any() or (coords[...,1]<0).any() or (coords[...,0]>=raw.shape[1]-1).any() or (coords[...,1]>=raw.shape[0]-1).any():continue
        valid[y,x]=True
        ids,operator=_profile_operator(coords,aw,raw.shape)
        profile=operator@flat[ids];slope,intercept=pinv@profile[ends];corrected=profile-design@np.array([slope,intercept])
        peak=int(central[np.argmax(corrected[central])]);height=float(corrected[peak])
        effective=np.zeros(len(offsets));effective[peak]=1.;effective[ends]-=design[peak]@pinv
        native=effective@operator;noise=float(np.linalg.norm(native*native_rms[ids]));snr=height/noise if noise>0 else 0.
        score[y,x]=snr
        if height<=0 or corrected[peak]<max(corrected[peak-1],corrected[peak+1]):continue
        half=PARAMETERS['half_height_fraction']*height;left=peak;right=peak
        while left>0 and corrected[left]>half:left-=1
        while right<len(offsets)-1 and corrected[right]>half:right+=1
        if corrected[left]>half or corrected[right]>half:continue
        lo=float(np.interp(half,[corrected[left],corrected[left+1]],[offsets[left],offsets[left+1]]))
        hi=float(np.interp(half,[corrected[right],corrected[right-1]],[offsets[right],offsets[right-1]]))
        width[y,x]=hi-lo
        if not (lo<=0<=hi and 0<hi-lo<=PARAMETERS['maximum_width_psf']*psf_fwhm):continue
        if snr<PARAMETERS['low_nominal_coordinate']:continue
        accepted[y,x]=True
        measurements[(int(y),int(x))]=dict(normal_xy=normal.tolist(),tangent_xy=tangent.tolist(),
            measurement_plane='native_residual',height_and_noise_units='native_input_flux_per_pixel',
            orientation_plane='residual_over_rms',
            peak_offset_px=float(offsets[peak]),half_height_bounds_px=[lo,hi],observed_width_px=hi-lo,
            residual_peak_above_endpoint_baseline=height,conditional_diagonal_noise=noise,
            conditional_nominal_coordinate=snr,orientation_estimated_from_same_data=True,
            source_only_profile=False,intrinsic_width=False,selection_significance_calibrated=False)
    components,n=ndi.label(accepted,CONNECTIVITY);retained=np.zeros_like(pool)
    for c in range(1,n+1):
        m=components==c
        if m.sum()>=PARAMETERS['minimum_area_psf2']*psf_fwhm**2 and np.max(score[m])>=PARAMETERS['high_nominal_coordinate']:
            retained|=m
    basins,seeds=unmerged_peak_basins(score,retained,psf_fwhm)
    labels=np.zeros(pool.shape,np.int32);segments=[]
    for bid,(_,y,x) in enumerate(seeds,1):
        pieces,n=ndi.label(basins==bid,CONNECTIVITY)
        for piece in range(1,n+1):
            m=pieces==piece;yy,xx=np.where(m);i=int(np.argmax(score[m]));sy,sx=int(yy[i]),int(xx[i]);label=len(segments)+1;labels[m]=label
            segments.append(dict(id=f'S{label:02d}',label=label,pixels=int(m.sum()),seed_xy=[sx,sy],
                centroid_xy=[float(xx.mean()),float(yy.mean())],bbox_xyxy=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                original_body_pixels=int((body&m).sum()),peak_local_contrast_coordinate=float(score[sy,sx]),
                local_transverse_profile=measurements[(sy,sx)],
                observed_width_median_px=float(np.median(width[m])),
                aperture=aperture_probe(raw,rms,model,residual,[sx,sy],psf_fwhm,pool),
                physical_identity='unresolved',physical_connection='unresolved',joint_shape_is_ring_evidence=False))
    candidate_labels=labels.copy()
    seam,relations,unknown,connection_masks=_longitudinal_connections(labels,score,segments,raw,rms,model,residual,pool,psf_fwhm)
    labels[seam]=0
    segments=_finalize_segments(segments,labels,body,width)
    uncertain=pool&(labels==0)
    np.testing.assert_array_equal((labels>0).astype(int)+uncertain,pool.astype(int))
    return dict(schema='local_transverse_profile_trial_v4',parameters=dict(PARAMETERS),segments=segments,relations=relations,
        uncertain_connections=unknown,connection_uncertainty_does_not_prove_physical_break=True,
        physical_image_count=None,formal_models_changed=False,background_is_foreground_model=False,
        limits=['Local half-height ribbons are observational support, not physical images or arcs.',
            'Local endpoint baseline can contain source/foreground; observed width is not intrinsic width.',
            'Thresholds and orientation/peak choices are uncalibrated under selection and correlated noise.',
            'Relative longitudinal valleys remain measured as uncertain connections, not deleted or proven breaks.',
            'No longitudinal merge; adjacency is an unresolved relation, not ring evidence.',
            'No source outside the original pool is recovered. All other pool pixels remain uncertain.'],
        arrays=dict(signal_labels=labels,uncertain_mask=uncertain.astype(np.uint8),contrast_coordinate=score,
                    candidate_footprint_labels=candidate_labels,connection_mask=seam.astype(np.uint8),
                    valid_interior=valid.astype(np.uint8),observed_width_px=width,**connection_masks))
