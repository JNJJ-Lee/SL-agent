"""Read-only, PSF-forward predictive morphology comparisons on frozen data.

These are restricted explanatory models, not a mass reconstruction, new
segmentation, or a proof of lens origin. Negative/check pixels remain in loss.
"""
import hashlib
import math
import numpy as np
from scipy.signal import fftconvolve

VERSION='candidate_predictive_morphology_v2_full_context_SIS'


def source_reliability(band,index):
    flux=band['source_flux'][index];variance=band['nominal_covariance'][index][index]
    shift=band['spatial_split_shift'][index]
    if flux is None or variance is None or shift is None or variance<=0:
        return dict(status='unknown',conditional_snr=None)
    return dict(status='measured',conditional_snr=float(flux/math.sqrt(variance+shift*shift)),
        flux=float(flux),nominal_variance=float(variance),foreground_split_shift=float(shift),
        scope='Fixed common-PSF aperture and foreground-shape assumption, not confirmed isolated source.')


def simple_lens_geometry(positions,psf_width):
    xy=np.asarray(positions,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all() or psf_width<=0:
        return dict(status='unavailable',physical_same_source_confirmed=False)
    radius=np.linalg.norm(xy,axis=1)
    if np.any(radius<=0):return dict(status='unavailable',physical_same_source_confirmed=False)
    unit=xy/radius[:,None];xc=xy-xy.mean(axis=0);uc=unit-unit.mean(axis=0)
    denominator=float(np.sum(uc*uc))
    if denominator<=np.finfo(float).eps:return dict(status='underdetermined',physical_same_source_confirmed=False)
    b=float(np.sum(xc*uc)/denominator)
    if b<=0:return dict(status='outside_positive_mass_SIS_family',physical_same_source_confirmed=False)
    beta=xy-b*unit;mean=beta.mean(axis=0)
    return dict(status='measured',einstein_radius_px=b,source_position_xy=mean.tolist(),
        source_plane_scatter_psf=float(np.sqrt(np.mean(np.sum((beta-mean)**2,axis=1)))/psf_width),
        radius_ratio=float(radius.max()/radius.min()),physical_same_source_confirmed=False,
        scope='SIS point-centroid hypothesis with fixed light reference; unequal radii allowed; failure does not veto general lenses.')


def comparison_context(model,psf,center):
    model=np.asarray(model,float);psf=np.asarray(psf,float)
    if psf.ndim!=2 or any(s%2==0 for s in psf.shape) or not np.isfinite(psf).all() or psf.sum()<=0:raise ValueError('Finite odd positive PSF required')
    if abs(psf[psf<0].sum())/max(float(abs(psf).sum()),np.finfo(float).tiny)>1e-5:raise ValueError('Substantial negative PSF')
    psf=np.maximum(psf,0);psf=psf/psf.sum();py,px=np.indices(psf.shape)
    mx=float(np.sum(px*psf));my=float(np.sum(py*psf))
    psf_cov=np.array([[np.sum((px-mx)**2*psf),np.sum((px-mx)*(py-my)*psf)],
        [np.sum((px-mx)*(py-my)*psf),np.sum((py-my)**2*psf)]])
    psf_variance=float(np.trace(psf_cov)/2)
    fwhm=2.35482*math.sqrt(max(psf_variance,1/12))
    yy,xx=np.indices(model.shape);dx=xx-center[0];dy=yy-center[1]
    gy,gx=np.gradient(model);gyy,_=np.gradient(gy);_,gxx=np.gradient(gx)
    modes=np.stack([np.ones(model.shape),model,gx*fwhm,gy*fwhm,(gxx+gyy)*fwhm*fwhm],axis=-1)
    return dict(psf=psf,psf_cov=psf_cov,psf_variance=psf_variance,psf_width=fwhm,
        xx=xx,yy=yy,dx=dx,dy=dy,radius=np.hypot(dx,dy),angle=np.arctan2(dy,dx),modes=modes,
        psf_support_radius=float(np.hypot((psf.shape[0]-1)/2,(psf.shape[1]-1)/2)))


def _templates(residual,train_source,context,slices):
    y,x=np.where(train_source);weights=np.maximum(residual[train_source],0)
    if len(weights)<3 or weights.sum()<=0:return None
    weights=weights/weights.sum();xy=np.column_stack((x,y));mean=np.sum(xy*weights[:,None],axis=0)
    delta=xy-mean;cov=(delta*weights[:,None]).T@delta-context['psf_cov']
    eigen,vectors=np.linalg.eigh(cov);cov=(vectors*np.maximum(eigen,1/12))@vectors.T
    gx=context['xx'][slices];gy=context['yy'][slices];delta_grid=np.stack((gx-mean[0],gy-mean[1]),axis=-1)
    line=np.exp(-.5*np.einsum('...i,ij,...j->...',delta_grid,np.linalg.inv(cov),delta_grid))
    radii=context['radius'][train_source];angles=context['angle'][train_source]
    r0=float(np.sum(weights*radii));angle0=math.atan2(float(np.sum(weights*np.sin(angles))),float(np.sum(weights*np.cos(angles))))
    angle_delta=np.angle(np.exp(1j*(angles-angle0)));angular_variance=float(np.sum(weights*angle_delta**2))
    radial_variance=max(float(np.sum(weights*(radii-r0)**2))-context['psf_variance'],1/12)
    angular_variance=max(angular_variance-context['psf_variance']/max(r0*r0,1/12),(1/12)/max(r0*r0,1/12))
    rr=context['radius'][slices];aa=np.angle(np.exp(1j*(context['angle'][slices]-angle0)))
    ring=np.exp(-.5*(rr-r0)**2/radial_variance)
    arc=ring*np.exp(-.5*aa*aa/angular_variance)
    point=np.zeros(line.shape)
    floor_x=int(math.floor(mean[0]));floor_y=int(math.floor(mean[1]));fx=mean[0]-floor_x;fy=mean[1]-floor_y
    for ox,oy,w in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
        local_x=floor_x+ox-slices[1].start;local_y=floor_y+oy-slices[0].start
        if 0<=local_x<point.shape[1] and 0<=local_y<point.shape[0]:point[local_y,local_x]+=w
    # Circular Gaussian source through a SIS. Tangential/radial width ratio
    # supplies a data-derived initial mass scale, not an imported grade cut.
    elongation=r0*math.sqrt(angular_variance/radial_variance)
    einstein=max(0.,r0*(1-1/max(elongation,np.finfo(float).eps)))
    dx=context['dx'][slices];dy=context['dy'][slices];safe=np.where(rr>0,rr,1.)
    bx=dx-einstein*dx/safe;by=dy-einstein*dy/safe
    source_x=(r0-einstein)*math.cos(angle0);source_y=(r0-einstein)*math.sin(angle0)
    sis=np.exp(-.5*((bx-source_x)**2+(by-source_y)**2)/radial_variance)
    if einstein>0:sis=np.where(rr>0,sis,0.)
    return {name:fftconvolve(value,context['psf'],mode='same') for name,value in dict(arc=arc,line=line,ring=ring,point=point,sis=sis).items()}


def _fit_context(train,check,response,error,modes):
    design=modes[train]/error[train,None];target=response[train]/error[train]
    scale=np.sqrt(np.mean(design*design,axis=0));scale[scale<=np.finfo(float).eps]=1.
    design=design/scale;full=modes/scale
    # SVD residualisation keeps unrestricted nuisance coefficients and one
    # nonnegative source amplitude, without an arbitrary regularisation cut.
    pinv=np.linalg.pinv(design)
    return dict(design=design,target=target,pinv=pinv,full=full,coef=pinv@target)


def _predict(train,check,response,error,modes,template,prepared=None):
    prepared=_fit_context(train,check,response,error,modes) if prepared is None else prepared
    design=prepared['design'];target=prepared['target'];pinv=prepared['pinv'];full=prepared['full'];coef=prepared['coef'].copy()
    if template is not None:
        t=template[train]/error[train];projection=pinv@t;orthogonal=t-design@projection
        norm=float(orthogonal@orthogonal)
        amplitude=max(0.,float(orthogonal@target/norm)) if norm>np.finfo(float).eps else 0.
        coef=coef-amplitude*projection
    else:amplitude=0.
    prediction=full[check]@coef
    if template is not None:prediction=prediction+amplitude*template[check]
    return float(np.sum(((response[check]-prediction)/error[check])**2)),amplitude


def compare_frozen_candidate(raw,rms,model,residual,psf,mask,center_xy,other_support,*,context=None,keep_pixel_ids=True):
    arrays=[np.asarray(x) for x in (raw,rms,model,residual,mask,other_support)];shape=arrays[0].shape
    if len(shape)!=2 or any(a.shape!=shape for a in arrays):raise ValueError('Matching fixed scientific planes required')
    mask=np.asarray(mask,bool);other_support=np.asarray(other_support,bool)&~mask
    if not mask.any():return dict(status='unavailable',reason='empty_aperture',physical_lens_confirmed=False)
    context=comparison_context(model,psf,center_xy) if context is None else context
    radius=context['radius'];margin=context['psf_support_radius'];radii=radius[mask]
    hi=float(radii.max()+margin)
    # Keep all inner/counter-image/context pixels. An unassigned observation
    # is not an independently established foreground object to mask away.
    roi=radius<=hi
    roi|=mask
    valid=np.isfinite(residual)&np.isfinite(rms)&(rms>0)&(rms<np.median(rms)*1e6)
    roi&=valid
    ys,xs=np.where(roi)
    if len(ys)<=context['modes'].shape[-1]:return dict(status='unavailable',reason='too_few_valid_model_operands',physical_lens_confirmed=False)
    # Include the exact PSF footprint around the test annulus before cropping.
    pad=int(math.ceil(margin));sy=slice(max(0,int(ys.min())-pad),min(shape[0],int(ys.max())+pad+1));sx=slice(max(0,int(xs.min())-pad),min(shape[1],int(xs.max())+pad+1));slices=(sy,sx)
    tile=max(1,int(math.ceil(context['psf_width'])))
    fold_map=(context['xx']//tile+context['yy']//tile)%3
    response=np.asarray(residual[slices],float);error=np.asarray(rms[slices],float);modes=context['modes'][slices]
    losses={name:0. for name in ('foreground','arc','line','ring','point','sis')};folds=[];amplitudes=[]
    model_amplitudes={name:[] for name in ('arc','line','ring','point','sis')}
    for fold in range(3):
        train=roi&(fold_map!=fold);check=roi&(fold_map==fold);source=mask&train
        if int(train.sum())<=modes.shape[-1] or not check.any():return dict(status='unavailable',reason='insufficient_spatial_training_or_check',physical_lens_confirmed=False)
        templates=_templates(residual,source,context,slices)
        if templates is None:return dict(status='unavailable',reason='too_few_training_source_operands',physical_lens_confirmed=False)
        train_crop=train[slices];check_crop=check[slices]
        prepared=_fit_context(train_crop,check_crop,response,error,modes)
        value,_=_predict(train_crop,check_crop,response,error,modes,None,prepared);losses['foreground']+=value
        for name,template in templates.items():
            value,amplitude=_predict(train_crop,check_crop,response,error,modes,template,prepared);losses[name]+=value
            model_amplitudes[name].append(amplitude)
            if name=='arc':amplitudes.append(amplitude)
        ti=np.flatnonzero(train);ci=np.flatnonzero(check)
        record=dict(fold=fold,training_count=len(ti),check_count=len(ci),source_training_count=int(source.sum()),
            training_sha256=hashlib.sha256(ti.tobytes()).hexdigest(),check_sha256=hashlib.sha256(ci.tobytes()).hexdigest(),
            train_check_overlap=0)
        if keep_pixel_ids:record.update(training_pixels=ti.tolist(),check_pixels=ci.tolist())
        folds.append(record)
    count=int(roi.sum());normal=math.sqrt(2*count)
    return dict(version=VERSION,status='measured',roi_pixels=count,source_pixels=int(mask.sum()),
        psf_width_px=context['psf_width'],spatial_tile_px=tile,folds=folds,held_pixel_losses=losses,
        arc_over_line_predictive_gain=(losses['line']-losses['arc'])/normal,
        arc_over_ring_predictive_gain=(losses['ring']-losses['arc'])/normal,
        arc_over_foreground_predictive_gain=(losses['foreground']-losses['arc'])/normal,
        extended_over_point_predictive_gain=(losses['point']-min(losses['line'],losses['arc'],losses['sis']))/normal,
        ring_over_line_predictive_gain=(losses['line']-losses['ring'])/normal,
        best_source_over_foreground_gain=(losses['foreground']-min(losses[n] for n in ('arc','line','ring','point','sis')))/normal,
        sis_over_ordinary_predictive_gain=(min(losses[n] for n in ('foreground','line','ring','point'))-losses['sis'])/normal,
        retained_other_observation_pixels=int(np.count_nonzero(roi&other_support)),
        arc_amplitudes=amplitudes,model_amplitudes=model_amplitudes,physical_lens_confirmed=False,
        scope='Same valid native full-context pixels including possible counter-images, fitted foreground derivative nuisance, training-only shape/amplitude, PSF-forward arc and restricted SIS source templates. Loss differences are not calibrated probabilities or lens confirmation.')
