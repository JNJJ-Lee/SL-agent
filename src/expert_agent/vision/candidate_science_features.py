"""Shared continuous observations for candidate ranking and scientific checks.

No identity/reference/ABC input. Flux aggregation is linear under ONE fixed
full-observation control fit, including its nominal covariance. Descriptive
light profiles neither separate physical sources nor fill observed gaps.
"""
from copy import deepcopy
import math
import numpy as np
from .grouping_learning import describe_atom, ATOM_NAMES
from .group_science_measurements import angular_support, local_shape

VERSION='candidate_science_features_20261102_v1'
EXTRA_NAMES=('positive_angle_deg','enclosing_angle_deg','positive_angle_fraction',
 'raw_peak_over_rms','raw_peak_over_mean','residual_peak_over_mean','core_positive_fraction',
 'positive_weighted_minor_major','positive_radial_width_psf','tangent_median_deg',
 'circle_center_error_psf','circle_line_gain','raw_residual_profile_corr','raw_model_profile_corr',
 'raw_harmonic_2','raw_harmonic_4','residual_harmonic_2','residual_harmonic_4',
 'raw_azimuth_variation','residual_azimuth_variation','annulus_residual_snr',
 'foreground_absolute_fraction','other_observed_annulus_fraction')


def aggregate_photometry(atomic, groups):
    ids=atomic['region_ids'];index={v:i for i,v in enumerate(ids)}
    weights=np.zeros((len(groups),len(ids)))
    for row,members in enumerate(groups.values()):
        if len(set(members))!=len(members):raise ValueError('duplicate atomic aperture in group')
        if not members or any(m not in index for m in members):raise ValueError('Known nonempty atomic apertures required')
        weights[row,[index[m] for m in members]]=1
    output={k:deepcopy(v) for k,v in atomic.items() if k not in ('bands','region_ids','aperture_hashes','aperture_pixels')}
    output.update(region_ids=list(groups),bands={},aggregation='Exact disjoint aperture sums under fixed controls, with cross-aperture covariance')
    for name,band in atomic['bands'].items():
        row={k:deepcopy(v) for k,v in band.items() if k not in ('source_flux','raw_common_aperture_flux','foreground_aperture_flux','spatial_split_shift','nominal_covariance','region_status')}
        valid_fields={}
        for field in ('source_flux','raw_common_aperture_flux','foreground_aperture_flux','spatial_split_shift'):
            values=np.array([np.nan if v is None else v for v in band[field]],float)
            valid=(weights@(~np.isfinite(values)).astype(int))==0
            totals=weights@np.nan_to_num(values,nan=0.)
            row[field]=[float(v) if ok else None for v,ok in zip(totals,valid)]
            valid_fields[field]=valid
        covariance=np.array([[np.nan if v is None else v for v in line] for line in band['nominal_covariance']],float)
        usable=valid_fields['source_flux']
        combined=weights@np.nan_to_num(covariance,nan=0.)@weights.T
        row['nominal_covariance']=[[float(combined[i,j]) if usable[i] and usable[j] else None for j in range(len(groups))] for i in range(len(groups))]
        row['region_status']=['measured_with_foreground_sensitivity' if usable[i] and valid_fields['spatial_split_shift'][i] else 'measured_split_unavailable' if usable[i] else 'unavailable_atomic_aperture' for i in range(len(groups))]
        output['bands'][name]=row
    return output


def colour_features(photo, region):
    i=photo['region_ids'].index(region);mags=[];errors=[];shifts=[];snrs=[]
    vis=photo.get('bands',{}).get('VIS')
    for name in ('NIR_Y','NIR_J','NIR_H'):
        band=photo.get('bands',{}).get(name)
        if vis is None or band is None:
            mags.append(None);errors.append(None);shifts.append(None);snrs.append(None);continue
        a,b=vis['source_flux'][i],band['source_flux'][i]
        va,vb=vis['nominal_covariance'][i][i],band['nominal_covariance'][i][i]
        if any(v is None or not math.isfinite(v) for v in (a,b,va,vb)) or a<=0 or b<=0 or va<=0 or vb<=0:
            mags.append(None);errors.append(None);shifts.append(None);snrs.append(None);continue
        factor=2.5/math.log(10)
        mags.append(-2.5*math.log10(a/b))
        errors.append(factor*math.sqrt(va/a**2+vb/b**2))
        sa,sb=vis['spatial_split_shift'][i],band['spatial_split_shift'][i]
        shifts.append(None if sa is None or sb is None else factor*(-sa/a+sb/b))
        snrs.append(min(a/math.sqrt(va),b/math.sqrt(vb)))
    return dict(magnitudes=mags,nominal_errors=errors,control_split_shifts=shifts,
                minimum_band_snrs=snrs,available_bands=sum(v is not None for v in mags),
                condition='Matched PSF, signed flux retained; magnitudes only for positive flux; native covariance beyond supplied RMS unknown.',
                same_source_confirmed=False)


def _corr(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);valid=np.isfinite(a)&np.isfinite(b)
    if valid.sum()<2 or np.std(a[valid])==0 or np.std(b[valid])==0:return None
    return float(np.corrcoef(a[valid],b[valid])[0,1])


def _harmonic(values,centers,order,resolved):
    values=np.asarray(values,float)
    if not resolved or not np.isfinite(values).all():return None
    # Remove the circular baseline; this is a profile descriptor, not four detections.
    signal=values-np.median(values);den=float(abs(values).sum())
    return float(abs(np.sum(signal*np.exp(1j*order*centers)))/den) if den>0 else 0.


def annular_profiles(mask, context):
    arrays=context['arrays'];center=np.asarray(context['center']);psf=float(context['psf'])
    yy,xx=np.indices(mask.shape)
    radius=context['_radius'] if '_radius' in context else np.hypot(xx-center[0],yy-center[1])
    theta=context['_theta'] if '_theta' in context else np.arctan2(yy-center[1],xx-center[0])%(2*np.pi)
    r=radius[mask];middle=float(np.median(r));lo,hi=np.quantile(r,[.1,.9])
    region=(radius>=max(0.,lo-psf/2))&(radius<=hi+psf/2)
    native_resolution=2*np.pi*middle/psf
    bins=max(9,int(math.ceil(native_resolution)))  # Nyquist sampling for order 4; not a science acceptance cut.
    indices=np.minimum((theta/(2*np.pi)*bins).astype(int),bins-1)
    count=np.bincount(indices[region],minlength=bins);centers=(np.arange(bins)+.5)*2*np.pi/bins
    result=dict(radius_psf=middle/psf,radial_bounds_px=[float(max(0.,lo-psf/2)),float(hi+psf/2)],
                centers_rad=centers.tolist(),pixel_counts=count.tolist(),same_exposure=True,
                physical_image_count=None,two_physical_layers_separated=False,
                includes_unselected_pixels=True,method='Native annular means at PSF angular sampling; angular pattern is not an image count.')
    values={}
    for key in ('data','model','residual'):
        sums=np.bincount(indices[region],weights=np.asarray(arrays[key])[region],minlength=bins)
        means=np.divide(sums,count,out=np.full(bins,np.nan),where=count>0)
        values[key]=means;result[key]=[float(v) if np.isfinite(v) else None for v in means]
    rms=np.asarray(arrays['rms']);noise=float(np.linalg.norm(rms[region]))
    other=context['full']&~mask&region
    extras=dict(raw_residual_profile_corr=_corr(values['data'],values['residual']),
                raw_model_profile_corr=_corr(values['data'],values['model']),
                annulus_residual_snr=float(np.asarray(arrays['residual'])[region].sum()/noise) if noise>0 else None,
                other_observed_annulus_fraction=float(other.sum()/region.sum()) if region.any() else None)
    for key,prefix in [('data','raw'),('residual','residual')]:
        for order in (2,4):extras[f'{prefix}_harmonic_{order}']=_harmonic(values[key],centers,order,native_resolution>=2*order)
        finite=values[key][np.isfinite(values[key])]
        extras[prefix+'_azimuth_variation']=float(np.std(finite)/np.mean(abs(finite))) if len(finite) and np.mean(abs(finite))>0 else None
    return result,extras


def describe_candidate(mask,context):
    if set(context)&{'reference','expert_grade','grade','label'}:raise ValueError('Reference/grade forbidden in measurements')
    mask=np.asarray(mask,bool);arrays=context['arrays'];center=np.asarray(context['center'],float);psf=float(context['psf'])
    if not mask.any() or mask.shape!=arrays['data'].shape or np.any(mask&~context['full']):raise ValueError('Exact observed candidate subset required')
    raw,model,residual,rms=[np.asarray(arrays[k],float) for k in ('data','model','residual','rms')]
    if not np.allclose(raw[mask]-model[mask],residual[mask],rtol=1e-9,atol=1e-12):raise ValueError('Subtraction source mismatch')
    basic=describe_atom(mask,arrays,center,psf)
    positive=mask&(residual>0);projection=angular_support(mask,center)
    positive_projection=angular_support(positive,center)['angular_projection_deg'] if positive.any() else 0.
    y,x=np.where(mask);xy=np.column_stack((x,y)).astype(float);weights=np.maximum(residual[mask],0)
    extras=dict(positive_angle_deg=positive_projection,enclosing_angle_deg=projection['enclosing_span_deg'],
                positive_angle_fraction=positive_projection/projection['angular_projection_deg'] if projection['angular_projection_deg'] else None,
                raw_peak_over_rms=float(np.max(raw[mask]/rms[mask])),
                raw_peak_over_mean=float(np.max(raw[mask])/np.mean(abs(raw[mask]))) if np.mean(abs(raw[mask]))>0 else None,
                residual_peak_over_mean=float(np.max(residual[mask])/np.mean(abs(residual[mask]))) if np.mean(abs(residual[mask]))>0 else None,
                core_positive_fraction=None,positive_weighted_minor_major=None,
                positive_radial_width_psf=None,tangent_median_deg=None,
                circle_center_error_psf=None,circle_line_gain=None,
                foreground_absolute_fraction=float(abs(model[mask]).sum()/abs(raw[mask]).sum()) if abs(raw[mask]).sum()>0 else None)
    if weights.sum()>0:
        peak=xy[int(np.argmax(residual[mask]))]
        extras['core_positive_fraction']=float(weights[np.linalg.norm(xy-peak,axis=1)<=psf].sum()/weights.sum())
        mean=np.average(xy,axis=0,weights=weights);delta=xy-mean
        eig=np.linalg.eigvalsh((delta*weights[:,None]).T@delta/weights.sum())
        extras['positive_weighted_minor_major']=float(math.sqrt(max(0.,eig[0])/eig[-1])) if eig[-1]>0 else None
        radii=np.linalg.norm(xy[weights>0]-center,axis=1)
        extras['positive_radial_width_psf']=float(np.ptp(np.quantile(radii,[.1,.9]))/psf)
        extras['tangent_median_deg']=local_shape(positive,center,psf)['local_tangent_angle_median_deg']
    q=xy-xy.mean(axis=0);fit,_,rank,_=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),np.sum(q*q,axis=1),rcond=None)
    radius2=float(fit[2]+fit[:2]@fit[:2])
    if rank==3 and radius2>0:
        radius=math.sqrt(radius2);circle_mse=float(np.mean((np.linalg.norm(q-fit[:2],axis=1)-radius)**2))
        eig=np.linalg.eigvalsh(q.T@q/len(q));line_mse=float(max(0.,eig[0]));total=circle_mse+line_mse
        extras['circle_center_error_psf']=float(np.linalg.norm(xy.mean(axis=0)+fit[:2]-center)/psf)
        extras['circle_line_gain']=(line_mse-circle_mse)/total if total>0 else None
    profiles,more=annular_profiles(mask,context);extras.update(more)
    assert set(extras)==set(EXTRA_NAMES)
    return dict(version=VERSION,base_features=basic.tolist(),extra=extras,
                features=basic.tolist()+[extras[k] for k in EXTRA_NAMES],profiles=profiles,
                physical_source_confirmed=False,photometry=None,
                footprint_pixels=int(mask.sum()),width_is_intrinsic=False,
                limitations='Mask-conditioned shapes and mixed annular light; profile peaks/widths do not certify independent images or resolve foreground/source identity.')


FEATURE_NAMES=tuple(ATOM_NAMES)+EXTRA_NAMES

COLOUR_NAMES=tuple(f'{band}_{kind}' for kind in ('mag','nominal_error','control_shift','minimum_snr')
                   for band in ('VIS_Y','VIS_J','VIS_H'))+('colour_available_bands',)
CANDIDATE_FEATURE_NAMES=FEATURE_NAMES+COLOUR_NAMES
PAIR_COLOUR_NAMES=('colour_available_pairs','mean_colour_difference_mag','maximum_colour_difference_mag',
                   'maximum_nominal_colour_pull','maximum_control_split_difference_mag')


def colour_vector(value):
    return [v for key in ('magnitudes','nominal_errors','control_split_shifts','minimum_band_snrs') for v in value[key]]+[value['available_bands']]


def pair_colour_features(atomic, first, second):
    """Exact nominal covariance for group colour differences, not source identity."""
    ids=atomic['region_ids'];w1=np.array([float(i in first) for i in ids]);w2=np.array([float(i in second) for i in ids])
    if w1.sum()!=len(set(first)) or w2.sum()!=len(set(second)):raise ValueError('Unknown atomic aperture')
    deltas=[];pulls=[];shifts=[];factor=2.5/math.log(10)
    for name in ('NIR_Y','NIR_J','NIR_H'):
        if any(b not in atomic.get('bands',{}) for b in ('VIS',name)):continue
        total_difference=0.;variance=0.;split_difference=0.;valid=True;split_valid=True
        for band,sign in [('VIS',-1.),(name,1.)]:
            row=atomic['bands'][band]
            flux=np.array([np.nan if v is None else v for v in row['source_flux']])
            relevant=(w1+w2)>0
            if not np.isfinite(flux[relevant]).all():valid=False;break
            flux=np.nan_to_num(flux,nan=0.);a=float(w1@flux);b=float(w2@flux)
            if a<=0 or b<=0:valid=False;break
            total_difference+=sign*factor*math.log(a/b)
            gradient=sign*factor*(w1/a-w2/b)
            covariance=np.array([[np.nan if v is None else v for v in line] for line in row['nominal_covariance']])
            if not np.isfinite(covariance[np.ix_(relevant,relevant)]).all():valid=False;break
            variance+=float(gradient@np.nan_to_num(covariance,nan=0.)@gradient)
            shift=np.array([np.nan if v is None else v for v in row['spatial_split_shift']])
            if np.isfinite(shift[relevant]).all():split_difference+=float(gradient@np.nan_to_num(shift,nan=0.))
            else:split_valid=False
        if valid:
            deltas.append(abs(total_difference))
            if variance>0:pulls.append(abs(total_difference)/math.sqrt(variance))
            if split_valid:shifts.append(abs(split_difference))
    return [len(deltas),float(np.mean(deltas)) if deltas else None,max(deltas) if deltas else None,
            max(pulls) if pulls else None,max(shifts) if shifts else None]
