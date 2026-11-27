"""Compare morphology-only trimming with nominal weak-signal trimming.

Curves are hypotheses, including when trained on other supports. Every removed
pixel is retained in a separate mask. This module never edits the input masks.
"""
import numpy as np
from scipy import ndimage as ndi
from experiments.hybrid_line_b.joint_arc.geometry import investigate


def _coherent(plane,rms,valid,psf):
    sigma=max(.6,psf/2.355);radius=int(np.ceil(3*sigma))
    x=np.arange(-radius,radius+1);k=np.exp(-.5*(x/sigma)**2);kernel=np.outer(k,k);kernel/=kernel.sum()
    numerator=ndi.convolve(np.where(valid,plane,0.),kernel,mode='constant',cval=0.)
    noise=np.sqrt(ndi.convolve(np.where(valid,rms*rms,0.),kernel*kernel,mode='constant',cval=0.))
    return np.divide(numerator,noise,out=np.zeros(plane.shape),where=noise>0)


def analyse(arrays,target,compact,references,point,psf,*,background=None):
    target=np.asarray(target,bool);compact=np.asarray(compact,bool);refs=np.asarray(references,bool)
    if target.ndim!=2 or compact.shape!=target.shape or refs.shape!=target.shape:raise ValueError('Native shape mismatch')
    point=np.asarray(point,float)
    if point.shape!=(2,) or not np.isfinite(point).all() or not np.isfinite(psf) or psf<=0:raise ValueError('Finite point and positive PSF required')
    if not target.any() or not compact.any() or (compact&~target).any() or (refs&target).any():raise ValueError('Disjoint references and compact subset required')
    for key in ('data','residual','rms'):
        if np.asarray(arrays[key]).shape!=target.shape:raise ValueError('Plane shape mismatch')
    valid=np.isfinite(arrays['data'])&np.isfinite(arrays['residual'])&np.isfinite(arrays['rms'])&(arrays['rms']>0)
    if not valid[target|refs].all():raise ValueError('Invalid support pixels')
    yy,xx=np.indices(target.shape);radius=np.hypot(xx-point[0],yy-point[1])
    external=investigate(target,refs,point,arrays,psf)
    result=dict(status='insufficient_reference',candidates=[],geometry_external=external['geometry'],contamination_confirmed=False,
        limitation='Nominal diagonal-noise statistics; PSF-scale tests correlated; raw/residual same exposure. Curves and local background are conditional hypotheses, not physical truth.')
    if 'distance_map' not in external:return result
    # Include target support outside the compact mask and one-PSF query disc.
    # 'Unaffected' is an unverified hypothesis, not an independent observation.
    unaffected=target&~compact&(radius>psf)
    heldout=target&~unaffected
    joint=investigate(heldout,refs|unaffected,point,arrays,psf)
    joint['geometry'].update(original_target_used_for_fit=bool(unaffected.any()),
        original_target_training_pixels=int(unaffected.sum()),original_target_heldout_pixels=int(heldout.sum()),
        target_used_for_fit=bool(unaffected.any()),
        exclusion='Compact mask plus PSF-radius query disc withheld; other original target support participates. References/unaffected membership unconfirmed.')
    result['geometry_joint']=joint['geometry'];result['unaffected_target_pixels']=int(unaffected.sum())
    if 'distance_map' not in joint:
        result['status']='joint_track_unavailable';return result
    if background is None:
        ann=(radius>2*psf)&(radius<=3*psf)&valid&~(target|refs)
        if ann.sum()<8:result['status']='background_unavailable';return result
        background=np.full(target.shape,float(np.median(np.asarray(arrays['data'])[ann])))
        result['background_source']='conditional local annulus median'
    else:
        background=np.asarray(background,float)
        if background.shape!=target.shape or not np.isfinite(background[valid]).all():raise ValueError('Finite native background required')
        result['background_source']='supplied conditional local foreground/background estimate'
    rms=np.asarray(arrays['rms'],float);res=np.asarray(arrays['residual'],float);contrast=np.asarray(arrays['data'],float)-background
    safe=np.where(valid,rms,1.);pixel=res/safe;raw_pixel=contrast/safe
    coherent=_coherent(res,rms,valid,psf);raw_coherent=_coherent(contrast,rms,valid,psf)
    result.update(status='measured',nominal_pixel_snr=pixel,nominal_coherent_snr=coherent,
        raw_contrast_snr=raw_pixel,raw_coherent_snr=raw_coherent,training=refs|unaffected,
        distance_external=external['distance_map'],distance_joint=joint['distance_map'])
    remainder=target&~compact
    # Fixed sweep, not calibrated cutoffs. Never optimize these against labels.
    for width in (1.,1.5):
        off_ext=external['distance_map']>width*psf;off_joint=joint['distance_map']>width*psf
        near=radius<=3*psf
        off=remainder&off_ext&off_joint&near
        disagreement=remainder&(off_ext^off_joint)&near
        for method,removed in [('morphology_only',off),('weak_and_offtrack',off&(pixel<2)&(raw_pixel<2)&(coherent<3)&(raw_coherent<3))]:
            labels,n=ndi.label(removed,np.ones((3,3)));groups=[]
            for label in range(1,n+1):
                m=labels==label;noise=float(np.sqrt(np.square(rms[m]).sum()))
                groups.append(dict(pixels=int(m.sum()),residual_diagonal_snr=float(res[m].sum()/noise),
                    raw_contrast_diagonal_snr=float(contrast[m].sum()/noise)))
            result['candidates'].append(dict(method=method,width_psf=width,kept=remainder&~removed,compact=compact.copy(),attachment=removed,
                geometry_disagreement=disagreement,contamination_confirmed=False,
                counts=dict(original=int(target.sum()),compact=int(compact.sum()),attachment=int(removed.sum()),kept=int((remainder&~removed).sum()),
                    geometry_disagreement=int(disagreement.sum()),groups=groups),
                interpretation='Separate hypotheses only; weak candidates use correlated nominal statistics, not proof of noise. No recovery or new pixels.'))
    return result
