"""Conditional, read-only PSF-forward photometry with fixed VIS templates.

Foreground and original regions keep their geometry. Fitted band amplitudes
are measurement nuisances, never a replacement foreground image/mask. Native
noise covariance is propagated through convolution and the linear estimator;
VIS-derived template uncertainty remains conditional, not certified pure light.
"""
import math
import numpy as np
from scipy.signal import fftconvolve

VERSION='fixed_VIS_template_joint_photometry_v1'


def _convolve(a,k):return a.copy() if k.shape==(1,1) else fftconvolve(a,k,mode='same')


def native_noise_covariance(operator,valid,native_variance,kernel):
    maps=np.zeros((len(operator),*valid.shape));maps[:,valid]=operator
    for j in range(len(maps)):maps[j]=_convolve(maps[j],np.asarray(kernel)[::-1,::-1])
    flat=maps.reshape(len(maps),-1)
    return (flat*np.asarray(native_variance).ravel())@flat.T


def _solve(image,error,modes,valid):
    x=modes[valid];e=error[valid];design=x/e[:,None]
    if len(x)<modes.shape[-1]:return None
    scale=np.sqrt(np.mean(design*design,axis=0));scale[scale==0]=1.;z=design/scale
    u,s,vh=np.linalg.svd(z,full_matrices=False);tol=np.finfo(float).eps*max(z.shape)*(s[0] if len(s) else 0.);good=s>tol
    if not good.any():return None
    operator=((vh[good].T/s[good])@u[:,good].T)/scale[:,None]/e[None,:]
    identifiable=np.sum(vh[~good]**2,axis=0)<=np.finfo(float).eps*max(z.shape) if (~good).any() else np.ones(modes.shape[-1],bool)
    coefficient=operator@image[valid]
    return dict(coefficient=coefficient,operator=operator,identifiable=identifiable,rank=int(good.sum()),condition=float(s[0]/s[good][-1]))


def measure_scene(bands,foreground,residual,masks,center,psf_width):
    if 'VIS' not in bands:raise ValueError('Fixed VIS reference required')
    foreground=np.asarray(foreground,float);residual=np.asarray(residual,float);shape=foreground.shape;yy,xx=np.indices(shape);dx=xx-center[0];dy=yy-center[1]
    ids=list(masks);profiles=[];active=[];hashes=[]
    import hashlib
    for i,uid in enumerate(ids):
        mask=np.asarray(masks[uid],bool);hashes.append(hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest())
        value=np.where(mask,np.maximum(residual,0),0.);total=float(value.sum())
        if total>0:profiles.append(value/total);active.append(i)
    union=np.logical_or.reduce(list(masks.values())) if masks else np.zeros(shape,bool);r=float(np.hypot(dx[union],dy[union]).max()) if union.any() else psf_width
    pad=max(math.hypot((p.shape[0]-1)/2,(p.shape[1]-1)/2) for _,_,p in bands.values())+math.hypot((bands['VIS'][2].shape[0]-1)/2,(bands['VIS'][2].shape[1]-1)/2)
    roi=np.hypot(dx,dy)<=r+pad;fgnorm=float(np.linalg.norm(foreground))
    if fgnorm<=0:raise ValueError('Nonzero fixed foreground template required')
    fg=foreground/fgnorm;gy,gx=np.gradient(fg);gyy,_=np.gradient(gy);_,gxx=np.gradient(gx)
    # Shared template normalization preserves integrated band amplitudes.
    base=np.stack([fg,*profiles,gx*psf_width,gy*psf_width,(gxx+gyy)*psf_width**2],axis=-1)
    result={}
    for name,(image,error,psf) in bands.items():
        image=np.asarray(image,float);error=np.asarray(error,float);psf=np.maximum(np.asarray(psf,float),0);psf=psf/psf.sum()
        data_kernel=np.ones((1,1)) if name=='VIS' else bands['VIS'][2]
        template_kernel=np.ones((1,1)) if name=='VIS' else psf
        # Reuse the existing RMS sentinel convention; this is data validity,
        # never a detection or ABC threshold. Coverage uses integer support.
        valid_native=np.isfinite(image)&np.isfinite(error)&(error>0)&(error<np.median(error)*1e6)
        data=_convolve(np.where(valid_native,image,0.),data_kernel)
        variance=_convolve(np.where(valid_native,error*error,0.),data_kernel*data_kernel)
        support=(data_kernel!=0).astype(float);coverage=_convolve(valid_native.astype(float),support)>=support.sum()-.5
        valid=roi&coverage&np.isfinite(variance)&(variance>0)
        modes=np.stack([_convolve(base[...,j],template_kernel) for j in range(base.shape[-1])]+[np.ones(shape),dx/max(r+pad,1.),dy/max(r+pad,1.)],axis=-1)
        fit=_solve(data,np.sqrt(np.maximum(variance,0)),modes,valid)
        if fit is None:
            result[name]=dict(status='unavailable',source_flux=[None]*len(ids),reason='No identifiable joint template fit');continue
        coefficient=fit['coefficient'];n=len(coefficient)
        cov=native_noise_covariance(fit['operator'],valid,np.where(valid_native,error*error,0.),data_kernel)
        # Delete PSF-scale spatial blocks: a sensitivity diagnostic, not an
        # externally calibrated distribution of foreground/morphology errors.
        ky,kx=np.indices(psf.shape);mx=float(np.sum(kx*psf));my=float(np.sum(ky*psf));band_width=2.35482*math.sqrt(float(np.sum(((kx-mx)**2+(ky-my)**2)*psf))/2)
        common_width=psf_width if name=='VIS' else math.hypot(psf_width,band_width)
        tile=max(1,int(math.ceil(common_width)));blocks=(xx//tile+2*(yy//tile))%3;jack=[];jack_identifiable=[]
        for fold in range(3):
            trial=_solve(data,np.sqrt(np.maximum(variance,0)),modes,valid&(blocks!=fold))
            if trial is not None:jack.append(trial['coefficient']);jack_identifiable.append(trial['identifiable'])
        if len(jack)==3:
            j=np.array(jack);delta=j-j.mean(axis=0);sensitivity=(len(j)-1)/len(j)*delta.T@delta;spatial_identified=np.all(jack_identifiable,axis=0)
        else:sensitivity=None;spatial_identified=np.zeros(n,bool)
        lookup={old:new+1 for new,old in enumerate(active)};flux=[];nominal=[];spatial=[];effective=[]
        identified=[i in lookup and fit['identifiable'][lookup[i]] for i in range(len(ids))]
        for i in range(len(ids)):
            flux.append(float(coefficient[lookup[i]]) if identified[i] else None)
            nominal.append([float(cov[lookup[i],lookup[j]]) if identified[i] and identified[j] else None for j in range(len(ids))])
            spatial.append([float(sensitivity[lookup[i],lookup[j]]) if sensitivity is not None and identified[i] and identified[j] and spatial_identified[lookup[i]] and spatial_identified[lookup[j]] else None for j in range(len(ids))])
            effective.append([nominal[-1][j]+spatial[-1][j] if nominal[-1][j] is not None and spatial[-1][j] is not None else None for j in range(len(ids))])
        residual_image=data-np.einsum('...j,j->...',modes,coefficient);fgok=bool(fit['identifiable'][0])
        result[name]=dict(status='measured',source_flux=flux,nominal_covariance=nominal,spatial_covariance=spatial,effective_covariance=effective,
            foreground_amplitude=float(coefficient[0]) if fgok else None,foreground_nominal_variance=float(cov[0,0]) if fgok else None,
            foreground_spatial_variance=float(sensitivity[0,0]) if fgok and sensitivity is not None and spatial_identified[0] else None,
            foreground_source_nominal_covariance=[float(cov[0,lookup[i]]) if fgok and identified[i] else None for i in range(len(ids))],
            foreground_source_spatial_covariance=[float(sensitivity[0,lookup[i]]) if fgok and sensitivity is not None and identified[i] and spatial_identified[0] and spatial_identified[lookup[i]] else None for i in range(len(ids))],
            fit_pixels=int(valid.sum()),rank=fit['rank'],columns=n,condition=fit['condition'],
            normalized_residual_rms=float(np.sqrt(np.mean(residual_image[valid]**2/variance[valid]))),spatial_checks=len(jack),
            scope='Fixed positive VIS residual profiles and fixed foreground shape/derivative nuisance. Exact native-diagonal noise propagation conditional on templates; spatial sensitivity is a diagnostic, not certified pure-source uncertainty.')
    return dict(version=VERSION,region_ids=ids,aperture_hashes=hashes,bands=result,foreground_changed=False,masks_changed=False,
        colour_morphology_assumption='Each original region has one fixed VIS morphology across bands; T remains mixed nuisance, no physical source identity is established.')


def foreground_colour_contrast(photo,uid):
    ids=photo['region_ids'];i=ids.index(uid);vis=photo['bands'].get('VIS',{});out=[]
    def operands(b):
        try:
            values=[b['source_flux'][i],b['foreground_amplitude'],b['nominal_covariance'][i][i],b['foreground_nominal_variance'],b['foreground_source_nominal_covariance'][i],b['spatial_covariance'][i][i],b['foreground_spatial_variance'],b['foreground_source_spatial_covariance'][i]]
            return values if all(v is not None and math.isfinite(v) for v in values) and values[1]>0 else None
        except (KeyError,IndexError):return None
    v=operands(vis)
    if v is not None:
        for name,band in photo['bands'].items():
            if name=='VIS':continue
            b=operands(band)
            if b is None:continue
            difference=v[0]*b[1]-b[0]*v[1];gv=np.array([b[1],-b[0]]);gb=np.array([-v[1],v[0]])
            def quadratic(a,g,offset):return float(g@np.array([[a[offset],a[offset+2]],[a[offset+2],a[offset+1]]])@g)
            nominal=quadratic(v,gv,2)+quadratic(b,gb,2)+v[2]*b[3]+b[2]*v[3]-2*v[4]*b[4]
            sensitivity=(math.sqrt(max(0.,quadratic(v,gv,5)))+math.sqrt(max(0.,quadratic(b,gb,5))))**2
            if nominal+sensitivity>0:out.append(dict(band=name,contrast=float(difference/math.sqrt(nominal+sensitivity)),difference=difference,nominal_variance=nominal,spatial_sensitivity_variance=sensitivity))
    return dict(blue_contrast=float(np.median([r['contrast'] for r in out])) if out else None,distinct_contrast=float(np.median([abs(r['contrast']) for r in out])) if out else None,comparisons=out,
        scope='Conditional fixed-template colour relative to foreground. Independent-band nominal bilinear variance includes second-order terms; spatial sensitivity is a first-order shared-systematic bound, not certified complete nonlinear uncertainty. No source/lens identity confirmation.')
