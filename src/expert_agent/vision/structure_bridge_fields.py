"""Offline signal/foreground measurements; no selection, identities, or grades.

Signed coordinates and nominal errors are NOT calibrated probabilities. Smooth
foreground corrections are inferred outside frozen support, never hand masks.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

MORPH_NAMES=tuple(f'{kind}_{scale}' for scale in (0.75,1.5,3.0) for kind in ('res_matched','ridge','along_curvature'))
FOREGROUND_NAMES=('fg_correction','fg_uncertainty','fg_control_coverage')+tuple(f'corrected_matched_{s}' for s in (.75,1.5,3.))
BAND_NAMES=('NIR_Y','NIR_J','NIR_H')
COLOR_NAMES=tuple(f'{band}_{kind}' for band in BAND_NAMES for kind in ('source_snr','vis_source_snr','difference','fraction','fg_uncertainty','available'))

def _valid(data,rms,model,residual,support,center,psf):
    shape=np.shape(data)
    if len(shape)!=2 or any(np.shape(a)!=shape for a in (rms,model,residual,support)):raise ValueError('Matching 2D arrays required')
    if not all(np.isfinite(a).all() for a in (data,rms,model,residual)) or np.any(np.asarray(rms)<=0):raise ValueError('Finite arrays and positive RMS required')
    if not np.isin(support,[0,1]).all() or len(center)!=2 or not np.isfinite(center).all() or not np.isfinite(psf) or psf<=0:raise ValueError('Binary support, finite center and positive PSF required')

def _scaled(v):return np.arcsinh(np.clip(v,-1000,1000)/3.)

def gaussian_nominal_snr(data,rms,sigma):
    radius=max(1,int(np.ceil(4*sigma)));x=np.arange(-radius,radius+1);k=np.exp(-x*x/(2*sigma*sigma));k/=k.sum()
    def conv(a,k):return ndi.convolve1d(ndi.convolve1d(a,k,axis=0,mode='reflect'),k,axis=1,mode='reflect')
    return conv(data,k)/np.sqrt(np.maximum(conv(np.square(rms),k*k),1e-30))

def fit_smooth_contamination(response,rms,foreground,support,center_xy,psf_fwhm):
    """Protected robust regression, plus spatial split sensitivity.

    The response may be the primary residual (correction only) or a raw matched
    band (foreground prediction). A true broad source outside support can still
    bias controls: callers must retain the original data and report this limit.
    """
    response=np.asarray(response,float);rms=np.asarray(rms,float);foreground=np.asarray(foreground,float);support=np.asarray(support,bool)
    _valid(response,rms,foreground,response,support,center_xy,psf_fwhm)
    y,x=np.indices(response.shape);dx=x-center_xy[0];dy=y-center_xy[1];radius=np.hypot(dx,dy)
    protected=ndi.binary_dilation(support,iterations=max(1,int(np.ceil(psf_fwhm/2))))
    control=(radius<=52)&~protected
    if control.sum()<100:return dict(status='unavailable',reason='insufficient_unprotected_control',prediction=np.zeros_like(response),uncertainty=None,control_pixels=int(control.sum()),inference_reads_human_masks=False)
    # Smooth physical nuisance modes, deliberately unable to paint individual
    # narrow arc pixels. No fit sees values inside the protected support.
    modes=[foreground,ndi.gaussian_filter(foreground,1,order=(0,1))*psf_fwhm,
        ndi.gaussian_filter(foreground,1,order=(1,0))*psf_fwhm]
    for scale in (4.,8.,16.,32.):modes.append(foreground*np.exp(-.5*(radius/scale)**2))
    modes.extend([np.ones_like(response),dx/52,dy/52])
    b=np.stack(modes,axis=-1);design=(b/rms[...,None])[control];target=(response/rms)[control]
    scale=np.sqrt(np.mean(design**2,axis=0));scale[scale<1e-10]=1
    design/=scale;full=b/scale;penalty=max(1.,len(target)*.002);eye=np.eye(design.shape[1])
    def solve(use):
        z=design[use];t=target[use];weights=np.ones(len(t));coefficient=np.zeros(z.shape[1]);scatter=1.
        for _ in range(5):
            normal=z.T@(z*weights[:,None])+penalty*eye
            coefficient=np.linalg.solve(normal,z.T@(weights*t))
            error=t-z@coefficient;scatter=max(1.,float(1.4826*np.median(abs(error-np.median(error)))))
            weights=np.minimum(1.,2.5*scatter/np.maximum(abs(error),1e-9))
        return coefficient,np.linalg.inv(normal)*scatter**2,scatter
    coeff,cov,scatter=solve(np.ones(len(target),bool));prediction=full@coeff
    tile=max(2,int(np.ceil(psf_fwhm)));parity=((x//tile+y//tile)%2)[control]
    alternate=[full@solve(parity==i)[0] for i in (0,1)]
    uncertainty=np.sqrt(np.maximum(np.einsum('...i,ij,...j->...',full,cov,full),0)+((alternate[0]-alternate[1])/2)**2)
    # Coverage is a local control count, never a physical absence statement.
    coverage=ndi.gaussian_filter(control.astype(float),max(2.,psf_fwhm*2))
    return dict(status='measured',prediction=prediction,uncertainty=uncertainty,control_coverage=coverage,
        control_pixels=int(control.sum()),parameters=coeff.tolist(),normalized_control_scatter=scatter,
        prediction_error_includes_spatial_split=True,correlated_noise_calibrated=False,inference_reads_human_masks=False)

def measure_fields(data,rms,model,residual,support,center_xy,psf_fwhm):
    _valid(data,rms,model,residual,support,center_xy,psf_fwhm)
    residual=np.asarray(residual,float);rms=np.asarray(rms,float)
    correction=fit_smooth_contamination(residual,rms,model,support,center_xy,psf_fwhm)
    corrected=residual-correction['prediction'];maps=[]
    for factor in (.75,1.5,3.):
        sigma=max(.5,psf_fwhm/2.355*factor)
        snr=gaussian_nominal_snr(residual,rms,sigma)
        image=residual/rms
        xx=ndi.gaussian_filter(image,sigma,order=(0,2))*sigma**2
        yy=ndi.gaussian_filter(image,sigma,order=(2,0))*sigma**2
        xy=ndi.gaussian_filter(image,sigma,order=(1,1))*sigma**2
        discriminant=np.sqrt((xx-yy)**2+4*xy*xy)
        maps.extend([_scaled(snr),_scaled((discriminant-xx-yy)/2),_scaled((xx+yy+discriminant)/2)])
    uncertainty=correction['uncertainty']
    maps.extend([_scaled(correction['prediction']/rms),_scaled(uncertainty/rms) if uncertainty is not None else np.zeros_like(rms),correction.get('control_coverage',np.zeros_like(rms))])
    for factor in (.75,1.5,3.):maps.append(_scaled(gaussian_nominal_snr(corrected,rms,max(.5,psf_fwhm/2.355*factor))))
    diagnostics={k:v for k,v in correction.items() if k not in ('prediction','uncertainty','control_coverage')}
    return dict(features=np.stack(maps,axis=-1).astype(np.float32),feature_names=MORPH_NAMES+FOREGROUND_NAMES,
        corrected_residual=corrected,foreground_prediction=correction['prediction'],foreground_uncertainty=uncertainty,diagnostics=diagnostics)

def load_aligned_bands(path):
    from astropy.io import fits
    from astropy.wcs import WCS
    bands={};report={}
    with fits.open(path,memmap=False) as hdus:
        if 'VIS_FLUX' not in hdus:return {},dict(reason='VIS_unavailable')
        ref=hdus['VIS_FLUX'];shape=ref.data.shape;wcs=WCS(ref.header).celestial
        yy,xx=np.meshgrid(np.linspace(0,shape[0]-1,5),np.linspace(0,shape[1]-1,5),indexing='ij')
        for name in ('VIS',)+BAND_NAMES:
            keys=[name+s for s in ('_FLUX','_RMS','_PSF')]
            reason=None
            if not all(k in hdus for k in keys):reason='missing_arrays'
            else:
                data,rms,psf=[np.asarray(hdus[k].data,float) for k in keys];h=hdus[keys[0]].header;other=WCS(h).celestial;zp=h.get('MAGZERO')
                if data.shape!=shape or rms.shape!=shape:reason='shape_mismatch'
                elif not all(np.isfinite(a).all() for a in (data,rms,psf)) or np.any(rms<=0) or psf.ndim!=2 or psf.sum()<=0 or any(s%2==0 for s in psf.shape):reason='invalid_arrays'
                elif abs(psf[psf<0].sum())/np.maximum(abs(psf).sum(),1e-30)>1e-5:reason='substantially_negative_PSF'
                elif not wcs.has_celestial or not other.has_celestial:reason='missing_celestial_wcs'
                elif zp is None or not np.isfinite(zp):reason='missing_zeropoint'
                else:
                    bx,by=other.world_to_pixel_values(*wcs.pixel_to_world_values(xx,yy))
                    if not np.isfinite([bx,by]).all() or np.max(np.hypot(bx-xx,by-yy))>.05:reason='wcs_mismatch'
            if reason:report[name]=dict(status='unavailable',reason=reason);continue
            negative_mass=float(abs(psf[psf<0].sum())/np.maximum(abs(psf).sum(),1e-30));psf=np.maximum(psf,0)
            factor=10**(-.4*(zp-25.));bands[name]=(data*factor,rms*factor,psf/psf.sum())
            report[name]=dict(status='available',magzero=float(zp),scale_to_zp25=float(factor),wcs_max_offset_px=float(np.max(np.hypot(bx-xx,by-yy))),clipped_roundoff_PSF_negative_fraction=negative_mass)
    return bands,report

def matched_band_fields(bands,foreground,support,center_xy,psf_fwhm):
    """Pairwise exact PSF cross-convolution; VIS geometry stays unblurred.

    Source-vs-foreground coordinates are signed and keep non-detections. Matching
    introduces correlated pixels: no downstream diagonal sum is a p-value.
    """
    output={};metadata={}
    if 'VIS' not in bands:return output,dict(reason='VIS_unavailable')
    vis,vrms,vpsf=bands['VIS']
    for name in BAND_NAMES:
        if name not in bands:metadata[name]=dict(status='unavailable');continue
        raw,rms,psf=bands[name]
        valid_v=vrms<np.median(vrms)*1e6;valid_b=rms<np.median(rms)*1e6
        coverage_v=fftconvolve(valid_v.astype(float),psf,mode='same');coverage_b=fftconvolve(valid_b.astype(float),vpsf,mode='same')
        available=(coverage_v>=1-1e-6)&(coverage_b>=1-1e-6)
        v=fftconvolve(np.where(valid_v,vis,0),psf,mode='same');b=fftconvolve(np.where(valid_b,raw,0),vpsf,mode='same')
        vs=np.sqrt(np.maximum(fftconvolve(np.where(valid_v,vrms**2,0),psf**2,mode='same'),1e-30));bs=np.sqrt(np.maximum(fftconvolve(np.where(valid_b,rms**2,0),vpsf**2,mode='same'),1e-30))
        # Invalid pixels get ordinary computational RMS but remain excluded
        # from fitting and output. No 1e32 variance enters an FFT.
        vs=np.where(available,vs,np.median(vs[available]) if available.any() else 1.)
        bs=np.where(available,bs,np.median(bs[available]) if available.any() else 1.)
        fg=fftconvolve(foreground,psf,mode='same')
        # Convolution spreads protected source light beyond the original mask.
        # Exclude the entire discrete support of the paired PSFs. Boolean
        # overlap counts use .5 solely to suppress FFT roundoff, not as a
        # surface-brightness threshold. Insufficient controls stay unavailable.
        footprint=fftconvolve((vpsf>0).astype(float),(psf>0).astype(float),mode='full')>.5
        protected_spread=fftconvolve(np.asarray(support,float),footprint.astype(float),mode='same')>.5
        control_exclude=protected_spread|~available
        fvis=fit_smooth_contamination(v,vs,fg,control_exclude,center_xy,psf_fwhm)
        fband=fit_smooth_contamination(b,bs,fg,control_exclude,center_xy,psf_fwhm)
        if fvis['status']!='measured' or fband['status']!='measured':metadata[name]=dict(status='unavailable',reason='foreground_controls_unavailable');continue
        ev=np.hypot(vs,fvis['uncertainty']);eb=np.hypot(bs,fband['uncertainty'])
        sv=(v-fvis['prediction'])/ev;sb=(b-fband['prediction'])/eb
        fraction=(b-fband['prediction'])/np.maximum(abs(fband['prediction']),eb)
        output[name]={k:np.where(available,value,0.) for k,value in dict(source_snr=sb,vis_source_snr=sv,difference=_scaled(sb)-_scaled(sv),fraction=fraction,fg_uncertainty=fband['uncertainty']/bs,
            source_flux_zp25=b-fband['prediction'],vis_source_flux_zp25=v-fvis['prediction'],source_error_per_pixel=eb,vis_source_error_per_pixel=ev,foreground_flux_zp25=fband['prediction']).items()}
        output[name]['available']=available
        metadata[name]=dict(status='measured',matching='pairwise_exact_PSF_cross_convolution',correlated_pixels=True,
            errors_exclude_unknown_PSF_and_native_covariance=True,foreground_controls=fband['control_pixels'],valid_pixels=int(available.sum()),rms_sentinel_pixels=int((~valid_v).sum()+(~valid_b).sum()),protected_PSF_spread_pixels=int(protected_spread.sum()))
    return output,metadata

def color_features(maps,shape):
    result=[]
    for name in BAND_NAMES:
        if name not in maps:result.extend([np.zeros(shape) for _ in range(6)]);continue
        m=maps[name]
        result.extend([_scaled(m['source_snr']),_scaled(m['vis_source_snr']),m['difference'],_scaled(m['fraction']),_scaled(m['fg_uncertainty']),m['available'].astype(float)])
    return np.stack(result,axis=-1).astype(np.float32)
