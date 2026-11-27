"""Exact pairwise-PSF, same-aperture local colour diagnostics.

Inputs must already share a verified pixel grid and photometric zeropoint.
Foreground curvature remains: these are not uncontaminated source colours.
Noise uses the convolution adjoint on the original aligned RMS, not a diagonal
sum after convolution. Native covariance and PSF uncertainty remain unknown.
"""
import numpy as np
from scipy.signal import fftconvolve
from .numeric_scene_measurements import _point


def _validate_bands(bands,shape):
    for raw,rms,psf in bands.values():
        if raw.shape!=shape or rms.shape!=shape or np.any(rms<=0):raise ValueError('Band shape / RMS mismatch')
        if not all(np.isfinite(v).all() for v in (raw,rms,psf)):raise ValueError('Finite bands required')
        if psf.ndim!=2 or any(n%2==0 for n in psf.shape) or np.any(psf<0) or not np.isclose(psf.sum(),1):
            raise ValueError('Positive normalized odd PSF required')


def paired_colour_contrasts(bands,points_xy,psf_fwhm,support):
    mask=np.asarray(support)
    if mask.ndim!=2 or not np.isin(mask,(0,1)).all():raise ValueError('Binary support required')
    if not np.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Positive PSF required')
    _validate_bands(bands,mask.shape);yy,xx=np.indices(mask.shape);results=[]
    unknown=lambda reason:dict(status='unavailable',reason=reason,not_negative_evidence=True)
    for xy in points_xy:
        x,y=_point(xy);distance=np.hypot(xx-x,yy-y)
        core=np.exp(-.5*(distance/max(.5,.65*psf_fwhm/2.355))**2)*(distance<=psf_fwhm)
        annulus=(distance>=1.5*psf_fwhm)&(distance<=2.5*psf_fwhm)&~mask.astype(bool)
        output={}
        for name in ('NIR_Y','NIR_J','NIR_H'):
            if 'VIS' not in bands or name not in bands:output[name]=unknown('band_or_alignment_unavailable');continue
            if annulus.sum()<10 or core.sum()==0:output[name]=unknown('insufficient_controls');continue
            vis,vrms,vpsf=bands['VIS'];raw,rms,bpsf=bands[name]
            half=np.maximum(np.array(vpsf.shape)//2,np.array(bpsf.shape)//2)
            # Every source pixel entering a core/control convolution must exist.
            margin=2.5*psf_fwhm+half
            if x<margin[1] or y<margin[0] or x+margin[1]>=mask.shape[1] or y+margin[0]>=mask.shape[0]:
                output[name]=unknown('PSF_or_aperture_crosses_edge');continue
            weights=core/core.sum()-annulus/annulus.sum()
            vw=fftconvolve(weights,bpsf[::-1,::-1],mode='same');bw=fftconvolve(weights,vpsf[::-1,::-1],mode='same')
            # Suppress only floating FFT roundoff in the compact weight support.
            vw[abs(vw)<1e-14]=0;bw[abs(bw)<1e-14]=0
            if ((vrms>np.median(vrms)*1e6)&(vw!=0)).any() or ((rms>np.median(rms)*1e6)&(bw!=0)).any():
                output[name]=unknown('invalid_RMS_in_effective_aperture');continue
            vc=float(np.sum(vw*vis));bc=float(np.sum(bw*raw))
            ve=float(np.sqrt(np.sum((vw*vrms)**2)));be=float(np.sqrt(np.sum((bw*rms)**2)))
            colour=float(-2.5*np.log10(vc/bc)) if vc>0 and bc>0 else None
            output[name]=dict(status='measured',vis_contrast=vc,band_contrast=bc,
                vis_nominal_noise=ve,band_nominal_noise=be,raw_local_colour_mag=colour,
                matching='pairwise_exact_PSF_cross_convolution',source_colour_established=False,
                control_pixels=int(annulus.sum()),
                limitation='Raw local contrast includes foreground curvature and neighbours. Pair PSFs differ between band pairs; noise omits native covariance/PSF and foreground uncertainty.')
        results.append(output)
    return results
