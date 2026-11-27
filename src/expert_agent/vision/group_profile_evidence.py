"""PSF-spaced transverse profiles over an entire observed candidate footprint.

Samples summarize the same image, not independent structures/votes. Analytic
profile noise retains interpolation covariance; source/foreground separation
and intrinsic widths are not claimed. Full native tool keeps its MC default.
"""
import math
import numpy as np
from .local_observation_measurements import covering_points,directional_profile

VERSION='observed_group_profiles_20261102_v1'


def _q(values):
    values=[v for v in values if v is not None and np.isfinite(v)]
    return np.quantile(values,[.1,.5,.9]).tolist() if values else None


def measure_group_profiles(mask,context):
    mask=np.asarray(mask,bool);arrays=context['arrays'];center=np.asarray(context['center']);psf=float(context['psf'])
    if not mask.any() or np.any(mask&~context['full']):raise ValueError('Observed candidate support required')
    pixels=np.argwhere(mask)[:,::-1].astype(float);anchors=covering_points(mask,[],psf);rows=[]
    for p in anchors:
        p=np.asarray(p,float);local=pixels[np.linalg.norm(pixels-p,axis=1)<=2*psf]
        direction=p-center
        if len(local)>1:
            q=local-local.mean(axis=0);values,vectors=np.linalg.eigh(q.T@q/len(q))
            if values[-1]>0 and not np.isclose(values[0],values[-1],rtol=1e-12,atol=1e-14):direction=vectors[:,0]
        if np.linalg.norm(direction)==0:direction=np.array([1.,0.])
        direction=direction/np.linalg.norm(direction);tangent=np.array([-direction[1],direction[0]])
        row=dict(relative_xy=(p-center).tolist(),normal_direction_xy=direction.tolist(),profiles={})
        for name,vector in [('normal',direction),('tangent',tangent)]:
            result=directional_profile(arrays['data'],arrays['rms'],arrays['model'],arrays['residual'],p,vector,psf,noise_trials=0)
            row['profiles'][name]=result
        rows.append(row)
    summary={}
    for plane in ('raw','residual','foreground'):
        for axis in ('normal','tangent'):
            measured=[r['profiles'][axis] for r in rows if r['profiles'][axis]['status']=='measured']
            shapes=[r['shape'][plane] for r in measured]
            widths=[s['fwhm_px']/psf for s in shapes if s['fwhm_px'] is not None]
            summary[f'{plane}_{axis}_width_psf_10_50_90']=_q(widths)
            summary[f'{plane}_{axis}_peak_snr_10_50_90']=_q([s['peak_nominal_snr'] for s in shapes])
            summary[f'{plane}_{axis}_measurable_fraction']=len(widths)/len(rows) if rows else None
            sensitivity=[];contrast=[]
            for profile,shape in zip(measured,shapes):
                a,b=shape['fwhm_px'],shape['alternate_endpoint_fwhm_px']
                if a is not None and b is not None and a>0 and b>0:sensitivity.append(abs(math.log(a/b)))
                mean=float(np.mean(abs(np.asarray(profile[plane]))))
                if mean>0:contrast.append(shape['peak_above_endpoint_baseline']/mean)
            summary[f'{plane}_{axis}_endpoint_log_width_change_10_50_90']=_q(sensitivity)
            summary[f'{plane}_{axis}_peak_fraction_10_50_90']=_q(contrast)
    changes=[]
    for row in rows:
        profile=row['profiles']['normal']
        if profile['status']!='measured':continue
        a,b=profile['shape']['raw']['fwhm_px'],profile['shape']['residual']['fwhm_px']
        if a is not None and b is not None and a>0 and b>0:changes.append(abs(math.log(a/b)))
    summary['raw_residual_normal_log_width_change_10_50_90']=_q(changes)
    count=sum(r['profiles']['normal']['status']=='measured' for r in rows)
    return dict(version=VERSION,status='measured' if count==len(rows) and count else 'partial' if count else 'unavailable',
                anchor_count=len(rows),measurement_profile_count=count,summary=summary,samples=rows,
                anchor_spacing_psf=.75,profile_radius_psf=3.,intrinsic_width=False,
                source_only_profile=False,independent_evidence_added=0,not_a_global_rejection=True,
                limitation='Observed mixed-light FWHM after endpoint baselines; PSF and interpolation included, intrinsic source and foreground-systematic uncertainty unresolved. Analytic summaries omit per-anchor MC draws.')
