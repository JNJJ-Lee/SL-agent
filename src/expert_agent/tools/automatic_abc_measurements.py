"""Angular descriptions on an immutable saved aperture, no recognition."""
import hashlib
import math
import numpy as np

VERSION='fixed_aperture_sector_facts_v1'


def aperture_sectors(mask,residual,rms,center,psf):
    mask=np.asarray(mask,bool);res=np.asarray(residual,float);rms=np.asarray(rms,float)
    if mask.shape!=res.shape or res.shape!=rms.shape or not psf>0:raise ValueError('Bound aperture/planes/PSF required')
    y,x=np.where(mask);r=np.hypot(x-center[0],y-center[1]);good=(r>0)&np.isfinite(res[y,x])&np.isfinite(rms[y,x])&(rms[y,x]>0)
    if not good.any():return dict(status='unavailable',whole_ring_established=False)
    x=x[good];y=y[good];r=r[good];radius=float(np.median(r));n=max(3,int(math.ceil(2*math.pi*radius/psf)))
    angle=np.mod(np.arctan2(y-center[1],x-center[0]),2*math.pi);phases=[]
    for phase in (0.,.5):
        bins=np.floor(np.mod(angle/(2*math.pi)*n-phase,n)).astype(int)
        count=np.bincount(bins,minlength=n);flux=np.bincount(bins,weights=res[y,x],minlength=n);variance=np.bincount(bins,weights=rms[y,x]**2,minlength=n)
        observed=count>0;positive=observed&(flux>0);nonpositive=observed&~positive
        phases.append(dict(phase_bin=phase,observed_sectors=int(observed.sum()),positive_sectors=int(positive.sum()),nonpositive_sectors=int(nonpositive.sum()),unobserved_sectors=int((~observed).sum()),
            positive_coverage_percent=float(100*positive.mean()),observed_coverage_percent=float(100*observed.mean()),
            sectors=[dict(index=i,pixels=int(count[i]),signed_flux=float(flux[i]) if observed[i] else None,nominal_diagonal_sigma=float(math.sqrt(variance[i])) if observed[i] else None,state='unobserved' if not observed[i] else 'positive' if positive[i] else 'nonpositive') for i in range(n)]))
    return dict(version=VERSION,status='measured',radius_psf=radius/psf,sector_count=n,sector_width_deg=360/n,phases=phases,
        positive_coverage_phase_range=[min(p['positive_coverage_percent'] for p in phases),max(p['positive_coverage_percent'] for p in phases)],
        aperture_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),whole_ring_established=False,source_identity_established=False,
        scope='Only saved-aperture angular sampling. Positive means signed sum>0, not significance/detection. Missing aperture angles are unobserved, not physical dark gaps. PSF-sized sectors/half-sector phases are resolution definitions; covariance, foreground bias and radial selection remain.')


def region_supplement(mask,native,center,psf):
    nominal=aperture_sectors(mask,native['residual'],native['rms'],center,psf);alternatives={}
    for name in ('old_residual','comparison_residual'):
        if name in native:
            m=aperture_sectors(mask,native[name],native['rms'],center,psf)
            alternatives[name]=dict(status=m['status'],positive_coverage_phase_range=m.get('positive_coverage_phase_range'),signed_flux=float(native[name][mask].sum()),independent_data=False)
    return dict(sectors=nominal,model_sensitivity=alternatives,nominal_signed_flux=float(native['residual'][mask].sum()),new_region_discovery=False)
