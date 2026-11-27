"""Threshold-free common-PSF aperture fluxes and continuous pair diagnostics.

The fixed VIS foreground SHAPE is a photometry nuisance template. Its per-band
coefficients/controls do not alter the original visual foreground solution.
"""
import hashlib
from itertools import combinations
import math
import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import minimize_scalar

VERSION='common_psf_template_aperture_v1'
CONTROL_LEAKAGE=1e-4
COMPLETE_KERNEL_COVERAGE=1-1e-8


def array_digest(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()


def _positive_kernel(value):
    a=np.asarray(value,float)
    if a.ndim!=2 or any(n%2==0 for n in a.shape) or not np.isfinite(a).all() or a.sum()<=0:raise ValueError('Finite positive odd PSF required')
    if np.any(a< -1e-12*max(1.,abs(a).max())):raise ValueError('Substantial negative PSF')
    a=np.maximum(a,0);return a/a.sum()


def common_psf_kernels(psfs):
    if not psfs:raise ValueError('PSFs required')
    values={name:_positive_kernel(p) for name,p in psfs.items()}
    def combine(names):
        value=np.ones((1,1))
        for name in names:value=_positive_kernel(fftconvolve(value,values[name],mode='full'))
        return value
    return combine(values),{name:combine([other for other in values if other!=name]) for name in values}


def _linear_fit(image,error,modes,control):
    if int(control.sum())<32:return None
    x=modes[control];e=error[control];scale=np.sqrt(np.mean((x/e[:,None])**2,axis=0));scale[scale<=1e-30]=1.
    z=modes/scale;design=z[control]/e[:,None]
    if np.linalg.matrix_rank(design)<modes.shape[-1]:return None
    normal=design.T@design
    operator=np.linalg.solve(normal,(z[control]/np.square(e[:,None])).T)
    coefficient=operator@image[control]
    return dict(modes=z,operator=operator,coefficient=coefficient,scale=scale,
        condition=float(np.linalg.cond(normal)),control=control)


def measure_multiband_apertures(bands,foreground_template,masks,center_xy):
    if 'VIS' not in bands:raise ValueError('VIS reference required')
    template=np.asarray(foreground_template,float);shape=template.shape
    if template.ndim!=2 or not np.isfinite(template).all() or len(center_xy)!=2 or not np.isfinite(center_xy).all():raise ValueError('Finite fixed template/center required')
    names=list(bands);ids=list(masks);apertures=[]
    for mask in masks.values():
        mask=np.asarray(mask)
        if mask.shape!=shape or not np.isin(mask,(0,1)).all() or not mask.any():raise ValueError('Matching nonempty frozen masks required')
        apertures.append(mask.astype(bool))
    for raw,rms,psf in bands.values():
        if raw.shape!=shape or rms.shape!=shape or not np.isfinite(raw).all() or not np.isfinite(rms).all() or not (rms>0).all():raise ValueError('Finite aligned bands and positive RMS required')
    psfs={name:bands[name][2] for name in names};common,kernels=common_psf_kernels(psfs)
    yy,xx=np.indices(shape);common_template=fftconvolve(template,kernels['VIS'],mode='same')
    modes=np.stack([common_template,np.ones(shape),(xx-center_xy[0])/shape[1],(yy-center_xy[1])/shape[0]],axis=-1)
    support=np.logical_or.reduce(apertures) if apertures else np.zeros(shape,bool)
    spread=fftconvolve(support.astype(float),common,mode='same')
    protected=spread>CONTROL_LEAKAGE
    common_y,common_x=np.indices(common.shape);cx=float(np.sum(common_x*common));cy=float(np.sum(common_y*common))
    target_fwhm=2.35482*math.sqrt(float(np.sum(common*((common_x-cx)**2+(common_y-cy)**2))/2))
    tile=max(2,int(math.ceil(target_fwhm)));parity=(xx//tile+yy//tile)%2
    result=dict(version=VERSION,region_ids=ids,aperture_hashes=[array_digest(m.astype(np.uint8)) for m in apertures],
        aperture_pixels=[int(m.sum()) for m in apertures],common_psf_sha256=array_digest(common),common_psf_fwhm_px=target_fwhm,
        nominal_noise_model='Original aligned RMS diagonal, exact PSF/aperture/control-fit adjoint; native covariance unknown.',
        foreground_method='Fixed VIS shape plus per-band amplitude/planar nuisance outside PSF-protected frozen support; primary model unchanged.',
        control_leakage_tolerance=CONTROL_LEAKAGE,bands={},physical_source_identity='unresolved')
    n=len(ids)
    for name in names:
        raw,rms,_=bands[name];raw=np.asarray(raw,float);rms=np.asarray(rms,float);kernel=kernels[name]
        valid=rms<np.median(rms)*1e6
        coverage=fftconvolve(valid.astype(float),kernel,mode='same');complete=coverage>=COMPLETE_KERNEL_COVERAGE
        image=fftconvolve(np.where(valid,raw,0.),kernel,mode='same')
        error=np.sqrt(np.maximum(fftconvolve(np.where(valid,rms*rms,0.),kernel*kernel,mode='same'),1e-30))
        control=complete & ~protected
        fit=_linear_fit(image,error,modes,control)
        row=dict(status='unavailable',reason='insufficient_template_controls',control_pixels=int(control.sum()),
            source_flux=[None]*n,raw_common_aperture_flux=[None]*n,foreground_aperture_flux=[None]*n,
            nominal_covariance=[[None]*n for _ in ids],spatial_split_shift=[None]*n,region_status=['unavailable']*n)
        result['bands'][name]=row
        if not fit:continue
        splits=[_linear_fit(image,error,modes,control & (parity==i)) for i in (0,1)]
        flux=[];raw_flux=[];foreground=[];shift=[];weights=[];active=[];statuses=[]
        for aperture in apertures:
            if not complete[aperture].all():
                flux.append(None);raw_flux.append(None);foreground.append(None);shift.append(None);weights.append(np.zeros(shape));active.append(False);statuses.append('incomplete_effective_aperture');continue
            integration=fit['modes'][aperture].sum(axis=0);background=float(integration@fit['coefficient'])
            w=aperture.astype(float);w[control]-=integration@fit['operator']
            native=fftconvolve(w,kernel[::-1,::-1],mode='same')
            bad_mass=float(np.sum(abs(native[~valid])))
            if bad_mass>1e-10*max(float(np.sum(abs(native))),1.):
                flux.append(None);raw_flux.append(None);foreground.append(None);shift.append(None);weights.append(np.zeros(shape));active.append(False);statuses.append('invalid_native_RMS_weight');continue
            native=np.where(valid,native,0.)
            observed=float(image[aperture].sum());flux.append(observed-background);raw_flux.append(observed);foreground.append(background)
            delta=None
            if all(splits):
                split_background=[float(s['modes'][aperture].sum(axis=0)@s['coefficient']) for s in splits]
                delta=(split_background[0]-split_background[1])/2
            shift.append(delta);weights.append(native);active.append(True);statuses.append('measured_with_foreground_sensitivity' if delta is not None else 'measured_split_unavailable')
        weighted=np.array([w.ravel()*np.where(valid,rms,0.).ravel() for w in weights]) if n else np.empty((0,raw.size))
        covariance=weighted@weighted.T
        predicted=np.einsum('...i,i->...',fit['modes'],fit['coefficient'])
        row.update(status='measured',reason=None,source_flux=flux,raw_common_aperture_flux=raw_flux,
            foreground_aperture_flux=foreground,spatial_split_shift=shift,region_status=statuses,
            nominal_covariance=[[float(covariance[i,j]) if active[i] and active[j] else None for j in range(n)] for i in range(n)],
            template_amplitude=float(fit['coefficient'][0]/fit['scale'][0]),normal_matrix_condition=fit['condition'],
            normalized_control_rms=float(np.sqrt(np.mean(((image[control]-predicted[control])/error[control])**2))),
            foreground_assumption='Local band foreground follows the fixed VIS template plus a plane; split sensitivity is not a calibrated physical error.',
            flux_unit='native_flux_rescaled_to_AB_zeropoint25',instrumentally_matched=True)
    return result


def _sed_scale_fit(values):
    """Scan for multiple minima before local refinement, keeping endpoints.

    Signed flux/error ratios need not give a unimodal objective. This bounded
    numerical search is a descriptive fit, not a same-source significance test.
    """
    v=np.asarray(values,float)
    def objective(logscale):
        scale=np.exp(np.asarray(logscale)[...,None])
        variance=v[:,2]+scale*scale*v[:,3]-2*scale*v[:,4]+(v[:,5]-scale*v[:,6])**2
        safe=np.all((variance>0)&np.isfinite(variance),axis=-1)
        with np.errstate(divide='ignore',invalid='ignore'):
            value=np.sum((v[:,0]-scale*v[:,1])**2/variance,axis=-1)
        return np.where(safe,value,np.inf)
    # Strongly correlated apertures can create minima much narrower than a
    # uniform log grid. Solve the rational derivative polynomial as additional
    # seeds, and bracket every band's zero/smallest-variance characteristic.
    q0=v[:,2]+v[:,5]**2;q1=-2*(v[:,4]+v[:,5]*v[:,6]);q2=v[:,3]+v[:,6]**2
    scale0=float(np.exp(np.median(.5*np.log(np.maximum(q0,1e-300)/np.maximum(q2,1e-300)))))
    scale0=float(np.clip(scale0,math.exp(-8),math.exp(8)))
    denominators=[];derivatives=[];seeds=[]
    from numpy.polynomial import Polynomial as P
    for row,a,b,c in zip(v,q0,q1,q2):
        n=np.array([row[0]**2,-2*row[0]*row[1]*scale0,(row[1]*scale0)**2])
        d=np.array([a,b*scale0,c*scale0**2]);normal=max(float(abs(d).max()),1e-300);n/=normal;d/=normal
        denominators.append(P(d)**2)
        derivatives.append(P([n[1]*d[0]-n[0]*d[1],2*(n[2]*d[0]-n[0]*d[2]),n[2]*d[1]-n[1]*d[2]]))
        if row[1]!=0 and row[0]/row[1]>0:seeds.append(float(row[0]/row[1]))
        if c>0 and -b/(2*c)>0:seeds.append(float(-b/(2*c)))
    numerator=P([0.])
    for i,derivative in enumerate(derivatives):
        term=derivative
        for j,denominator in enumerate(denominators):
            if i!=j:term=term*denominator
        numerator=numerator+term
    coefficients=numerator.coef
    if np.any(coefficients) and np.isfinite(coefficients).all():
        for root in P(coefficients/max(abs(coefficients))).roots():
            if abs(root.imag)<=1e-5*max(abs(root.real),1e-12) and root.real>0:seeds.append(float(root.real)*scale0)
    logs=[math.log(x) for x in seeds if math.exp(-8)<x<math.exp(8)]
    enriched=[x+delta for x in logs for delta in (-.02,-.001,-1e-5,0.,1e-5,.001,.02) if -8<x+delta<8]
    grid=np.unique(np.r_[np.linspace(-8.,8.,1025),enriched]);cost=objective(grid)
    candidates=[(float(cost[0]),float(grid[0])),(float(cost[-1]),float(grid[-1]))]
    minima=np.flatnonzero(np.isfinite(cost[1:-1])&(cost[1:-1]<=cost[:-2])&(cost[1:-1]<=cost[2:]))+1
    for k in minima:
            fitted=minimize_scalar(lambda x:float(objective(x)),bounds=(grid[k-1],grid[k+1]),
                method='bounded',options={'xatol':1e-9})
            candidates.append((float(cost[k]),float(grid[k])))
            if fitted.success and np.isfinite(fitted.fun):candidates.append((float(fitted.fun),float(fitted.x)))
    value,logscale=min(candidates)
    return dict(value=value,logscale=logscale,grid_points=len(grid),bounds=[-8.,8.]) if np.isfinite(value) else None


def pair_sed_measurements(photometry):
    ids=photometry['region_ids'];hashes=photometry['aperture_hashes'];pairs=[]
    for i,j in combinations(range(len(ids)),2):
        row=dict(members=[ids[i],ids[j]],physical_same_source_confirmed=False)
        if hashes[i]==hashes[j]:
            row.update(state='same_aperture_not_independent',bands=[]);pairs.append(row);continue
        values=[];bands=[];missing_sensitivity=[]
        for band,m in photometry['bands'].items():
            if m['source_flux'][i] is None or m['source_flux'][j] is None:continue
            cov=m['nominal_covariance'];di=m['spatial_split_shift'][i];dj=m['spatial_split_shift'][j]
            if di is None or dj is None:
                missing_sensitivity.append(band);continue
            values.append([m['source_flux'][i],m['source_flux'][j],cov[i][i],cov[j][j],cov[i][j],di,dj]);bands.append(band)
        row['bands']=bands
        row['bands_missing_foreground_sensitivity']=missing_sensitivity
        if len(values)<2:row.update(state='insufficient_comparable_bands');pairs.append(row);continue
        v=np.array(values,float)
        fitted=_sed_scale_fit(v)
        if fitted is None:row.update(state='unconstrained_scale');pairs.append(row);continue
        scale=math.exp(fitted['logscale']);row.update(state='measured_conditional_SED_residual',flux_scale_A_over_B=scale,
            chi2_total=fitted['value'],nominal_dof=len(values)-1,scale_near_search_boundary=abs(fitted['logscale'])>7.99,
            numerical_search=dict(grid_points=fitted['grid_points'],logscale_bounds=fitted['bounds'],refinement='rational_derivative_roots_band_characteristics_grid_local_minima_and_endpoints'),
            residual_flux=(v[:,0]-scale*v[:,1]).tolist(),
            scope='Same common PSF/aperture method and fixed foreground assumption. Does not identify corresponding source parts or prove same source.')
        pairs.append(row)
    return pairs
