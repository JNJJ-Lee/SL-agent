"""Continuous, exact-support scientific descriptors; no lens/ABC thresholds.

PSF scales set estimator neighbourhoods, not acceptance boundaries. Masks are
search-conditioned observed support, never a reconstructed luminous source.
"""
from itertools import combinations
import hashlib
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from .group_relation_measurements import support_geometry, pair_geometry

VERSION='exact_group_science_v1'


def mask_hash(mask):
    return hashlib.sha256(np.ascontiguousarray(mask,dtype=np.uint8).tobytes()).hexdigest()


def angular_support(mask,center):
    """Union angular projection of native pixel squares, with true empty gaps."""
    yy,xx=np.nonzero(mask);xy=np.column_stack((xx,yy))-center
    if np.any(np.max(np.abs(xy),axis=1)<=.5):
        return dict(angular_projection_deg=360.,enclosing_span_deg=360.,largest_empty_angle_deg=0.,center_pixel_in_support=True)
    mid=np.arctan2(xy[:,1],xy[:,0]);corners=xy[:,None,:]+np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
    angles=np.arctan2(corners[:,:,1],corners[:,:,0]);delta=np.angle(np.exp(1j*(angles-mid[:,None])))
    lo=(mid+delta.min(axis=1))%(2*np.pi);hi=lo+np.ptp(delta,axis=1)
    intervals=[]
    for a,b in zip(lo,hi):
        if b>2*np.pi:intervals.extend([(float(a),2*np.pi),(0.,float(b-2*np.pi))])
        else:intervals.append((float(a),float(b)))
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    total=sum(b-a for a,b in merged)
    gaps=[merged[i+1][0]-merged[i][1] for i in range(len(merged)-1)]+[merged[0][0]+2*np.pi-merged[-1][1]]
    empty=max(gaps)
    return dict(angular_projection_deg=float(np.degrees(total)),enclosing_span_deg=float(np.degrees(2*np.pi-empty)),
                largest_empty_angle_deg=float(np.degrees(empty)),center_pixel_in_support=False)


def _quantiles(values):
    values=np.asarray(values,float)
    return np.quantile(values,[.1,.5,.9]).tolist() if len(values) else None


def local_shape(mask,center,psf):
    """PCA at two explicit PSF scales, no elongation/angle acceptance gate."""
    skeleton=skeletonize(mask.copy());labels,_=ndi.label(mask,np.ones((3,3)))
    points=np.argwhere(skeleton)[:,::-1].astype(float);pixels=np.argwhere(mask)[:,::-1].astype(float)
    if not len(points):return dict(samples=[],local_tangent_angle_median_deg=None)
    # Deterministic PSF-separated estimator anchors; all anchors are footprint
    # summaries, not detections, independent observations or physical images.
    chosen=[];distance=np.full(len(points),np.inf);index=0
    while True:
        p=points[index];chosen.append(p);distance=np.minimum(distance,np.linalg.norm(points-p,axis=1))
        if distance.max()<=psf:break
        index=int(np.argmax(distance))
    samples=[];angles=[]
    for p in chosen:
        component=labels[int(p[1]),int(p[0])]
        same=labels[points[:,1].astype(int),points[:,0].astype(int)]==component
        for scale in (1.,2.):
            selected=points[same & (np.linalg.norm(points-p,axis=1)<=scale*psf)]
            angle=anisotropy=width=None;direction=None
            if len(selected)>1:
                q=selected-selected.mean(axis=0);values,vectors=np.linalg.eigh(q.T@q/len(q))
                if values[-1]>0 and not np.isclose(values[-1],values[0],rtol=1e-12,atol=1e-14):
                    direction=vectors[:,-1];normal=np.array([-direction[1],direction[0]])
                    anisotropy=float((values[-1]-values[0])/values.sum())
                    offset=p-center;radius=np.linalg.norm(offset)
                    if radius>0:angle=float(np.degrees(np.arccos(np.clip(abs(direction@np.array([-offset[1],offset[0]])/radius),0.,1.))))
                    local=pixels[(labels[pixels[:,1].astype(int),pixels[:,0].astype(int)]==component)&(np.linalg.norm(pixels-p,axis=1)<=scale*psf)]
                    projected=(local-p)@normal
                    if len(projected)>1:width=float(np.ptp(np.quantile(projected,[.1,.9])))
            samples.append(dict(relative_xy=(p-center).tolist(),baseline_psf=scale,native_skeleton_points=len(selected),
                tangent_misalignment_deg=angle,skeleton_anisotropy=anisotropy,normal_support_90_10_width_px=width))
            if scale==1. and angle is not None:angles.append(angle)
    return dict(samples=samples,local_tangent_angle_median_deg=float(np.median(angles)) if angles else None,
                local_tangent_angle_10_50_90_deg=_quantiles(angles),local_anchor_count=len(chosen),
                estimator_scales_psf=[1.,2.],width_is_intrinsic=False)


def radial_controls(mask,context):
    arrays=context['arrays'];raw=arrays['data'];rms=arrays['rms'];psf=context['psf'];full=context['full']
    yy,xx=np.indices(mask.shape);r=np.hypot(xx-context['center'][0],yy-context['center'][1])
    bins=np.floor(r/psf).astype(int)
    controls=(ndi.distance_transform_edt(~full)>psf)&context['domain']&np.isfinite(raw)&np.isfinite(rms)&(rms>0)
    rows=[];flux=variance=0.;covered=0
    for b in np.unique(bins[mask]):
        use=mask&(bins==b);c=controls&(bins==b);n=int(c.sum());k=int(use.sum())
        row=dict(radial_bin_psf=int(b),selected_pixels=k,control_pixels=n,raw_median_control=None,raw_control_mad=None)
        if n>1:
            base=float(np.median(raw[c]));mad=float(1.4826*np.median(abs(raw[c]-base)))
            # A shared control baseline creates covariance within each ring.
            # Include its full k^2 term, not k independent baseline errors.
            base_error=max(mad,float(np.median(rms[c])))/math.sqrt(n)
            flux+=float(raw[use].sum()-k*base);variance+=float(np.square(rms[use]).sum())+(k*base_error)**2
            covered+=k;row.update(raw_median_control=base,raw_control_mad=mad)
        rows.append(row)
    return dict(raw_radial_excess_flux=flux if covered else None,raw_radial_excess_diagonal_snr=flux/math.sqrt(variance) if variance else None,
        raw_radial_excess_nominal_noise=math.sqrt(variance) if variance else None,
        control_covered_fraction=covered/int(mask.sum()),control_covered_pixels=covered,whole_footprint_pixels=int(mask.sum()),
        describes_full_footprint=covered==int(mask.sum()),uncovered_pixel_contrast=None,
        negative_subset_is_not_opposition_to_unmeasured_pixels=True,rings=rows,estimator_radial_width_psf=1.,
        controls_exclude_all_observations=True,limitation='Circular background control, not an isolated source flux or full elliptical/spiral galaxy fit. Selection/native covariance and foreground uncertainty uncalibrated.')


def component_fits(mask,center):
    labels,n=ndi.label(mask,np.ones((3,3)));result=[]
    for index in range(1,n+1):
        xy=np.argwhere(labels==index)[:,::-1].astype(float);centroid=xy.mean(axis=0);q=xy-centroid
        values=np.linalg.eigvalsh(q.T@q/len(q));line=float(math.sqrt(max(0.,values[0])))
        design=np.column_stack((2*q,np.ones(len(q))))
        fit,res,rank,singular=np.linalg.lstsq(design,np.sum(q*q,axis=1),rcond=None)
        row=dict(selected_pixels=len(q),line_orthogonal_rms_px=line,circle_radial_rms_px=None,
            circle_radius_px=None,circle_center_relative_xy=None,circle_design_condition=None,physical_mass_fit=False)
        if rank==3:
            radius2=float(fit[2]+fit[:2]@fit[:2])
            if radius2>0:
                radius=math.sqrt(radius2);row.update(circle_radius_px=radius,
                    circle_radial_rms_px=float(np.sqrt(np.mean((np.linalg.norm(q-fit[:2],axis=1)-radius)**2))),
                    circle_center_relative_xy=(centroid+fit[:2]-center).tolist(),circle_design_condition=float(singular[0]/singular[-1]))
        result.append(row)
    return result


def measure_group(mask,context):
    mask=np.asarray(mask,bool);arrays=context['arrays'];center=np.asarray(context['center'],float);psf=float(context['psf'])
    if mask.shape!=arrays['data'].shape or not mask.any() or np.any(mask&~context['full']):raise ValueError('Exact observed subset required')
    raw,model,residual,rms=[np.asarray(arrays[k],float) for k in ('data','model','residual','rms')]
    if any(not np.isfinite(a[mask]).all() for a in (raw,model,residual,rms)) or np.any(rms[mask]<=0):raise ValueError('Invalid native values')
    if not np.allclose(raw[mask]-model[mask],residual[mask],rtol=1e-9,atol=1e-12):raise ValueError('Subtraction version mismatch')
    xy=np.argwhere(mask)[:,::-1].astype(float);r=np.linalg.norm(xy-center,axis=1);noise=float(np.linalg.norm(rms[mask]));flux=float(residual[mask].sum())
    absolute=float(abs(residual[mask]).sum());geometry=support_geometry(mask,psf_fwhm=psf,center_xy=center,full_support=context['full'],analysis_domain=context['domain'])
    local=local_shape(mask,center,psf);angle=angular_support(mask,center);eig=np.linalg.eigvalsh(np.cov(xy,rowvar=False,bias=True)) if len(xy)>1 else [0.,0.]
    shape=dict(**angle,**local,connected_components=geometry['connected_components'],
        component_geometric_fits=component_fits(mask,center),
        skeleton_edge_length_px=geometry['skeleton_edge_length_px'],skeleton_edge_length_psf=geometry['skeleton_edge_length_px']/psf,
        skeleton_branch_vertices=geometry['branch_vertices'],median_radius_psf=float(np.median(r)/psf),
        radial_90_10_width_psf=float(np.ptp(np.quantile(r,[.1,.9]))/psf),
        footprint_minor_over_major=float(math.sqrt(max(0.,eig[0])/eig[-1])) if eig[-1]>0 else None,
        projection_is_continuous_luminous_arc=False,scientific_acceptance_threshold=None,
        limitation='Projected pixel-square angle and support skeleton are mask descriptors. No dark gaps added, no luminous length or physical ring certification; mask selection is brightness-conditioned.')
    widths=[s['normal_support_90_10_width_px'] for s in local['samples'] if s['baseline_psf']==1. and s['normal_support_90_10_width_px'] is not None]
    shape['local_normal_support_width_10_50_90_px']=_quantiles(widths)
    compare={}
    for k in ('comparison_psf_mge_residual',):
        if k in arrays and arrays[k].shape==mask.shape and np.isfinite(arrays[k][mask]).all():
            compare[k]=dict(flux=float(arrays[k][mask].sum()),nominal_snr=float(arrays[k][mask].sum()/noise))
    return dict(status='measured',version=VERSION,footprint=dict(sha256=mask_hash(mask),pixels=int(mask.sum()),
            centroid_relative_xy=(xy.mean(axis=0)-center).tolist(),support_contacts=geometry['support_contacts']),
        signal=dict(raw_flux=float(raw[mask].sum()),foreground_flux=float(model[mask].sum()),residual_flux=flux,
            diagonal_noise=noise,nominal_residual_snr=flux/noise,negative_fraction=float(np.mean(residual[mask]<0)),
            largest_pixel_absolute_flux_fraction=float(abs(residual[mask]).max()/absolute) if absolute else None,
            same_exposure=True,foreground_error_included=False,native_covariance_included=False),
        shape=shape,visibility=radial_controls(mask,context),
        foreground=dict(saved_alternatives=compare,status='measured' if compare else 'no_saved_alternative',
            residual_to_absolute_raw_flux=flux/float(abs(raw[mask]).sum()) if abs(raw[mask]).sum()>0 else None,
            alternative_is_independent=False),
        ordinary=dict(radial_control_test='measured_circular_background_only',spiral_test='not_implemented',
            intrinsic_ring_test='not_resolved_by_angular_coverage',projection_test='layout_not_population_probability'),
        endpoints=geometry['endpoints'],limitations=['All facts are conditional on the frozen observed support and foreground.',
            'Quantile widths describe selected pixels, not a deconvolved source or a calibrated confidence interval.'])


def measure_relation(a,b,context):
    from .group_relation_measurements import pair_geometry
    a=np.asarray(a,bool);b=np.asarray(b,bool)
    kwargs=dict(psf_fwhm=context['psf'],center_xy=context['center'],full_support=context['full'],analysis_domain=context['domain'])
    g=pair_geometry(a,b,**kwargs)
    ca=np.argwhere(a)[:,::-1].mean(axis=0);cb=np.argwhere(b)[:,::-1].mean(axis=0);d1=ca-context['center'];d2=cb-context['center']
    norm=np.linalg.norm(d1)*np.linalg.norm(d2)
    endpoint_pairs=[]
    for p in g['endpoint_pairs']:
        p=dict(p)
        for key in ('a_xy','b_xy'):
            p[key.replace('_xy','_relative_xy')]=(np.asarray(p.pop(key))-context['center']).tolist()
        endpoint_pairs.append(p)
    return dict(minimum_distance_psf=g['minimum_pixel_center_distance_psf'],overlap_pixels=int((a&b).sum()),
        centroid_distance_psf=float(np.linalg.norm(ca-cb)/context['psf']),
        azimuth_separation_deg=float(np.degrees(np.arccos(np.clip(d1@d2/norm,-1,1)))) if norm else None,
        endpoint_pairs=endpoint_pairs,same_source_established=False,
        limitation='Nearness/continuity/compatible directions propose a relation; they do not identify a common source.')
