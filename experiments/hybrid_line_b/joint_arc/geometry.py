"""Fit other observed supports; do not interpret the track as a lens critical curve."""
import numpy as np
from scipy import ndimage as ndi
from experiments.hybrid_line_b.arc_deblend.geometry import _circle


def investigate(target,references,point,arrays,psf):
    target=np.asarray(target,bool);refs=np.asarray(references,bool);point=np.asarray(point,float)
    if target.shape!=refs.shape or (target&refs).any():raise ValueError('Reference and target must be disjoint')
    if point.shape!=(2,) or not np.isfinite(point).all() or not np.isfinite(psf) or psf<=0:raise ValueError('Finite point and positive PSF required')
    h,w=target.shape
    if not (0<=point[0]<w and 0<=point[1]<h):raise ValueError('Point outside native image')
    yy,xx=np.indices(target.shape);query_distance=np.hypot(xx-point[0],yy-point[1])
    if not (target&(query_distance<=psf)).any():raise ValueError('Point not near target')
    geometry=dict(status='insufficient_reference_support',training_pixels=int(refs.sum()),excluded_pixels=int(target.sum()),
        target_used_for_fit=False,lens_center_used_for_fit=False,physical_identity_confirmed=False,
        exclusion='Entire target withheld; references are explicit competing membership hypothesis, not confirmed same source',
        guard_sensitivity=[dict(radius_psf=f,reference_pixels_outside=int((refs&(query_distance>f*psf)).sum())) for f in (.5,1.,1.5)],
        limitation='Observed support geometry; Gaussian-equivalent PSF width; same exposure, uncalibrated lens probability')
    result=dict(point=point.tolist(),geometry=geometry,training=refs,excluded=target.copy(),proposals=[])
    xy=np.column_stack(np.where(refs)[::-1]).astype(float)
    if len(xy)>=12 and np.linalg.norm(np.ptp(xy,axis=0))>=2*psf:
        mean=xy.mean(0);_,_,axes=np.linalg.svd(xy-mean,full_matrices=False)
        u=(xy-mean)@axes[0];v=(xy-mean)@axes[1]
        cells=np.floor(xy/max(psf,1)).astype(int);_,blocks=np.unique(cells,axis=0,return_inverse=True)
        errors={k:[] for k in ('line','quadratic','circle')}
        for fold in range(3):
            train=xy[blocks%3!=fold];test=xy[blocks%3==fold]
            if len(train)<8 or len(test)<3:continue
            tu=(train-mean)@axes[0];tv=(train-mean)@axes[1];vu=(test-mean)@axes[0];vv=(test-mean)@axes[1]
            for name,degree in [('line',1),('quadratic',2)]:
                c=np.polyfit(tu,tv,degree)
                errors[name].append(float(np.median(abs(vv-np.polyval(c,vu))/np.sqrt(1+np.polyval(np.polyder(c),vu)**2))))
            try:
                c,_=_circle(train);errors['circle'].append(float(np.median(abs(np.linalg.norm(test-c[:2],axis=1)-c[2]))))
            except (ValueError,np.linalg.LinAlgError):pass
        scores={k:float(np.median(a)) for k,a in errors.items() if len(a)>=2}
        if scores:
            selected=min(scores,key=scores.get)
            if 'line' in scores and scores['line']<=scores[selected]+.15*psf:selected='line'
            if selected=='circle':
                c,cond=_circle(xy);dist=abs(np.hypot(xx-c[0],yy-c[1])-c[2])
                angles=np.sort(np.arctan2(xy[:,1]-c[1],xy[:,0]-c[0])%(2*np.pi));gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
                start=angles[(np.argmax(gaps)+1)%len(angles)];span=2*np.pi-gaps.max()
                qangle=np.arctan2(point[1]-c[1],point[0]-c[0])%(2*np.pi)
                extrapolation=bool((qangle-start)%(2*np.pi)>span)
                stable=bool(span>=np.radians(35) and c[2]<5*max(h,w) and cond<1e7)
                geometry['circle']=dict(center=c[:2].tolist(),radius=float(c[2]),angular_span_deg=float(np.degrees(span)))
                point_distance=float(abs(np.linalg.norm(point-c[:2])-c[2]))
            else:
                c=np.polyfit(u,v,1 if selected=='line' else 2)
                qu=(xx-mean[0])*axes[0,0]+(yy-mean[1])*axes[0,1]
                qv=(xx-mean[0])*axes[1,0]+(yy-mean[1])*axes[1,1]
                dist=abs(qv-np.polyval(c,qu))/np.sqrt(1+np.polyval(np.polyder(c),qu)**2)
                a=(point-mean)@axes[0];b=(point-mean)@axes[1]
                point_distance=float(abs(b-np.polyval(c,a))/np.sqrt(1+np.polyval(np.polyder(c),a)**2))
                extrapolation=bool(a<u.min() or a>u.max());stable=bool(np.ptp(u)>=3*psf)
            width=max(psf/2.355,float(np.percentile(dist[refs],68)))
            stable=bool(stable and not extrapolation and scores[selected]<psf)
            geometry.update(status='measured' if stable else 'unstable_or_extrapolated',selected_track=selected,
                heldout_psf_cell_errors_px=scores,selected_track_width_px=width,point_outside_observed_track=extrapolation,
                peak_distance_px=point_distance,peak_distance_psf=point_distance/psf,
                distance_definition='queried point to reference-fitted track; NOT distance to foreground center')
            result['distance_map']=dist
            if stable:
                outside=target&(dist>max(2*width,psf));labels,_=ndi.label(outside,np.ones((3,3)))
                intersect=np.unique(labels[target&(query_distance<=1.5*psf)]);intersect=intersect[intersect>0]
                separated=np.isin(labels,intersect)
                if separated.any() and (target&~separated).sum()>=5:
                    result['proposals'].append(dict(method='reference_'+selected+'_band',kept=target&~separated,separated=separated,
                        interpretation='off reference track; no physical source classification'))
    # Independent tool: lack of a reference curve must never skip intensity partition.
    geometry['watershed_attempted']=True
    try:
        from skimage.segmentation import watershed
        residual=np.nan_to_num(np.asarray(arrays['residual'],float));smooth=ndi.gaussian_filter(residual,max(.6,psf/3))
        far=target&(query_distance>max(2.,psf))
        if far.any():
            markers=np.zeros(target.shape,np.int32)
            first=np.argmin(np.where(target,query_distance,np.inf));second=np.argmax(np.where(far,smooth,-np.inf))
            markers.flat[first]=1;markers.flat[second]=2
            labels=watershed(-smooth,markers,mask=target,connectivity=np.ones((3,3)))
            separated=target&(labels==1);kept=target&~separated
            if separated.any() and kept.sum()>=5:
                result['proposals'].append(dict(method='seeded_residual_watershed',kept=kept,separated=separated,
                    interpretation='two intensity basins; can split genuine arc knots; prefer retaining both if identity uncertain'))
    except ImportError:geometry['watershed_status']='unavailable_dependency'
    unique=[];seen=set()
    for q in result['proposals']:
        sha=q['separated'].tobytes()
        if sha in seen:continue
        seen.add(sha)
        for key in ('kept','separated'):
            m=q[key];noise=float(np.sqrt(np.square(np.asarray(arrays['rms'])[m]).sum()))
            q[key+'_measurement']=dict(pixels=int(m.sum()),raw_sum=float(np.asarray(arrays['data'])[m].sum()),
                residual_diagonal_snr=float(np.asarray(arrays['residual'])[m].sum()/noise) if noise else None)
        unique.append(q)
    result['proposals']=unique
    return result
