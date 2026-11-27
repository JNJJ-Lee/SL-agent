"""Observed-support geometry, not critical curves or physical lens identification."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares


def _circle(xy):
    # Algebraic initialization followed by robust geometric distances. No flux weights.
    x,y=xy.T;A=np.column_stack((2*x,2*y,np.ones(len(x))));b=x*x+y*y
    c=np.linalg.lstsq(A,b,rcond=None)[0];r=np.sqrt(max(1e-6,c[2]+c[0]**2+c[1]**2))
    fit=least_squares(lambda v:np.linalg.norm(xy-v[:2],axis=1)-v[2],[c[0],c[1],r],
                      loss='soft_l1',f_scale=1.,max_nfev=300,bounds=([-1e4,-1e4,.1],[1e4,1e4,1e4]))
    return fit.x,np.linalg.cond(A)


def _dist_circle(shape,parameters):
    yy,xx=np.indices(shape);cx,cy,r=parameters
    return np.abs(np.hypot(xx-cx,yy-cy)-r)


def peak_candidates(mask,arrays,psf,limit=5):
    residual=np.asarray(arrays['residual'],float);sigma=max(.65,psf/2.355)
    valid=np.isfinite(residual)&np.isfinite(arrays['rms'])&(arrays['rms']>0)
    smooth=ndi.gaussian_filter(np.where(valid,residual,0.),sigma)
    contrast=smooth-ndi.gaussian_filter(np.where(valid,residual,0.),sigma*2.5)
    maxima=(contrast==ndi.maximum_filter(contrast,size=max(3,int(round(psf))*2+1)))&mask&valid
    y,x=np.where(maxima&(contrast>0))
    order=sorted(range(len(x)),key=lambda i:(-contrast[y[i],x[i]],int(y[i]),int(x[i])))[:limit]
    return [dict(id='K'+str(j+1),point=[int(x[i]),int(y[i])],local_prominence=float(contrast[y[i],x[i]]),
                 meaning='local peak suggestion, not compact-source or contamination label') for j,i in enumerate(order)]


def analyse(mask,point,arrays,psf):
    mask=np.asarray(mask,bool);h,w=mask.shape;point=np.asarray(point,float)
    if point.shape!=(2,) or not np.isfinite(point).all() or not (0<=point[0]<w and 0<=point[1]<h):raise ValueError('Hint outside native image')
    if not np.isfinite(psf) or psf<=0:raise ValueError('Positive observed PSF required')
    yy,xx=np.indices(mask.shape);distance=np.hypot(xx-point[0],yy-point[1])
    if not np.any(mask&(distance<=psf)):raise ValueError('Hint not near selected structure')
    excluded=mask&(distance<=max(2.,1.5*psf));training=mask&~excluded
    xy=np.column_stack(np.where(training)[::-1]).astype(float)
    geometry=dict(status='unconstrained',excluded_pixels=int(excluded.sum()),training_pixels=int(training.sum()),
        excluded_radius_px=max(2.,1.5*psf),physical_identity_confirmed=False,
        limitation='Leave-out same-image geometry; PSF and foreground covariance uncalibrated; not a lens posterior.')
    result=dict(point=point.tolist(),geometry=geometry,proposals=[],training=training,excluded=excluded)
    if len(xy)<12 or np.linalg.norm(np.ptp(xy,axis=0))<2*psf:return result
    mean=xy.mean(axis=0);_,_,axes=np.linalg.svd(xy-mean,full_matrices=False)
    u=(xy-mean)@axes[0];v=(xy-mean)@axes[1]
    line=np.polyfit(u,v,1);quad=np.polyfit(u,v,2)
    circle,cond=_circle(xy);radial=np.linalg.norm(xy-circle[:2],axis=1)-circle[2]
    med=float(np.median(radial));width=max(psf/2.355,float(1.4826*np.median(abs(radial-med))))
    theta=np.sort(np.arctan2(xy[:,1]-circle[1],xy[:,0]-circle[0])%(2*np.pi));gaps=np.diff(np.r_[theta,theta[0]+2*np.pi])
    span=float(np.degrees(2*np.pi-gaps.max()))
    circular_distance=float(abs(np.linalg.norm(point-circle[:2])-circle[2]))
    boot=[];rng=np.random.default_rng(261126)
    cells=np.floor(xy/max(psf,1.)).astype(int);_,cellid=np.unique(cells,axis=0,return_inverse=True)
    blocks=[xy[cellid==i] for i in range(int(cellid.max())+1)]
    for _ in range(16):
        sample=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        try:
            fitted,_=_circle(sample);boot.append(abs(np.linalg.norm(point-fitted[:2])-fitted[2]))
        except (ValueError,np.linalg.LinAlgError):pass
    interval=np.percentile(boot,[10,90]).tolist() if boot else None
    model_errors={'line_rms':float(np.sqrt(np.mean((v-np.polyval(line,u))**2))),
                  'quadratic_rms':float(np.sqrt(np.mean((v-np.polyval(quad,u))**2))),
                  'circle_rms':float(np.sqrt(np.mean(radial**2)))}
    # A circle degenerates to an unconstrained huge-radius line on a short/straight support.
    stable=bool(span>=35 and circle[2]<5*max(h,w) and len(boot)>=12 and
                interval[1]-interval[0]<2*max(width,psf) and cond<1e7)
    a=(point-mean)@axes[0];extrapolation=bool(a<u.min() or a>u.max())
    folds=np.arange(len(blocks))%3;scores={k:[] for k in ('circle','quadratic','line')}
    for fold in range(3):
        train=np.concatenate([b for i,b in enumerate(blocks) if folds[i]!=fold]);test=np.concatenate([b for i,b in enumerate(blocks) if folds[i]==fold])
        if len(train)<8 or len(test)<3:continue
        try:
            fit,_=_circle(train);scores['circle'].append(float(np.median(abs(np.linalg.norm(test-fit[:2],axis=1)-fit[2]))))
            tu=(train-mean)@axes[0];tv=(train-mean)@axes[1];vu=(test-mean)@axes[0];vv=(test-mean)@axes[1]
            for name,degree in [('line',1),('quadratic',2)]:
                coefficients=np.polyfit(tu,tv,degree);derivative=np.polyval(np.polyder(coefficients),vu)
                scores[name].append(float(np.median(abs(vv-np.polyval(coefficients,vu))/np.sqrt(1+derivative**2))))
        except (ValueError,np.linalg.LinAlgError):continue
    cv={k:float(np.median(v)) if v else None for k,v in scores.items()}
    chosen=min((k for k,v in cv.items() if v is not None),key=lambda k:cv[k],default='circle')
    if cv['line'] is not None and cv[chosen] is not None and cv['line']<=cv[chosen]+.15*psf:chosen='line'
    # Circular interpolation must be supported in angular position, not just PCA projection.
    # The shortest containing angular interval excludes the largest unobserved gap.
    start=theta[(int(np.argmax(gaps))+1)%len(theta)]
    query_angle=np.arctan2(point[1]-circle[1],point[0]-circle[0])%(2*np.pi)
    angular_extrapolation=bool((query_angle-start)%(2*np.pi)>2*np.pi-gaps.max())
    projection_extrapolation=extrapolation
    if chosen=='circle':extrapolation=angular_extrapolation;stable=stable and not extrapolation
    geometry.update(status='measured' if stable else 'unconstrained',circle=dict(center=circle[:2].tolist(),radius=float(circle[2]),
        angular_span_deg=span,robust_width_px=width),peak_distance_px=circular_distance,
        peak_distance_psf=circular_distance/psf,circle_bootstrap_distance_10_90_px=interval,
        support_models=model_errors,point_outside_training_projection=projection_extrapolation,
        point_outside_observed_track=extrapolation,circle_angular_extrapolation=angular_extrapolation,
        lens_center_used_for_fit=False,flux_weighted=False,classification='morphology_only',
        selected_track=chosen,heldout_psf_cell_errors_px=cv,
        bootstrap='16 PSF-sized block resamples; diagnostic not calibrated confidence')
    result['distance_map']=_dist_circle(mask.shape,circle)
    if chosen in ('quadratic','line'):
        coefficients=quad if chosen=='quadratic' else line
        query=np.column_stack((xx.ravel(),yy.ravel()))-mean
        qu=query@axes[0];qv=query@axes[1];slope=np.polyval(np.polyder(coefficients),qu)
        dist=(abs(qv-np.polyval(coefficients,qu))/np.sqrt(1+slope*slope)).reshape(mask.shape)
        width=max(psf/2.355,float(np.percentile(dist[training],68)))
        result['distance_map']=dist
        geometry['peak_distance_px']=float(abs((point-mean)@axes[1]-np.polyval(coefficients,a))/np.sqrt(1+np.polyval(np.polyder(coefficients),a)**2))
        geometry['peak_distance_psf']=geometry['peak_distance_px']/psf
        stable=bool(np.ptp(u)>3*psf and not extrapolation and cv[chosen] is not None and cv[chosen]<psf)
        geometry['status']='measured' if stable else 'unconstrained'
    geometry['selected_track_width_px']=width
    candidates=[]
    # Candidate partitions, never a decision to reject. Both pieces remain observable.
    outside=mask&(result['distance_map']>max(2.0*width,psf)) if stable and not extrapolation else np.zeros(mask.shape,bool)
    labels,n=ndi.label(outside,np.ones((3,3)))
    if n:
        candidate_labels=[i for i in range(1,n+1) if np.any((labels==i)&excluded)]
        separated=np.isin(labels,candidate_labels)
        if separated.any() and (mask&~separated).sum()>=5:
            candidates.append(dict(method='leave_peak_out_'+chosen+'_band',kept=mask&~separated,separated=separated,
                                   interpretation='off-band component; not identified as foreground'))
    # Independent intensity-based partition. It may split a genuine on-arc knot.
    try:
        from skimage.segmentation import watershed
        residual=np.where(np.isfinite(arrays['residual']),arrays['residual'],0.)
        smooth=ndi.gaussian_filter(residual,max(.6,psf/3))
        marker=np.zeros(mask.shape,np.int32)
        peak=np.argmin(np.where(mask,distance,np.inf));py,px=np.unravel_index(peak,mask.shape);marker[py,px]=1
        far=training&(distance>2*psf)
        if far.any():
            second=np.argmax(np.where(far,smooth,-np.inf));sy,sx=np.unravel_index(second,mask.shape);marker[sy,sx]=2
            labels=watershed(-smooth,marker,mask=mask,connectivity=np.ones((3,3)))
            separated=(labels==1)&mask;kept=mask&~separated
            if separated.any() and kept.sum()>=5:
                candidates.append(dict(method='seeded_residual_watershed',kept=kept,separated=separated,
                    interpretation='two seeded intensity basins; no claim of physical independence'))
    except ImportError:
        geometry['watershed_status']='unavailable_dependency_no_install'
    # Deduplicate exact partitions and provide comparable observed pixel sums, not confidence.
    seen=set()
    for c in candidates:
        key=c['separated'].tobytes()
        if key in seen:continue
        seen.add(key)
        def measure(m):
            rms=np.asarray(arrays['rms'])[m];noise=np.sqrt(np.square(rms).sum())
            return dict(pixels=int(m.sum()),raw_sum=float(np.asarray(arrays['data'])[m].sum()),
                        residual_diagonal_snr=float(np.asarray(arrays['residual'])[m].sum()/noise) if noise else None)
        c['kept_measurement']=measure(c['kept']);c['separated_measurement']=measure(c['separated'])
        result['proposals'].append(c)
    return result
