"""Read-only geometry on the positive support of a frozen region.

No image discovery, gap filling, new science mask or physical grouping. The
skeleton is a measurement scaffold; its paths are observational hypotheses.
"""
import hashlib
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

VERSION='frozen_positive_support_ridge_v1'


def measure_ridge(mask,residual,rms,center,psf,role='B'):
    if role=='T':return dict(status='local_only',reason='Mixed T is not one arc',physical_identity_confirmed=False)
    mask=np.asarray(mask,bool);residual=np.asarray(residual,float);rms=np.asarray(rms,float)
    support=mask&np.isfinite(residual)&np.isfinite(rms)&(rms>0)&(residual>0)
    labels,count=ndi.label(support,structure=np.ones((3,3)));skeleton=skeletonize(support,method='zhang')
    yy,xx=np.where(skeleton);n=len(xx)
    if n<2:return dict(status='unavailable',reason='No resolved positive-support route',positive_components=count,physical_identity_confirmed=False)
    index=np.full(mask.shape,-1,int);index[yy,xx]=np.arange(n);a=[];b=[];weight=[]
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        ny=yy+dy;nx=xx+dx;valid=(ny>=0)&(ny<mask.shape[0])&(nx>=0)&(nx<mask.shape[1]);i=np.where(valid)[0];j=index[ny[valid],nx[valid]];good=j>=0;i=i[good];j=j[good]
        if dy and dx:
            # Avoid artificial triangular shortcuts at right-angle corners.
            good=~(skeleton[yy[i],xx[j]]|skeleton[yy[j],xx[i]]);i=i[good];j=j[good]
        a.extend(i.tolist());b.extend(j.tolist());weight.extend([math.hypot(dx,dy)]*len(i))
    graph=csr_matrix((weight+weight,(a+b,b+a)),shape=(n,n));best=None
    for component in range(1,count+1):
        vertices=np.flatnonzero(labels[yy,xx]==component)
        if len(vertices)<2:continue
        seed=int(vertices[0]);dist=dijkstra(graph,directed=False,indices=seed);end=int(vertices[np.argmax(dist[vertices])])
        dist,predecessors=dijkstra(graph,directed=False,indices=end,return_predecessors=True);start=int(vertices[np.argmax(dist[vertices])]);length=float(dist[start])
        if not math.isfinite(length) or length<=0:continue
        route=[start];cur=start
        while cur!=end:
            cur=int(predecessors[cur])
            if cur<0:raise ValueError('Disconnected route in one observed component')
            route.append(cur)
        if best is None or length>best[0]:best=(length,route,component)
    if best is None:return dict(status='unavailable',reason='Isolated skeleton pixels',positive_components=count,physical_identity_confirmed=False)
    length,route,component=best;route=np.array(route);xy=np.column_stack((xx[route],yy[route])).astype(float)
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1);along=np.r_[0.,np.cumsum(ds)];angles=[]
    for i,p in enumerate(xy):
        lo=max(0,int(np.searchsorted(along,along[i]-psf/2,'left')));hi=min(len(xy)-1,int(np.searchsorted(along,along[i]+psf/2,'right')))
        tangent=xy[hi]-xy[lo];radius=p-np.asarray(center);den=np.linalg.norm(tangent)*np.linalg.norm(radius)
        if den>0:
            cosine=float(np.clip(abs(tangent@np.array([-radius[1],radius[0]]))/den,0,1));angles.append(2*cosine*cosine-1)
    local_width=2*ndi.distance_transform_edt(support)[yy[route],xx[route]];width=float(np.median(local_width))
    circle=[];line=[];relative=xy-np.array(center);r=np.linalg.norm(relative,axis=1)
    # Geometric leave-block prediction, not a noise-calibrated p-value: the
    # frozen support itself was discovered using the original observations.
    block=np.floor(along/psf).astype(int)%3
    for fold in range(3):
        train=block!=fold;check=block==fold
        if train.sum()<2 or not check.any():continue
        radius=float(np.mean(r[train]));circle.extend((r[check]-radius)**2)
        mean=xy[train].mean(axis=0);_,_,vectors=np.linalg.svd(xy[train]-mean,full_matrices=False);normal=vectors[-1]
        line.extend(((xy[check]-mean)@normal)**2)
    selected=labels==component;variance=float(np.square(rms[selected]).sum());snr=float(residual[selected].sum()/math.sqrt(variance)) if variance>0 else None
    angles_all=np.sort(np.mod(np.arctan2(yy[labels[yy,xx]==component]-center[1],xx[labels[yy,xx]==component]-center[0]),2*np.pi))
    span=float(2*np.pi-np.diff(np.r_[angles_all,angles_all[0]+2*np.pi]).max()) if len(angles_all)>1 else 0.
    return dict(version=VERSION,status='measured',length_psf=length/psf,width_psf=width/psf,elongation=length/max(width,psf),
        tangent_cos2=float(np.mean(angles)) if angles else None,circle_over_line_gain=float((np.mean(line)-np.mean(circle))/(psf*psf)) if circle else None,
        bend_psf=float(math.sqrt(max(0.,np.mean(line)))/psf) if line else None,
        enclosing_angle_deg=math.degrees(span),component_snr=snr,snr_per_psf_length=snr/math.sqrt(max(length/psf,1.)) if snr is not None else None,
        radius_psf=float(np.median(r)/psf),positive_components=count,path_vertices=len(route),path_xy=xy.astype(int).tolist(),
        path_on_positive_support=bool(np.all(support[yy[route],xx[route]])),support_sha256=hashlib.sha256(support.astype(np.uint8).tobytes()).hexdigest(),
        physical_identity_confirmed=False,
        scope='Two-sweep lower-bound geodesic on one positive observed component; not an exact arbitrary-graph diameter or total ring circumference. Pixel adjacency is not same-source evidence. Width is footprint-dependent, observed not deconvolved; original masks unchanged.')
