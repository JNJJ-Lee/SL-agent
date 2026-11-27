"""Read-only geometry of exact observed supports; no merge or grading policy.

Endpoints are endpoints of an 8-neighbour skeleton representation. A sampling
partition can cut a continuous support: support contacts are flagged, while
assignment of that contact to a specific endpoint may remain unresolved.
Graph length and pixel-centre distance are not luminous arc length or dark-gap
width. Neither contact, alignment nor a loop establishes physical identity.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from scipy.ndimage import label, binary_dilation
from scipy.spatial import cKDTree
from scipy import __version__ as scipy_version
from skimage import __version__ as skimage_version
from skimage.morphology import skeletonize

VERSION='observed_support_geometry_v2'
SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OFFSETS=tuple((dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy,dx)!=(0,0))


def _mask(value,shape=None):
    a=np.asarray(value)
    if a.ndim!=2 or not a.size or not np.isin(a,(0,1)).all() or shape is not None and a.shape!=shape:
        raise ValueError('Finite binary 2D supports in one exact frame required')
    return a.astype(bool,copy=True)


def _hash(mask):return hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()


def _context(mask,psf,center,full_support,analysis_domain,baseline_psf):
    mask=_mask(mask)
    if not mask.any():raise ValueError('Empty support has no measurable geometry')
    center=np.asarray(center,float)
    if center.shape!=(2,) or not np.isfinite(center).all():raise ValueError('Finite native XY centre required')
    if not np.isfinite(psf) or psf<=0 or not np.isfinite(baseline_psf) or baseline_psf<=0:
        raise ValueError('Positive PSF and estimator baseline required')
    full=mask.copy() if full_support is None else _mask(full_support,mask.shape)
    domain=np.ones_like(mask) if analysis_domain is None else _mask(analysis_domain,mask.shape)
    if np.any(mask&~full) or np.any(mask&~domain):raise ValueError('Selected support escapes declared support/domain')
    binding=dict(version=VERSION,source_sha256=SOURCE_SHA256,shape=list(mask.shape),mask_sha256=_hash(mask),
                 full_support_sha256=_hash(full),analysis_domain_sha256=_hash(domain),
                 center_xy=center.tolist(),psf_fwhm_px=float(psf),baseline_psf=float(baseline_psf),
                 numpy_version=np.__version__,scipy_version=scipy_version,skimage_version=skimage_version)
    return mask,center,full,domain,binding


def _graph(skeleton):
    points={tuple(map(int,p)) for p in np.argwhere(skeleton)}
    return {p:tuple(sorted((p[0]+dy,p[1]+dx) for dy,dx in OFFSETS if (p[0]+dy,p[1]+dx) in points)) for p in sorted(points)}


def _support_contacts(mask,full,domain):
    other=binary_dilation(full&~mask,np.ones((3,3),bool))&mask
    image_edge=np.zeros_like(mask);image_edge[[0,-1],:]=True;image_edge[:,[0,-1]]=True
    scope_edge=binary_dilation(~domain,np.ones((3,3),bool),border_value=1)&mask
    return dict(other_observed_support=bool(other.any()),other_support_interface_pixels=int(other.sum()),
                image_boundary=bool((mask&image_edge).any()),image_boundary_pixels=int((mask&image_edge).sum()),
                analysis_boundary=bool(scope_edge.any()),analysis_boundary_pixels=int(scope_edge.sum()))


def _endpoint_contact_status(local,whole_support):
    if local:return 'confirmed_local_adjacency'
    return 'unresolved_endcap_assignment' if whole_support else 'not_present_in_support'


def _endpoint(point,graph,psf,baseline_psf,mask,full,domain,contacts):
    chain=[point];length=0.;previous=None;current=point;target=psf*baseline_psf
    while length<target:
        neighbours=[p for p in graph[current] if p!=previous]
        if len(neighbours)!=1 or current!=point and len(graph[current])!=2:break
        nxt=neighbours[0]
        if nxt in chain:break
        length+=math.dist(current,nxt);chain.append(nxt);previous,current=current,nxt
    xy=np.asarray([(x,y) for y,x in chain],float)
    tangent=None;outward=None;variance=None;reason=None
    if len(xy)>=2:
        centred=xy-xy.mean(axis=0);covariance=centred.T@centred/len(xy)
        values,vectors=np.linalg.eigh(covariance);variance=values.tolist()
        tolerance=np.finfo(float).eps*max(float(values[-1]),np.finfo(float).tiny)
        if values[-1]-values[0]>tolerance:
            axis=vectors[:,-1];tangent=axis.tolist();guide=xy[0]-xy[1:].mean(axis=0)
            projection=float(axis@guide)
            if abs(projection)>np.finfo(float).eps*max(float(np.linalg.norm(guide)),np.finfo(float).tiny):
                outward=(axis if projection>0 else -axis).tolist()
            else:reason='outward_sign_indeterminate'
        else:reason='no_distinct_principal_axis'
    else:reason='no_unbranched_baseline'
    h,w=mask.shape;y,x=point
    near_image_edge=not(0<y<h-1 and 0<x<w-1)
    touches_domain=near_image_edge or any(not domain[y+dy,x+dx] for dy,dx in OFFSETS if 0<=y+dy<h and 0<=x+dx<w)
    cut=any(full[y+dy,x+dx] and not mask[y+dy,x+dx] for dy,dx in OFFSETS if 0<=y+dy<h and 0<=x+dx<w)
    return dict(xy=[x,y],tangent_direction_xy=tangent,outward_direction_xy=outward,
                tangent_eigenvalues_px2=variance,direction_limitation=reason,
                requested_baseline_px=float(target),actual_baseline_px=float(length),baseline_reached=bool(length>=target),
                baseline_native_xy=xy.tolist(),local_image_boundary_adjacency=near_image_edge,
                local_analysis_boundary_adjacency=touches_domain,local_other_support_adjacency=bool(cut),
                partition_cut_status=_endpoint_contact_status(cut,contacts['other_observed_support']),
                image_boundary_status=_endpoint_contact_status(near_image_edge,contacts['image_boundary']),
                analysis_boundary_status=_endpoint_contact_status(touches_domain,contacts['analysis_boundary']),
                endpoint_contact_limitation='A skeleton endpoint may retract inside thick support; whole-support contact is exact, assignment to this endcap may be unresolved.',
                physical_endpoint_established=False)


def support_geometry(mask,*,psf_fwhm,center_xy,full_support=None,analysis_domain=None,baseline_psf=1.):
    mask,center,full,domain,binding=_context(mask,psf_fwhm,center_xy,full_support,analysis_domain,baseline_psf)
    skeleton=skeletonize(mask.copy());graph=_graph(skeleton)
    xy=np.argwhere(mask)[:,::-1].astype(float);centroid=xy.mean(axis=0);relative=centroid-center
    _,count=label(mask,np.ones((3,3),bool));skeleton_labels,n_skeleton=label(skeleton,np.ones((3,3),bool))
    contacts=_support_contacts(mask,full,domain)
    endpoints=[_endpoint(p,graph,psf_fwhm,baseline_psf,mask,full,domain,contacts) for p in graph if len(graph[p])==1]
    closed=0
    for k in range(1,n_skeleton+1):
        component=[p for p in graph if skeleton_labels[p]==k]
        if component and all(len(graph[p])==2 for p in component):closed+=1
    total_length=sum(math.dist(p,q) for p in graph for q in graph[p] if q>p)
    return dict(status='measured_geometry',schema=VERSION,binding=binding,
                binding_sha256=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest(),
                selected_pixels=int(mask.sum()),connected_components=int(count),
                centroid_xy=centroid.tolist(),centroid_relative_xy=relative.tolist(),
                centroid_definition='unweighted selected pixel centres; not flux/source centroid',
                centroid_radius_px=float(np.linalg.norm(relative)),median_pixel_radius_px=float(np.median(np.linalg.norm(xy-center,axis=1))),
                skeleton_pixels=len(graph),skeleton_edge_length_px=float(total_length),
                skeleton_edge_length_definition='sum of unique 8-neighbour thinned-support graph edges; not luminous arc length',
                isolated_skeleton_pixels=sum(len(v)==0 for v in graph.values()),
                branch_vertices=sum(len(v)>2 for v in graph.values()),closed_skeleton_components=closed,
                support_contacts=contacts,endpoints=endpoints,physical_ring_established=False,same_image_established=False,
                limitations=['Support topology is a processing description, not source topology.',
                             'Short or partition-cut endpoint directions remain descriptors, not resolved physical tangents.',
                             'baseline_psf is an explicit estimator scale, not a same-image acceptance threshold.'])


def _angle(a,b,axial=False):
    if a is None or b is None:return None
    a=np.asarray(a,float);b=np.asarray(b,float);norm=np.linalg.norm(a)*np.linalg.norm(b)
    if norm==0:return None
    cosine=float(a@b/norm)
    return math.degrees(math.acos(float(np.clip(abs(cosine) if axial else cosine,-1,1))))


def pair_geometry(a,b,*,psf_fwhm,center_xy,full_support=None,analysis_domain=None,baseline_psf=1.):
    a=_mask(a);b=_mask(b,a.shape)
    full=(a|b) if full_support is None else full_support
    kwargs=dict(psf_fwhm=psf_fwhm,center_xy=center_xy,full_support=full,analysis_domain=analysis_domain,baseline_psf=baseline_psf)
    ga=support_geometry(a,**kwargs);gb=support_geometry(b,**kwargs)
    ax=np.argwhere(a)[:,::-1].astype(float);bx=np.argwhere(b)[:,::-1].astype(float)
    distances,indices=cKDTree(bx).query(ax);which=int(np.argmin(distances));distance=float(distances[which])
    pairs=[]
    for ea in ga['endpoints']:
        for eb in gb['endpoints']:
            direction=np.asarray(eb['xy'],float)-np.asarray(ea['xy'],float)
            pairs.append(dict(a_xy=ea['xy'],b_xy=eb['xy'],distance_px=float(np.linalg.norm(direction)),
                              distance_psf=float(np.linalg.norm(direction)/psf_fwhm),
                              tangent_axial_difference_deg=_angle(ea['tangent_direction_xy'],eb['tangent_direction_xy'],True),
                              a_outward_to_connection_deg=_angle(ea['outward_direction_xy'],direction),
                              b_outward_to_connection_deg=_angle(eb['outward_direction_xy'],-direction),
                              a_baseline_reached=ea['baseline_reached'],b_baseline_reached=eb['baseline_reached'],
                              a_partition_cut_status=ea['partition_cut_status'],b_partition_cut_status=eb['partition_cut_status'],
                              connection_is_detected_signal=False))
    binding=dict(version=VERSION,a_binding=ga['binding_sha256'],b_binding=gb['binding_sha256'])
    return dict(schema=VERSION,binding_sha256=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest(),
                a=ga,b=gb,overlap_pixels=int((a&b).sum()),union_pixels=int((a|b).sum()),
                minimum_pixel_center_distance_px=distance,minimum_pixel_center_distance_psf=distance/psf_fwhm,
                representative_nearest_pixel_centres_xy=[ax[which].tolist(),bx[int(indices[which])].tolist()],
                minimum_distance_is_dark_gap_width=False,nearest_pair_may_have_ties=True,
                endpoint_pairs=pairs,same_image_established=False,
                limitations=['All endpoint combinations are geometric descriptors, not all lens-system hypotheses.',
                             'Sampling partitions can create endpoints on an otherwise continuous selected support.',
                             'No signal, colour, physical correspondence, merge decision or ABC is inferred here.'])
