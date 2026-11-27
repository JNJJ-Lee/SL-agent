"""PSF-scale signal parts inside a frozen, learned support mask.

Every support pixel is retained either as a measured signal part or uncertain
support. Spatial parts do not establish source identity, lensing, or a ring.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import heapq
import json
import numpy as np
from scipy import ndimage as ndi

CONNECTIVITY=np.ones((3,3),dtype=np.uint8)
NEIGHBOURS=tuple((dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx)
CONFIG=Path(__file__).resolve().parents[1]/'models/structure_expression.json'

def mask_hash(mask):
    return hashlib.sha256(np.ascontiguousarray(mask,dtype=np.uint8).tobytes()).hexdigest()

def signal_map(residual,rms,sigma):
    radius=max(1,int(np.ceil(4*sigma)));v=np.arange(-radius,radius+1,dtype=float)
    kernel=np.exp(-v*v/(2*sigma*sigma));kernel/=kernel.sum()
    def filt(a,k):
        return ndi.convolve1d(ndi.convolve1d(a,k,axis=0,mode='reflect'),k,axis=1,mode='reflect')
    # Nominal propagated RMS; correlated noise and subtraction systematics are
    # NOT included. Values are signal coordinates, not calibrated p-values.
    return filt(residual,kernel)/np.sqrt(np.maximum(filt(rms*rms,kernel*kernel),np.finfo(float).tiny))

def _basins(signal,mask,psf,params):
    """Deterministic maximin watershed and prominence/saddle merging."""
    radius=max(1,int(np.ceil(psf*params['peak_distance_psf'])))
    yy,xx=np.ogrid[-radius:radius+1,-radius:radius+1]
    footprint=xx*xx+yy*yy<=radius*radius
    inside=np.where(mask,signal,-np.inf)
    maxima=mask&(inside==ndi.maximum_filter(inside,footprint=footprint,mode='constant',cval=-np.inf))
    regions,n=ndi.label(maxima,CONNECTIVITY)
    seeds=[]
    for i in range(1,n+1):
        y,x=np.where(regions==i);j=np.argmax(signal[y,x]);seeds.append((float(signal[y[j],x[j]]),int(y[j]),int(x[j])))
    seeds.sort(key=lambda p:(-p[0],p[1],p[2]))
    owner=np.zeros(mask.shape,np.int32);capacity=np.full(mask.shape,-np.inf);distance=np.full(mask.shape,np.iinfo(np.int32).max,np.int32)
    fixed=np.zeros(mask.shape,bool);queue=[]
    for i,(peak,y,x) in enumerate(seeds,1):
        owner[y,x]=i;fixed[y,x]=True;capacity[y,x]=peak;distance[y,x]=0
        heapq.heappush(queue,(-peak,0,i,y,x))
    h,w=mask.shape
    while queue:
        neg,d,label,y,x=heapq.heappop(queue);cap=-neg
        if owner[y,x]!=label or capacity[y,x]!=cap or distance[y,x]!=d:continue
        for dy,dx in NEIGHBOURS:
            ny,nx=y+dy,x+dx
            if not (0<=ny<h and 0<=nx<w and mask[ny,nx]) or fixed[ny,nx]:continue
            new=min(cap,float(signal[ny,nx]));nd=d+1
            if new>capacity[ny,nx] or (new==capacity[ny,nx] and (nd<distance[ny,nx] or (nd==distance[ny,nx] and label<owner[ny,nx]))):
                capacity[ny,nx]=new;distance[ny,nx]=nd;owner[ny,nx]=label
                heapq.heappush(queue,(-new,nd,label,ny,nx))
    saddles={}
    for y,x in zip(*np.where(mask)):
        for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
            ny,nx=y+dy,x+dx
            if not (0<=ny<h and 0<=nx<w and mask[ny,nx]):continue
            a,b=sorted((int(owner[y,x]),int(owner[ny,nx])))
            if a!=b:saddles[a,b]=max(saddles.get((a,b),-np.inf),min(float(signal[y,x]),float(signal[ny,nx])))
    parent=list(range(len(seeds)+1));heights=[0.]+[s[0] for s in seeds]
    def root(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for (a,b),saddle in sorted(saddles.items(),key=lambda item:(-item[1],item[0])):
        a,b=root(a),root(b)
        if a==b:continue
        low=min(heights[a],heights[b])
        if low-saddle<params['prominence'] or saddle>=params['saddle_fraction']*low:
            if heights[a]<heights[b] or (heights[a]==heights[b] and a>b):a,b=b,a
            parent[b]=a
    mapping=np.array([root(i) for i in range(len(seeds)+1)],np.int32)
    merged=mapping[owner]
    connections={}
    for (a,b),s in saddles.items():
        a,b=sorted((root(a),root(b)))
        if a!=b:connections[a,b]=max(connections.get((a,b),-np.inf),s)
    return merged,seeds,connections

def _measure(mask,residual,rms,signal,center,psf):
    y,x=np.where(mask);flux=np.maximum(residual[mask],0);weight=flux if flux.sum()>0 else np.ones(len(x))
    cx,cy=np.average(np.column_stack([x,y]),axis=0,weights=weight)
    cov=np.cov(np.column_stack([x,y]),rowvar=False,bias=True) if len(x)>1 else np.zeros((2,2))
    eigen=np.linalg.eigvalsh(cov);ratio=float(np.sqrt(eigen[1]/eigen[0])) if eigen[0]>1e-8 else None
    radii=np.hypot(x-center[0],y-center[1]);angles=np.sort(np.mod(np.arctan2(y-center[1],x-center[0]),2*np.pi))
    center_in_mask=(0<=round(center[1])<mask.shape[0] and 0<=round(center[0])<mask.shape[1] and bool(mask[round(center[1]),round(center[0])]))
    span=float(np.degrees(2*np.pi-np.diff(np.r_[angles,angles[0]+2*np.pi]).max())) if len(x)>=3 and ratio is not None and not center_in_mask else None
    return dict(pixels=int(len(x)),mask_sha256=mask_hash(mask),centroid_xy=[float(cx),float(cy)],
        bbox_xyxy=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)],axis_ratio=ratio,
        angular_span_deg=span,angular_span_is_ring_evidence=False,
        angular_span_unavailable_reason=('contains_reference_center' if center_in_mask else 'rank_deficient_or_too_few_pixels') if span is None else None,
        radius_min_px=float(radii.min()),radius_max_px=float(radii.max()),psf_fwhm_px=float(psf),
        positive_residual_fraction=float(np.mean(residual[mask]>0)),nominal_aperture_snr=float(residual[mask].sum()/np.sqrt((rms[mask]**2).sum())),
        signal_peak=float(signal[mask].max()),physical_identity='unresolved')

def decompose_support(residual,rms,support,center_xy,psf_fwhm,parameters):
    residual=np.asarray(residual,float);rms=np.asarray(rms,float);raw=np.asarray(support)
    if residual.ndim!=2 or rms.shape!=residual.shape or raw.shape!=residual.shape or not np.isin(raw,[0,1]).all():raise ValueError('Matching 2D scientific arrays and binary support required')
    if not np.isfinite(residual).all() or not np.isfinite(rms).all() or np.any(rms<=0):raise ValueError('Finite residual and positive RMS required')
    if not np.isfinite(psf_fwhm) or psf_fwhm<=0 or len(center_xy)!=2 or not np.isfinite(center_xy).all():raise ValueError('Finite center and positive PSF required')
    required=('sigma_psf','peak_distance_psf','prominence','saddle_fraction','edge_fraction','edge_floor')
    if set(parameters)!=set(required) or not np.isfinite([parameters[k] for k in required]).all():raise ValueError('Invalid expression parameters')
    if parameters['sigma_psf']<=0 or parameters['peak_distance_psf']<=0 or parameters['prominence']<0 or not 0<=parameters['saddle_fraction']<1 or not 0<=parameters['edge_fraction']<1:raise ValueError('Expression parameters outside domain')
    support=raw.astype(bool);signal=signal_map(residual,rms,max(.5,psf_fwhm/2.355*parameters['sigma_psf']))
    parents,n=ndi.label(support,CONNECTIVITY);labels=np.zeros(support.shape,np.int32);basin_labels=np.zeros_like(labels)
    parent_rows=[];parts=[];relations=[];next_basin=0
    for pid,cut in enumerate(ndi.find_objects(parents),1):
        pm=parents[cut]==pid;s=signal[cut];basins,seeds,connections=_basins(s,pm,psf_fwhm,parameters)
        children=[];basin_parts={};global_basins={}
        for basin in sorted(set(np.unique(basins))-{0}):
            next_basin+=1;global_basins[int(basin)]=next_basin
            basin_labels[cut][basins==basin]=next_basin
            peak=seeds[basin-1][0];level=(max(parameters['edge_floor'],parameters['edge_fraction']*max(peak,0.)) if parameters['edge_fraction']>0 else parameters['edge_floor'])
            measured=(basins==basin)&(s>level)
            component,count=ndi.label(measured,CONNECTIVITY);basin_parts[int(basin)]=[]
            for child in range(1,count+1):
                label=len(parts)+1;mask=np.zeros_like(support);mask[cut]=component==child
                labels[mask]=label;row=_measure(mask,residual,rms,signal,center_xy,psf_fwhm)
                py,px=np.where(mask);maximum=int(np.argmax(signal[mask]))
                row.update(id=f'P{pid}.S{len(children)+1}',label=label,parent_id=f'P{pid}',basin_label=next_basin,
                    mask_key='structure_signal_labels',boundary_level=float(level),
                    boundary_model='local_peak_fraction_with_noise_floor',
                    peak_xy=[int(px[maximum]),int(py[maximum])],
                    basin_peak_xy=[int(seeds[basin-1][2]+cut[1].start),int(seeds[basin-1][1]+cut[0].start)])
                parts.append(row);children.append(row['id']);basin_parts[int(basin)].append(row['id'])
            ids=basin_parts[int(basin)]
            for a in range(len(ids)):
                for b in range(a+1,len(ids)):
                    relations.append(dict(parent_id=f'P{pid}',kind='boundary_disconnect',parts_a=[ids[a]],parts_b=[ids[b]],
                        saddle_signal=None,saddle_signal_upper_bound=float(level),physical_grouping='unresolved',same_support_parent=True))
        # Relations express measured saddles, never a mandatory physical split.
        for (a,b),saddle in sorted(connections.items()):
            low=min(seeds[a-1][0],seeds[b-1][0])
            relations.append(dict(parent_id=f'P{pid}',kind='peak_saddle',basin_a=global_basins[a],basin_b=global_basins[b],
                parts_a=basin_parts[a],parts_b=basin_parts[b],saddle_signal=float(saddle),
                prominence_signal=float(low-saddle),saddle_to_lower_peak=float(saddle/low) if low>0 else None,
                physical_grouping='unresolved',same_support_parent=True))
        parent_mask=parents==pid
        parent_rows.append(dict(id=f'P{pid}',label=pid,mask_key='structure_support_labels',pixels=int(pm.sum()),mask_sha256=mask_hash(parent_mask),
            children=children,uncertain_pixels=int((parent_mask&(labels==0)).sum()),geometry_role='support_only_not_ring_evidence'))
    uncertain=support&(labels==0)
    assert np.array_equal((labels>0)|uncertain,support)
    return dict(schema='structure_expression_v1',parameters=dict(parameters),parents=parent_rows,parts=parts,relations=relations,
        inference_reads_human_masks=False,physical_grouping='unresolved',grade_changed=False,
        limits=['Parts are spatial signal subregions, not arc or image identities.','Uncertain support is retained, not vetoed as noise.',
                'Nominal RMS propagation excludes correlated noise and subtraction systematics.','Parent mask angular extent must not be used as ring evidence.'],
        arrays=dict(structure_support_labels=parents.astype(np.int32),structure_basin_labels=basin_labels,
                    structure_signal_labels=labels,structure_uncertain_mask=uncertain.astype(np.uint8),structure_signal_coordinate=signal.astype(np.float32)))

def _express_selected_boundary(document,arrays):
    """Partition the exact accepted boundary; do not impose another edge cut.

    Peak basins are sampling regions only. Their contact never certifies a
    single physical image, and original wide support remains available.
    """
    from .structure_measurement import _psf_width
    from .structure_support import array_sha
    diagnostic=document.supplementary_diagnostics['structure_boundary']
    versioned={k:v for k,v in diagnostic.items() if k!='measurement_version_digest'}
    if hashlib.sha256(json.dumps(versioned,sort_keys=True,allow_nan=False).encode()).hexdigest()!=diagnostic.get('measurement_version_digest'):
        raise ValueError('Boundary provenance version binding mismatch')
    for key,digest in diagnostic['input_array_hashes'].items():
        if key not in arrays or array_sha(arrays[key])!=digest:raise ValueError('Boundary science input hash binding mismatch')
    for key,digest in diagnostic['derived_array_hashes'].items():
        if key not in arrays or array_sha(arrays[key])!=digest:raise ValueError('Derived boundary hash binding mismatch')
    width=_psf_width(arrays['psf']) if 'psf' in arrays else 3.
    original=np.asarray(arrays['structure_original_pixel_mask'],bool)
    selected=np.asarray(arrays['structure_pixel_mask'],bool)
    basins=np.asarray(arrays['structure_boundary_basin_labels'],np.int32)
    signal=np.asarray(arrays['structure_boundary_signal_coordinate'])
    retained=np.asarray(arrays['structure_boundary_retained_mask'],bool)
    if selected.shape!=original.shape or np.any(selected&~original) or np.any(selected&(basins==0)):
        raise ValueError('Unbound selected boundary or peak partition')
    parent_labels,n=ndi.label(original,CONNECTIVITY);labels=np.zeros_like(parent_labels,np.int32)
    parts=[];parents=[];relations=[]
    for pid in range(1,n+1):
        parent=parent_labels==pid;children=[]
        for bid in sorted(set(np.unique(basins[parent&selected]))-{0}):
            fragments,count=ndi.label(parent&selected&(basins==bid),CONNECTIVITY)
            basin_children=[]
            for number in range(1,count+1):
                mask=fragments==number;label=len(parts)+1;labels[mask]=label
                row=_measure(mask,arrays['residual'],arrays['rms'],signal,document.nucleus_xy,width)
                yy,xx=np.where(mask);peak=int(np.argmax(signal[mask]));identifier=f'P{pid}.S{len(children)+1}'
                row.update(id=identifier,label=label,parent_id=f'P{pid}',basin_label=int(bid),
                    mask_key='structure_signal_labels',boundary_level=None,
                    boundary_model='local_relative_guarded_exact_selection',peak_xy=[int(xx[peak]),int(yy[peak])],
                    basin_peak_xy=[int(xx[peak]),int(yy[peak])],
                    constraint_retained_pixels=int((mask&retained).sum()),
                    constraint_pixels_are_positive_evidence=False)
                parts.append(row);children.append(identifier);basin_children.append(identifier)
            for a in range(len(basin_children)):
                for b in range(a+1,len(basin_children)):
                    relations.append(dict(parent_id=f'P{pid}',kind='boundary_disconnect',
                        parts_a=[basin_children[a]],parts_b=[basin_children[b]],
                        saddle_signal=None,physical_grouping='unresolved',same_support_parent=True))
        parents.append(dict(id=f'P{pid}',label=pid,mask_key='structure_support_labels',pixels=int(parent.sum()),
            mask_sha256=mask_hash(parent),children=children,uncertain_pixels=int((parent&~selected).sum()),
            geometry_role='support_only_not_ring_evidence'))
    # Explicitly record adjacent sampling parts, without promoting continuity to identity.
    contacts={}
    for y,x in zip(*np.where(selected)):
        for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
            yy,xx=y+dy,x+dx
            if not (0<=yy<labels.shape[0] and 0<=xx<labels.shape[1] and selected[yy,xx]):continue
            a,b=sorted((int(labels[y,x]),int(labels[yy,xx])))
            if a!=b:contacts[a,b]=max(contacts.get((a,b),-np.inf),min(float(signal[y,x]),float(signal[yy,xx])))
    for (a,b),saddle in contacts.items():
        pa,pb=parts[a-1],parts[b-1];low=min(pa['signal_peak'],pb['signal_peak'])
        relations.append(dict(parent_id=pa['parent_id'],kind='peak_saddle',
            basin_a=pa['basin_label'],basin_b=pb['basin_label'],parts_a=[pa['id']],parts_b=[pb['id']],
            saddle_signal=saddle,prominence_signal=float(low-saddle),
            saddle_to_lower_peak=float(saddle/low) if low>0 else None,
            physical_grouping='unresolved',same_support_parent=True))
    uncertain=original&~selected
    if not np.array_equal(labels>0,selected):raise ValueError('Expression must cover exact default boundary')
    diag=diagnostic
    result=dict(schema='structure_expression_v1',parameters=diag['parameters'],parents=parents,parts=parts,
        relations=relations,inference_reads_human_masks=False,physical_grouping='unresolved',grade_changed=False,
        boundary_rethresholded=False,measurement_mask_key='structure_pixel_mask',
        original_support_key='structure_original_pixel_mask',measurement_mask_sha256=mask_hash(selected),
        support_mask_sha256=mask_hash(original),config_sha256=diag['policy_sha256'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        boundary_source_sha256=diag['source_sha256'],
        measurement_version_digest=diag['measurement_version_digest'],
        signal_coordinate_kind='smoothed_residual_over_input_rms_not_calibrated_SNR',
        input_array_hashes={k:hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest() for k in ('residual','rms','psf') if k in arrays},
        limits=['Parts are sampling subregions, not physical arcs/images.',
                'Wide support removed from the default measurement remains uncertain, not certified noise.',
                'Retained skeleton/core pixels do not establish positive signal.',
                'Nominal RMS propagation excludes correlated noise and subtraction systematics.'])
    updated=dict(arrays);updated.update(structure_support_labels=parent_labels.astype(np.int32),
        structure_basin_labels=basins,structure_signal_labels=labels,
        structure_uncertain_mask=uncertain.astype(np.uint8),structure_signal_coordinate=signal.astype(np.float32))
    doc=document.model_copy(deep=True)
    doc.supplementary_diagnostics={**doc.supplementary_diagnostics,'structure_expression':result}
    return doc,updated


def attach_structure_expression(document,arrays,config_path=CONFIG):
    if document.supplementary_diagnostics.get('structure_boundary',{}).get('method')=='local_relative_guarded':
        return _express_selected_boundary(document,arrays)
    payload=Path(config_path).read_bytes();config=json.loads(payload)
    if config.get('schema')!='structure_expression_config_v1' or config.get('inference_reads_human_masks') is not False:raise ValueError('Invalid expression configuration contract')
    from .structure_measurement import _psf_width
    width=_psf_width(arrays['psf']) if 'psf' in arrays else 3.
    result=decompose_support(arrays['residual'],arrays['rms'],arrays['structure_pixel_mask'],document.nucleus_xy,width,config['parameters'])
    updated=dict(arrays);updated.update(result.pop('arrays'))
    result.update(config_sha256=hashlib.sha256(payload).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  support_mask_sha256=mask_hash(arrays['structure_pixel_mask']),input_array_hashes={})
    for key in ('residual','rms','psf'):
        if key in arrays:result['input_array_hashes'][key]=hashlib.sha256(np.ascontiguousarray(arrays[key]).tobytes()).hexdigest()
    doc=document.model_copy(deep=True);doc.supplementary_diagnostics['structure_expression']=result
    return doc,updated
