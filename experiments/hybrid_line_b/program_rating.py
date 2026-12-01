"""Experimental evidence routes; no images, labels, identity or model calls.

Support is an auditable conjunction strength, NOT a probability. Numerical
ramps are provisional operational descriptors; ABC boundaries are calibrated
separately. A selected route never certifies the other members of its parent H.
"""
import math
from itertools import combinations

VERSION='b_major_route_program_v6'
FIELDS={'id','members','integrated_snr','pixel_count','angular_occupied_deg','axis_ratio',
 'tangential_misalignment_deg','local_tangential_fraction','radial_fractional_width',
 'radius_px','position_angle_deg','centroid_xy','subtraction_core_overlap_fraction',
 'input_radial_contrast_snr','input_radial_control_coverage','input_radial_positive_fraction',
 'components','psf_fwhm','valid','mask_sha256','median_radius_px','radial_width_psf'}
PARAMETERS=dict(signal_low=2.,signal_high=15.,arc_extent_low=10.,arc_extent_high=120.,
 alignment_good=10.,alignment_poor=55.,axis_low=1.2,axis_high=3.,
 fractional_width_good=.15,fractional_width_poor=.8,raw_signal_low=1.,raw_signal_high=6.,
 control_coverage_min=.5,raw_positive_min=.5,core_overlap_max=.25,
 multi_radius_good=1.5,multi_radius_poor=3.,multi_span_low=45.,multi_span_high=180.,
 independent_separation_psf=1.,arc_specificity_min=.35)


def ramp(x,lo,hi):
    if x is None or not math.isfinite(float(x)):return 0.
    return min(1.,max(0.,(float(x)-lo)/(hi-lo)))


def image_evidence(im,p):
    signal=ramp(im['integrated_snr'],p['signal_low'],p['signal_high'])
    extent=ramp(im.get('angular_occupied_deg'),p['arc_extent_low'],p['arc_extent_high'])
    alignment=1-ramp(im.get('tangential_misalignment_deg'),p['alignment_good'],p['alignment_poor']) if im.get('tangential_misalignment_deg') is not None else ramp(im.get('local_tangential_fraction'),.3,.8)
    elong=ramp(im.get('axis_ratio'),p['axis_low'],p['axis_high'])
    # Curved long arcs can have low global axis ratios; local shape and actual
    # occupied angles provide a separate route, never interpolated gap length.
    curved=min(ramp(im.get('angular_occupied_deg'),45.,180.),ramp(im.get('local_tangential_fraction'),.3,.8))
    width=1-ramp(im.get('radial_fractional_width'),p['fractional_width_good'],p['fractional_width_poor']) if im.get('radial_fractional_width') is not None else 0.
    shape=max(min(alignment,elong,width),min(curved,width))
    morphology=min(shape,extent)
    # The existing estimator has already recorded where a control exists.
    # Partial coverage is a scope limitation, not a universal 50%-area veto.
    raw_ready=im.get('input_radial_control_coverage') is not None and im['input_radial_control_coverage']>0
    raw=ramp(im.get('input_radial_contrast_snr'),p['raw_signal_low'],p['raw_signal_high']) if raw_ready else None
    core=im.get('subtraction_core_overlap_fraction')
    # This is an observed footprint caution, not an assertion of a spiral/PSF origin.
    core_caution=bool(core is not None and core>p['core_overlap_max'] and
      im.get('radial_fractional_width') is not None and im['radial_fractional_width']>=.55 and
      im.get('local_tangential_fraction') is not None and im['local_tangential_fraction']<=.34)
    projected_length_psf=im.get('median_radius_px',im['radius_px'])*math.radians(im.get('angular_occupied_deg') or 0)/im['psf_fwhm']
    resolution=ramp(projected_length_psf,1.,6.)
    score=min(signal,morphology,resolution)
    if core_caution:score*=max(.2,1-core)
    corroborated=raw is not None and raw>=.4 and (im.get('input_radial_positive_fraction') or 0)>=p['raw_positive_min']
    return dict(signal=signal,morphology=morphology,alignment=alignment,extent=extent,width=width,
      raw_control_coverage=im.get('input_radial_control_coverage'),projected_length_psf=projected_length_psf,resolution=resolution,
      raw=raw,core_caution=core_caution,support=score,
      a_eligible=bool(corroborated and not core_caution and min(morphology,resolution)>=p['arc_specificity_min']))


def validate(packet):
    if not {'images','hypotheses'}<=set(packet) or set(packet)-{'images','hypotheses','colours'}:raise ValueError('Prediction schema excludes identities and labels')
    images={}
    for im in packet['images']:
        if set(im)-FIELDS:raise ValueError('Image schema contains unsupported fields')
        if any(isinstance(v,(int,float)) and not isinstance(v,bool) and not math.isfinite(v) for v in im.values()):raise ValueError('Measurements must be finite or explicitly missing')
        if im['psf_fwhm']<=0:raise ValueError('Positive measured PSF required')
        if im['id'] in images or not im['members'] or len(set(im['members']))!=len(im['members']):raise ValueError('Duplicate image/member')
        images[im['id']]=im
    for h in packet['hypotheses']:
        if set(h)!={'id','images'} or not h['images'] or len(set(h['images']))!=len(h['images']):raise ValueError('Hypothesis schema invalid')
        seen=set()
        for iid in h['images']:
            if iid not in images:raise ValueError('Unknown image')
            atoms=set(images[iid]['members'])
            if seen&atoms:raise ValueError('Hypothesis images reuse atoms')
            seen|=atoms
    for e in packet.get('colours',[]):
        if set(e)!={'first','second','status','evidence_tier'}:raise ValueError('Colour schema invalid')
    return images


def assess(packet,parameters=None):
    ims=validate(packet);p={**PARAMETERS,**(parameters or {})};routes=[]
    evidence={i:image_evidence(im,p) for i,im in ims.items() if im['valid']}
    working=[dict(**h,parent_images=h['images'],member_exclusions={}) for h in packet['hypotheses']]
    derived=[]
    for h in packet['hypotheses']:
        strong=[i for i in h['images'] if i in evidence and evidence[i]['signal']>=.35 and not evidence[i]['core_caution']]
        if 2<=len(strong)<len(h['images']):
            derived.append(dict(id=h['id'],images=strong,parent_images=h['images'],
              member_exclusions={i:'not_used_for_primary_multiple_due_to_low_measured_signal_or_broad_core_pattern; identity_unconfirmed' for i in h['images'] if i not in strong}))
    seen=set()
    for h in sorted(derived,key=lambda h:(-sum(evidence[i]['signal'] for i in h['images'])/len(h['images']),
      tuple(sorted(tuple(sorted(ims[i]['members'])) for i in h['images'])),h['id'])):
        key=tuple(sorted(tuple(sorted(ims[i]['members'])) for i in h['images']))
        if key in seen:continue
        seen.add(key);working.append(h)
        if len(seen)==2:break
    for h in working:
        valid=[i for i in h['images'] if i in evidence]
        for iid in valid:
            e=evidence[iid]
            routes.append(dict(parent_h=h['id'],primary_images=[iid],optional_images=sorted(set(h['parent_images'])-{iid}),
              route='segmented_arc' if ims[iid]['components']>1 else 'arc',support=e['support'],a_eligible=e['a_eligible'],
              facts={iid:e},cautions=['primary_core_overlap'] if e['core_caution'] else []))
            im=ims[iid]
            radial_direction=ramp(im.get('tangential_misalignment_deg'),55.,85.)
            radial_length_proxy=im.get('radial_width_psf')
            if radial_length_proxy is None:radial_length_proxy=(im.get('radial_fractional_width') or 0)*im.get('median_radius_px',im['radius_px'])/im['psf_fwhm']
            radial_score=min(e['signal'],ramp(im.get('axis_ratio'),1.5,3.),radial_direction,ramp(radial_length_proxy,1.,5.))
            if radial_score>0:
                routes.append(dict(parent_h=h['id'],primary_images=[iid],optional_images=sorted(set(h['parent_images'])-{iid}),
                  route='radial',support=radial_score,a_eligible=False,
                  facts={iid:dict(signal=e['signal'],radial_direction=radial_direction,radial_length_proxy_psf=radial_length_proxy)},
                  cautions=['isolated_radial_origin_unresolved']))
        # Do not search subsets until a grade improves: only the explicitly
        # proposed whole H is eligible for this multiple-image route.
        if len(valid)!=len(h['images']) or len(valid)<2:continue
        rows=[ims[i] for i in valid];ee=[evidence[i] for i in valid]
        if any(im['components']!=1 for im in rows):continue
        radii=[im['radius_px'] for im in rows]
        if min(radii)<=0:continue
        ratios=max(radii)/min(radii)
        angles=sorted(im['position_angle_deg'] for im in rows)
        gaps=[(angles[(j+1)%len(angles)]-a)%360 for j,a in enumerate(angles)]
        span=360-max(gaps)
        separations=[]
        for a,b in combinations(rows,2):
            angle=math.radians(a['position_angle_deg']-b['position_angle_deg'])
            distance=math.sqrt(max(0,a['radius_px']**2+b['radius_px']**2-2*a['radius_px']*b['radius_px']*math.cos(angle)))
            separations.append(distance/max(a['psf_fwhm'],b['psf_fwhm']))
        if min(separations)<p['independent_separation_psf']:continue
        radius_compatibility=1-ramp(ratios,p['multi_radius_good'],p['multi_radius_poor'])
        wide_layout=min(radius_compatibility,ramp(span,p['multi_span_low'],p['multi_span_high']))
        local_layout=min(radius_compatibility,ramp(min(separations),1.,3.),1-ramp(span,60.,120.),
          min(e['alignment'] for e in ee)) if len(valid) in (2,3) else 0.
        layout=max(wide_layout,local_layout)
        score=min(layout,min(e['signal'] for e in ee))
        core=any(e['core_caution'] for e in ee)
        if core:score*=.5
        # Geometry by itself cannot establish same-source compact multiples.
        # A multi route needs an actual strong arc anchor already measured.
        anchor=any(e['a_eligible'] and e['morphology']>=.5 for e in ee)
        coherent_extended=sum(e['a_eligible'] and e['morphology']>=.35 for e in ee)>=2
        routes.append(dict(parent_h=h['id'],primary_images=sorted(valid),optional_images=sorted(set(h['parent_images'])-set(valid)),
          member_exclusions=h['member_exclusions'],route='multiple',support=score,
          a_eligible=bool((anchor or coherent_extended) and not core),morphological_joint_support=coherent_extended,
          facts=dict(layout=layout,configuration_route='local_fold_cusp_candidate' if local_layout>wide_layout else 'distributed_multiple_candidate',
          radius_ratio=ratios,span_deg=span,min_separation_psf=min(separations),
          images={i:evidence[i] for i in valid}),cautions=(['primary_core_overlap'] if core else [])+([] if anchor or coherent_extended else ['image_correspondence_unestablished'])))
    # Deduplicate physical routes. IDs/order/candidate replication never add votes.
    unique={}
    for r in routes:
        r['required_snr']=min(ims[i]['integrated_snr'] for i in r['primary_images'])
        key=(r['route'],tuple(sorted(tuple(sorted(ims[i]['members'])) for i in r['primary_images'])))
        if key not in unique or r['parent_h']<unique[key]['parent_h']:unique[key]=r
    routes=sorted(unique.values(),key=lambda r:(-r['support'],-int(r['a_eligible']),r['route'],r['primary_images'],r['parent_h']))
    for r in routes:
        members={s for i in r['primary_images'] for s in ims[i]['members']}
        relevant=[e for e in packet.get('colours',[]) if e['first'] in members and e['second'] in members and e['evidence_tier']=='high_confidence']
        if any(e['status']=='strongly_inconsistent' for e in relevant):
            r['a_eligible']=False;r['cautions'].append('required_pair_colour_conflict')
        r['colour_relations']=relevant
        neighbours={i:set() for i in r['primary_images']}
        for e in relevant:
            if e['status']!='consistent_with_achromatic_scaling':continue
            first=next((i for i in neighbours if e['first'] in ims[i]['members']),None)
            second=next((i for i in neighbours if e['second'] in ims[i]['members']),None)
            if first and second and first!=second:neighbours[first].add(second);neighbours[second].add(first)
        reached=set();pending=[r['primary_images'][0]]
        while pending:
            i=pending.pop()
            if i not in reached:reached.add(i);pending.extend(neighbours[i]-reached)
        r['source_correspondence_support']=len(neighbours)>1 and len(reached)==len(neighbours)
        if r['route']=='multiple' and r['source_correspondence_support']:
            r['cautions']=[c for c in r['cautions'] if c!='image_correspondence_unestablished']
        # Colour corroborates a morphology-supported route; it cannot create
        # A eligibility for otherwise unestablished round-blob configurations.
    for r in routes:
        r['major_route_eligible']=True
        if r['route']=='multiple' and not r['source_correspondence_support'] and not r['morphological_joint_support']:
            anchors=[q for q in routes if q['route']!='multiple' and q['a_eligible'] and set(q['primary_images'])<=set(r['primary_images'])]
            if anchors:
                r['major_route_eligible']=False
                r['cautions'].append('unverified_extension_does_not_displace_independent_arc')
    routes.sort(key=lambda r:(not r['major_route_eligible'],-r['support'],-int(r['a_eligible']),r['route'],r['primary_images'],r['parent_h']))
    if not routes or routes[0]['support']<=0:return dict(status='unresolved',support=None,route=None,primary_images=[],routes=routes,limitations=['no_valid_measured_route'])
    best=routes[0]
    return dict(status='assessed',**best,routes=routes,limitations=['colour_unmeasured','ordinary_origin_not_determined',
      'support_is_not_probability','same_exposure_measurements_correlated','descriptor_ranges_provisional'])


def predict(packet,profile,parameters=None):
    if not {'b','a'}<=set(profile) or set(profile)-{'b','a','a_snr'} or not 0<=profile['b']<profile['a']<=1 or not math.isfinite(profile.get('a_snr',0)) or profile.get('a_snr',0)<0:raise ValueError('Ordered empirical boundaries required')
    r=assess(packet,parameters)
    if r['status']=='unresolved':return dict(**r,grade='unresolved',version=VERSION)
    score=r['support']
    grade='A' if score>=profile['a'] and r['a_eligible'] and r['required_snr']>=profile.get('a_snr',0) else ('B' if score>=profile['b'] else 'C')
    return dict(**r,grade=grade,version=VERSION,profile=profile,
      grade_reason='major_route_support_with_measured_corroboration' if grade=='A' else 'major_route_empirical_ordinal_boundary',
      explicit_scope='Grade concerns primary route only; optional members are not certified.')
