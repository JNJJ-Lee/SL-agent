"""Versioned offline interpretation with typed, member-scoped issues.

The v6 scorer remains untouched. This is an experimental policy, not physical
confirmation. Unassessed natural-language questions never become grade caps.
"""
from copy import deepcopy
import math
from . import program_rating as old

VERSION='b_scoped_interpretation_v2'
DEFAULT_PROFILE=dict(b=.025,a=.65,a_snr=0.)


def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def image_support(im):
    """Known morphology operands only; omitted operands are explicitly missing."""
    p=old.PARAMETERS;e=old.image_evidence(im,{**p,'arc_extent_high':90.})
    missing=[k for k in ('axis_ratio','tangential_misalignment_deg','local_tangential_fraction','radial_fractional_width','angular_occupied_deg') if im.get(k) is None]
    paths=[]
    if im.get('axis_ratio') is not None and im.get('tangential_misalignment_deg') is not None:
        paths.append(min(old.ramp(im['axis_ratio'],1.2,3.),1-old.ramp(im['tangential_misalignment_deg'],10.,55.)))
    if im.get('angular_occupied_deg') is not None and im.get('local_tangential_fraction') is not None:
        paths.append(min(old.ramp(im['angular_occupied_deg'],45.,180.),old.ramp(im['local_tangential_fraction'],.3,.8)))
    if not paths:return dict(**e,scoped_support=None,scoped_morphology=None,missing_shape=missing)
    shape=max(paths)
    if im.get('radial_fractional_width') is not None:shape=min(shape,1-old.ramp(im['radial_fractional_width'],.15,.8))
    if im.get('angular_occupied_deg') is None:return dict(**e,scoped_support=None,scoped_morphology=None,missing_shape=missing)
    morphology=min(shape,old.ramp(im['angular_occupied_deg'],10.,90.))
    return dict(**e,scoped_support=min(e['signal'],morphology,e['resolution']),scoped_morphology=morphology,missing_shape=missing)


def validate_envelope(envelope):
    if set(envelope)!={'observations','issues','observed_unions'}:raise ValueError('Rating envelope schema excludes labels/identities')
    ims=old.validate(envelope['observations'])
    for u in envelope['observed_unions']:
        if set(u)!={'id','parent_h','source_images','measurement'}:raise ValueError('Observed-union schema invalid')
        im=u['measurement'];old.validate(dict(images=[im],hypotheses=[dict(id='bound_union',images=[im['id']])]))
        h=next((h for h in envelope['observations']['hypotheses'] if h['id']==u['parent_h']),None)
        if h is None or set(u['source_images'])!=set(h['images']):raise ValueError('Union must bind exactly a saved parent H')
        members={s for i in h['images'] for s in ims[i]['members']}
        if members!=set(im['members']) or u['id']!=im['id']:raise ValueError('Observed union members do not match parent')
    seen=set()
    for q in envelope['issues']:
        allowed={'id','kind','members','status','facts','text','applies_to_image'}
        if not {'id','kind','members','status','facts'}<=set(q) or set(q)-allowed:raise ValueError('Issue schema forbids declared impact/label overrides')
        if q['id'] in seen or (not q['members'] and q['kind']!='reported_question') or len(q['members'])!=len(set(q['members'])):raise ValueError('Invalid issue identity/members')
        seen.add(q['id'])
        if q['kind']=='reported_question':
            if q['status']!='unassessed' or q['facts']:raise ValueError('Reported text cannot assert measured facts')
        elif q['kind']=='weak_member_dependency':
            f=q['facts']
            if q['status']!='measured_tension' or not {'before','without','member_snr'}<=set(f):raise ValueError('Actual dependency measurements required')
            if not all(finite(f[k]) for k in ('before','without','member_snr')) or not 0<=f['without']<=f['before']<=1:raise ValueError('Invalid dependency operands')
            if f['member_snr']>3. or f['before']-f['without']<.15:raise ValueError('Dependency issue not supported by operands')
        else:raise ValueError('Unknown issue kind')
    return ims


def predict(envelope,profile=None,*,route_policy=True,missing_policy=True,scope_policy=True):
    profile=profile or DEFAULT_PROFILE
    if set(profile)!={'a','b','a_snr'} or not all(finite(x) for x in profile.values()) or not 0<=profile['b']<profile['a']<=1 or profile['a_snr']<0:raise ValueError('Ordered fixed profile required')
    ims=validate_envelope(envelope);base=old.assess(envelope['observations'],dict(arc_extent_high=90.));routes=deepcopy(base['routes'])
    ev={i:image_support(im) for i,im in ims.items() if im['valid']}
    for r in routes:
        r['configuration']=r['route'];r['old_a_eligible']=r['a_eligible'];r['generated_observed_union']=False
        if missing_policy and r['route'] in ('arc','segmented_arc'):
            e=ev[r['primary_images'][0]]
            if e['scoped_support'] is not None:r['support']=e['scoped_support']
            r['a_eligible']=bool(e['scoped_morphology'] is not None and min(e['scoped_morphology'],e['resolution'])>=.35)
            r['facts'][r['primary_images'][0]]=e
        if r['route']=='multiple':
            ee=[ev[i] for i in r['primary_images']]
            if missing_policy:
                anchor=any(e['scoped_morphology'] is not None and min(e['scoped_morphology'],e['resolution'])>=.5 for e in ee)
                joint=sum(e['scoped_morphology'] is not None and min(e['scoped_morphology'],e['resolution'])>=.35 for e in ee)>=2
                r['a_eligible']=anchor or joint;r['morphological_joint_support']=joint
                r['facts']['images']={i:ev[i] for i in r['primary_images']}
                if anchor or joint:r['cautions']=[c for c in r['cautions'] if c!='image_correspondence_unestablished']
            if route_policy:
                ii=[ims[i] for i in r['primary_images']];angles=sorted(im['position_angle_deg'] for im in ii)
                gaps=[(angles[(j+1)%len(angles)]-v)%360 for j,v in enumerate(angles)]
                compact=all((im.get('angular_occupied_deg') or 0)<=45. and im['pixel_count']/im['psf_fwhm']**2<=4. for im in ii)
                distributed=len(ii)>=4 and min(gaps)>=20. and max(gaps)<=180.
                if compact and distributed and r['facts']['radius_ratio']<=2.5 and r['facts']['min_separation_psf']>=1. and r['source_correspondence_support']:
                    r['configuration']='distributed_compact';r['a_eligible']=True
                    r['cautions']=[c for c in r['cautions'] if c!='image_correspondence_unestablished']
            # Geometry without positive source/image roles cannot turn two
            # round points into A, even when their colours agree.
        if 'required_pair_colour_conflict' in r['cautions']:r['a_eligible']=False
    if route_policy:
        for u in envelope['observed_unions']:
            im=u['measurement'];e=image_support(im);ims[u['id']]=im;ev[u['id']]=e
            if not im['valid'] or e['scoped_support'] is None:continue
            support=e['scoped_support'] if missing_policy else e['support']
            eligible=min(e['scoped_morphology'],e['resolution'])>=.35 if missing_policy else e['a_eligible']
            r=dict(parent_h=u['parent_h'],primary_images=[u['id']],optional_images=[],route='observed_segmented_arc',configuration='observed_segmented_arc',
              support=support,a_eligible=eligible,
              old_a_eligible=False,required_snr=im['integrated_snr'],cautions=[],facts={u['id']:e},
              generated_observed_union=True,physical_image_count='unresolved',source_images=u['source_images'])
            members=set(im['members'])
            if any(q['status']=='strongly_inconsistent' and q['first'] in members and q['second'] in members for q in envelope['observations'].get('colours',[])):
                r['a_eligible']=False;r['cautions'].append('required_pair_colour_conflict')
            routes.append(r)
    for r in routes:
        members={s for i in r['primary_images'] for s in ims[i]['members']};issues=[]
        for i in r['primary_images']:
            im=ims[i]
            if im.get('input_radial_contrast_snr') is None or not im.get('input_radial_control_coverage'):
                issues.append(dict(id='missing_raw:'+i,kind='missing_raw_measurement',members=im['members'],effect='not_negative',status='unavailable'))
            elif im['input_radial_contrast_snr']<=-3. and im.get('input_radial_positive_fraction') is not None and im['input_radial_positive_fraction']<.5:
                issues.append(dict(id='negative_raw:'+i,kind='negative_raw_contrast',members=im['members'],effect='limits_primary',status='measured_tension',facts=dict(contrast_snr=im['input_radial_contrast_snr'],positive_fraction=im['input_radial_positive_fraction'],control_coverage=im['input_radial_control_coverage'])))
            e=ev[i]
            if e['missing_shape']:issues.append(dict(id='missing_shape:'+i,kind='missing_shape_operands',members=im['members'],effect='not_negative',status='unavailable',fields=e['missing_shape']))
            if e['core_caution']:
                issues.append(dict(id='core_pattern:'+i,kind='intrinsic_compatible_core_pattern',members=im['members'],effect='limits_primary',status='measured_tension',
                  facts=dict(core_overlap=im.get('subtraction_core_overlap_fraction'),radial_fractional_width=im.get('radial_fractional_width'),local_tangential_fraction=im.get('local_tangential_fraction'))))
        for q in envelope['issues']:
            overlap=bool(set(q['members'])&members)
            bound=q.get('applies_to_image') is None or q['applies_to_image'] in r['primary_images']
            effect='unassessed' if q['status']=='unassessed' and (overlap or not q['members']) else 'optional_only'
            if overlap and bound and q['kind']=='weak_member_dependency':effect='limits_primary'
            issues.append(dict(**q,effect=effect))
        if 'required_pair_colour_conflict' in r['cautions']:
            issues.append(dict(id='colour:'+','.join(r['primary_images']),kind='required_pair_colour_conflict',members=sorted(members),effect='limits_primary',status='measured_tension'))
        r['issues']=issues;r['primary_members']=sorted(members)
        r['has_primary_tension']=any(q['effect']=='limits_primary' for q in issues) if scope_policy else False
        # Rank by supported interpretation; explicitly conflicting routes have
        # bounded confidence. This is not a posterior or an expert-label search.
        r['ranking_support']=min(r['support'],profile['a']-1e-9) if r['has_primary_tension'] else r['support']
    routes=[r for r in routes if r['support']>0]
    if not routes:return dict(version=VERSION,grade='unresolved',status='no_supported_route',support=None,primary_images=[],primary_members=[],issues=[],routes=[],unassessed_issue_count=0,raw_corroboration_claimed=False)
    for r in routes:
        if missing_policy or r['configuration']=='distributed_compact':r['major_route_eligible']=True
        r.setdefault('major_route_eligible',True)
        if missing_policy and r['route']=='multiple' and r['configuration']!='distributed_compact' and not r.get('source_correspondence_support') and not r.get('morphological_joint_support'):
            if any(q['route']!='multiple' and q['a_eligible'] and not q['has_primary_tension'] and set(q['primary_images'])<=set(r['primary_images']) for q in routes):r['major_route_eligible']=False
    if not (route_policy or missing_policy or scope_policy):
        routes.sort(key=lambda r:(not r['major_route_eligible'],-r['support'],-int(r['a_eligible']),r['route'],r['primary_images'],r['parent_h']))
    else:routes.sort(key=lambda r:(not r['major_route_eligible'],-r['ranking_support'],-r['support'],-int(r['a_eligible']),r['configuration'],tuple(sorted(tuple(sorted(ims[i]['members'])) for i in r['primary_images'])),r['parent_h']))
    best=routes[0]
    grade='A' if best['support']>=profile['a'] and best['a_eligible'] and best['required_snr']>=profile['a_snr'] and not best['has_primary_tension'] else 'B' if best['support']>=profile['b'] else 'C'
    raw_positive=all(ev[i]['raw'] is not None and ev[i]['raw']>=.4 and (ims[i].get('input_radial_positive_fraction') or 0)>=old.PARAMETERS['raw_positive_min'] for i in best['primary_images'])
    return dict(version=VERSION,grade=grade,status='experimental',**best,routes=routes,
      unassessed_issue_count=sum(q['effect']=='unassessed' for q in best['issues']),raw_corroboration_claimed=raw_positive,
      policy=dict(route_specific=route_policy,missing_is_neutral=missing_policy,scoped_issues=scope_policy),
      physical_confirmation=False,limitations=['Reported questions retain unassessed scientific impact.','No calibrated posterior; descriptor thresholds remain provisional.','A concerns major evidence, not every optional member or a unique physical partition.'])
