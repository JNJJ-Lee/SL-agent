"""Explicit minimum witness contracts; no grade, labels, learned priority or hard unknown veto."""
from itertools import combinations
import math
ROOT={'configuration','images','layout','min_separation','span','radius_ratio','strong_color_edges','critical_facts','pair_geometry'}
IM={'id','members','signal','shape','length','angle'}
def finite(v):return isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)
def check(v,op,t):return None if v is None else v>=t if op=='>=' else v>t
def combined(values):return 'insufficient' if False in values else 'missing' if None in values else 'established'
def assess(c):
    if set(c)!=ROOT:raise ValueError('Only scoped measured witness facts allowed')
    if c['configuration'] not in ('arc','segmented_arc','observed_segmented_arc','multiple'):raise ValueError('Unknown observed configuration')
    images=sorted(c['images'],key=lambda im:im['id']);seen=set();members=set()
    for im in images:
        if set(im)!=IM or not im['members'] or im['id'] in seen or members&set(im['members']):raise ValueError('Distinct images/members required')
        seen.add(im['id']);members.update(im['members'])
        if any(im[k] is not None and not finite(im[k]) for k in ('signal','shape','length','angle')):raise ValueError('Finite measurements/None required')
    verified=[]
    for f in c['critical_facts']:
        if set(f)!={'kind','status','members','source'}:raise ValueError('Explicit sourced counterevidence schema required')
        if f['status']=='verified' and f['kind']=='confirmed_non_lensing_origin':
            if not f['source'] or not f['members']:raise ValueError('Verified counterevidence requires source and affected members')
            if set(f['members'])&members:verified.append(f)
    routes=[]
    def add(kind,required,conditions):
        required_members=sorted({s for im in required for s in im['members']});status=combined([v for label,v in conditions])
        blocked=[f for f in verified if set(f['members'])&set(required_members)]
        if blocked:status='blocked'
        routes.append(dict(kind=kind,images=[im['id'] for im in required],required_members=required_members,status=status,
            checks=[dict(condition=label,value=value) for label,value in conditions],counterevidence=blocked))
    if c['configuration']!='multiple':
        if len(images)!=1:raise ValueError('Arc observation must bind one I/observed union')
        im=images[0]
        add('resolved_arc',images,[('positive_measured_shape',check(im['shape'],'>',0.)),('signal_above_nominal_noise',check(im['signal'],'>=',2.)),
            ('at_least_one_PSF_length',check(im['length'],'>=',1.)),('nonzero_angular_structure',check(im['angle'],'>=',10.))])
    else:
        for pair in combinations(images,2):
            same={im['id'] for im in pair}
            geometry=next((g for g in c['pair_geometry'] if {g['first'],g['second']}==same),None)
            layout=[('positive_pair_layout',check(geometry['layout'] if geometry else None,'>',0.)),
                ('pair_nominally_separate',check(geometry['min_separation'] if geometry else None,'>=',1.))]
            signals=[('signal_'+im['id'],check(im['signal'],'>=',2.)) for im in pair]
            for anchor in pair:
                add('extended_anchor',list(pair),layout+signals+[('anchor_'+anchor['id'],check(anchor['shape'],'>=',.2)),('anchor_resolved',check(anchor['length'],'>=',1.))])
            add('two_extended',list(pair),layout+signals+[(im['id']+'_extended',check(im['shape'],'>=',.1)) for im in pair]+[(im['id']+'_resolved',check(im['length'],'>=',1.)) for im in pair])
            coverage={im['id']:set() for im in pair}
            for e in c['strong_color_edges']:
                if {e['first'],e['second']}!=same or e['status']!='consistent_with_achromatic_scaling' or e['tier']!='high_confidence':continue
                if 'first_members' in e and 'second_members' in e:
                    coverage[e['first']].update(e['first_members']);coverage[e['second']].update(e['second_members'])
                elif all(len(im['members'])==1 for im in pair):
                    for im in pair:coverage[im['id']].update(im['members'])
            corresponding=all(set(im['members'])<=coverage[im['id']] for im in pair)
            add('compact_correspondence',list(pair),layout+signals+[('high_confidence_corresponding_pair',corresponding)])
        if len(images)>=4:
            add('distributed_quad',images,[(im['id']+'_positive_signal',check(im['signal'],'>=',2.)) for im in images]+[
                ('distributed_azimuth',check(c['span'],'>=',180.)),('radius_compatible',None if c['radius_ratio'] is None else c['radius_ratio']<=2.5),
                ('nominally_separate',check(c['min_separation'],'>=',1.))])
    routes.sort(key=lambda r:(r['kind'],tuple(r['images']),str(r['checks'])))
    rejected_members={s for f in verified for s in f['members']}
    return dict(A_route_established=any(r['status']=='established' for r in routes),routes=routes,
        all_primary_evidence_rejected=bool(verified) and members<=rejected_members,
        verified_counterevidence_present=bool(verified),science_note='Operational minimum witness, not physical confirmation; other evidence jointly determines confidence.')
