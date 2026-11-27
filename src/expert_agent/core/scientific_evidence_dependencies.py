"""Executable condition states and scoped evidence dependency propagation.

This graph determines WHERE an issue applies, not whether it proves a lens or
which ABC grade is deserved. Same-exposure observations are never extra votes.
"""
from copy import deepcopy
import math
import operator

VERSION='scientific_evidence_dependencies_20261102_v1'
OPERATORS={'<=':operator.le,'>=':operator.ge,'<':operator.lt,'>':operator.gt}


def quantitative_condition(fact,quantity,comparison,threshold,calibration_id):
    if comparison not in OPERATORS:raise ValueError('Known quantitative comparison required')
    value=fact.get('values',{})
    for part in quantity.split('.'):
        value=value.get(part) if isinstance(value,dict) else None
    result=dict(quantity=quantity,value=value,comparison=comparison,threshold=threshold,
                calibration_id=calibration_id,not_a_physical_identity_test=True)
    if fact.get('status')=='not_applicable':return dict(result,state='not_applicable')
    if value is None or fact.get('status')!='measured':return dict(result,state='not_measured')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('Finite measurement required')
    if threshold is None or not calibration_id:return dict(result,state='not_calibrated')
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold):raise ValueError('Finite calibrated threshold required')
    return dict(result,state='met' if OPERATORS[comparison](value,threshold) else 'not_met')


def dependency_graph(facts,claims,issues,hypotheses=None):
    byid={c['id']:c for c in claims}
    if len(byid)!=len(claims):raise ValueError('Duplicate claim id')
    cache={};visiting=set()
    def ancestors(cid):
        if cid in cache:return cache[cid]
        if cid in visiting:raise ValueError('Claim dependency cycle')
        if cid not in byid:raise ValueError('Unknown dependency claim')
        visiting.add(cid);claim=byid[cid];used=set(claim['fact_ids'])
        if not used or not used<=set(facts):raise ValueError('Claim references unknown fact')
        for parent in claim.get('depends_on',[]):used.update(ancestors(parent))
        visiting.remove(cid);cache[cid]=used;return used
    result=dict(version=VERSION,claims={},hypotheses={},issues={})
    for claim in claims:
        cid=claim['id'];used=ancestors(cid);hid=claim['hypothesis_id']
        members={m for f in used for m in facts[f]['members']}
        if hypotheses is not None and (hid not in hypotheses or not members<=set(hypotheses[hid])):
            raise ValueError('Claim evidence exceeds hypothesis member scope')
        result['claims'][cid]=dict(hypothesis_id=hid,fact_ids=sorted(used),members=sorted(members))
        row=result['hypotheses'].setdefault(hid,dict(fact_ids=set(),claim_ids=[],open_issue_ids=[]))
        row['fact_ids'].update(used);row['claim_ids'].append(cid)
    for hid,row in result['hypotheses'].items():
        row['fact_ids']=sorted(row['fact_ids'])
        origins={facts[f].get('origin_id','unregistered_origin') for f in row['fact_ids']}
        row.update(origin_ids=sorted(origins),independent_origin_count=len(origins),
                   origin_count_is_not_evidence_strength=True)
    for issue in issues:
        iid=issue['id']
        if iid in result['issues']:raise ValueError('Duplicate issue id')
        targets=set(issue.get('target_fact_ids',[]));members=set(issue.get('target_members',[]))
        if targets and not targets<=set(facts):raise ValueError('Issue references unknown fact')
        if not targets and not members:raise ValueError('Concrete issue target scope required')
        if not targets:targets={fid for fid,fact in facts.items() if members.intersection(fact['members'])}
        affected=sorted(h for h,row in result['hypotheses'].items() if targets.intersection(row['fact_ids']))
        if 'affected_hypotheses' in issue and sorted(issue['affected_hypotheses'])!=affected:
            raise ValueError('Declared issue scope conflicts with actual dependencies')
        result['issues'][iid]=dict(issue,state=issue.get('state','unresolved'),target_fact_ids=sorted(targets),affected_hypotheses=affected)
        if issue.get('state','unresolved') not in ('resolved','not_applicable'):
            for hid in affected:result['hypotheses'][hid]['open_issue_ids'].append(iid)
    return result


def tool_fact(query_id,reply,members,origin_id):
    return dict(id=query_id,members=sorted(members),origin_id=origin_id,
                status=reply.get('status','unavailable'),values=deepcopy(reply),
                physical_same_source_confirmed=False,independent_evidence_added=0,
                failed_request_is_not_negative_evidence=reply.get('status')!='measured')
