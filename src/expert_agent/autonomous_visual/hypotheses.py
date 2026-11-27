"""Receipt-bound hypothesis statements; auditability does not establish identity.

The analysis event log remains authoritative. Histories below are projections,
not another database, and never invent an agent's knowledge/evidence relations.
"""
from copy import deepcopy
import hashlib
import json
import re

from .knowledge_trace import mentions

VERSION = 'hypothesis_receipt_links_v1'
ROLES = ('basis', 'supports', 'conflicts', 'context', 'inconclusive')
DISPOSITIONS = ('proposed', 'retained', 'revised', 'rejected', 'merged')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def hypothesis_schema():
    text={'type':'string','minLength':1,'maxLength':4000}
    ids={'type':'array','items':text,'maxItems':64,'uniqueItems':True}
    def obj(props):
        return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}
    association=obj(dict(evidence_id=text,pointer={'type':'string','maxLength':500,
                         'description':'Prefer @exact returned object ID, optionally /features/exact_feature_name; actual JSON Pointer also accepted.'},
                         role={'type':'string','enum':list(ROLES)},claim=text))
    assessment=obj(dict(disposition={'type':'string','enum':list(DISPOSITIONS)},reason=text,
        parents={'type':'array','maxItems':12,'items':obj(dict(id=text,revision={'type':'integer','minimum':1}))},
        links={'type':'array','minItems':1,'maxItems':24,'items':association},
        knowledge_gap={'type':['string','null'],'maxLength':4000}))
    return obj(dict(id=text,statement=text,atom_ids=ids,image_ids=ids,system_ids=ids,evidence=ids,
                    uncertainty={'type':'array','items':text,'maxItems':24},assessment=assessment))


def pointer_value(value, pointer):
    if not isinstance(pointer,str) or len(pointer)>500 or (pointer and not pointer.startswith('/')):
        raise ValueError('A bounded JSON pointer is required')
    if not pointer:
        return value
    for raw in pointer[1:].split('/'):
        if re.search(r'~(?![01])',raw):raise ValueError('Invalid JSON pointer escape')
        token=raw.replace('~1','/').replace('~0','~')
        if token.startswith('private') or token.endswith('_path') or token in ('path','uri','sample_id'):
            raise ValueError('Private field is not a model-visible result')
        try:
            if isinstance(value,list):
                if not re.fullmatch(r'0|[1-9][0-9]*',token):raise ValueError('Invalid list pointer')
                value=value[int(token)]
            elif isinstance(value,dict):value=value[token]
            else:raise ValueError('Pointer traverses a scalar')
        except (KeyError,IndexError) as exc:raise ValueError('Pointer not present in actual receipt') from exc
    return value


def _status(result):
    return result.get('measurement',{}).get('status',result.get('measurement_status',result.get('status')))


def _kind(pointer,tool):
    p=pointer.lower()
    if tool=='scientific_node' or p=='/measurement_semantics' or p.startswith('/measurement_semantics/'):
        return 'measurement_definition'
    if tool=='knowledge_search':return 'scientific_knowledge'
    if any(s in p for s in ('ranking_score','fragment_score','relevance','within_image_score','between_image_score')):return 'proposal_priority'
    if 'snr' in p or 'diagonal_noise' in p:return 'nominal_signal'
    if 'center_xy' in p or 'nucleus' in p:return 'working_center'
    return 'tool_result'


def _contains_priority(value):
    if isinstance(value,dict):
        if any(_kind('/'+name,'')=='proposal_priority' for name in value.get('feature_names',[]) if isinstance(name,str)):
            return True
        return any(_kind('/'+k,'')=='proposal_priority' or _contains_priority(v) for k,v in value.items())
    return isinstance(value,list) and any(_contains_priority(v) for v in value)


def _feature_kind(result,pointer):
    match=re.fullmatch(r'(.*)/features(?:/([0-9]+))?',pointer)
    if not match:return None
    parent=pointer_value(result,match[1]);names=parent.get('feature_names',[]) if isinstance(parent,dict) else []
    if match[2] is not None:
        index=int(match[2])
        return _kind('/'+names[index],'') if index<len(names) else None
    return 'proposal_priority' if any(_kind('/'+n,'')=='proposal_priority' for n in names) else None


def _knowledge_identity(pointer,result):
    tokens=pointer.split('/')
    if len(tokens)<3 or tokens[1] not in ('sections','cards','decision_rules','entries'):
        raise ValueError('Knowledge basis must select an actual returned knowledge item')
    try:item=result[tokens[1]][int(tokens[2])]
    except (KeyError,ValueError,IndexError):raise ValueError('Unknown returned knowledge item') from None
    return item.get('section_id') or item.get('knowledge_id') or item.get('id') or item.get('entry_id')


def validate_assessments(rows,receipts,initial,history,*,final=False):
    """Resolve declared associations against consumed results; never judge truth."""
    from .runtime import public
    versions={(v['hypothesis']['id'],v['revision']) for v in history}
    latest={v['hypothesis']['id']:v for v in history}
    enriched=[];replaced={(p['id'],p['revision']) for v in history
        for p in v['hypothesis'].get('assessment',{}).get('parents',[])}
    for row in rows:
        a=row.get('assessment')
        if not isinstance(a,dict) or set(a)!={'disposition','reason','parents','links','knowledge_gap'}:
            raise ValueError(row['id']+': complete assessment required; no automatic knowledge linking')
        if a['disposition'] not in DISPOSITIONS or not isinstance(a['reason'],str) or not a['reason'].strip():
            raise ValueError('Hypothesis disposition and reason required')
        if not isinstance(a['parents'],list) or len(a['parents'])>12:raise ValueError('Bounded parent versions required')
        parent_set=set()
        for parent in a['parents']:
            if (not isinstance(parent,dict) or set(parent)!={'id','revision'} or type(parent['revision']) is not int
                    or (parent['id'],parent['revision']) not in versions):raise ValueError('Unknown parent hypothesis revision')
            key=(parent['id'],parent['revision'])
            if key in parent_set:raise ValueError('Duplicate parent version')
            parent_set.add(key);replaced.add(key)
        if a['disposition']=='merged' and len(parent_set)<2:raise ValueError('Merged hypothesis needs at least two actual parent versions')
        if a['disposition']=='revised' and row['id'] not in latest and not parent_set:
            raise ValueError('Revised hypothesis needs an actual previous version or parent')
        gap=a['knowledge_gap']
        if gap is not None and (not isinstance(gap,str) or not gap.strip() or len(gap)>4000):raise ValueError('Knowledge gap must be explicit text or null')
        if not isinstance(a['links'],list) or not 1<=len(a['links'])<=24:raise ValueError('Hypothesis needs bounded receipt links')
        resolved=[];knowledge_ids=set();has_observation=False;seen=set()
        for link in a['links']:
            if not isinstance(link,dict) or set(link)!={'evidence_id','pointer','role','claim'}:
                raise ValueError('Closed evidence association required')
            eid,pointer,role=link['evidence_id'],link['pointer'],link['role']
            if role not in ROLES or not isinstance(link['claim'],str) or not link['claim'].strip() or len(link['claim'])>4000:
                raise ValueError('Association role and bounded claim required')
            if not isinstance(eid,str) or eid not in row['evidence']:raise ValueError('Linked receipt must be in this hypothesis evidence')
            key=(eid,pointer,role)
            if key in seen:raise ValueError('Duplicate association')
            seen.add(key)
            if eid in initial:
                if pointer!='' or role=='basis':raise ValueError('Input observation uses an empty pointer and is not scientific knowledge')
                resolved.append(dict(**link,kind='input_observation',actual_value=deepcopy(initial[eid]),
                    receipt_sha256=fingerprint(initial[eid]),limitations=['Image interpretation is an agent claim, not a pixel identity verification.']))
                has_observation=True;continue
            t=receipts.get(eid)
            if t is None or not t.get('returned_to_model'):raise ValueError('Receipt was not actually consumed by the model: '+eid)
            tool=t['call']['function']['name'];result=t['result'];visible=public(result)
            from .evidence_refs import reference_pointer
            resolved_pointer=reference_pointer(visible,pointer)
            value=pointer_value(visible,resolved_pointer);kind=_feature_kind(visible,resolved_pointer) or _kind(resolved_pointer,tool)
            image_rows=[v for v in result.get('images',[]) if isinstance(v,dict)]+([result['image']] if isinstance(result.get('image'),dict) else [])
            image_observation=tool in ('crop_evidence','view_evidence','request_region_observation') and any(v.get('sha256') for v in image_rows)
            if image_observation:kind='image_observation'
            if tool!='knowledge_search' and _contains_priority(value):kind='proposal_priority'
            if tool=='save_hypotheses':raise ValueError('A saved assertion is not independent observational evidence')
            if _status(result) not in ('completed','measured','retrieved','partial') and role!='inconclusive':
                raise ValueError('Unavailable result can only be inconclusive')
            limits=['Receipt verification does not verify the scientific claim or physical identity.']
            if tool=='knowledge_search':
                if role not in ('basis','context','inconclusive'):raise ValueError('Knowledge is a basis, not an observation supporting this object')
                ident=_knowledge_identity(resolved_pointer,result);knowledge_ids.add(ident)
                claimed_owners={v.upper() for v in re.findall(r'\bSCI-[A-Z]+(?:-[A-Z]+)*\b',link['claim'],re.I)}
                if any(v!=ident.split('#')[0].upper() for v in claimed_owners):
                    locations={}
                    for field in ('sections','cards','decision_rules','entries'):
                        for index,item in enumerate(result.get(field,[])):
                            candidate=item.get('section_id') or item.get('knowledge_id') or item.get('id') or item.get('entry_id')
                            if candidate and candidate.split('#')[0].upper() in claimed_owners:
                                locations[candidate]='/'+field+'/'+str(index)
                    raise ValueError(row['id']+' '+eid+pointer+': selected '+ident+'; claim '+','.join(sorted(claimed_owners))+'; returned item locations '+json.dumps(locations))
                if any(s.upper()!=ident.upper() for s in mentions(link['claim'])):
                    raise ValueError('Knowledge link claim names a different item than its actual pointer')
            else:
                if kind=='measurement_definition':
                    if role!='context':raise ValueError('Measurement definitions are context only, not observations')
                else:has_observation=True
                if role=='basis':raise ValueError('Only actual scientific knowledge can be a knowledge basis')
                if role in ('supports','conflicts'):
                    if not pointer and not image_observation:raise ValueError('Select the actual result field rather than a whole tool success')
                    atoms=result.get('atom_ids')
                    if atoms and row['atom_ids'] and not set(atoms)&set(row['atom_ids']):raise ValueError('Measurement has no overlap with hypothesis atoms')
            if kind=='proposal_priority':
                if role!='context':raise ValueError(row['id']+' '+eid+pointer+': Proposal priority can only provide context, never physical support or counterevidence; actual role='+role)
                limits.append('Learned proposal ordering is not physical probability, same-source evidence or ABC.')
            if kind=='nominal_signal':limits.append('Nominal noise/SNR omits full covariance and foreground systematics; signal is not lens identity.')
            if kind=='working_center':limits.append('Captured working light center is not a confirmed mass center or stellar classification.')
            if kind=='image_observation':limits.append('The image was returned; the agent visual reading is not a verified physical interpretation.')
            if result.get('precise_mask_created') is False:limits.append('No new precise mask was generated.')
            resolved.append(dict(**link,resolved_pointer=resolved_pointer,kind=kind,tool=tool,actual_value=deepcopy(value),
                parameters=json.loads(t['call']['function'].get('arguments','{}')),receipt_sha256=fingerprint(result),
                asset=result.get('knowledge_asset'),knowledge_id=ident if tool=='knowledge_search' else None,
                limitations=limits+result.get('limitations',[])))
        asserted=dict(statement=row['statement'],reason=a['reason'],claims=[l['claim'] for l in a['links']])
        cited=set(mentions(asserted))
        normalized={s.upper() for s in knowledge_ids if isinstance(s,str)}
        if any(s.upper() not in normalized for s in cited):raise ValueError('Statement chapter lacks its actual linked knowledge receipt')
        # Plain SCI owners are also claims of using a knowledge item, not free text evidence.
        owners=set(re.findall(r'\bSCI-[A-Z]+(?:-[A-Z]+)*\b',json.dumps(asserted,ensure_ascii=False),re.I))
        if any(s.upper() not in {k.split('#')[0].upper() for k in knowledge_ids if isinstance(k,str)} for s in owners):
            raise ValueError('Statement SCI item lacks its actual linked knowledge receipt')
        if not knowledge_ids and not gap:raise ValueError('Knowledge basis or an honest knowledge_gap is required')
        if not has_observation:raise ValueError('Hypothesis needs an actual observation/result link, not knowledge alone')
        enriched.append(dict(hypothesis_id=row['id'],links=resolved,scientific_correctness_verified=False))
    if final:
        omitted=[ident for ident,v in latest.items() if ident not in {r['id'] for r in rows}
            and v['hypothesis'].get('assessment',{}).get('disposition')!='rejected'
            and (ident,v['revision']) not in replaced]
        if omitted:raise ValueError('Previously saved competitors omitted without explicit rejection/replacement: '+','.join(omitted))
    return enriched


def validate_global_knowledge(answer,resolved):
    """A global scientific citation must have at least one actual owner hypothesis."""
    global_text={k:answer.get(k) for k in ('summary','support','opposition')}
    linked={l.get('knowledge_id','').upper() for h in resolved for l in h['links'] if l.get('knowledge_id')}
    owners={v.split('#')[0] for v in linked}
    if (any(m.upper() not in linked for m in mentions(global_text)) or
            any(m.upper() not in owners for m in re.findall(r'\bSCI-[A-Z]+(?:-[A-Z]+)*\b',json.dumps(global_text,ensure_ascii=False),re.I))):
        raise ValueError('A global knowledge citation has no individual hypothesis receipt link')


def project_history(events,final=None):
    history=[];latest={}
    def add(rows,source):
        for row in rows:
            h=fingerprint(row);old=latest.get(row['id'])
            if old and old['content_sha256']==h:continue
            entry=dict(hypothesis=deepcopy(row),revision=old['revision']+1 if old else 1,
                previous_revision=old['revision'] if old else None,source=source,content_sha256=h,
                association_state='declared_pending_validation' if 'assessment' in row else 'legacy_untraced')
            history.append(entry);latest[row['id']]=entry
    for event in events:
        for t in event.get('tools',[]):
            if t['call']['function']['name']=='save_hypotheses' and t['result'].get('status')=='completed':
                add(t['result']['hypotheses'],t['evidence_id'])
    if final:add(final.get('interpretations',[]),'accepted_final')
    return history


def build_hypothesis_trace(state):
    initial={r['image_type']:r for r in state.get('initial_images',[])}
    history=project_history(state.get('events',[]),state.get('final_interpretation'))
    receipts={t['evidence_id']:t for e in state.get('events',[]) for t in e.get('tools',[])}
    earlier=[]
    for version in history:
        source=version['source']
        # A save call can only use previous-round receipts, never a later sibling call.
        round_limit=int(source.split('_')[0][1:]) if source.startswith('T') else float('inf')
        consumed={eid:t for eid,t in receipts.items() if int(eid.split('_')[0][1:])<round_limit}
        try:
            version['verified_associations']=validate_assessments([version['hypothesis']],consumed,initial,earlier)[0]
            version['association_state']='receipt_links_verified'
        except (ValueError,TypeError,KeyError) as exc:
            version['association_state']='unverified';version['association_error']=str(exc)
        earlier.append(version)
    attempts=[]
    for event in state.get('events',[]):
        candidates=[]
        for t in event.get('tools',[]):
            if t['call']['function']['name']=='save_hypotheses' and t['result'].get('status')!='completed':
                try:
                    arguments=json.loads(t['call']['function'].get('arguments','{}'))
                    rows=arguments.get('hypotheses',[]) if isinstance(arguments,dict) else []
                except (ValueError,TypeError):rows=[]
                candidates.append((t['evidence_id'],rows,t['result'].get('error')))
        if event.get('final_validation_error'):
            try:rows=json.loads(event['decision'].get('content','')).get('interpretations',[])
            except (ValueError,TypeError,AttributeError):rows=[]
            candidates.append(('rejected_final_round_'+str(event['round']),rows,event['final_validation_error']))
        for source,rows,error in candidates:
            if not isinstance(rows,list):continue
            prior={eid:t for eid,t in receipts.items() if int(eid.split('_')[0][1:])<event['round']}
            prior_history=project_history([e for e in state['events'] if e.get('round',0)<event['round']])
            for row in rows:
                if not isinstance(row,dict):continue
                item=dict(hypothesis=deepcopy(row),source=source,revision=None,published=False,
                          submission_error=error,association_state='unverified')
                try:
                    item['verified_associations']=validate_assessments([row],prior,initial,prior_history)[0]
                    item['association_state']='receipt_links_verified'
                except (ValueError,KeyError,TypeError) as exc:item['association_error']=str(exc)
                attempts.append(item)
    return dict(version=VERSION,history=history,attempts=attempts,scientific_correctness_verified=False,
        hidden_reasoning_recorded=False,source_of_truth='analysis.json events and accepted final; this file is a projection')
