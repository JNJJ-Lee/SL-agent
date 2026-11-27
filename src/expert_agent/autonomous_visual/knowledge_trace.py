"""Audit observable knowledge receipts and citations, not hidden thought or truth."""
import json
import re


def mentions(value):
    found=re.findall(r'SCI-[A-Z]+(?:-[A-Z]+)*#[a-z0-9-]+',
                     json.dumps(value,ensure_ascii=False),re.I)
    return sorted({owner.upper()+'#'+anchor.lower() for owner,anchor in
                   (value.split('#',1) for value in found)})


def available(consumed):
    return {s['section_id'] for t in consumed.values()
            if t.get('returned_to_model') and t.get('result', {}).get('status') in ('retrieved', 'partial')
            for s in t['result'].get('sections', [])}


def assertion_mentions(answer):
    if not isinstance(answer,dict):
        return []
    claims={k:answer.get(k) for k in ('summary','support','opposition')}
    claims['statements']=[row.get('statement') for row in answer.get('interpretations',[])
                          if isinstance(row,dict)] if isinstance(answer.get('interpretations',[]),list) else []
    return mentions(claims)


def validate_knowledge_citations(answer, consumed):
    missing = set(assertion_mentions(answer)) - available(consumed)
    if missing:
        raise ValueError('Knowledge chapter not actually returned: '+', '.join(sorted(missing)))


def build_knowledge_trace(state):
    tools = {t['evidence_id']: t for event in state.get('events', []) for t in event.get('tools', [])}
    receipts = []
    for eid, t in tools.items():
        if t['call']['function']['name'] == 'knowledge_search':
            r = t.get('result', {})
            receipts.append(dict(evidence_id=eid, returned_to_model=t.get('returned_to_model', False),
                query=t['call']['function'].get('arguments'), status=r.get('status'),
                knowledge_asset=r.get('knowledge_asset'), sources=r.get('sources', []),
                section_ids=[s['section_id'] for s in r.get('sections', [])], budget=r.get('budget')))
    answer = state.get('final_interpretation', {})
    return dict(version='observable_knowledge_trace_v1', problems=state.get('decision_checks', {}),
        knowledge_receipts=receipts, returned_sections=sorted(available(tools)),
        explicit_section_mentions=assertion_mentions(answer),
        planned_or_uncertain_section_mentions=sorted(set(mentions(answer))-set(assertion_mentions(answer))),
        interpretations=answer.get('interpretations', []),
        supporting_statements=answer.get('support', []), opposing_statements=answer.get('opposition', []),
        uncertainties=answer.get('uncertainties', []), stop_reason=answer.get('stop_reason'),
        tool_receipts=[dict(evidence_id=eid, tool=t['call']['function']['name'],
                           arguments=t['call']['function'].get('arguments'),
                           status=t.get('result', {}).get('status'),
                           returned_to_model=t.get('returned_to_model', False)) for eid, t in tools.items()],
        scientific_performance_validated=False,
        inference_limit='Saved receipt, explicit mention and co-cited evidence are observable records; neither prove correct application or scientific identity.')
