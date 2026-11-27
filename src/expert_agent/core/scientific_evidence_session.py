"""Science-node input and diagnostic interpretation contracts; offline only.

Qualitative opinions are stored separately, never as overwritten program facts
or as a calibrated pass. The contract does not validate their scientific merit.
"""
from copy import deepcopy
import json
from pathlib import Path

from .numeric_scene_contract import assert_blind
from .numeric_node_runtime import NodeRuntimeBudget, ScriptedNodeClient
from .numeric_node_workflow import node_payload, _bounded_structure
from .ordinary_case_graph import build_case_graph
from .ordinary_case_selection import digest
from .scientific_evidence_nodes import compile_scientific_evidence, validate_scientific_evidence


PROMPT=Path(__file__).resolve().parents[1]/'skills/lens_scientific_evidence_node.md'


def _keys(value,names):
    if not isinstance(value,dict) or set(value)!=set(names.split()):raise ValueError('Science node schema mismatch')


def _text(value):
    if not isinstance(value,str) or not value.strip() or len(value)>6000:raise ValueError('Bounded nonempty science-node text required')


def prepare_science_node_input(base_payload,packet):
    if (base_payload.get('scene_id')!=packet['scene_id'] or base_payload.get('source_digest')!=packet['source_digest'] or
            base_payload.get('registered_hypotheses')!=packet['proposals'] or
            digest(base_payload.get('scene'))!=packet['public_scene_digest'] or
            digest(base_payload.get('scientific_rules'))!=packet['scientific_rules_digest'] or
            digest(base_payload.get('program_applications'))!=packet['base_program_applications_digest']):
        raise ValueError('Scientific node input/source/registry binding mismatch')
    result=deepcopy(base_payload)
    result.update(stage='science_evaluate',phase='offline_scientific_evidence_validation',
        scientific_evidence=deepcopy(packet),node_contract=dict(required_fields=['reviews','summary','ABC_status'],
            opinion_kind='qualitative_diagnostic_not_program_condition',
            scientific_claim_verified=False))
    assert_blind(result)
    return result


def validate_scientific_review(output,packet):
    _bounded_structure(output);assert_blind(output);_keys(output,'reviews summary ABC_status')
    _text(output['summary'])
    if output['ABC_status']!='not_executed':raise ValueError('Science diagnostic does not grade ABC')
    if not isinstance(output['reviews'],list) or len(output['reviews'])!=len(packet['applications']):
        raise ValueError('Each registered scientific application needs a review or explicit limitation')
    seen=set()
    for r in output['reviews']:
        _keys(r,'application_id assessment scope_members source_partition fact_ids refs reason limitations')
        aid=r['application_id']
        if not isinstance(aid,str) or aid not in packet['applications'] or aid in seen:raise ValueError('Unbound/repeated science application')
        a=packet['applications'][aid];seen.add(aid)
        if r['assessment'] not in a['allowed_assessments']:raise ValueError('Interpretation exceeds this rule/premise capability')
        if r['scope_members']!=a['scope_members'] or r['source_partition']!=a['source_partition']:
            raise ValueError('Science interpretation scope/partition mismatch')
        if not isinstance(r['fact_ids'],list) or len(r['fact_ids'])!=len(set(r['fact_ids'])) or set(r['fact_ids'])!=set(a['required_fact_ids']):
            raise ValueError('Science application must retain its complete bound operand set')
        expected={ref for fid in r['fact_ids'] for ref in packet['facts'][fid]['source_refs']}
        if (not isinstance(r['refs'],list) or not r['refs'] or len(r['refs'])!=len(set(r['refs']))
                or not set(r['refs'])<=expected):
            raise ValueError('Science references must resolve within bound exact operands')
        # Fact IDs retain full immutable provenance without repeating all paths.
        if any(not set(r['refs']) & set(packet['facts'][fid]['source_refs']) for fid in r['fact_ids']):
            raise ValueError('Every cited fact needs a bound scalar reference')
        _text(r['reason'])
        if not isinstance(r['limitations'],list) or not r['limitations'] or len(r['limitations'])>20:
            raise ValueError('Scientific limitations must be explicit')
        for limit in r['limitations']:_text(limit)
    return dict(valid=True,scientific_claim_verified=False,program_conditions_unchanged=True,
                ABC_executed=False,reviewed_applications=len(seen),complete_fact_provenance_preserved=True)


def make_scientific_fixture(packet):
    """Program-authored diagnostic example, never an LLM scientific result."""
    reviews=[]
    for aid,a in packet['applications'].items():
        rid=a['rule_id'];assessment='unresolved'
        if rid in ('SCI-ARC','SCI-COLOUR-READY','SCI-COLOUR-SOURCE','SCI-FOREGROUND'):
            assessment='measurement_limited'
        elif rid=='SCI-ALTERNATIVES':assessment='comparison_needed'
        elif rid=='SCI-RAW-RESIDUAL' and any(packet['facts'][fid]['values']['sign_changed'] is True for fid in a['required_fact_ids']):
            assessment='requires_model_comparison'
        reasons=(a['missing_premises'] or ['Descriptive positions/views are available; lens compatibility has not been established.'])
        reviews.append(dict(application_id=aid,assessment=assessment,scope_members=a['scope_members'],
            source_partition=a['source_partition'],fact_ids=a['required_fact_ids'],
            refs=sorted({packet['facts'][fid]['source_refs'][0] for fid in a['required_fact_ids']}),
            reason='Offline fixture: '+' '.join(reasons),
            limitations=['Program-authored example, not validated model reasoning; no calibrated pass, physical identity or grade.']))
    return dict(reviews=reviews,summary='Offline scientific-node interface exercised; competing hypotheses and scientific gaps remain.',ABC_status='not_executed')


class ScientificEvidenceSession:
    def __init__(self,foundation):self.foundation=deepcopy(foundation)

    def run(self,source,sid,proposals,client):
        before=digest(source);graph=build_case_graph(source,sid,self.foundation,proposals=proposals)
        packet=compile_scientific_evidence(source,sid,self.foundation,proposals=proposals)
        base=node_payload('evaluate',graph,self.foundation,{},[],NodeRuntimeBudget())
        payload=prepare_science_node_input(base,packet);prompt=PROMPT.read_text(encoding='utf-8')
        events=[];output=None;validation=None;calls=0;status='client_not_enabled_for_this_phase'
        if type(client) is ScriptedNodeClient:
            for attempt in range(2):
                calls+=1;raw=None
                try:
                    raw,metadata=client.complete(prompt,payload)
                    if not isinstance(raw,str) or len(raw)>300000:raise ValueError('Bounded scientific-node JSON required')
                    output=json.loads(raw,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite science output')))
                    validation=validate_scientific_review(output,packet)
                except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError) as exc:
                    events.append(dict(kind='rejected_scientific_review',call=calls,response_digest=digest(raw),error_type=type(exc).__name__))
                    payload['repair']='Return the closed scientific-review object; prior response did not satisfy the contract.'
                    status='node_validation_failed';output=None
                    continue
                events.append(dict(kind='accepted_scientific_review',call=calls,input_digest=digest(payload),
                    output_digest=digest(output),metadata=metadata))
                status='completed';break
        validate_scientific_evidence(packet,source,sid,self.foundation)
        if digest(source)!=before:raise ValueError('Source changed during science-node session')
        return dict(schema='scientific_evidence_session_v1',scene_id=sid,status=status,packet=packet,
            output=output,validation=validation,events=events,
            client_inputs=deepcopy(client.inputs) if type(client) is ScriptedNodeClient else [],
            origin='program_authored_offline_fixture',scripted_client_calls=calls,actual_model_calls=0,
            new_measurements=0,source_unchanged=True,ABC_status='not_executed',prompt_digest=digest(prompt))
