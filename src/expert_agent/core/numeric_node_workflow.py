"""Bounded, append-only offline node controller. ABC and live clients are disabled."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .numeric_scene_contract import assert_blind
from .numeric_node_protocol import NODE_CONTRACTS, validate_node_output
from .numeric_node_runtime import FrozenCacheBroker, NodeRuntimeBudget, ScriptedNodeClient
from .ordinary_case_graph import build_case_graph, validate_case_graph
from .ordinary_case_selection import digest


PROMPT_PATH=Path(__file__).resolve().parents[1]/'skills'/'lens_numeric_node_runtime.md'


def _bounded_structure(value):
    pending=[(value,0)]
    while pending:
        item,depth=pending.pop()
        if depth>32:raise ValueError('Node output nesting exceeds protocol limit')
        if isinstance(item,dict):pending.extend((v,depth+1) for v in item.values())
        elif isinstance(item,list):pending.extend((v,depth+1) for v in item)


def node_payload(stage,graph,foundation,replies,history,budget,repair=None):
    """Expose only public numbers, registered hypotheses, rules and audit outputs."""
    payload=dict(stage=stage,node_contract=deepcopy(NODE_CONTRACTS[stage]),scene_id=graph['scene_id'],source_digest=graph['source_digest'],
        scene=deepcopy(graph['scene']),registered_hypotheses=deepcopy(graph['proposals']),
        program_applications={k:deepcopy(v) for k,v in graph['nodes'].items() if v['kind']=='RuleApplication'},
        scientific_rules=deepcopy(foundation['rules']),
        runtime_tools=dict(cached_colour=dict(new_measurement=False,source_colour_established=False)),
        query_results=deepcopy(replies),accepted_history=deepcopy(history),budget=asdict(budget),
        phase='offline_protocol_validation',repair=repair)
    assert_blind(payload)
    return payload


class NumericNodeWorkflow:
    def __init__(self, foundation):
        self.foundation=deepcopy(foundation)

    def run(self,source,scene_id,client,budget=None):
        budget=budget or NodeRuntimeBudget()
        source_before=digest(source)
        graph=build_case_graph(source,scene_id,self.foundation)
        broker=FrozenCacheBroker(graph)
        events=[];history=[];calls=0;rounds=0;requests=0;stage='propose';status='running'
        coverage=dict(observations=True,composition=False,lens_evidence=False,
                      alternatives=False,next_query=False,diagnostic_conclusion=False)
        prompt=PROMPT_PATH.read_text(encoding='utf-8')
        if type(client) is not ScriptedNodeClient:
            status='client_not_enabled_for_this_phase'
        elif len(graph['proposals'])>budget.max_registered_proposals:
            status='budget_limited'
        while status=='running':
            repair=None;accepted=None
            for attempt in range(budget.max_format_repairs+1):
                if calls>=budget.max_client_calls:
                    status='budget_limited'; break
                payload=node_payload(stage,graph,self.foundation,broker.replies,history,budget,repair)
                calls+=1
                raw=None
                try:
                    raw,metadata=client.complete(prompt,payload)
                    if not isinstance(raw,str) or len(raw)>120000: raise ValueError('Bounded JSON object required')
                    output=json.loads(raw,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
                    _bounded_structure(output)
                    accepted=validate_node_output(stage,output,graph,self.foundation,broker.replies)
                    proposed=(accepted['proposals'] if stage=='propose' else
                              [r['proposal'] for r in accepted['revisions']] if stage=='update' else [])
                    if len(graph['proposals'])+len(proposed)>budget.max_registered_proposals:
                        status='budget_limited'
                        events.append(dict(kind='budget_rejected_node_output',stage=stage,output=accepted))
                        accepted=None; break
                    if stage=='query' and (rounds>=budget.max_query_rounds or requests+len(accepted['requests'])>budget.max_query_requests):
                        status='budget_limited'
                        events.append(dict(kind='budget_rejected_node_output',stage=stage,output=accepted))
                        accepted=None; break
                except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError) as exc:
                    # Unsafe rejected text is quarantined by digest; it is never fed back as facts.
                    events.append(dict(kind='rejected_node_output',stage=stage,call=calls,
                        response_digest=digest(raw),error_type=type(exc).__name__,
                        input_digest=digest(payload)))
                    repair='Prior output failed the closed node contract; return a valid object for this stage.'
                    if attempt==budget.max_format_repairs: status='node_validation_failed'
                    continue
                events.append(dict(kind='accepted_node_output',stage=stage,call=calls,
                    input_digest=digest(payload),output_digest=digest(accepted),output=deepcopy(accepted),metadata=metadata))
                break
            if status!='running': break
            history.append(dict(stage=stage,output=deepcopy(accepted)))
            if stage=='propose':
                graph=build_case_graph(source,scene_id,self.foundation,proposals=graph['proposals']+accepted['proposals'])
                coverage['composition']=True;coverage['lens_evidence']=False;coverage['alternatives']=False
                stage='evaluate'
            elif stage=='evaluate':
                coverage['lens_evidence']=coverage['alternatives']=True
                stage=accepted['next_action']
            elif stage=='query':
                rounds+=1
                for request in accepted['requests']:
                    reply=broker.execute(request,graph,self.foundation);requests+=1
                    events.append(dict(kind='query_result',stage=stage,reply=deepcopy(reply)))
                coverage['next_query']=True;stage='update'
            elif stage=='update':
                revisions=accepted['revisions']
                if revisions:
                    graph=build_case_graph(source,scene_id,self.foundation,
                        proposals=graph['proposals']+[r['proposal'] for r in revisions])
                coverage['lens_evidence']=coverage['alternatives']=False
                stage=accepted['next_action']
            elif stage=='synthesize':
                coverage['next_query']=coverage['diagnostic_conclusion']=True
                status='completed'
        validate_case_graph(graph,source,scene_id,self.foundation)
        if digest(source)!=source_before: raise ValueError('Source mutated during workflow')
        return dict(schema='numeric_node_offline_workflow_v1',scene_id=scene_id,status=status,
            origin='program_authored_offline_fixture',source_unchanged=True,source_digest=graph['source_digest'],
            final_graph=graph,semantic_outputs=history,events=events,replies=deepcopy(broker.replies),
            client_inputs=deepcopy(client.inputs) if type(client) is ScriptedNodeClient else [],
            client_calls=calls,actual_model_calls=0,network_calls=0,new_measurements=0,
            required_topic_coverage=coverage,coverage_is_scientific_validation=False,
            prompt_digest=digest(prompt),budget=asdict(budget),ABC_status='not_executed')
