"""Offline diagnostic capability and deterministic protocol fixtures. No transport."""
from copy import deepcopy
from dataclasses import dataclass
import json

from .ordinary_case_graph import build_case_graph
from .ordinary_case_selection import digest
from .numeric_node_protocol import validate_query


@dataclass(frozen=True)
class NodeRuntimeBudget:
    max_client_calls: int = 6
    max_registered_proposals: int = 6
    max_query_requests: int = 2
    max_query_rounds: int = 1
    max_format_repairs: int = 1

    def __post_init__(self):
        for key,value in vars(self).items():
            if type(value) is not int or value < (1 if key in ('max_client_calls','max_registered_proposals') else 0):
                raise ValueError('Invalid runtime budget')
        if self.max_client_calls>24 or self.max_registered_proposals>6 or self.max_query_requests>2 or self.max_query_rounds>1 or self.max_format_repairs>1:
            raise ValueError('Budget exceeds offline phase limits')


class ScriptedNodeClient:
    def __init__(self, responses):
        self.responses=deepcopy(responses); self.inputs=[]; self.network_calls=0

    def complete(self, system, payload):
        self.inputs.append(dict(system=system,payload=deepcopy(payload)))
        if not self.responses: raise ValueError('Offline fixture exhausted')
        response=self.responses.pop(0)
        if response['stage']!=payload['stage']: raise ValueError('Offline fixture stage mismatch')
        raw=response['output']
        if not isinstance(raw,str): raw=json.dumps(raw,ensure_ascii=False,allow_nan=False)
        return raw,dict(origin='program_authored_offline_fixture',network_calls=0)


class FrozenCacheBroker:
    def __init__(self, graph):
        self.binding=(graph['source_digest'],digest(graph['scene']))
        self.cache={}; self.replies={}

    def execute(self, request, graph, foundation):
        if (graph['source_digest'],digest(graph['scene']))!=self.binding:
            raise ValueError('Frozen cache source binding changed')
        validate_query(request,graph,foundation)
        if request['id'] in self.replies: raise ValueError('Repeated query ID')
        key=digest(dict(binding=self.binding,tool=request['tool'],arguments=request['arguments']))
        hit=key in self.cache
        if not hit:
            bands=deepcopy(graph['scene']['measurements'][request['arguments']['measurement_id']]['colour'])
            self.cache[key]=dict(status='cached' if bands else 'unavailable',bands=bands,
                source_colour_established=False,new_photometry=False)
        reply=dict(request=deepcopy(request),answer=deepcopy(self.cache[key]),cache_key=key,
            cache_hit=hit,independent_evidence_added=0,origin='existing_frozen_cache')
        self.replies[request['id']]=deepcopy(reply)
        return reply


def make_scripted_validation_client(source, sid, foundation):
    """Program-authored example: cannot measure model quality or scientific success."""
    initial=build_case_graph(source,sid,foundation)
    scene=initial['scene']
    members=[u['measurement_ids'][0] for u in scene['units'].values() if u['measurement_ids']]
    proposal=dict(id='D1',members=members,source_partitions=[dict(id='ONE',groups=[dict(members=members)])],
        reason='Offline protocol fixture: one sampled location per processing region; identity untested.')
    graph=build_case_graph(source,sid,foundation,proposals=initial['proposals']+[proposal])
    def evaluation(action):
        js=[];alts=[]
        for p in graph['proposals']:
            mid=p['members'][0];aid='A:'+mid+':signal';a=graph['nodes'][aid]['application']
            refs=[r for premise in a['premises'].values() for r in premise['refs']]
            js.append(dict(hypothesis_id=p['id'],application_id=aid,scope_members=[mid],stance=a['stance'],refs=refs,
                reason='Only local residual-contrast condition is recorded.',limitations=['No lens/source identity or independent image count established.']))
            alts.append(dict(hypothesis_id=p['id'],alternative_id='ALT:'+p['id']+':ordinary_neighbours_or_projection',
                state='unresolved',refs=refs,reason='No distinguishing test for projection is available in this offline cache.'))
        return dict(judgements=js,alternative_checks=alts,next_action=action,reason='Fixture transition, not scientific choice.')
    query=dict(id='Q1',tool='cached_colour',arguments=dict(measurement_id=members[0]),
        question='Does the existing cached colour establish applicability to source comparison?',
        hypothesis_id='D1',target_members=[members[0]],rule_id='SCI-COLOUR-READY',target_proposition='source_colour_applicability')
    responses=[
        dict(stage='propose',output=dict(proposals=[proposal],basis=[dict(hypothesis_id='D1',
            refs=[f'{sid}.measurements.{mid}.relative_xy.0' for mid in members],
            reason='These registered sampled positions motivate a comparison branch, not lens identity.')],
            reason='Validate append-only registration.')),
        dict(stage='evaluate',output=evaluation('query')),
        dict(stage='query',output=dict(requests=[query],reason='Inspect existing cache, without new photometry.')),
        dict(stage='update',output=dict(updates=[dict(hypothesis_id='D1',query_ids=['Q1'],change_kind='information_confirmed',
            refs=['Q.Q1.answer.source_colour_established'],reason='Cache does not establish isolated source colour; keep source-colour evidence unknown.')],
            revisions=[],next_action='evaluate',reason='Revisit before concluding.')),
        dict(stage='evaluate',output=evaluation('synthesize')),
        dict(stage='synthesize',output=dict(preferred_hypotheses=[],summary='Offline protocol completed; no scientifically preferred system or grade established.',
            support_refs=[],opposition_refs=[],unknowns=['Lens-compatible geometry','Physical image/source grouping','Applicable isolated source colour','Distinguishing competing explanations'],
            stop_reason='tools_cannot_resolve',ABC_status='not_executed'))]
    return ScriptedNodeClient(responses)
