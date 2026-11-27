"""Attach shared whole-group facts to the existing investigation controller.

Neither candidate membership answers nor grade labels enter this adapter.
Unseen LLM groupings are remeasured on existing masks, never inferred as facts.
"""
from copy import deepcopy
from itertools import combinations
import numpy as np
from .grouped_science_investigation import GroupedScienceAdapter,_id
from .numeric_scene_contract import assert_blind
from .ordinary_case_selection import digest
from .scientific_evidence_dependencies import dependency_graph,tool_fact
from .integrated_investigation import _reply_leaf
from ..vision.candidate_science_features import pair_colour_features
from ..vision.group_profile_evidence import measure_group_profiles
from ..vision.ordinary_structure_checks import polar_shape_comparison,foreground_pattern_comparison

VERSION='unified_scientific_adapter_20261103_v1'


def _has_number(value):
    if type(value) in (int,float):return True
    if isinstance(value,dict):return any(_has_number(v) for v in value.values())
    if isinstance(value,list):return any(_has_number(v) for v in value)
    return False


def _public_ordinary(value):
    pattern=value['foreground_pattern']
    # Retain descriptors, not radial sampling arrays in the LLM payload.
    planes={('processed' if k=='residual' else k):{a:b for a,b in pattern[k].items() if a!='samples'}
            for k in ('raw','foreground','residual')}
    return dict(polar_geometry=deepcopy(value['geometry']),projected_patterns=planes,
                complete_annuli_measured=pattern['annuli_measured'],complete_annuli_requested=pattern['annuli_requested'],
                physical_origin_certified=False,measurements_are_independent_votes=False,
                comparison_scope='Observed projected geometry and radial phase trend; no disk deprojection, lens or intrinsic-galaxy certification.')


class UnifiedScienceAdapter(GroupedScienceAdapter):
    def __init__(self,context,*,atomic_photometry=None,premeasured=None,origin_id='same_native_exposure',scheduled_question=None):
        super().__init__(context)
        self.atomic=deepcopy(atomic_photometry) if atomic_photometry is not None else dict(region_ids=[],bands={})
        self.additional_measurements=deepcopy(premeasured or {})
        self.origin_id=origin_id;self.scheduled_question=deepcopy(scheduled_question)
        self.citation_normalizations=[]
        self.prompt+='\n本次增加了整组原图/处理后剖面和普通结构的投影几何/径向相位实测。它们不是独立票，也不能据此认证旋臂或排除普通环。只用实际被测范围。nodes不填scope_members，程序按fact_ids确定。若有scheduled_question且尚未回复，先查询它；回复后说明实际改变，不把局部结果扩大成整圈。候选优先级不是等级。本次不要求输出ABC。'

    def additional(self,atoms):
        key=tuple(sorted(atoms))
        if key not in self.additional_measurements:
            mask=np.logical_or.reduce([self.context['masks'][a] for a in key])
            self.additional_measurements[key]=dict(observed_only=True,
                profiles=measure_group_profiles(mask,self.context),
                ordinary=dict(geometry=polar_shape_comparison(mask,self.context['center'],self.context['psf']),
                              foreground_pattern=foreground_pattern_comparison(mask,self.context)))
        return self.additional_measurements[key]

    def build_packet(self,source,sid,registry):
        # Parent validates all members/overlap before any exact-aperture update.
        packet=super().build_packet(source,sid,registry)
        if self.atomic.get('bands'):
            for h in registry:
                for ia,ib in combinations(h['images'],2):
                    aa,bb=tuple(sorted(ia['atoms'])),tuple(sorted(ib['atoms']))
                    colour=pair_colour_features(self.atomic,list(aa),list(bb))
                    self.colour[tuple(sorted((aa,bb)))]=dict(
                        state='conditional_exact_aperture_colour',comparable_colour_count=colour[0],
                        mean_absolute_colour_difference_mag=colour[1],maximum_absolute_colour_difference_mag=colour[2],
                        maximum_nominal_colour_pull=colour[3],maximum_control_split_colour_shift=colour[4],
                        controls_exclude_all_observations=True,physical_same_source_confirmed=False)
            packet=super().build_packet(source,sid,registry)
        for h in packet['scenarios']:
            h['competitor_status']['spiral']='projected_shapes_measured_limited'
            h['competitor_status']['intrinsic_ring']='projected_geometry_only'
            for image in h['measured_images']:
                added=self.additional(image['atoms']);gid=image['id']
                packet['facts'][gid+':ordinary']['values'].update(_public_ordinary(added['ordinary']))
                packet['facts'][gid+':reliability']['values'].update(
                    whole_observed_profile_summary=deepcopy(added['profiles']['summary']),
                    observed_profile_anchor_count=added['profiles']['anchor_count'],intrinsic_width=False,
                    foreground_source_decomposition=False)
                for category in ('ordinary','reliability'):
                    packet['facts'][gid+':'+category]['origin_id']=self.origin_id
        assert_blind(packet);return packet

    def public_payload(self,packet,stage,registry,tools,replies,prior_claims):
        for qid,reply in replies.items():
            if reply['request']['tool']=='candidate_batch':continue
            members=sorted(reply['request']['target_members'])
            categories=('fragments','reliability') if reply['request']['tool']=='measure_path' else ('reliability',)
            fact=dict(category=categories[0],scope_members=members,values=deepcopy(reply['answer']),
                      origin_id=self.origin_id,dependency_key='same_native_exposure',independent_evidence_added=0)
            if qid in packet['facts'] and packet['facts'][qid]!=fact:raise ValueError('Query fact cannot overwrite prior measurement')
            packet['facts'][qid]=fact
            for h in packet['scenarios']:
                if not set(members)<=set(h['members']):continue
                for question in h['questions']:
                    if question['id'] in categories and question['applicable'] and qid not in question['fact_ids']:
                        question['fact_ids'].append(qid)
                if qid not in h['fact_ids']:h['fact_ids'].append(qid)
        payload=super().public_payload(packet,stage,registry,tools,replies,prior_claims)
        # Controller consumes this internal shape; the separate output_contract
        # lists scientific fields. Never remove the controller's required key.
        payload['response_schema']=dict(type='object',required=list(payload['output_contract']))
        payload['output_contract']['reviews'][0]['nodes'][0].pop('scope_members')
        if packet['scenarios']:
            payload['output_contract']['reviews'][0]['competitor_status']=deepcopy(packet['scenarios'][0]['competitor_status'])
        payload['output_requirements']+=' 顶层从reviews开始，仅含output_contract的键，不输出type或schema。nodes仅写node_id,state,fact_ids,reason；程序按引用确定成员。spiral投影实测不是身份确认，intrinsic_ring只有形状对照，不得写已排除。'
        if self.scheduled_question and self.scheduled_question['id'] not in replies:
            payload['scheduled_question']=deepcopy(self.scheduled_question)
            payload['output_contract'].update(queries=[deepcopy(self.scheduled_question)],next_action='query',stop_reason='specific_question')
        assert_blind(payload);return payload

    def validate_assessment(self,o,packet,replies,tools,prior_claims=()):
        # The appended query fact and reply envelope refer to identical values.
        # Resolve only this exact alias; missing fields/other query IDs fail.
        for update in o.get('updates',[]):
            qid=update.get('query_id');refs=update.get('result_refs',[])
            if qid in replies and qid in packet['facts'] and packet['facts'][qid]['values']==replies[qid]['answer']:
                for i,ref in enumerate(refs):
                    prefix=qid+'.'
                    if isinstance(ref,str) and ref.startswith(prefix) and not ref.startswith(qid+'.answer.'):
                        canonical=qid+'.answer.'+ref[len(prefix):]
                        _reply_leaf(replies,canonical)
                        self.citation_normalizations.append(dict(original=ref,canonical=canonical))
                        refs[i]=canonical
        task=self.scheduled_question
        if task and task['id'] not in replies:
            if o.get('next_action')!='query' or len(o.get('queries',[]))!=1:
                raise ValueError('Execute registered unresolved question before finishing')
            q=o['queries'][0]
            if any(q.get(k)!=task[k] for k in ('id','tool','arguments','hypothesis_id','target_members')):
                raise ValueError('Use registered query scope and actual coordinates')
        for review in o.get('reviews',[]):
            for node in review.get('nodes',[]):
                refs=node.get('fact_ids',[])
                if not refs or any(fid not in packet['facts'] for fid in refs):raise ValueError('Actual fact references required')
                used=[f for f in refs if _has_number(packet['facts'][f]['values'])] if node.get('state') in ('support','tension') else refs
                if not used and node.get('state') in ('support','tension'):
                    raise ValueError('Support/tension requires measured numeric facts')
                node['scope_members']=sorted({a for fid in used for a in packet['facts'][fid]['scope_members']})
        return super().validate_assessment(o,packet,replies,tools,prior_claims)

    def evidence_graph(self,assessment,packet,replies):
        facts={fid:dict(members=f['scope_members'],origin_id=self.origin_id,values=f['values']) for fid,f in packet['facts'].items()}
        claims=[];issues=[]
        hs={h['id']:h['members'] for h in packet['scenarios']}
        for review in assessment['reviews']:
            for node in review['nodes']:
                cid=review['hypothesis_id']+':'+node['node_id']
                claims.append(dict(id=cid,hypothesis_id=review['hypothesis_id'],fact_ids=node['fact_ids']))
                if node['state'] in ('unknown','tension'):
                    issues.append(dict(id='issue:'+cid,target_fact_ids=node['fact_ids'],state='unresolved',
                                       reason=node['reason'],is_automatically_grade_decisive=False))
        for qid,reply in replies.items():
            request=reply['request'];facts[qid]=tool_fact(qid,reply['answer'],request['target_members'],self.origin_id)
            claims.append(dict(id='tool:'+qid,hypothesis_id=request['hypothesis_id'],fact_ids=[qid]))
        return dependency_graph(facts,claims,issues,hs)
