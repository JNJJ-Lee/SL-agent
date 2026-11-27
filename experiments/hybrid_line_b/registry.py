"""B-line adapter: model chooses handles; legacy scientific guards remain authoritative."""
from copy import deepcopy
from pathlib import Path
from expert_agent.autonomous_visual.tools import ToolRegistry
from expert_agent.autonomous_visual.runtime import sha
from .catalog import catalog, project
from .environment import validate_bundle


class Registry(ToolRegistry):
    def __init__(self, root, bundle, out, **kwargs):
        validate_bundle(bundle)
        super().__init__(root,bundle,out,**kwargs)

    def knowledge_binding(self):
        result=super().knowledge_binding()
        result['b_protocol']={name:sha(Path(__file__).with_name(name))
                              for name in ('registry.py','catalog.py','system.md','environment.py')}
        return result

    def definitions(self):
        schema=super().definitions()
        save=next(x['function'] for x in schema if x['function']['name']=='save_hypotheses')
        hypothesis=save['parameters']['properties']['hypotheses']['items']
        hypothesis['required'].remove('evidence');hypothesis['properties'].pop('evidence')
        link=hypothesis['properties']['assessment']['properties']['links']['items']
        link['required']=['handle','role','claim']
        link['properties'].pop('evidence_id');link['properties'].pop('pointer')
        link['properties']['handle']={'type':'string','minLength':1,'maxLength':80}
        save['description']='追加假设，links只填真实返回的handle、role、claim。程序绑定证据与版本，保留科学守卫；不改变mask。'
        return schema

    def initial_context(self, initial):
        return {'input_evidence_handles':[dict(image_type=x['image_type'],handle=catalog(x['image_type'],x)[0]['handle'],
            allowed_roles=['supports','conflicts','context','inconclusive'],evidence_kind='input_observation_not_knowledge') for x in initial]}

    def tool_context(self, eid, result, tool_name=None):
        from expert_agent.autonomous_visual.hypotheses import _feature_kind, _kind, _contains_priority, pointer_value, _status
        from expert_agent.autonomous_visual.runtime import public
        visible=public(result);tool=tool_name or result.get('tool','')
        if tool=='save_hypotheses':
            return {'evidence_handles':[], 'catalog_note':'Saved assertions are history, never independent evidence.'}
        entries=[]
        for entry in catalog(eid,result):
            pointer=entry['pointer'];value=pointer_value(visible,pointer)
            kind=_feature_kind(visible,pointer) or _kind(pointer,tool)
            if tool!='knowledge_search' and _contains_priority(value):kind='proposal_priority'
            roles=['supports','conflicts','context','inconclusive']
            if kind in ('proposal_priority','measurement_definition'):roles=['context']
            elif kind=='scientific_knowledge':
                roles=['basis','context'] if any(pointer.startswith('/'+k+'/') for k in ('sections','cards','entries','decision_rules')) else []
            elif not pointer:roles=['context','inconclusive']
            if _status(result) not in ('completed','measured','retrieved','partial'):roles=['inconclusive']
            if roles:entries.append({k:v for k,v in entry.items() if k!='pointer'}|dict(allowed_roles=roles,evidence_kind=kind))
        return {'evidence_handles':entries,
                'catalog_limit':512,'catalog_note':'目录有上限；需要未列出的量可调用candidate_detail或具体测量。'}

    def prepare_arguments(self, name, args):
        if name!='save_hypotheses':return args
        receipts,initial,_=self._evidence_context
        return {**args,'hypotheses':project(args['hypotheses'],receipts,initial)}

    def prepare_final(self, answer):
        if not isinstance(answer,dict) or 'interpretations' not in answer:
            raise ValueError('Final JSON requires interpretations')
        answer=deepcopy(answer)
        receipts,initial,_=self._evidence_context
        answer['interpretations']=project(answer['interpretations'],receipts,initial)
        return answer
