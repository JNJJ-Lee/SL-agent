import json
import numpy as np
import pytest
from experiments.llm_first_arc_discovery.core import RawScene
from experiments.llm_first_arc_discovery.runtime import Discovery
from experiments.llm_first_arc_discovery.test_core import scene


class Scripted:
    def __init__(self,actions): self.actions=iter(actions); self.inputs=[]
    def complete(self,messages,tools=None,tool_choice='auto'):
        from expert_agent.visual_workflow.client import _validate_messages
        self.inputs.append(json.dumps(messages))
        action=next(self.actions)
        return {'role':'assistant','content':None,'tool_calls':[{'id':str(len(self.inputs)),'type':'function','function':{'name':'arc_action','arguments':json.dumps(action)}}]}, {'estimated_cost_rmb':0,'usage':{},'fixture':True,'images':_validate_messages(messages)[0]}


def test_discovery_refine_finish_and_no_reference_payload(tmp_path):
    c=Scripted([
        {'action':'propose','region':{'kind':'box','bounds':[35,15,55,35]},'reason':'elongated','alternatives':'galaxy','uncertainty':'high'},
        {'action':'refine','candidate_id':'R01','operation':'threshold','parameters':{'k':3,'seed':[42,22]},'reason':'remove faint surroundings'},
        {'action':'finish','reason':'uncertain physical identity; morphology only'}])
    r=Discovery(scene(tmp_path),tmp_path/'run',c,max_calls=4).run()
    assert r['status']=='completed' and r['model_calls']==3 and r['tool_calls']==3
    assert len(r['history'])==2 and r['candidates']['R01']['measurements']['pixels']==98
    assert all('original_path' not in s and 'reference_mask' not in s and 'expert_grade' not in s for s in c.inputs)


def test_invalid_operation_stops_and_preserves_log(tmp_path):
    c=Scripted([{'action':'refine','candidate_id':'OLD1','operation':'erode'}, {'action':'read_old_candidates'}])
    r=Discovery(scene(tmp_path),tmp_path/'run',c).run()
    assert r['status']=='invalid_operation_stop' and r['model_calls']==2
    assert (tmp_path/'run'/'events.jsonl').is_file()


def test_call_budget_and_nonoverwrite(tmp_path):
    c=Scripted([{'action':'view','bounds':[0,0,300,300]}])
    s=scene(tmp_path)
    r=Discovery(s,tmp_path/'run',c,max_calls=1).run()
    assert r['status']=='call_limit' and r['model_calls']==1
    with pytest.raises(FileExistsError): Discovery(s,tmp_path/'run',c)


def test_finish_cannot_skip_visual_review_and_region_alias(tmp_path):
    d=Discovery(scene(tmp_path),tmp_path/'run',Scripted([]))
    r,_=d.execute({'action':'propose','region':{'kind':'box','bounds':[35,15,55,35]},'reason':'x','alternatives':'x','uncertainty':'x'})
    with pytest.raises(ValueError,match='review'): d.execute({'action':'finish','reason':'done'})
    r,_=d.execute({'action':'refine','candidate_id':'R01','operation':'replace','region':{'kind':'box','bounds':[40,20,50,30]},'reason':'x'})
    assert r['measurements']['pixels']==98
