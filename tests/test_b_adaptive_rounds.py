from types import SimpleNamespace
def test_progress_extensions_never_exceed_eight_calls(tmp_path):
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    state=SimpleNamespace(version=0,nodes={},events=[],consume_view=lambda _:None,save=lambda:None)
    class T:
        final_decision_actions=set()
        def packet(self,node):return dict(version=0,text={'mask_version':0},images=[],evidence_ids=[])
        def extension_reason(self,node,records):return 'pending_partition_review'
        def definitions(self,node):return [{'type':'function','function':{'name':n,'parameters':{'type':'object','properties':{}}}} for n in ('record_claim','end_node')]
        def execute(self,node,name,args):
            if name=='end_node':state.nodes[node]={'status':'completed'}
            return {'status':'saved'}
    class C:
        calls=0
        def complete(self,*args,**kwargs):
            self.calls+=1;n='end_node' if self.calls==8 else 'record_claim'
            return {'role':'assistant','tool_calls':[{'id':str(self.calls),'type':'function','function':{'name':n,'arguments':'{}'}}]},{}
    client=C();result=node_loop(state,T(),client,'visual',tmp_path/'node',3)
    assert client.calls==8 and result['status']=='completed'
    assert all(e['to_calls']<=8 for e in state.events)
