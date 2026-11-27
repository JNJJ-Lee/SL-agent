import gzip
import json


def test_distribution_even_length_uses_mathematical_median():
    from experiments.hybrid_line_b.context_audit import distribution
    assert distribution([2,973])['median']==487.5
    assert distribution([])['median']==0


def test_repeated_inspections_and_schema_size_are_audited(tmp_path):
    from experiments.hybrid_line_b.context_audit import audit
    node=tmp_path/'runs/C001_r1/nodes/0_visual';node.mkdir(parents=True)
    for i in (1,2):
        request={'messages':[{'role':'user','content':[{'type':'text','text':json.dumps({'current':{'recent_evidence':{'E1':{'value':'x'*400}}},'remaining_calls':3-i})}]}],
                 'tools':[{'function':{'name':'inspect','parameters':{'a':'b'*100}}}]}
        (node/f'request_{i:02}.json.gz').write_bytes(gzip.compress(json.dumps(request).encode()))
        reply={'metadata':{'usage':{'prompt_tokens':100,'completion_tokens':10}},'actions':[{'name':'inspect','arguments':json.dumps({'bounds':[0,0,20,20],'plane':'raw','reason':str(i)}),'result':{'status':'returned'}}]}
        (node/f'reply_{i:02}.json').write_text(json.dumps(reply))
    result=audit(tmp_path)
    assert result['total']['requests']==2 and result['total']['repeated_investigations']==1
    assert result['total']['tool_schema_chars']['max']>100
    assert result['largest_current_fields'][0]['field']=='recent_evidence'


def test_rejected_attempts_are_not_successful_repeated_observations(tmp_path):
    from experiments.hybrid_line_b.context_audit import audit
    node=tmp_path/'runs/C001_r1/nodes/0_system';node.mkdir(parents=True)
    request={'messages':[{'content':[{'type':'text','text':'{"current":{"mask_version":0}}'}]}],'tools':[]}
    for i in (1,2):
        (node/f'request_{i:02}.json.gz').write_bytes(gzip.compress(json.dumps(request).encode()))
        reply={'actions':[{'name':'program_proposals','arguments':'{}','result':{'status':'rejected' if i==1 else 'returned'}}]}
        (node/f'reply_{i:02}.json').write_text(json.dumps(reply))
    total=audit(tmp_path)['total']
    assert total['investigations']==2 and total['repeated_investigations']==1
    assert total['accepted_investigations']==1 and total['repeated_accepted_investigations']==0
