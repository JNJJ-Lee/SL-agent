def test_round_limit_is_not_reported_as_RMB_exhaustion():
    from experiments.hybrid_line_b.selection_view import summarize
    state={'version':0,'relations':{'images':{},'systems':{}},'nodes':{'stitch':{'decision':dict(version=0,outcome='incomplete',ids=[],actor='program',reason_codes=['budget_exhausted'],reason='Program-observed bounded_stop; calls=8; rejected operations=1.')}}}
    result=summarize('stitch',state,[])
    assert result['operational_cause']=='round_limit'
    assert result['reason_codes']==['budget_exhausted']
