def test_stitch_can_retain_nine_valid_images_without_silent_drop():
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    from expert_agent.autonomous_visual.tools import ToolRegistry
    from types import SimpleNamespace
    t=ActiveTools.__new__(ActiveTools);t.s=SimpleNamespace(active={'S1'},version=0,relations={'images':{},'systems':{}});t.partitions={};t.offered_evidence=[]
    schema=next(d['function']['parameters'] for d in t.definitions('stitch') if d['function']['name']=='end_node')
    ids=['I'+str(i) for i in range(9)]
    args=dict(outcome='selected',ids=ids,reason_codes=['investigation_complete'],reason='retain9 alternatives',uncertainties=[],upstream_policy='none',
        image_dispositions=[dict(image_id=i,disposition='single_independent',reason='independent candidate') for i in ids])
    ToolRegistry._validate(args,schema)
    assert schema['properties']['ids']['maxItems']==24
