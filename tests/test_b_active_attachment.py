def test_live_attachment_investigate_packet_choose_conserves(tmp_path):
    import numpy as np
    from astropy.io import fits
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    y,x=np.indices((300,300));r=np.hypot(x-150,y-150);theta=np.arctan2(y-150,x-150)
    ring=(abs(r-25)<1.5)&(theta>.2)&(theta<2.8)
    target=ring&(theta>1)&(theta<1.6);refs=ring&~target;target|=(x-152)**2+(y-181)**2<9
    target|=(x>=153)&(x<=158)&(y>=178)&(y<=180)
    data=ring*4.+25*np.exp(-((x-152)**2+(y-181)**2)/2)
    s=Workspace(tmp_path/'run',dict(data=data,residual=data,rms=np.ones(data.shape),model=np.zeros(data.shape)),{'S1':target,'S2':refs},[150,150],fits.Header())
    np.savez(tmp_path/'psf.npz',psf_fwhm=2.4)
    t=ActiveTools(s,{'private_context':{'path':str(tmp_path/'psf.npz')}},tmp_path)
    t.execute('visual','investigate_arc',dict(target='S1',references=['S2'],point=[152,181],reason='program-only check'))
    qid=next(k for k,p in t.partitions.items() if p['method'].startswith('attachment_'))
    seen=set()
    for _ in range(4):
        packet=t.packet('visual')
        for eid in packet['evidence_ids']:s.receipts[eid]['consumed']=True;s.receipts[eid]['consumed_by']=['visual']
        s.consume_view(s.version);t.after_consumed('visual',packet)
        for k in list(t.next_presented):
            assert t.partitions[k]['image_path'] in packet['images']
            seen.add(k)
            if k!=qid:t.execute('visual','choose_partition',dict(proposal=k,decision='keep',reason='comparison'))
        if qid in seen:break
    assert qid in seen
    out=t.execute('visual','choose_partition',dict(proposal=qid,decision='separate_uncertain',reason='retain alternatives'))
    assert out['status']=='changed'
    import pytest
    with pytest.raises(ValueError):t.execute('visual','choose_partition',dict(proposal=qid,decision='keep',reason='stale batch action must be rejected safely'))
    assert np.array_equal(np.logical_or.reduce([s.masks[k] for k in s.active]),target|refs)
    t.execute('visual','inspect',dict(bounds=[140,170,165,190],plane='raw',reason='fresh requested image'))
    requested=t.pending_images[-1]
    packet=t.packet('visual')
    assert requested in packet['images']
    assert any(s.receipts[e]['value'].get('view',{}).get('path')==requested for e in packet['evidence_ids'])
    assert t.partitions[qid]['image_path'] in packet['images']
