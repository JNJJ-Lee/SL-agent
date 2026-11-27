"""Bind a posthoc offline study to its original observation, not a live model step."""
import hashlib,json
from pathlib import Path

def attachment(lane,case,raw_sha,store):
    root=Path(lane)/'outputs/hybrid_line_b/arc_attachments_20261127'
    if case!='C104' or not (root/'protocol.json').is_file():return None
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    protocol=read(root/'protocol.json')
    if protocol['raw_fits_sha256']!=raw_sha:return None
    summary=read(root/'C104/summary.json')
    for filename,key in [('preview.png','preview_sha256'),('arrays.npz','arrays_sha256')]:
        if hashlib.sha256((root/'C104'/filename).read_bytes()).hexdigest()!=summary[key]:raise ValueError('Offline attachment study changed')
    nominal=next(v for v in summary['variants'] if v['contour_sigma']=='1.5')
    return dict(kind='posthoc_program_only',API_calls=0,candidates=nominal['candidates'],
        conclusion='本轮未解决戒指托：仅按形态主要裁掉顶部外围；加入弱信号条件后不额外移出像素。不能据此确认噪声或真实弧。',
        source='V0原始S1支持；本轮程序试验，未调用DeepSeek、未改旧Mask、未选择方案。',
        image=store.file(root/'C104/preview.png','连接部分调查：粉=附着候选，橙=亮斑候选，绿=余部',False,
            '事后离线程序候选，未送入LLM。弧带裁剪未消除托架主体；颜色不是物理身份。'),
        report_uri=(root/'index.html').as_uri())
