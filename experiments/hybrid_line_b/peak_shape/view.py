"""Read-only attachment of posthoc program-only study, never an executed LLM step."""
import json,hashlib
from pathlib import Path
def attachment(lane,case,raw_sha,store):
    root=Path(lane)/'outputs/hybrid_line_b/peak_shape_20261127_final'
    if case!='C104' or not (root/'protocol.json').exists():return None
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf8'))
    if protocol['raw_fits_sha256']!=raw_sha:return None
    directory=root/case;summary=json.loads((directory/'summary.json').read_text(encoding='utf8'))
    for name,key in [('preview.png','preview_sha256'),('arrays.npz','arrays_sha256')]:
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=summary[key]:raise ValueError('Offline shape artifact changed')
    return dict(kind='posthoc_program_only',API_calls=0,source='V0原始S1支持；不是本次模型决策，原Mask未改',
        candidates=summary['candidates'],image=store.file(directory/'preview.png','事后形状分区：绿为剩余支持，橙为亮斑候选',False,
            '离线工具新结果，未送入LLM；不确认橙色污染或粉色真实弧。外推不禁用形状工具；该图不回填旧运行。'),
        report_uri=(root/'index.html').as_uri(),limitation='切分不等于证明无关。亮结对照可被同样切分；恢复必须在原图与残差都得到支持，仍只是假设。')
