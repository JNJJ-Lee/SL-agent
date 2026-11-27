"""Read-only chronology. Never label filesystem dates as measured run starts."""
import json
from datetime import datetime,timezone
from pathlib import Path

def run_timeline(run):
    run=Path(run);times=[];sources=[]
    for p in sorted((run/'nodes').glob('*/process.jsonl')):
        for line in p.read_text(encoding='utf8').splitlines():
            try:
                value=json.loads(line).get('timestamp')
                stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
                if stamp.tzinfo is None:continue
            except (ValueError,TypeError,AttributeError):continue
            times.append(stamp.astimezone(timezone.utc).timestamp());sources.append(str(p.relative_to(run)))
    source='recorded_operations'
    note='程序操作记录区间，非精确启动/结束时刻；显示北京时间。'
    if not times:
        paths=[p for p in (run/'nodes').glob('*/*') if p.is_file() and p.name.startswith(('request_','reply_'))]
        if not paths and (run/'state.json').exists():paths=[run/'state.json']
        times=[p.stat().st_mtime for p in paths];sources=[str(p.relative_to(run)) for p in paths]
        source='artifact_mtime';note='旧记录缺少操作时间；使用文件修改时间排序，非运行起止，复制文件可能改变此时间。'
    if not times:return dict(source='unknown',first_at=None,last_at=None,sort_epoch=None,note='未记录可核验时间',timezone='Asia/Shanghai',sources=[])
    def iso(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()
    return dict(source=source,first_at=iso(min(times)),last_at=iso(max(times)),sort_epoch=min(times),
        note=note,timezone='Asia/Shanghai',sources=sorted(set(sources)))
