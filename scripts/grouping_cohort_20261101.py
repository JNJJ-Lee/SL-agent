"""Shared, source-bound grouping cohort and resume policy (no training)."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
POINTER='outputs/grouping_annotation_20261101/cohort_pointer.json'
SEED='outputs/backend_foundation_20261101/private/current_observation_inventory.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def workspace_path(relative,root=ROOT):
    root=Path(root).resolve();p=(root/relative).resolve()
    if not p.is_relative_to(root):raise ValueError('来源路径必须位于项目目录内。')
    return p


def active_inventory(root=ROOT):
    pointer=Path(root)/POINTER
    if not pointer.exists():return read(Path(root)/SEED)
    value=read(pointer);path=workspace_path(value['path'],root)
    if sha(path)!=value['sha256']:raise ValueError('扩样清单校验失败，不能混用其他版本。')
    return read(path)


def bound_template(row,root=ROOT):
    path=workspace_path(row.get('template_path','outputs/backend_foundation_20261101/'+row.get('template','')),root)
    if row.get('template_sha256') and sha(path)!=row['template_sha256']:raise ValueError('标注模板校验失败。')
    return read(path)


def next_pending(statuses,start=None):
    if start is None:
        if 'draft' in statuses:return statuses.index('draft')
        return next((i for i,s in enumerate(statuses) if s!='submitted'),None)
    return next((i for offset in range(1,len(statuses)+1)
                 if statuses[i:=(start+offset)%len(statuses)]!='submitted'),None)
