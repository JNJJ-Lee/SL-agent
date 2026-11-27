"""Human grouping sidecars over exact current supports. No detector or ABC run."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import uuid

from scripts.backend_foundation_contracts_20261101 import validate_bound_reference
from expert_agent.vision.foreground_annotation import atomic_json


def new_reference(template):
    record=deepcopy(template);record['usage']='human_reference'
    record['notes']='';record['needs_split_atoms']=[]
    return record


def _selected(values, known):
    if not values or len(values)!=len(set(values)) or not set(values)<=set(known):
        raise ValueError('请选择存在的编号，不能重复或留空。')
    return set(values)


def _system_unknown(record):
    systems=record['systems'];known={g['id'] for g in record['fragments']['image_groups']}
    used=set().union(*(set(h['images']) for h in systems['accepted'])) if systems['accepted'] else set()
    systems['excluded_images']=[i for i in systems['excluded_images'] if i in known]
    systems['unknown_images']=sorted(known-used-set(systems['excluded_images']))
    systems['coverage']='partial'


def assign_image(record, atoms):
    f=record['fragments'];known={a['id'] for a in record['binding']['atoms']};chosen=_selected(atoms,known)
    used=set().union(*(set(g['atoms']) for g in f['image_groups'])) if f['image_groups'] else set()
    if chosen&used:
        raise ValueError('选中的块已属于某个结构；请先解散相应结构再重新组合，避免悄悄移动成员。')
    if chosen&set(record.get('needs_split_atoms',[])):
        raise ValueError('有块被标为需要细分，请先撤销该标记或保留未知。')
    ids={g['id'] for g in f['image_groups']};number=1
    while f'I{number}' in ids:number+=1
    f['image_groups'].append(dict(id=f'I{number}',atoms=sorted(chosen)))
    f['unknown_atoms']=[a for a in f['unknown_atoms'] if a not in chosen]
    f['excluded_atoms']=[a for a in f['excluded_atoms'] if a not in chosen]
    f['coverage']='partial';_system_unknown(record)


def remove_image(record, image_id):
    f=record['fragments'];group=next((g for g in f['image_groups'] if g['id']==image_id),None)
    if group is None:raise ValueError('请选择要解散的结构。')
    f['image_groups']=[g for g in f['image_groups'] if g['id']!=image_id]
    f['unknown_atoms']=sorted(set(f['unknown_atoms'])|set(group['atoms']))
    f['coverage']='partial'
    record['systems']['accepted']=[h for h in record['systems']['accepted'] if image_id not in h['images']]
    _system_unknown(record)


def mark_atoms(record, atoms, status):
    chosen=_selected(atoms,{a['id'] for a in record['binding']['atoms']})
    f=record['fragments'];used=set().union(*(set(g['atoms']) for g in f['image_groups'])) if f['image_groups'] else set()
    if chosen&used:raise ValueError('这些块已分到结构；先解散该结构，再更改归属。')
    if status not in ('unknown','excluded','needs_split'):raise ValueError('未知标记。')
    for key in ('unknown_atoms','excluded_atoms'):f[key]=[a for a in f[key] if a not in chosen]
    record['needs_split_atoms']=[a for a in record.get('needs_split_atoms',[]) if a not in chosen]
    target='excluded_atoms' if status=='excluded' else 'unknown_atoms'
    f[target]=sorted(set(f[target])|chosen)
    if status=='needs_split':record['needs_split_atoms']=sorted(set(record['needs_split_atoms'])|chosen)
    f['coverage']='partial'


def add_system(record, images):
    if record.get('local_expert_grade')!='A':raise ValueError('首版系统组合只标A样本；本例仍可标碎片归属。')
    chosen=_selected(images,{g['id'] for g in record['fragments']['image_groups']})
    systems=record['systems']
    if chosen&set(systems['excluded_images']):raise ValueError('含有明确不参与的结构，请先改回未知。')
    if any(set(h['images'])==chosen for h in systems['accepted']):raise ValueError('这套系统组合已经保存。')
    ids={h['id'] for h in systems['accepted']};number=1
    while f'H{number}' in ids:number+=1
    systems['accepted'].append(dict(id=f'H{number}',images=sorted(chosen)))
    _system_unknown(record)


def mark_images(record, images, status):
    if record.get('local_expert_grade')!='A':raise ValueError('本例不收集系统组合标签。')
    chosen=_selected(images,{g['id'] for g in record['fragments']['image_groups']});s=record['systems']
    used=set().union(*(set(h['images']) for h in s['accepted'])) if s['accepted'] else set()
    if chosen&used:raise ValueError('成员已在认可方案中；请先删除相关方案。')
    if status not in ('excluded','unknown'):raise ValueError('未知标记。')
    s['excluded_images']=[i for i in s['excluded_images'] if i not in chosen]
    if status=='excluded':s['excluded_images']=sorted(set(s['excluded_images'])|chosen)
    _system_unknown(record)


class ReviewStore:
    """Optimistic locking, immutable revisions, atomic pointer, explicit submit."""
    def __init__(self, root):self.root=Path(root)

    def directory(self, case_id):
        if not isinstance(case_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',case_id):
            raise ValueError('无效对象编号。')
        return self.root/case_id

    def load(self, template):
        directory=self.directory(template['case_id']);pointer=directory/'latest.json'
        if not pointer.exists():return new_reference(template),None,'new'
        p=json.loads(pointer.read_text('utf8'));revision=p['revision']
        if not re.fullmatch(r'[a-f0-9]{32}',revision):raise ValueError('标注版本编号错误。')
        file=directory/'versions'/f'{revision}.json'
        if hashlib.sha256(file.read_bytes()).hexdigest()!=p['sha256']:raise ValueError('标注记录校验失败，原文件保留。')
        entry=json.loads(file.read_text('utf8'));record=entry['record']
        validate_bound_reference(record,template)
        if entry['revision']!=revision or entry['status'] not in ('draft','submitted'):raise ValueError('标注状态错误。')
        return record,revision,entry['status']

    def load_submitted(self, template):
        record,_,status=self.load(template)
        if status!='submitted':raise ValueError('尚未明确提交的草稿不能当训练参考。')
        return record

    def save(self, record, template, *, expected_revision, status):
        self.directory(record['case_id']);validate_bound_reference(record,template)
        if record.get('usage')!='human_reference' or status not in ('draft','submitted'):
            raise ValueError('只能保存真实人工参考的草稿/提交。')
        if not isinstance(record.get('notes',''),str):raise ValueError('备注必须为文本。')
        split=set(record.get('needs_split_atoms',[]))
        if not split<=set(record['fragments']['unknown_atoms']):raise ValueError('需细分的块应保留为未知。')
        directory=self.directory(record['case_id']);directory.mkdir(parents=True,exist_ok=True)
        lock=directory/'saving.lock'
        try:handle=lock.open('x',encoding='utf8')
        except FileExistsError as exc:raise ValueError('另一个窗口正在保存；请稍后重试。') from exc
        try:
            handle.write('grouping UI save');handle.close()
            _,current,_=self.load(template)
            if current!=expected_revision:raise ValueError('其他窗口已更新这例；请重新载入，防止覆盖新标注。')
            revision=uuid.uuid4().hex;file=directory/'versions'/f'{revision}.json'
            entry=dict(schema='grouping_review_revision_v1',revision=revision,previous_revision=current,
                       created_utc=datetime.now(timezone.utc).isoformat(),status=status,record=record)
            atomic_json(file,entry)
            atomic_json(directory/'latest.json',dict(revision=revision,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            return revision
        finally:
            if not handle.closed:handle.close()
            lock.unlink(missing_ok=True)
