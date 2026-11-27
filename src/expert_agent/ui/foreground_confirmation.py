"""Explicit foreground approvals and relative-mask audits, outside science runs."""
from pathlib import Path
import os
import uuid
import numpy as np
from ..vision.foreground_annotation import atomic_json, load, sha, file_lock, now
from ..vision.foreground_capture import array_hash


def receipt_root(root,oid):
    path=(Path(root)/'foreground_confirmations'/oid).resolve()
    # Test roots and long astronomical identifiers can exceed MAX_PATH; no
    # operating-system setting or existing scientific path is changed.
    if os.name=='nt' and not str(path).startswith('\\\\?\\'):
        path=Path('\\\\?\\'+str(path))
    return path


def compare_extent(machine, human, protection=None, center_xy=None):
    human=np.asarray(human,bool)
    result={'reference':'expert_confirmed_visible_extent_not_flux_truth',
            'human_pixels':int(human.sum()),'machine_available':machine is not None,
            'automatically_judges_subtraction_or_lens_identity':False}
    if not human.any():
        return dict(result,status='human_extent_unavailable')
    if machine is None:
        return dict(result,status='machine_extent_unavailable')
    machine=np.asarray(machine,bool)
    if machine.shape!=human.shape:
        raise ValueError('机器和人工范围必须使用同一原生像素网格')
    intersection=int(np.count_nonzero(machine&human))
    union=int(np.count_nonzero(machine|human))
    result.update(status='compared',machine_pixels=int(machine.sum()),
        intersection_pixels=intersection,relative_missed_pixels=int(np.count_nonzero(human&~machine)),
        relative_extra_pixels=int(np.count_nonzero(machine&~human)),
        iou=intersection/union,exact_match=bool(np.array_equal(machine,human)))
    if protection is not None:
        result['overlap_drawn_protection_pixels']=int(np.count_nonzero(machine&np.asarray(protection,bool)))
    if center_xy is not None:
        x,y=map(lambda v:int(round(v)),center_xy)
        result['machine_center_inside_human_extent']=bool(0<=y<human.shape[0] and 0<=x<human.shape[1] and human[y,x])
    return result


def confirmation(root,oid,human,input_sha256):
    pointer=receipt_root(root,oid)/'latest.json'
    if not pointer.exists():
        return None
    ref=load(pointer)
    path=pointer.parent/ref['confirmation_id']/'record.json'
    if sha(path)!=ref['record_sha256']:
        raise ValueError('前景确认记录hash不符')
    record=load(path)
    source=Path(root)/record['source_review_record']
    if sha(source)!=record['source_record_sha256'] or sha(source.parent/'labels.npz')!=record['source_labels_sha256']:
        raise ValueError('前景确认的原始标注hash不符')
    if record['input_sha256']!=input_sha256 or record['foreground_mask_sha256']!=array_hash(np.asarray(human,bool)):
        return None
    return record


def confirm_extent(store,oid,revision,machine,protection=None,center_xy=None):
    # Use the same lock as ReviewStore.save: a different window cannot change
    # the revision between checking it and sealing the explicit approval.
    with file_lock(store.pointer(oid).with_suffix('.lock')):
        current,record,masks=store.current(oid)
        if current!=revision:
            raise RuntimeError('另一窗口已更新，请载入新版本后确认前景')
        human=np.asarray(masks.get('foreground_extent',False),bool)
        if not human.any():
            raise ValueError('前景范围为空；请画出范围或保留机器范围后再确认')
        report=compare_extent(machine,human,protection,center_xy)
        identifier=uuid.uuid4().hex
        directory=receipt_root(store.root,oid)/identifier
        directory.mkdir(parents=True)
        source=store.pointer(oid).parent/revision/'record.json'
        approved=dict(schema='foreground_extent_confirmation_v1',status='CONFIRMED',
            confirmation_id=identifier,object_id=oid,input_sha256=record['input_sha256'],
            run_id=record['run_id'],created_utc=now(),foreground_mask_sha256=array_hash(human),
            approval='machine_accepted_unchanged' if report.get('exact_match') else 'human_revised_or_drawn',
            source_review_record=str(source.relative_to(store.root)),source_record_sha256=sha(source),
            source_labels_sha256=record['labels_sha256'],automatic_extent_audit=report,
            training_release='NOT_RELEASED',scientific_run_modified=False)
        atomic_json(directory/'record.json',approved)
        atomic_json(directory.parent/'latest.json',dict(confirmation_id=identifier,record_sha256=sha(directory/'record.json')))
        return approved


def audit_text(report):
    if report.get('status')!='compared':
        return '已确认人工范围；当前没有可对照的机器范围。'
    details=[]
    if report.get('machine_center_inside_human_extent') is False:
        details.append('运行中心不在你圈定的范围内，需复核。')
    if report.get('overlap_drawn_protection_pixels',0)>0:
        details.append(f'机器范围与所画保护区重叠 {report["overlap_drawn_protection_pixels"]} 像素，需看图检查。')
    if report['exact_match']:
        return '已确认：保留机器前景，不修改。范围与人工确认一致。'+''.join(details)
    return (f'已按你确认的范围自动对照：机器相对漏画 {report["relative_missed_pixels"]} 像素，'
            f'多画 {report["relative_extra_pixels"]} 像素；交并比 {report["iou"]:.1%}。'
            +''.join(details)+'这些是范围差异，不代表已经判断扣光质量或透镜身份。')
