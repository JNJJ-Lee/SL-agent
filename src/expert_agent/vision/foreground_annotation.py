"""Versioned review sidecars. Labels never enter ObservationDocument or grades."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid
import numpy as np

SCHEMA = 'foreground_expert_annotation_v1'
UI_VERSION = 'foreground_expert_qt_v1'
UNKNOWN = ('NOT_REVIEWED', 'UNCERTAIN', 'NOT_ASSESSABLE', 'NOT_APPLICABLE')
FIELDS = {
    'target': ('correct', 'acceptable', 'wrong', 'candidate_pool_missing'),
    'center': ('good', 'acceptable', 'bad'),
    'core_extent': ('too_small', 'appropriate', 'too_large'),
    'protection_boundary': ('too_small', 'appropriate', 'too_large'),
    'residual': ('good', 'acceptable', 'bad'),
    'source_harm': ('visually_no_obvious_harm', 'slight_apparent_harm', 'significant_apparent_harm', 'NO_ASSESSABLE_STRUCTURE'),
    'candidate_quality': ('usable', 'locally_usable', 'unusable'),
    'usability': ('usable', 'locally_usable', 'unusable'),
    'preference': ('single_best', 'multiple_equivalent', 'all_unusable', 'cannot_distinguish'),
    'improvement_residual': ('improved', 'unchanged', 'worse', 'mixed'),
    'improvement_protection': ('improved', 'unchanged', 'worse', 'mixed'),
    'improvement_artifact': ('improved', 'unchanged', 'worse', 'mixed'),
}
PROBLEMS = ('background_residual', 'core_residual', 'outer_residual', 'oversubtraction',
            'pseudo_arc_ring_structure', 'contamination', 'other')
CAUSES = ('target', 'center', 'fit_exclusion', 'protection_boundary', 'model_expression',
          'low_signal', 'PSF_or_RMS', 'other')
LAYER_STATUS = ('NOT_REVIEWED', 'CHECKED_NO_CHANGE', 'DRAWN', 'NO_VISIBLE_OBJECT',
                'UNCERTAIN', 'NOT_ASSESSABLE', 'CONFIRMED_NONE_NEEDED')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('w', encoding='utf-8') as f:
            json.dump(clean(value), f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def file_lock(path):
    """OS-owned lock: automatically released even after a process crash."""
    import msvcrt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('另一窗口正在保存，请重试') from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def seal_run(directory, manifest):
    directory = Path(directory)
    manifest = dict(manifest, artifacts={p.name: sha(p) for p in directory.iterdir()
        if p.is_file() and p.name != 'run.json'})
    atomic_json(directory / 'run.json', manifest)
    return manifest


def verify_run(directory):
    directory = Path(directory)
    run = load(directory / 'run.json')
    for name, expected in run['artifacts'].items():
        if Path(name).name != name or sha(directory / name) != expected:
            raise ValueError('运行文件hash不符：' + name)
    return run


def anonymous_order(run):
    return sorted(run.get('candidates', []), key=lambda c: hashlib.sha256(
        (run['run_id'] + '|' + c['candidate_id']).encode()).hexdigest())


class ReviewStore:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def pointer(self, oid):
        return self.root / 'reviews' / oid / 'latest.json'

    def current(self, oid):
        pointer = self.pointer(oid)
        if not pointer.exists():
            return None, None, {}
        ref = load(pointer)
        record_path = pointer.parent / ref['revision'] / 'record.json'
        if sha(record_path) != ref['sha256']:
            raise ValueError('标注记录hash不符')
        record = load(record_path)
        if sha(record_path.parent / 'labels.npz') != record['labels_sha256']:
            raise ValueError('标注像素hash不符')
        with np.load(record_path.parent / 'labels.npz', allow_pickle=False) as arrays:
            masks = {k: arrays[k].copy() for k in arrays.files}
        return ref['revision'], record, masks

    def save(self, oid, run_dir, evaluation, masks, *, expected_revision,
             reviewer, submitted=False, correction=False):
        run_dir = Path(run_dir).resolve()
        run = verify_run(run_dir)
        if run['object_id'] != oid:
            raise ValueError('对象不匹配')
        if evaluation['run_id'] != run['run_id'] or evaluation['run_manifest_sha256'] != sha(run_dir / 'run.json'):
            raise ValueError('评价运行绑定不匹配')
        candidates = {r['candidate_id'] for r in run.get('candidates', [])}
        if evaluation.get('candidate_id') not in candidates | {'primary'}:
            raise ValueError('候选不属于该运行')
        if any(c not in candidates for c in evaluation.get('preferred_candidates', [])):
            raise ValueError('偏好候选不属于该运行')
        groups = {c.get('constraint_group') for c in run.get('candidates', [])
                  if c['candidate_id'] in evaluation.get('preferred_candidates', [])}
        if len(groups) > 1:
            raise ValueError('不同输入约束的候选需分别比较，不能放进同一偏好集合')
        if not run.get('parent_run_id') and any(evaluation.get(k, 'NOT_REVIEWED') not in UNKNOWN
                                               for k in FIELDS if k.startswith('improvement_')):
            raise ValueError('改善评价需要明确的修改前后配对运行')
        for field, choices in FIELDS.items():
            if evaluation.get(field, 'NOT_REVIEWED') not in (*UNKNOWN, *choices):
                raise ValueError('非法评价字段：' + field)
        if submitted and not reviewer.strip():
            raise ValueError('正式提交需要审核者标识')
        if submitted and all(evaluation.get(f, 'NOT_REVIEWED') == 'NOT_REVIEWED' for f in FIELDS):
            raise ValueError('请至少主动评价一项；允许不确定或不可评价')
        if evaluation.get('usability') == 'locally_usable' and not np.any(masks.get('evaluation_region', False)):
            raise ValueError('局部可用需要标记评价区域')
        shape = tuple(run.get('native_shape', ()))
        if any(np.asarray(v).shape != shape for v in masks.values()):
            raise ValueError('标注必须使用原生像素尺寸')
        for field in ('core', 'protection', 'ignore'):
            if evaluation.get('layers', {}).get(field, {}).get('status', 'NOT_REVIEWED') not in LAYER_STATUS:
                raise ValueError('非法图层检查状态')
        if correction:
            center = evaluation.get('annotated_center_xy')
            if not center or len(center) != 2 or not all(np.isfinite(center)) or not (0 <= center[0] < shape[1] and 0 <= center[1] < shape[0]):
                raise ValueError('人工中心必须位于原生图像中')
            if not np.any(masks.get('core', False)):
                raise ValueError('重拟合需要可信核心')
            if not evaluation.get('note', '').strip():
                raise ValueError('请记录修订理由')
        pointer = self.pointer(oid)
        with file_lock(pointer.with_suffix('.lock')):
            current = load(pointer)['revision'] if pointer.exists() else None
            if current != expected_revision:
                raise RuntimeError('另一窗口已更新该对象；当前内容未覆盖，请重新载入')
            revision = uuid.uuid4().hex
            directory = pointer.parent / revision
            directory.mkdir(parents=True)
            np.savez_compressed(directory / 'labels.npz', **masks)
            record = dict(schema=SCHEMA, ui_version=UI_VERSION, object_id=oid,
                revision=revision, previous_revision=current, created_utc=now(), reviewer=reviewer,
                status='SUBMITTED' if submitted else 'DRAFT', correction=correction,
                training_release='NOT_RELEASED', training_eligible=False, independent_test_eligible=False,
                run_dir=str(run_dir.relative_to(self.root)), run_id=run['run_id'],
                input_sha256=run['input_sha256'], source_hash=run['implementation_hash'],
                config_hash=run['config_hash'], dependency_hash=run['dependency_hash'],
                labels_sha256=sha(directory / 'labels.npz'), evaluation=evaluation,
                mask_contract='native_zero_based_xy; partial_supervision; unmarked_pixels_not_negatives')
            atomic_json(directory / 'record.json', record)
            atomic_json(pointer, dict(revision=revision, sha256=sha(directory / 'record.json')))
        return revision

    def export(self, output):
        rows = []
        for path in sorted((self.root / 'reviews').glob('*/*/record.json')):
            record = load(path)
            if record['status'] == 'SUBMITTED':
                if sha(path.parent / 'labels.npz') != record['labels_sha256']:
                    raise ValueError('导出像素hash不符')
                verify_run(self.root / record['run_dir'])
                rows.append(dict(record, source_record=str(path.relative_to(self.root)), source_record_sha256=sha(path)))
        atomic_json(output, dict(schema=SCHEMA, released_for_training=False, records=rows,
            historical_labels_auto_inherited=False, exported_utc=now()))
        return len(rows)
