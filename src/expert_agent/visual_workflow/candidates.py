"""Immutable, source-bound visual candidate revisions in native pixel coordinates.

These structures and hypotheses describe interpretations, never physical identities.
Snapshots are authoritative; history.json is a recoverable index.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from ..core.llm_client import atomic_json
from ..core.ordinary_case_graph import _proposals


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be nonempty text')


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', value):
        raise ValueError('Invalid structure ID')


def _list_text(value, name, nonempty=False):
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f'{name} must be a list')
    for item in value:
        _text(item, name)


def _publish(path, value):
    """Atomic publication with exclusive destination: concurrent writers cannot replace."""
    temporary = path.with_name('.publish-' + uuid.uuid4().hex + '.json')
    atomic_json(temporary, value)
    try:
        if os.name == "nt":
            os.rename(temporary, path)  # Windows rename refuses existing destinations.
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CandidateStore:
    def __init__(self, directory, sample_id, image_shape=(300, 300)):
        _text(sample_id, 'sample_id')
        if len(image_shape) != 2 or any(type(n) is not int or n <= 0 for n in image_shape):
            raise ValueError('image_shape must contain positive integer height,width')
        self.directory = Path(directory)
        self.sample_id = sample_id
        self.image_shape = tuple(image_shape)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.snapshot_directory = self.directory / 'snapshots'
        self.snapshot_directory.mkdir(exist_ok=True)
        metadata = {'schema_version': 1, 'sample_id': sample_id, 'image_shape': list(image_shape)}
        path = self.directory / 'store.json'
        if not path.exists():
            try:
                _publish(path, metadata)
            except FileExistsError:
                pass
        if json.loads(path.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Source sample or image shape does not match existing store')
        self._load()

    def _load(self):
        records = []
        for path in sorted(self.snapshot_directory.glob('v*.json')):
            value = json.loads(path.read_text(encoding='utf-8'))
            supplied_hash = value.get('sha256')
            body = {k: v for k, v in value.items() if k != 'sha256'}
            if supplied_hash != _hash(body):
                raise ValueError('Snapshot hash mismatch')
            if value.get('sample_id') != self.sample_id or value.get('image_shape') != list(self.image_shape):
                raise ValueError('Snapshot source mismatch')
            if value.get('version_id') != path.stem:
                raise ValueError('Snapshot version mismatch')
            expected = f'v{len(records) + 1:06d}'
            if value['version_id'] != expected:
                raise ValueError('Missing or unordered snapshot')
            parent = value.get('previous_version_id')
            if parent is not None and parent not in {r['version_id'] for r in records}:
                raise ValueError('Missing base version')
            self._validate(value['structures'], value['hypotheses'])
            self._validate_previous(value['structures'], records)
            records.append(value)
        journal_path = self.directory / 'history.json'
        entries = [{'version_id': v['version_id'], 'sha256': v['sha256']} for v in records]
        if journal_path.exists():
            old = json.loads(journal_path.read_text(encoding='utf-8'))
            if old.get('sample_id') != self.sample_id or old.get('versions') != entries[:len(old.get('versions', []))]:
                raise ValueError('History journal mismatch')
        atomic_json(journal_path, {'sample_id': self.sample_id, 'versions': entries})
        self._records = records

    def _validate(self, structures, hypotheses):
        if not isinstance(structures, list) or len(structures) > 32:
            raise ValueError('At most 32 structures allowed')
        seen = set()
        active = set()
        height, width = self.image_shape
        for row in structures:
            if not isinstance(row, dict):
                raise ValueError('Structure must be an object')
            _identifier(row.get('id'))
            if row['id'] in seen:
                raise ValueError('Duplicate structure ID')
            seen.add(row['id'])
            if row.get('sample_id', self.sample_id) != self.sample_id:
                raise ValueError('Structure source sample mismatch')
            _text(row.get('source'), 'source')
            geometry = row.get('geometry')
            if not isinstance(geometry, dict) or set(geometry) != {'bbox_xyxy'}:
                raise ValueError('Native geometry requires bbox_xyxy')
            box = geometry['bbox_xyxy']
            if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
                raise ValueError('bbox_xyxy requires four finite integers')
            x0, y0, x1, y1 = box
            if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
                raise ValueError('bbox_xyxy out of image bounds')
            if row.get('status') not in {'active', 'inactive', 'excluded'}:
                raise ValueError('Invalid structure status')
            for key in ('reason', 'modification_type'):
                _text(row.get(key), key)
            _list_text(row.get('evidence'), 'evidence', nonempty=True)
            _list_text(row.get('uncertainty'), 'uncertainty')
            if row['status'] == 'active':
                active.add(row['id'])
        for row in structures:
            parents = row.get('parents', [])
            if not isinstance(parents, list) or len(parents) != len(set(parents)) or not set(parents) <= seen or row['id'] in parents:
                raise ValueError('Invalid parent structure reference')
        if not isinstance(hypotheses, list) or len(hypotheses) > 8:
            raise ValueError('At most 8 hypotheses allowed')
        if hypotheses:
            _proposals(hypotheses, {'measurements': {sid: {} for sid in active}})
        # Ensures every extension field is JSON-compatible and finite.
        try:
            _hash({'structures': structures, 'hypotheses': hypotheses})
        except (TypeError, ValueError) as exc:
            raise ValueError('Non-finite or non-JSON candidate data') from exc

    @staticmethod
    def _validate_previous(structures, records):
        known = {r['version_id'] for r in records}
        for row in structures:
            if row.get('previous_version_id') is not None and row['previous_version_id'] not in known:
                raise ValueError('Unknown structure previous version')

    def get(self, version_id=None):
        self._load()
        if not self._records:
            raise ValueError('No candidate versions yet')
        if version_id is None:
            return deepcopy(self._records[-1])
        for row in self._records:
            if row['version_id'] == version_id:
                return deepcopy(row)
        raise ValueError('Unknown candidate version')

    def history(self):
        self._load()
        return deepcopy(self._records)

    def _replay(self, transaction_id, operation):
        if transaction_id is None:
            return None
        _text(transaction_id, 'transaction_id')
        self._load()
        matches = [r for r in self._records if r.get('transaction_id') == transaction_id]
        if matches:
            if matches[0]['operation'] != operation:
                raise ValueError('Transaction operation mismatch')
            return deepcopy(matches[0])
        return None

    def commit(self, structures, hypotheses, reason, evidence, uncertainties, base_version=None, operation='create', transaction_id=None, **metadata):
        replay = self._replay(transaction_id, operation)
        if replay is not None:
            return replay
        _text(reason, 'reason')
        _list_text(evidence, 'evidence', nonempty=True)
        _list_text(uncertainties, 'uncertainties')
        if operation not in {'create', 'modify', 'split', 'merge', 'exclude', 'restore'}:
            raise ValueError('Unknown operation')
        self._load()
        base = self.get(base_version) if base_version is not None or self._records else None
        previous = base['version_id'] if base else None
        if not isinstance(structures, list):
            raise ValueError('Structures must be a list')
        rows = deepcopy(structures)
        prior_rows = {r['id']: r for r in base['structures']} if base else {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('Structure must be an object')
            prior = prior_rows.get(row.get('id'))
            if operation != 'restore' and prior is not None and any(
                    row.get(key, prior.get(key)) != prior.get(key)
                    for key in ('geometry', 'status', 'source', 'parents')):
                row.update(modification_type=operation, reason=reason, evidence=deepcopy(evidence),
                           uncertainty=deepcopy(uncertainties), previous_version_id=previous)
            row.setdefault('status', 'active')
            row.setdefault('modification_type', operation)
            row.setdefault('reason', reason)
            row.setdefault('evidence', deepcopy(evidence))
            row.setdefault('uncertainty', deepcopy(uncertainties))
            row.setdefault('previous_version_id', previous)
            row.setdefault('parents', [])
        if base:
            by_id = {r['id']: r for r in rows}
            # Full replacement still retains all removed observations as inactive.
            for old in base['structures']:
                if old['id'] not in by_id:
                    retained = deepcopy(old)
                    retained.update(status='inactive', modification_type=operation, reason=reason,
                                    evidence=deepcopy(evidence), uncertainty=deepcopy(uncertainties), previous_version_id=previous)
                    rows.append(retained)
        self._validate(rows, hypotheses)
        self._validate_previous(rows, self._records)
        version = f'v{len(self._records) + 1:06d}'
        value = dict(schema_version=1, version_id=version, previous_version_id=previous,
                     sample_id=self.sample_id, image_shape=list(self.image_shape), operation=operation,
                     reason=reason, evidence=deepcopy(evidence), uncertainties=deepcopy(uncertainties),
                     structures=rows, hypotheses=deepcopy(hypotheses))
        if metadata:
            if not set(metadata) <= {'restored_from', 'exclusion_scope'}:
                raise ValueError('Unknown snapshot metadata')
            value.update(metadata)
        if transaction_id is not None:
            value['transaction_id'] = transaction_id
        value['sha256'] = _hash(value)
        _publish(self.snapshot_directory / f'{version}.json', value)
        self._load()
        return deepcopy(value)

    def apply(self, change):
        if not isinstance(change, dict):
            raise ValueError('Change must be an object')
        operation = change.get('operation')
        transaction_id = change.get('transaction_id')
        replay = self._replay(transaction_id, operation)
        if replay is not None:
            return replay
        common = {key: change.get(key) for key in ('reason', 'evidence', 'uncertainties')}
        base_version = change.get('base_version')
        if operation == 'restore':
            return self.restore(change.get('version_id'), base_version=base_version, transaction_id=transaction_id, **common)
        if operation == 'create':
            return self.commit(change.get('structures', []), change.get('hypotheses', []),
                               base_version=base_version, operation=operation, transaction_id=transaction_id, **common)
        base = self.get(base_version)
        rows = base['structures']
        registry = {row['id']: row for row in rows}
        def target(sid):
            if sid not in registry or registry[sid]['status'] != 'active':
                raise ValueError('Operation requires an active structure')
            return registry[sid]
        def mark(row, status):
            row.update(status=status, modification_type=operation, reason=common['reason'],
                       evidence=deepcopy(common['evidence']), uncertainty=deepcopy(common['uncertainties']),
                       previous_version_id=base['version_id'])
        def add(row, parents):
            if not isinstance(row, dict):
                raise ValueError('New structure must be an object')
            row = deepcopy(row)
            if row.get('id') in registry:
                raise ValueError('Split/merge requires fresh structure IDs')
            row['parents'] = parents
            row['source'] = row.get('source') or 'Derived from ' + ','.join(parents)
            mark(row, 'active')
            rows.append(row)
            registry[row['id']] = row
        exclusion_scope = None
        revised_hypotheses = None
        if operation == 'modify':
            row = target(change.get('id'))
            row['geometry'] = deepcopy(change.get('geometry'))
            mark(row, 'active')
        elif operation == 'exclude':
            sid = change.get('id')
            row = target(sid)
            hid = change.get('hypothesis_id')
            if hid is not None:
                selected = next((h for h in base['hypotheses'] if h['id'] == hid), None)
                if selected is None or sid not in selected['members']:
                    raise ValueError('Exclusion requires a target hypothesis member')
                exclusion_scope = {'hypothesis_id': hid, 'structure_id': sid}
            else:
                mark(row, 'excluded')
                exclusion_scope = 'global'
            revised_hypotheses = []
            for original in base['hypotheses']:
                hypothesis = deepcopy(original)
                if hid is None or hypothesis['id'] == hid:
                    hypothesis['members'] = [m for m in hypothesis['members'] if m != sid]
                    if not hypothesis['members']:
                        continue
                    hypothesis['reason'] = common['reason']
                    for partition in hypothesis['source_partitions']:
                        for group in partition['groups']:
                            group['members'] = [m for m in group['members'] if m != sid]
                        partition['groups'] = [g for g in partition['groups'] if g['members']]
                revised_hypotheses.append(hypothesis)
        elif operation == 'split':
            parent = target(change.get('id'))
            children = change.get('children')
            if not isinstance(children, list) or len(children) < 2:
                raise ValueError('Split requires at least two children')
            mark(parent, 'inactive')
            for child in children:
                add(child, [parent['id']])
        elif operation == 'merge':
            ids = change.get('ids')
            if not isinstance(ids, list) or len(ids) < 2 or len(ids) != len(set(ids)):
                raise ValueError('Merge requires distinct parents')
            for sid in ids:
                mark(target(sid), 'inactive')
            add(change.get('structure'), ids)
        else:
            raise ValueError('Unknown operation')
        # An explicit revised hypothesis set is required after membership changes;
        # stale systems are dropped, never silently interpreted as updated systems.
        if revised_hypotheses is not None:
            # Scoped exclusion cannot replace unrelated alternatives.
            hypotheses = revised_hypotheses
        else:
            hypotheses = change.get('hypotheses', base['hypotheses'] if operation == 'modify' else [])
        metadata = {'exclusion_scope': exclusion_scope} if exclusion_scope is not None else {}
        return self.commit(rows, hypotheses, base_version=base['version_id'], operation=operation,
                           transaction_id=transaction_id, **metadata, **common)

    def restore(self, version_id, reason, evidence, uncertainties, base_version=None, transaction_id=None):
        replay = self._replay(transaction_id, 'restore')
        if replay is not None:
            return replay
        source = self.get(version_id)
        # Restored data are copied verbatim; added later observations retained inactive.
        return self.commit(source['structures'], source['hypotheses'], reason, evidence, uncertainties,
                           base_version=base_version, operation='restore', restored_from=version_id, transaction_id=transaction_id)

    def compare(self, left, right):
        a, b = self.get(left), self.get(right)
        aa, bb = ({row['id']: row for row in v['structures']} for v in (a, b))
        common = set(aa) & set(bb)
        return {'left': left, 'right': right,
                'added': sorted(set(bb) - set(aa)), 'removed': sorted(set(aa) - set(bb)),
                'geometry_changed': sorted(sid for sid in common if aa[sid]['geometry'] != bb[sid]['geometry']),
                'status_changed': sorted(sid for sid in common if aa[sid]['status'] != bb[sid]['status']),
                'hypotheses_changed': a['hypotheses'] != b['hypotheses'],
                'membership_changed': {h['id']: h['members'] for h in a['hypotheses']} != {h['id']: h['members'] for h in b['hypotheses']}}

