"""Post-run display references only. Never expose expert labels to an agent."""
import hashlib,json
from pathlib import Path
from expert_agent.core.llm_client import atomic_json

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def attach(lane,root):
    lane=Path(lane).resolve();root=Path(root).resolve()
    if not root.is_relative_to(lane/'outputs'):raise ValueError('Reference output must stay in B outputs')
    seal=root/'predictions_sealed.json'
    if not seal.is_file():raise ValueError('Expert references require a sealed run')
    actual={str(p.relative_to(root)):sha(p) for p in (root/'runs').rglob('*') if p.is_file()}
    if actual!=json.loads(seal.read_text(encoding='utf8')):raise ValueError('sealed run artifacts changed')
    # The public release has no author's private catalogue. Optional references
    # belong to this user's project and are read only after predictions seal.
    source=lane
    inventory=source/'outputs/grouping_annotation_20261101/cohort_v1/inventory.json'
    records={};source_hash=None
    if inventory.is_file():
        raw=inventory.read_bytes();source_hash=hashlib.sha256(raw).hexdigest()
        for row in json.loads(raw).get('records',[]):records.setdefault(row['case_id'],[]).append(row)
    protocol_path=root/'protocol.json'
    inputs=json.loads(protocol_path.read_text(encoding='utf8')).get('inputs',[]) if protocol_path.is_file() else []
    references={};raw_hashes={}
    for binding_path in sorted((root/'runs').glob('*/input_binding.json')):
        binding=json.loads(binding_path.read_text(encoding='utf8')).get('original',{})
        case=binding_path.parent.name.split('_')[0]
        value=dict(status='not_loaded',reason='no matching expert catalogue reference')
        bundle_path=Path(binding['bundle_path']).resolve()
        if not bundle_path.is_relative_to(lane) or sha(bundle_path)!=binding['bundle_sha256']:
            raise ValueError('Reference bundle binding changed')
        bundle=json.loads(bundle_path.read_text(encoding='utf8'));sample_id=bundle.get('sample_id');object_id=sample_id
        index=int(case[1:])-1 if case[1:].isdigit() else -1
        if 0<=index<len(inputs) and inputs[index].get('original_name'):
            if inputs[index].get('sha256')!=binding.get('raw_fits_sha256'):
                raise ValueError('Imported original filename/raw hash binding changed')
            object_id=Path(inputs[index]['original_name']).stem
        rows=records.get(object_id,[])
        if len(rows)==1 and rows[0].get('local_expert_grade') in ('A','B','C','X'):
            row=rows[0];obs_path=(source/row['observation_path']).resolve()
            if not obs_path.is_relative_to(source) or sha(obs_path)!=row.get('observation_sha256'):
                raise ValueError('Expert observation hash changed')
            obs=json.loads(obs_path.read_text(encoding='utf8'));raw_path=Path(obs['input_path'])
            if obs.get('object_id')!=object_id:raise ValueError('Expert observation identity mismatch')
            if raw_path.is_file():
                if raw_path not in raw_hashes:raw_hashes[raw_path]=sha(raw_path)
                if raw_hashes[raw_path]==binding.get('raw_fits_sha256'):
                    value=dict(status='loaded',grade=row['local_expert_grade'],source=str(inventory),
                        source_sha256=source_hash,field='records.local_expert_grade',object_id=object_id,program_sample_id=sample_id,
                        observation_sha256=row['observation_sha256'],raw_fits_sha256=raw_hashes[raw_path],
                        input_bundle_sha256=binding['bundle_sha256'],loaded_after_prediction_seal=True,
                        role='catalogue_expert_reference_not_physical_truth')
                else:value['reason']='catalogue raw FITS hash mismatch'
            else:value['reason']='catalogue raw FITS unavailable for hash verification'
        references[case]=value
    atomic_json(root/'reference_grades.json',references)
    return references
