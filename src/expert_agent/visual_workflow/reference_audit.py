"""Local-only reference availability. Never imported by the model runtime."""
from pathlib import Path
import json,hashlib

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def audit(root,cohort):
    root=Path(root);inventory={r['case_id']:r for r in read(root/'outputs/grouping_annotation_20261101/cohort_v1/inventory.json')['records']};records=[]
    for sample in cohort:
        oid=sample['sample_id'];row=inventory[oid];base=root/'outputs/grouping_annotation_20261101/reviews'/oid;pointer=base/'latest.json';p=read(pointer);version=base/'versions'/(p['revision']+'.json')
        if sha(version)!=p['sha256']:raise ValueError('Human reference pointer hash mismatch')
        record=read(version);ref=record['record']
        binding=ref['binding']
        if binding['observation_sha256']!=row['observation_sha256'] or binding['boundary_digest']!=row['boundary_digest']:raise ValueError('Human reference observation mismatch')
        correction=sample['alias']=='C060'
        records.append(dict(alias=sample['alias'],sample_id=oid,reference_version=p['revision'],reference_sha256=p['sha256'],status=record['status'],
            fragment_coverage=ref['fragments']['coverage'],image_groups=ref['fragments']['image_groups'],unknown_atoms=ref['fragments']['unknown_atoms'],excluded_atoms=ref['fragments']['excluded_atoms'],
            system_coverage=ref['systems']['coverage'],accepted_systems=ref['systems']['accepted'],unknown_images=ref['systems']['unknown_images'],
            source_path=str(version),local_only=True,sent_to_model=False,
            withdrawn_reference_conflict=correction,limitation='C060后续撤回左侧竖亮体，旧组合不能无条件作当前系统真值' if correction else '局部/部分参考；未知不作负样本；draft不当完整确认标签'))
    return dict(schema='visual_workflow_local_reference_audit_v1',records=records,
                scientific_error_counts=dict(missed=None,false_identifications=None,split_errors=None,merge_errors=None,system_member_errors=None),
                counts_status='等待真实视觉分析及与部分参考的逐项相容性核对；不能以程序fixture产生科学成绩',
                geometry_limit='LLM粗框不等于人工精确mask；尚无经认证的粗框到原子/像/系统映射，不能用任意IoU阈值冒充科学错误统计')
