"""Versioned scientific meanings and migration references; no new grade gates.

Legacy empirical values remain reference data. The executable conditions are
the existing, narrowly scoped numeric predicates, not calibrated lens rules.
"""
import hashlib
import json
from pathlib import Path

from .rule_knowledge_graph import rule_catalog


def catalog_digest(catalog: dict) -> str:
    encoded = json.dumps(catalog, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def load_rule_catalog() -> dict:
    asset = Path(__file__).resolve().parents[1] / 'models' / 'legacy_rule_migration_v1.json'
    legacy = json.loads(asset.read_text(encoding='utf-8'))
    rows = legacy['legacy_rules']
    if len(rows) != 58 or {r['old_id'] for r in rows} != {f'R{i:02}' for i in range(1, 59)}:
        raise ValueError('Incomplete legacy migration inventory')
    if any(r['execution'] != 'migration_reference_only' for r in rows):
        raise ValueError('Legacy migration is not executable calibration')
    # (legacy lineage, exact operand meaning, unit). None establishes identity.
    definitions = {
        'R_MEMBER_RESIDUAL_POSITIVE': (['R10', 'R34'], 'member.aperture.residual_contrast > 0; measured status required', 'stored_native_image_unit'),
        'R_MEMBER_RAW_POSITIVE': (['R10', 'R34'], 'member.aperture.raw_contrast > 0; measured status required', 'stored_native_image_unit'),
        'R_PROFILE_AXIS_COMPARISON': (['R13', 'R15'], 'positive observed residual width along cached Hessian tangent > cached normal width', 'native_pixel'),
        'R_POSITION_GEOMETRY': (['R08', 'R11'], 'finite member position distance, radius difference, angular separation; not compatibility', 'native_pixel; degree'),
        'R_PATH_POINT_POSITIVITY': (['R07', 'R12', 'R52'], 'all actually sampled apertures on the addressed saved path have residual_contrast > 0', 'stored_native_image_unit'),
        'R_CAPTURED_MODEL_POSITIVITY': (['R04', 'R40'], 'same addressed aperture residual_contrast > 0 for every bound captured model; missing stays unknown', 'stored_native_image_unit'),
        'R_ISOLATED_COLOUR_READY': (['R28', 'R29', 'R31', 'R32'], 'all relevant isolated-source photometry applicability flags explicitly validated', 'boolean; colour values separately magnitude'),
        'R_SOURCE_MAPPING': (['R31', 'R35'], 'mapping support for this source partition; never inferred from processing adjacency', 'not_measured_physical_proposition'),
        'R_SYSTEM_MAPPING': (['R21', 'R25', 'R26'], 'joint lens mapping support; geometry alone is not the operand', 'not_measured_physical_proposition'),
        'R_PHYSICAL_RING': (['R12', 'R20'], 'physical closure support distinct from mask/path closure', 'not_measured_physical_proposition'),
        'R_DISCOVERY_COMPLETE': (['R05', 'R06'], 'explicitly validated source recall; absence outside pool is not a negative detection', 'boolean'),
    }
    conditions = {}
    for key, existing in rule_catalog().items():
        old_ids, operands, units = definitions[key]
        conditions[key] = dict(existing, legacy_rule_ids=old_ids, operands=operands,
            units=units, visual_grade_gate=False, returns='local_condition_only',
            calibration_status='descriptive_not_ABC_calibrated')
    meanings = {
        'P-DATA': (['R01', 'R02', 'R47'], '关键数据不可用须说明；缺测不能当作支持或反对，局部缺测不自动全局否决。'),
        'P-CONFIG': (['R21', 'R22', 'R27', 'R36'], '明确同一解释的成员和佐证；高SNR、角跨度、结构数均不是充分条件。'),
        'P-AB': (['R39', 'R43', 'R49'], '复现视觉确信等级；B不是非透镜。量化和ABC映射另行校准，当前不执行。'),
        'P-ALT': (['R14', 'R41', 'R49'], '比较具体竞争解释及实测区分项；未检验不得写成已排除。'),
        'P-COLOUR': (['R28', 'R30', 'R32'], '可靠颜色冲突只作用于涉及的同源解释；弱颜色、混合颜色及缺测保留适用限制。'),
        'P-SCOPE': (['R07', 'R35', 'R36', 'R46'], '不借其他构型最好值；同曝光相关；处理碎片不是独立像，接触不是物理同源。'),
        'P-LIMIT': (['R47', 'R49'], '缺少红移或质量模型不自动否决形态清楚的视觉A；不把视觉兼容等同于物理确认。'),
    }
    result = dict(version='scientific_rule_catalog_20261029_v1',
        legacy_rules=rows, origin_inventory_sha256=legacy['origin_inventory_sha256'],
        policies={k: dict(legacy_rule_ids=v[0], meaning=v[1], execution='policy_contract_not_grade_mapping') for k, v in meanings.items()},
        conditions=conditions, parameter_profile=dict(version='unquantified_20261029_v1',
            status='uncalibrated_reference_only', active_empirical_values={},
            legacy_declarations=legacy['legacy_declarations'], declaration_scope=legacy['scope']),
        legacy_inventory_acceptance='migration_review_only', abc_mapping='not_executed')
    catalog_digest(result)  # Reject nonfinite/unserialisable asset changes.
    return result
