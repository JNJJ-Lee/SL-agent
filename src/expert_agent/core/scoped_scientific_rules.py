"""Scoped scientific rules and operands, without pixels, transport or grading.

Image/source assignments are explicit alternatives, never detections. This layer
does not calibrate morphology, certify natural-language truth, or replace v1.
"""
from copy import deepcopy
from itertools import combinations
import math
import re

from .integrated_numeric_facts import bind_numeric_facts
from .numeric_scene_contract import assert_blind, leaf
from .ordinary_case_selection import digest
from .scientific_foundation import load_foundation
from .scientific_evidence_nodes import _span, _axis_angle


VERSION = 'scoped_scientific_rules_20261030_v2'
TYPES = {'undetermined', 'arc', 'ring', 'fold_cusp', 'compact_multiple', 'mixed', 'multi_source'}


def _family(ids, question, premises, support, opposition, unknown, forbidden, operands, types=()):
    return dict(rule_ids=ids.split(), question=question, premises=premises,
        support_meaning=support, opposition_meaning=opposition, unknown_policy=unknown,
        forbidden_inferences=forbidden, operands=operands.split(), configuration_types=list(types))


FAMILIES = {
    'input': _family('SCI-DATA SCI-COVERAGE SCI-DEFINITIONS',
        '用了什么数据、量的定义和发现覆盖？',
        '固定数据、中心、PSF、坐标与版本绑定；全部主体/弱候选/待定保留。',
        '输入可追溯只支持测量记录可使用，不支持天体身份。',
        '实际受损或缺失只限制受影响的测量与命题；绑定破坏属于工程失败。',
        '池外、遗漏、缺测分别说明；某种算法失败不直接全对象弃权。',
        '无节点即不存在；前景QC通过即源保形；为构型挪中心。',
        'psf_fwhm_px control_retained_fraction'),
    'signal': _family('SCI-SIGNAL',
        '当前局部测法到底测到了什么响应？',
        '测量状态有效；带符号对比、名义误差和控制域定义明确。',
        '正局部残差支持该位置该孔径存在正响应；较高名义SNR是测量描述。',
        '非正或弱响应限制该局部正响应命题；不是源不存在或非透镜判定。',
        '缺测不作零；名义噪声未含系统误差时不宣称校准显著性。',
        '高SNR即透镜；局部强度即起源区别；直接把弱点判B/C。',
        'raw_contrast residual_contrast nominal_residual_snr control_retained_fraction'),
    'views': _family('SCI-RAW-RESIDUAL SCI-FOREGROUND',
        '原图、残差与已有模型对照的冲突意味着什么？',
        '必须是相同位置/孔径/上下文；每个比较模型有实际回复。',
        '已测模型下响应保留可支持所查位置对这些减光选择不敏感。',
        '符号或形状随模型改变，约束该位置的模型稳定性，不自动认假。',
        '缺某模型不能写全部稳定；原图局部不突出不直接否定源。',
        '同曝光衍生视图算独立票；别处模型正值替当前构型作证。',
        'raw_contrast residual_contrast raw_residual_sign_changed captured_model_response'),
    'grouping': _family('SCI-MEMBERSHIP SCI-IMAGE-GROUPING SCI-SOURCE-PARTITION',
        '哪些测量属于候选同像分组，哪些候选像拟来自同一源？',
        '成员存在；像分组完整且不重复覆盖所选成员；源分区引用当前分组的候选像。',
        '位置、分辨率与适用形态对应可用于比较分组；当前登记仅建立假设。',
        '相互矛盾的同像/同源指派需要另提分组版本，不能悄悄忽略。',
        '分组数、点数均不是物理像数；没有可靠对应就保留替代分组。',
        '处理连通即同像/同源；每点一像；父处理区永久决定身份。',
        'sample_distance_px sample_distance_over_psf_fwhm declared_image_group_count image_correspondence'),
    'geometry': _family('SCI-GEOMETRY',
        '位置关系对当前构型、成员和源分区是否相容？',
        '共同固定光参考和原坐标；明确当前要比较的构型，中心不是已知质量中心。',
        '在适用构型下的位置关系可给定性相容意见；数值条件需独立校准。',
        '经适用性检验的位置张力只反对该构型/分区，其他组合另评。',
        '类型未定或经验界限未校准时，只给描述，不能宣称条件通过。',
        '所有系统必须等半径/对称；跨度大统一减分；越紧凑必越像透镜。',
        'sample_radius_px sample_radius_ratio sample_enclosing_span_deg sample_distance_over_psf_fwhm'),
    'arc': _family('SCI-ARC',
        '弧或单一延展结构有什么实际形态依据？',
        '需适用的结构形态、方向/弯曲与PSF背景；逐项说明局部测法限制。',
        '可靠延展/弯曲与相对参考方向可支持弧状解释，须与竞争解释比较。',
        '可靠形态不相容只限制该弧解释；局部剖面不可得不等于结构不延展。',
        '当前Hessian剖面不是整体源轴比，整体曲率尚未建立。',
        '切向/法向剖面比直接认证弧；单弧必A；缺反像必不能A。',
        'normal_profile_width_px tangent_profile_width_px normal_profile_width_over_psf_fwhm tangent_profile_width_over_psf_fwhm tangent_to_normal_width_ratio hessian_axis_to_reference_azimuth_deg whole_structure_curvature', ('arc',)),
    'ring': _family('SCI-RING',
        '环向覆盖、空隙和闭合各自实际测到了多少？',
        '局部采样、连续覆盖、处理mask闭合、物理环分开记录。',
        '可靠环向局部可支持环向解释；闭合需实际覆盖证据且仍比较普通环。',
        '实际低谷或断口限制连续/闭合命题，不直接否定其他弧或多像解释。',
        '未测段不插补；采样包围跨度不作连续弧覆盖。',
        '路径闭合即物理环；071断口被推理补齐；环形即透镜。',
        'sample_enclosing_span_deg continuous_arc_coverage', ('ring',)),
    'fold_cusp': _family('SCI-FOLD-CUSP',
        '近邻两块/三块是碎片、近邻像，还是其他结构？',
        '先有可替代像分组，再检查适用的位置、形态对应和分辨率限制。',
        '可靠近邻布局和对应可支持fold/cusp相容候选，不认证映射拓扑。',
        '可靠不对应或竞争解释限制当前像分组；不能用分割岛数证实。',
        '物理映射未测与可见相容性分开；不要求所有视觉评级先物理拟合。',
        '两岛必fold、三岛必cusp；像数不明仍按多像数量加分。',
        'sample_distance_over_psf_fwhm sample_radius_ratio image_correspondence', ('fold_cusp',)),
    'compact_mixed': _family('SCI-COMPACT SCI-MIXED',
        '紧致或混合形态的成员怎样联合解释？',
        '候选像分组、适用PSF形态与位置角色分别说明；允许无关邻居。',
        '合理成员对应和整体布局支持具体多像或混合解释。',
        '可靠邻源/星系自身结构证据作用于涉及成员，不要求全场亮点同属一套。',
        '局部宽度不认证紧致源；不同形态角色缺依据时保留未定。',
        '全场恰好四组；所有紧致点强行同源；径向切向各有一块就成立。',
        'normal_profile_width_px tangent_profile_width_px normal_profile_width_over_psf_fwhm tangent_profile_width_over_psf_fwhm image_correspondence', ('compact_multiple','mixed')),
    'colour': _family('SCI-COLOUR-READY SCI-COLOUR-SOURCE',
        '源相关颜色是否适用，若适用又约束哪套同源解释？',
        '配准、PSF、孔径、误差与前景污染前提明确；源相关适用性实际建立。',
        '允许总体亮度倍率后的可靠颜色相容，仅辅助当前同源分区。',
        '可靠冲突约束涉及的同源分区，不蔓延到无关源或全对象。',
        '当前混合颜色适用性未建立；弱一致/弱冲突不能取得决定性权限。',
        '有颜色数值就可用；颜色网络连通即同源；凭猜测尘埃消除反证。',
        'source_colour_applicable source_colour_difference'),
    'multi_source': _family('SCI-MULTI-SOURCE',
        '不同背景源能否参与同一套系统解释？',
        '源分区显式声明；各组成员依据与共同参考关系分别检查。',
        '各源解释及共同系统关系有依据时可共同参与；不要求全同色或单条弧。',
        '不合理联合关系只限制这一联合方案；拆源不能自动消除旧反证。',
        '共同系统仍是候选；物理确认单列，不作所有视觉解释的否决。',
        '不同颜色即不同系统；所有成员必须组成连续一条弧；任意拆组逃避冲突。',
        'sample_radius_ratio sample_enclosing_span_deg image_correspondence', ('multi_source',)),
    'alternatives': _family('SCI-ALTERNATIVES',
        '透镜与相关竞争解释，实际有哪些区别依据？',
        '选择与当前观测相关的邻源/投影、自身结构、前景/测法等解释。',
        '实际区别检验才能改变相关竞争解释的地位，不能靠解释名称。',
        '正面非透镜依据才约束透镜起源解释；相互作用与透镜不必互斥。',
        '未检验、工具无法区分和不适用分别记录；不强制逐一排除一切干扰。',
        '列出竞争者就算排除；高SNR/环形/蓝色独自证明透镜起源。',
        'alternative_distinguishing_evidence'),
    'scope': _family('SCI-SCOPE SCI-CORRELATION',
        '这条证据属于谁，是否被重复使用或跨方案借证？',
        '事实ID、成员、源分区、量的类型和曝光/模型来源全部绑定。',
        '完整引用支持当前明确命题；可以被其他方案引用但不增加独立票。',
        '相关反证仅约束涉及的命题；外部无关成员不改变原候选的数值事实。',
        '语义是否真正被引用事实支持，仍需科学审核，不能由ID存在替代。',
        '拿别处最好值作证；同曝光模型/复制引用当多票；视图卡替代剖面卡。',
        'independent_exposures'),
    'query': _family('SCI-QUERY SCI-UPDATE',
        '还有什么具体疑问值得查，回复改变了哪些命题？',
        '合法工具和冻结上下文；具体目标、预期区别和预算；实际回复绑定。',
        '新增实际信息只更新其依赖命题；新组合/分区保留版本。',
        '新反证保留，不因换分支消失；失败/超预算不是科学反对。',
        '缓存命中不算新测量；工具无法回答时保留未知，不循环重复查询。',
        '请求路径即发现弧；自动重拟合/改mask；预算耗尽判C。',
        'query_information_change'),
    'synthesis': _family('SCI-SYNTHESIS SCI-PHYSICAL-LIMIT SCI-GRADING SCI-PUBLICATION SCI-KNOWLEDGE SCI-EVALUATION SCI-HUMAN-OVERRIDE',
        '怎样综合同一解释，并在校准后复现专家ABC？',
        '完整解释内的支持/反对/局限；冻结规则/参数合同；开发与验证分开。',
        '整体视觉确信来自可核查解释及相关竞争比较，不是规则数量或模型自信。',
        '同一解释仅增加可靠反证、其余依据不变时，不应因分支顺序升级。',
        '量化未校准时仅诊断；缺物理拟合不自动否决视觉A；未决/工程失败不作B/C。',
        '首次命中即最终等级；跨方案取最大A；形式合规即科学正确；已见样本当盲测。',
        'expert_label_agreement per_class_confusion unresolved_fraction'),
}


OPERAND_DEFINITIONS = {
    'psf_fwhm_px': ('native_pixel','冻结上下文PSF FWHM；不把它当源本征宽度。','available'),
    'control_retained_fraction': ('fraction','实际有效控制像素相对请求控制域的保留比例，缺失不补零。','where_stored'),
    'raw_contrast': ('stored_native_unit','同孔径原图相对所定义局部背景的带符号对比，不是孤立源总通量。','where_measured'),
    'residual_contrast': ('stored_native_unit','同孔径冻结残差的带符号局部对比。','where_measured'),
    'nominal_residual_snr': ('dimensionless','冻结局部对比除名义噪声；不包含已校准前景系统误差和完整协方差。','where_stored'),
    'raw_residual_sign_changed': ('boolean','仅在原图和残差都有效时比较正/零/负三态。','where_both_measured'),
    'captured_model_response': ('stored_native_unit','同一已绑定孔径在每个实际保存前景模型下的有符号响应向量。','not_compiled_in_this_layer'),
    'sample_distance_px': ('native_pixel','固定坐标中两采样位置的欧氏距离。','computed'),
    'sample_distance_over_psf_fwhm': ('dimensionless','采样间距除当前冻结PSF FWHM；只是相对尺度，不单独定像数或可分辨性。','computed'),
    'declared_image_group_count': ('count','一套明确像分组假设中的组数，不能当物理像数。','declared_hypothesis'),
    'image_correspondence': ('not_established','跨候选像的适用形态/亮度对应；目前局部采样不建立该量。','not_established'),
    'sample_radius_px': ('native_pixel','采样点到固定光参考的距离，光参考不是已知质量中心。','computed'),
    'sample_radius_ratio': ('dimensionless','所选采样最大半径除最小半径；最小为零时不可得，不加epsilon。','computed'),
    'sample_enclosing_span_deg': ('degree','360减去采样方位的最大循环空隙；参考中心处无方位，单独计数。不是连续弧覆盖。','computed'),
    'normal_profile_width_px': ('native_pixel','缓存局部Hessian法向、端点基线剖面的观测半高宽；需剖面测法有效。','where_measured'),
    'tangent_profile_width_px': ('native_pixel','缓存局部Hessian切向、端点基线剖面的观测半高宽；切向不是已认证中心切向。','where_measured'),
    'normal_profile_width_over_psf_fwhm': ('dimensionless','有效局部法向观测剖面宽度除冻结PSF FWHM，不作解卷积或本征厚度。','where_measured'),
    'tangent_profile_width_over_psf_fwhm': ('dimensionless','有效局部切向观测剖面宽度除冻结PSF FWHM，不作整源延展显著性。','where_measured'),
    'tangent_to_normal_width_ratio': ('dimensionless','有效局部切向观测宽度除正法向观测宽度，不是源轴比。','where_both_measured'),
    'hessian_axis_to_reference_azimuth_deg': ('degree','局部Hessian轴与该位置绕固定光参考的圆周方向的锐角，不认证源主轴。','where_axis_available'),
    'whole_structure_curvature': ('not_established','属于整套候选结构的曲率，不能由零散采样方位代替。','not_established'),
    'continuous_arc_coverage': ('not_established','实际检测或测量到的连续弧向覆盖及空隙，不由包围角插补。','not_established'),
    'source_colour_applicable': ('boolean','源相关颜色的配准/PSF/孔径/误差/污染前提是否实际建立；本批false。','not_established'),
    'source_colour_difference': ('magnitude','当前同源分区内、允许总体亮度倍率差后的源相关颜色差及误差。','not_established'),
    'alternative_distinguishing_evidence': ('not_established','对当前成员的实际区别检验结果，不由竞争者名称生成。','not_established'),
    'independent_exposures': ('count','源绑定的独立曝光组数；本版所有相关视图属于同一组，不按引用数增加。','one_bound_exposure'),
    'query_information_change': ('structured_record','实际新回复与原已知信息之差；缓存命中、失败与新测量分别记录。','not_executed_here'),
    'expert_label_agreement': ('fraction','固定评估分母中与目标专家ABC一致的比例，保留未决/失败。','deferred_evaluation'),
    'per_class_confusion': ('count_matrix','按专家标签与预测类别/未决/失败分别列混淆，不与物理透镜纯度混同。','deferred_evaluation'),
    'unresolved_fraction': ('fraction','固定全对象分母中科学未决的比例；工程失败另报。','deferred_evaluation'),
    'minimum_sample_radius_px': ('native_pixel','当前成员采样到固定光参考的最小距离；不等于源边界。','computed'),
    'maximum_sample_radius_px': ('native_pixel','当前成员采样到固定光参考的最大距离；不等于源边界。','computed'),
    'sampled_origin_count': ('count','恰处固定参考中心、因此没有方位角的采样数，不默认为零度。','computed'),
    'physical_image_count': ('count','已确认独立物理像数；本层不可得，不能用分组数替代。','not_established'),
    'physical_source_count': ('count','已确认背景源数；本层不可得，不能用声明源组数替代。','not_established'),
    'discovery_coverage': ('structured_record','冻结观测的发现域与未定位/池外覆盖限制。','bound_context'),
    'measurement_definition': ('definition_record','冻结测量的定义、单位和适用性；非可调阈值。','bound_context'),
    'evidence_scope': ('scope_record','证据的解释、成员、源分区与分组版本绑定。','checked_contract'),
    'query_authority': ('process_record','工具白名单、冻结输入、目标命题和预算权限。','not_executed_here'),
    'interpretation_dossier': ('structured_record','同一完整解释的支持、反对、未知与相关竞争者。','diagnostic_only'),
    'physical_confirmation_state': ('state','进一步物理确认是否执行；本层未检验，不否决视觉判断。','not_established'),
    'calibration_state': ('state','当前科学/等级映射是否校准和冻结；本层尚未校准。','uncalibrated'),
    'publication_state': ('state','发布合同是否通过，不表示科学充分。','not_published'),
    'knowledge_provenance': ('provenance_record','正式项目规则和知识的版本/来源，运行时不自改。','bound_context'),
    'input_provenance': ('provenance_record','自动或人工输入修正的来源与版本，正常推理不要求逐例人审。','bound_context'),
}


# A family may contain several rules; their operands are not interchangeable.
PROPOSITION_OPERANDS = {
    'input_context_applicability': 'psf_fwhm_px',
    'discovery_coverage_description': 'discovery_coverage',
    'measurement_definition_applicability': 'measurement_definition',
    'local_signal_condition': 'raw_contrast residual_contrast nominal_residual_snr control_retained_fraction',
    'raw_residual_dependence': 'raw_contrast residual_contrast raw_residual_sign_changed',
    'captured_model_robustness': 'captured_model_response',
    'candidate_membership_proposal': 'declared_image_group_count',
    'image_grouping_proposal': 'declared_image_group_count physical_image_count sample_distance_px sample_distance_over_psf_fwhm image_correspondence',
    'source_partition_proposal': 'declared_image_group_count physical_source_count image_correspondence',
    'positional_compatibility': 'sample_radius_px sample_radius_ratio sample_enclosing_span_deg minimum_sample_radius_px maximum_sample_radius_px sampled_origin_count sample_distance_over_psf_fwhm',
    'arc_morphology_compatibility': 'normal_profile_width_px tangent_profile_width_px normal_profile_width_over_psf_fwhm tangent_profile_width_over_psf_fwhm tangent_to_normal_width_ratio hessian_axis_to_reference_azimuth_deg whole_structure_curvature',
    'azimuthal_structure_compatibility': 'sample_enclosing_span_deg continuous_arc_coverage',
    'fold_cusp_candidate_compatibility': 'sample_distance_over_psf_fwhm sample_radius_ratio image_correspondence',
    'compact_configuration_compatibility': 'normal_profile_width_px tangent_profile_width_px normal_profile_width_over_psf_fwhm tangent_profile_width_over_psf_fwhm image_correspondence',
    'mixed_configuration_compatibility': 'normal_profile_width_px tangent_profile_width_px normal_profile_width_over_psf_fwhm tangent_profile_width_over_psf_fwhm image_correspondence',
    'source_colour_applicability': 'source_colour_applicable',
    'colour_compatibility_for_partition': 'source_colour_applicable source_colour_difference',
    'multi_source_system_compatibility': 'sample_radius_ratio sample_enclosing_span_deg image_correspondence',
    'alternative_explanation_comparison': 'alternative_distinguishing_evidence',
    'evidence_scope_validity': 'evidence_scope',
    'evidence_dependence_description': 'independent_exposures',
    'query_relevance_and_authority': 'query_authority',
    'interpretation_update_trace': 'query_information_change',
    'visual_interpretation_comparison': 'interpretation_dossier',
    'visual_physical_boundary': 'physical_confirmation_state',
    'visual_grade_eligibility': 'calibration_state',
    'publication_contract_status': 'publication_state',
    'knowledge_applicability_description': 'knowledge_provenance',
    'evaluation_provenance_status': 'expert_label_agreement per_class_confusion unresolved_fraction',
    'input_mode_provenance': 'input_provenance',
}
PROPOSITION_TYPES = {
    'arc_morphology_compatibility': {'arc'}, 'azimuthal_structure_compatibility': {'ring'},
    'fold_cusp_candidate_compatibility': {'fold_cusp'},
    'compact_configuration_compatibility': {'compact_multiple'},
    'mixed_configuration_compatibility': {'mixed'}, 'multi_source_system_compatibility': {'multi_source'},
}


def rule_book():
    foundation=load_foundation();families=deepcopy(FAMILIES)
    flat=[rid for family in families.values() for rid in family['rule_ids']]
    if sorted(flat)!=sorted(foundation['rules']):raise ValueError('Incomplete or duplicate rule ownership')
    for family in families.values():
        family['legacy_ids']=sorted({old for rid in family['rule_ids'] for old in foundation['rules'][rid]['legacy_ids']})
        family['source_ids']=sorted({s for rid in family['rule_ids'] for s in foundation['rules'][rid]['source_ids']})
        family['allowed_propositions']=sorted({s for rid in family['rule_ids'] for s in foundation['rules'][rid]['allowed_propositions']})
    operands={key:dict(unit=row[0],definition=row[1],availability=row[2],
        value_policy='definition_or_descriptor_only_no_empirical_cut',empirical_value=None,
        owner_families=[family for family,entry in families.items() if key in entry['operands'] or
            any(key in PROPOSITION_OPERANDS[p].split() for p in entry['allowed_propositions'])])
        for key,row in OPERAND_DEFINITIONS.items()}
    if any(key not in operands for family in families.values() for key in family['operands']):raise ValueError('Unowned operand definition')
    if set(PROPOSITION_OPERANDS)!={p for row in families.values() for p in row['allowed_propositions']}:raise ValueError('Missing proposition capability contract')
    return dict(version=VERSION,foundation_version=foundation['version'],families=families,
        operands=operands,proposition_operands={key:value.split() for key,value in PROPOSITION_OPERANDS.items()},
        legacy_map=deepcopy(foundation['legacy_map']),active_empirical_parameters={},ABC_status='not_executed')


def _keys(value, expected):
    if not isinstance(value,dict) or set(value)!=set(expected.split()):raise ValueError('Unexpected scoped rule fields')


def _id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}',value):raise ValueError('Invalid scoped ID')
    return value


def _text(value):
    if not isinstance(value,str) or not value.strip() or len(value)>3000:raise ValueError('Bounded reason required')


def _unique(values):
    if not isinstance(values,list) or not values or len(values)>256:raise ValueError('Nonempty bounded IDs required')
    for value in values:_id(value)
    if len(set(values))!=len(values):raise ValueError('Duplicate IDs')
    return set(values)


def _partitions(groups, field, expected):
    if not isinstance(groups,list) or not groups or len(groups)>256:raise ValueError('Groups required')
    ids=set();seen=[]
    for group in groups:
        _keys(group,'id '+field);gid=_id(group['id'])
        if gid in ids:raise ValueError('Repeated group ID')
        ids.add(gid);_unique(group[field]);seen+=group[field]
    if len(seen)!=len(set(seen)) or set(seen)!=expected:raise ValueError('Partition must exactly cover selected members')
    return ids


def _scenarios(values, context):
    if not isinstance(values,list) or len(values)>32:raise ValueError('Bounded scenario registry required')
    scene=context.public_scene();result=[];seen=set()
    for p in values:
        _keys(p,'id members configuration_types image_groupings source_partitions reason')
        hid=_id(p['id']);_text(p['reason']);members=_unique(p['members'])
        if hid in seen or not members<=set(scene['measurements']):raise ValueError('Repeated scenario or unknown member')
        seen.add(hid)
        if not isinstance(p['configuration_types'],list) or not p['configuration_types'] or any(not isinstance(v,str) for v in p['configuration_types']) or len(set(p['configuration_types']))!=len(p['configuration_types']) or not set(p['configuration_types'])<=TYPES:
            raise ValueError('Explicit configuration types required')
        if 'undetermined' in p['configuration_types'] and len(p['configuration_types'])!=1:raise ValueError('Undetermined is not a confirmed type')
        images={}
        if not isinstance(p['image_groupings'],list) or not 1<=len(p['image_groupings'])<=16:raise ValueError('Explicit image alternatives required')
        for g in p['image_groupings']:
            _keys(g,'id groups reason refs');gid=_id(g['id']);_text(g['reason'])
            if gid in images:raise ValueError('Duplicate image grouping')
            images[gid]=_partitions(g['groups'],'members',members)
            if not isinstance(g['refs'],list) or not g['refs'] or len(g['refs'])>1024:raise ValueError('Grouping needs actual basis refs')
            covered=set()
            for ref in g['refs']:
                if not isinstance(ref,str):raise ValueError('Scalar reference text required')
                leaf({'scenes':{context.scene_id:scene}},ref,context.scene_id);bits=ref.split('.')
                if len(bits)<4 or bits[1]!='measurements' or bits[2] not in members:raise ValueError('Grouping reference outside members')
                covered.add(bits[2])
            if covered!=members:raise ValueError('Grouping basis must cover each proposed member')
        if not isinstance(p['source_partitions'],list) or not p['source_partitions'] or len(p['source_partitions'])>32:raise ValueError('Source alternatives required')
        sources=set();represented=set()
        for part in p['source_partitions']:
            _keys(part,'id image_grouping_id groups reason');pid=_id(part['id']);_text(part['reason'])
            _id(part['image_grouping_id'])
            if pid in sources or part['image_grouping_id'] not in images:raise ValueError('Unbound source partition')
            sources.add(pid);represented.add(part['image_grouping_id'])
            _partitions(part['groups'],'image_ids',images[part['image_grouping_id']])
        if represented!=set(images):raise ValueError('Each image alternative needs a corresponding source hypothesis')
        result.append(deepcopy(p))
    return result


def _finite(value):return type(value) in (int,float) and math.isfinite(value)


def _divide(a,b):
    if not (_finite(a) and _finite(b) and b>0):return None
    result=a/b
    return result if math.isfinite(result) else None


def scenarios_from_proposals(source, scene_id, proposals):
    """Lossless member/source migration; image groups are program hypotheses.

    Intersections with old source partitions merely avoid inconsistent nesting.
    This does not discover source boundaries or scientifically prefer a grouping.
    """
    scene=bind_numeric_facts(source,scene_id,load_foundation()).public_scene()
    result=[]
    if not isinstance(proposals,list) or len(proposals)>32:raise ValueError('Bounded proposals required')
    for old in proposals:
        if not isinstance(old,dict) or not {'id','members','source_partitions','reason'}<=set(old):raise ValueError('Legacy proposal incomplete')
        members=_unique(old['members']);_id(old['id']);_text(old['reason'])
        if not members<=set(scene['measurements']):raise ValueError('Unknown migrated member')
        groupings=[];partitions=[];source_ids=set()
        if not isinstance(old['source_partitions'],list) or not old['source_partitions']:raise ValueError('Source partitions required')
        for part in old['source_partitions']:
            _keys(part,'id groups');pid=_id(part['id'])
            if pid in source_ids:raise ValueError('Duplicate legacy source partition')
            source_ids.add(pid);flat=[]
            for group in part['groups']:
                _keys(group,'members');_unique(group['members']);flat+=group['members']
            if len(flat)!=len(set(flat)) or set(flat)!=members:raise ValueError('Invalid migrated source partition')
            groups=[];source_groups=[]
            for index,old_group in enumerate(part['groups'],1):
                by_parent={}
                for mid in old_group['members']:by_parent.setdefault(scene['measurements'][mid]['unit_id'],[]).append(mid)
                image_ids=[]
                for subset in by_parent.values():
                    ident='I'+str(len(groups)+1);groups.append(dict(id=ident,members=subset));image_ids.append(ident)
                source_groups.append(dict(id='S'+str(index),image_ids=image_ids))
            grouping_id='IG'+str(len(groupings)+1)
            groupings.append(dict(id=grouping_id,groups=groups,
                refs=[f'{scene_id}.measurements.{m}.relative_xy.0' for m in old['members']],
                reason='程序按旧源分区与父处理范围交集登记待检验像分组，不是识别结果。'))
            partitions.append(dict(id=pid,image_grouping_id=grouping_id,groups=source_groups,
                reason='保留原源分区声明，物理同源未确认。'))
        result.append(dict(id=old['id'],members=deepcopy(old['members']),configuration_types=['undetermined'],
            image_groupings=groupings,source_partitions=partitions,
            reason='仅迁移原提案成员和分区，科学理由未认证：'+old['reason']))
    return result


def build_rule_packet(source, scene_id, scenarios):
    """Compile bound descriptors and explicit rule applicability, never grades."""
    foundation=load_foundation();context=bind_numeric_facts(source,scene_id,foundation)
    scene=context.public_scene();proposals=_scenarios(scenarios,context);facts={};apps={};psf=scene['psf_fwhm_px']
    def fact(fid,kind,members,values,refs,hid=None):
        if fid in facts:raise ValueError('Repeated fact')
        for ref in refs:leaf({'scenes':{scene_id:scene}},ref,scene_id)
        facts[fid]=dict(kind=kind,scope_members=list(members),hypothesis_id=hid,values=values,
            quantities=list(values),source_refs=refs,correlation_group='EXPOSURE_1')
    def geom(members):
        positions=[scene['measurements'][m]['relative_xy'] for m in members]
        radii=[math.hypot(*p) for p in positions]
        angles=[math.degrees(math.atan2(p[1],p[0]))%360 if any(p) else None for p in positions]
        return dict(minimum_sample_radius_px=min(radii),maximum_sample_radius_px=max(radii),
            sample_radius_ratio=_divide(max(radii),min(radii)),sample_enclosing_span_deg=_span(angles),
            sampled_origin_count=sum(a is None for a in angles),continuous_arc_coverage=None,
            whole_structure_curvature=None,physical_image_count=None)
    for mid,m in scene['measurements'].items():
        base=f'{scene_id}.measurements.{mid}';xy=m['relative_xy']
        posrefs=[base+'.relative_xy.'+str(i) for i in (0,1)]
        fact(mid+':position','sample_position',[mid],dict(sample_radius_px=math.hypot(*xy)),posrefs)
        ap=m['aperture'];valid=ap.get('status')=='measured'
        sign=lambda v:(1 if v>0 else -1 if v<0 else 0) if valid and _finite(v) else None
        rs,ss=sign(ap.get('raw_contrast')),sign(ap.get('residual_contrast'))
        values={k:ap.get(k) if valid else None for k in ('raw_contrast','residual_contrast','nominal_residual_snr','control_retained_fraction')}
        values['raw_residual_sign_changed']=rs!=ss if rs is not None and ss is not None else None
        fact(mid+':views','signed_views',[mid],values,[base+'.aperture.'+k for k in ap if not isinstance(ap[k],(dict,list))])
        n,t=m['normal'],m['tangent']
        usable=lambda p:p.get('status')=='measured' and p.get('measurement_plane')=='native_profile_with_endpoint_baseline'
        nw=n.get('residual_observed_width_px') if usable(n) else None
        tw=t.get('residual_observed_width_px') if usable(t) else None
        values=dict(normal_profile_width_px=nw,tangent_profile_width_px=tw,
            normal_profile_width_over_psf_fwhm=_divide(nw,psf),tangent_profile_width_over_psf_fwhm=_divide(tw,psf),
            tangent_to_normal_width_ratio=_divide(tw,nw),
            hessian_axis_to_reference_azimuth_deg=_axis_angle(xy,t.get('direction_xy')) if usable(t) else None,
            whole_structure_curvature=None,image_correspondence=None)
        refs=posrefs+[base+'.'+name+'.'+key for name in ('normal','tangent') for key,v in m[name].items() if not isinstance(v,(dict,list))]
        if isinstance(t.get('direction_xy'),list):refs += [base+'.tangent.direction_xy.'+str(i) for i in (0,1)]
        fact(mid+':profiles','local_profiles',[mid],values,refs)
        colour=m['colour'];crefs=[base+'.colour.'+band+'.'+key for band,b in colour.items() for key,v in b.items() if not isinstance(v,(dict,list))]
        fact(mid+':colour','source_colour_unestablished',[mid],dict(source_colour_applicable=False,source_colour_difference=None),crefs or [base+'.unit_id'])
    for a,b in combinations(scene['measurements'],2):
        d=math.dist(scene['measurements'][a]['relative_xy'],scene['measurements'][b]['relative_xy'])
        fact('PAIR:'+a+':'+b,'sample_pair',[a,b],dict(sample_distance_px=d,sample_distance_over_psf_fwhm=_divide(d,psf)),
            [f'{scene_id}.measurements.{m}.relative_xy.{i}' for m in (a,b) for i in (0,1)]+[scene_id+'.psf_fwhm_px'])
    for p in proposals:
        hid=p['id'];members=p['members'];refs=[f'{scene_id}.measurements.{m}.relative_xy.{i}' for m in members for i in (0,1)]
        fact('SYS:'+hid+':geometry','hypothesis_sample_geometry',members,geom(members),refs,hid)
        for grouping in p['image_groupings']:
            grouping['physical_image_count']=None
            fact('GROUP:'+hid+':'+grouping['id'],'declared_image_grouping',members,
                dict(declared_image_group_count=len(grouping['groups']),physical_image_count=None),list(grouping['refs']),hid)
            facts['GROUP:'+hid+':'+grouping['id']]['image_grouping_id']=grouping['id']
            for group in grouping['groups']:
                group['physical_identity']='unresolved'
        for part in p['source_partitions']:
            part['physical_source_count']=None
            image_groups=next(g for g in p['image_groupings'] if g['id']==part['image_grouping_id'])['groups']
            by_id={g['id']:g for g in image_groups}
            for group in part['groups']:
                group['scope_members']=[m for ident in group['image_ids'] for m in by_id[ident]['members']]
        for family,definition in FAMILIES.items():
            eligible=definition['configuration_types'];types=set(p['configuration_types'])
            applicability=('undetermined' if types=={'undetermined'} else 'applicable' if types.intersection(eligible) else 'not_applicable') if eligible else 'applicable'
            if family=='geometry' and types=={'undetermined'}:applicability='undetermined'
            positive={mid:(facts[mid+':views']['values']['residual_contrast']>0
                if facts[mid+':views']['values']['residual_contrast'] is not None else None) for mid in members}
            conditions={
                'input':dict(binding_verified=True,full_observation_retained=True,source_recall_established=False),
                'signal':dict(local_residual_positive=positive),
                'views':dict(raw_residual_sign_changed={mid:facts[mid+':views']['values']['raw_residual_sign_changed'] for mid in members},captured_model_response=None),
                'grouping':dict(partition_contract_satisfied=True,physical_image_count=None,physical_source_count=None),
                'geometry':dict(sampling_positions_available=True,type_specific_cut_calibrated=False),
                'arc':dict(whole_structure_curvature=None,intrinsic_source_width=None),
                'ring':dict(continuous_arc_coverage=None,physical_ring_closure=None),
                'fold_cusp':dict(image_correspondence=None,physical_topology=None),
                'compact_mixed':dict(qualified_member_shapes=None),
                'colour':dict(source_colour_applicable=False,source_colour_difference=None),
                'multi_source':dict(source_partitions_declared=True,common_lens_system_confirmed=False),
                'alternatives':dict(distinguishing_tests_executed=False,alternative_excluded=False),
                'scope':dict(member_binding_verified=True,independent_exposures=1,semantic_entailment_verified=False),
                'query':dict(query_executed=False,new_information=None),
                'synthesis':dict(new_ABC_executed=False,expert_agreement_evaluated=False),
            }[family]
            apps[hid+':'+family]=dict(family=family,rule_ids=definition['rule_ids'],scope_members=list(members),
                applicability=applicability,scientific_condition='unknown',calibration_state='uncalibrated',
                program_conditions=conditions,
                premise_policy=definition['premises'],unknown_policy=definition['unknown_policy'],
                forbidden_inferences=definition['forbidden_inferences'],operands=definition['operands'])
    out=dict(version=VERSION,scene_id=scene_id,source_digest=context.source_digest,rule_book_digest=digest(rule_book()),
        reference_context=dict(psf_fwhm_px=psf,coordinates=scene['source_contract']['coordinates'],
            light_reference_is_mass_centre=False,measurement_definitions=scene['measurement_definitions']),
        retained_measurements=len(scene['measurements']),retained_regions=len(scene['units']),
        observations=deepcopy(scene['units']),measurements=deepcopy(scene['measurements']),
        coverage=deepcopy(scene['coverage']),scenarios=proposals,facts=facts,applications=apps,
        active_empirical_parameters={},independent_exposures=1,new_measurements=0,actual_model_calls=0,
        ABC_status='not_executed',scientific_acceptance=False)
    assert_blind(out)
    return out


def validate_claim(packet, claim):
    """Check quantity/scope/capability, not whether natural-language prose is true."""
    _keys(claim,'id hypothesis_id family scope_members source_partition_id source_group_id proposition fact_ids quantity assessment reason')
    _id(claim['id']);_text(claim['reason']);scope=_unique(claim['scope_members'])
    registry={p['id']:p for p in packet['scenarios']};hid=_id(claim['hypothesis_id']);family=claim['family']
    if not isinstance(family,str):raise ValueError('Family text required')
    if hid not in registry or family not in FAMILIES or not scope<=set(registry[hid]['members']):raise ValueError('Claim outside hypothesis')
    p=registry[hid];part=claim['source_partition_id'];selected=None
    source_group=claim['source_group_id']
    if part is not None:
        _id(part)
        selected=next((s for s in p['source_partitions'] if s['id']==part),None)
        if selected is None:raise ValueError('Unknown source partition')
        if source_group is not None:
            _id(source_group);group=next((g for g in selected['groups'] if g['id']==source_group),None)
            if group is None or not scope<=set(group['scope_members']):raise ValueError('Claim outside declared source group')
    elif source_group is not None:raise ValueError('Source group requires its partition')
    if family=='colour' and (part is None or source_group is None):raise ValueError('Colour interpretation needs an exact source group')
    definition=rule_book()['families'][family];proposition=claim['proposition']
    if not isinstance(proposition,str) or proposition not in definition['allowed_propositions']:raise ValueError('Rule does not own this proposition')
    if proposition=='source_partition_proposal' and selected is None:raise ValueError('Source proposition needs a declared partition')
    if not isinstance(claim['fact_ids'],list) or not claim['fact_ids'] or len(claim['fact_ids'])>64 or len(set(claim['fact_ids']))!=len(claim['fact_ids']):raise ValueError('Scoped facts required')
    role=claim['assessment'];quantity=claim['quantity'];covered=set();values=[]
    if not isinstance(quantity,str) or not isinstance(role,str):raise ValueError('Typed quantity and assessment required')
    if role in {'qualitative_support','qualitative_concern'} and proposition in PROPOSITION_TYPES and not set(p['configuration_types'])&PROPOSITION_TYPES[proposition]:
        raise ValueError('Declared proposition type is not applicable')
    if quantity not in PROPOSITION_OPERANDS[proposition].split():raise ValueError('Proposition requires its own evidence quantity')
    extra={'grouping':{'physical_image_count','physical_source_count'},'geometry':{'minimum_sample_radius_px','maximum_sample_radius_px','sampled_origin_count'}}
    if quantity not in set(definition['operands'])|extra.get(family,set()):raise ValueError('Quantity does not belong to this rule family')
    if role not in {'description','qualitative_support','qualitative_concern','unknown','not_applicable'}:raise ValueError('Unsupported claim role')
    for fid in claim['fact_ids']:
        f=packet['facts'].get(fid)
        if f is None or f['hypothesis_id'] not in (None,hid) or not set(f['scope_members'])<=scope:raise ValueError('Fact outside claim scope')
        if selected is not None and f.get('image_grouping_id',selected['image_grouping_id'])!=selected['image_grouping_id']:
            raise ValueError('Source partition cited a different image grouping')
        if quantity not in f['quantities']:raise ValueError('Cited facts do not contain asserted quantity')
        if role in {'qualitative_support','qualitative_concern'} and f['kind'] in {'local_profiles','source_colour_unestablished','declared_image_grouping'}:
            raise ValueError('Descriptor cannot certify whole structure, source or image identity')
        covered.update(f['scope_members']);values.append(f['values'][quantity])
    if covered!=scope:raise ValueError('Every claimed member needs cited operands')
    identity={'physical_image_count','physical_source_count','image_correspondence','continuous_arc_coverage','whole_structure_curvature','alternative_distinguishing_evidence'}
    if quantity in identity and role not in {'unknown','description'}:raise ValueError('Unestablished physical/structure claim')
    if role in {'qualitative_support','qualitative_concern'}:
        if any(v is None for v in values):raise ValueError('Missing value cannot support or oppose')
        if packet['applications'][hid+':'+family]['applicability']!='applicable':raise ValueError('Type-specific applicability not established')
    assert_blind(claim)
    return dict(valid=True,semantic_truth_verified=False,physical_confirmation=False,ABC_executed=False)


def merge_claims(packet, claims):
    """Append a review ledger, retaining concerns; no scores or winning grade."""
    unique={}
    if not isinstance(claims,list) or len(claims)>1024:raise ValueError('Bounded claim ledger required')
    for claim in claims:
        validate_claim(packet,claim);key=claim['id']
        if key in unique and unique[key]!=claim:raise ValueError('Cannot overwrite prior claim under same ID')
        unique[key]=deepcopy(claim)
    rows=list(unique.values())
    return dict(claims=rows,concerns=[c['id'] for c in rows if c['assessment']=='qualitative_concern'],
        independent_exposures=packet['independent_exposures'],no_evidence_count_score=True,
        scientific_acceptance=False,ABC_status='not_executed')
