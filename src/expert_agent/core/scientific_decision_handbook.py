"""Versioned scientific instructions actually supplied to the numeric agent.

Criteria are project operationalizations of the cited science, not claimed
universal quantitative ABC boundaries. ML queues are proposals, never truth.
"""
from copy import deepcopy
from .numeric_scene_contract import assert_blind

VERSION='scientific_decision_handbook_20261103_v1'
PHYSICS='https://ned.ipac.caltech.edu/level5/March04/Kochanek2/Kochanek_contents.html'
EUCLID='https://arxiv.org/html/2503.15324v1#S6'
CONTAMINANTS='https://arxiv.org/html/2503.15325v1'
PROJECT='project_scientific_rules_R10_R43_R56_and_confirmed_scope'


def _card(cid,title,rules,stages,inputs,when,support,tension,unknown,actions,sources=None,**extra):
    return dict(id=cid,title=title,inherited_rules=rules.split(),stages=stages,
                inputs=inputs,applies_when=when,joint_support=support,specific_tension=tension,
                unknown_means=unknown,next_actions=actions,sources=sources or [PHYSICS,PROJECT],
                universal_numeric_cut=None,ABC_threshold_status='not_calibrated',**extra)


def decision_handbook():
    cards=[
      _card('D01','真实信号与异常像素','R10 R34 R37 R56',['2','3','4','6'],
        ['signal.residual_flux','signal.diagonal_noise','signal.nominal_residual_snr','signal.negative_fraction','signal.largest_pixel_absolute_flux_fraction'],
        '每个实际参与解释的成员。数值来自该成员精确范围，误差仍不含全部前景系统误差。',
        '带符号通量、空间延展及异常像素贡献一起看；大范围协调的响应比一个异常亮像素更能承担形态解释。',
        '若所谓结构主要依赖孤立异常或已知处理风险，应削弱该成员；不得把低信噪自身直接改写成非透镜。',
        '没有通量/噪声是缺测；名义高SNR不代表前景分离可靠，也不单独证明透镜。',
        ['查局部孔径或剖面，确认信号在哪里；不为了提高SNR反复换阈值。']),
      _card('D02','新拼法何时测，旧测量何时复用','R20 R22 R31 R35 R56',['2','3','4'],
        ['actual_atom_ids','exact_group_aperture','fixed_full_observation_controls','cache_source_signature'],
        'LLM提出改变成员、拆开一幅候选像或合并几块时。',
        '新成员集合在同一版本观测上生成精确组测量；成员相同且测法/数据相同直接复用。',
        '旧组的长度、颜色或宽度不能直接拿给改变后的新组；不能把改变分组解释成新增科学像素。',
        '新方案仅因尚未测量保持待查，不是错误；必须保留原方案作对照。',
        ['用new_scenarios登记真实原子集合；程序自动测量新集合。无需为了重新分组重跑视觉。']),
      _card('D03','碎片拼接与分段像','R13 R20 R35',['2','4'],
        ['fragments.closest_endpoint_comparison','fragments.member_local_normal_widths_px','fragments.minimum_distance_psf','shape.connected_components'],
        '一个候选像由多块观测组成。连接处几何量与间隙发光是不同命题。',
        '端部走向、弯曲趋势与局部宽度共同协调，可保留同一分段弧解释；没有要求等亮或完全等宽。',
        '走向冲突、宽度/颜色突变且排除可测处理原因时，可建议拆开；接触本身不是同像证明。',
        '端帽/切口未确定会限制接续结论；未测间隙不能说无信号。',
        ['对存在分歧的具体间隙查路径；必要时同时保留合与分两套方案。'],
        dark_gap_action='keep_segmented_alternative_no_gap_length_added'),
      _card('D04','长弧、短弧及切向路线','R13 R15 R21 R23 R27 R38',['2','3','4','6'],
        ['shape.local_tangent_angle_10_50_90_deg','shape.skeleton_edge_length_psf','shape.component_geometric_fits','shape.radial_90_10_width_psf'],
        '候选有可测延展或弯曲；单弧可以独立成为主要解释。',
        '延展、弯曲相对前景的位置及局部走向协调，且信号/分辨率支持该形态时，形成联合形态支持；短、径向和切向分别解释。',
        '若弯曲仅来自把分离亮块的中心连线，或长度主要来自处理骨架而无对应信号，不能称清楚连续弧。',
        '缺反像、缺颜色不自动否定单弧。尚未校准的长度/角度不能临时自选A级门槛。',
        ['独立评估单弧；若额外成员不可靠，比较去掉该成员后本弧是否仍有力。']),
      _card('D05','环与分段环','R12 R13 R14 R21 R27',['2','3','4','6'],
        ['shape.angular_projection_deg','shape.enclosing_span_deg','shape.largest_empty_angle_deg','ordinary.polar_geometry','reliability.whole_observed_profile_summary'],
        '实际看见的结构覆盖前景周围多个方位，允许只见部分环。',
        '实际发光范围、多处走向和厚度分布共同支持围绕前景的延展结构；允许亮结、缺段和未分辨部分。',
        '只有规则圆形或覆盖角大不能区分透镜环与星系自身环；包围角不能补成已观测发光。',
        '同一环分成几块不等于多幅独立像；未能分离亮结和淡底环时，不能任选像数增强证据。',
        ['查选区覆盖的多位置剖面和原图/减除依赖；保留环、分段环或亮结解释。']),
      _card('D06','长弧加反像或对置结构','R11 R18 R22 R25',['3','4','6'],
        ['layout.azimuth_separation_deg','layout.centroid_distance_psf','shape.local_tangent_angle_10_50_90_deg','colour.pair','signal.nominal_residual_snr'],
        '有主要延展结构及可能的另一幅像，允许不同放大率、形状、亮度和半径。',
        '主弧自身的透镜支持与另一结构的位置、可比较颜色和角色相互协调，才是加入该成员的收益。',
        '另一结构若更像有亮核和圆胖包层的完整邻源，或其位置与该具体构型冲突，需要比较去掉它的解释；亮度大本身不否定反像。',
        '不能只因处于对面就确认反像，也不能因形状不相同就排除反像；没有物理模型不能断言某个位置绝对不可能。',
        ['比较主弧单独与联合方案；只把成员疑点作用到依赖它的解释。'],equal_member_shapes_required=False),
      _card('D07','fold或cusp的局部与整体关系','R16 R17 R24',['3','4','6'],
        ['layout.azimuth_separation_deg','layout.minimum_distance_psf','shape.local_tangent_angle_10_50_90_deg','colour.pair'],
        '近邻两像或三像的解释；不是所有透镜都需满足此类构型。',
        '局部排列、走向、延展与其他系统成员共同协调，可作为fold/cusp候选；不是任意近邻就属于此类。',
        '若只是同一弧被分割成两三块，就不能拿独立像数或fold/cusp身份重复加强。',
        '没有可辨对应形态或可靠源部分比较时，仅保留构型相容，不认证同源或fold/cusp类别。',
        ['同时比较同一分段像和多像解释；查端点、局部剖面及可比颜色。']),
      _card('D08','分布式多像及四像','R19 R20 R26 R42',['3','4','6'],
        ['layout.azimuth_separation_deg','layout.centroid_distance_psf','shape.connected_components','shape.local_tangent_angle_10_50_90_deg','colour.pair'],
        '多个可分辨成员共同构成系统的解释。',
        '多个成员的整体排列、各自形态/走向和可用颜色相互支持；四像可同时有延展宿主环，不要求全是点。',
        '像数不能由亮峰数、采样区数或碎片数直接得出；规则排布也要检查成员实际信号与普通投影。',
        '缺唯一源对应不让候选自动无效；宽亮结既不自动B，也不自动等于多幅像。',
        ['比较环上亮结与独立多像两套解释，只有可测到的区别才形成相对支持。'],all_members_pointlike_required=False),
      _card('D09','径向和混合形态','R15 R18 R27',['3','4','6'],
        ['shape.local_tangent_angle_10_50_90_deg','shape.component_geometric_fits','layout.centroid_distance_psf','reliability.whole_observed_profile_summary'],
        '结构可能径向伸展，或系统含不同角色的成员。',
        '相对前景的方向、位置及其他成员的整体关系应按相应角色解释，不能全部套切向弧条件。',
        '若以切向不合格直接排除径向解释，属于规则适用错误；前景残留也可能形成径向特征，需要同区对照。',
        '没有物理模型不能认证径向临界像，但可以保留有形态支持的候选。',
        ['测径向/横向剖面并与前景残留解释比较。']),
      _card('D10','颜色比较与对应范围','R28 R29 R30 R31 R32 R33',['2','3','4','6'],
        ['colour.pair.comparable_colour_count','colour.pair.mean_absolute_colour_difference_mag','colour.pair.maximum_nominal_colour_pull','colour.pair.maximum_control_split_colour_shift'],
        '同PSF、对齐波段和精确新孔径内的可比成员；源部分对应仍要说明。',
        '颜色与误差、前景敏感性一起比较；整体通量差可来自放大率，不要求一样亮。',
        '可靠差异先限制特定同源/对应部分解释，不能自动否定多源共同透镜系统；不同孔径混入光时不能作强冲突。',
        '低信噪或缺波段不是颜色相同；也不是颜色冲突。名义pull不含全部系统误差。',
        ['优先读取同版精确孔径缓存；若仅缺对应关系，不重复测同一通量期待颜色自己改变。']),
      _card('D11','原图、残差与PSF依赖','R34 R37 R40',['2','3','4','6'],
        ['reliability.visibility.control_covered_fraction','reliability.whole_observed_profile_summary','reliability.foreground.saved_alternatives','reliability.support_contacts'],
        '清楚形态是否被前景混光、PSF、选区或减除影响；必须是同一候选范围。',
        '原图可追踪的形态、残差中的对应响应及可实现的稳健性对照相互协调，可加强形态可靠性。',
        '真实不稳定且影响主要形态时记录关键依赖；仅原图被盖住、宽或残差变清楚，都不能独立决定B/A。',
        '某点没有正剖面峰不能外推整弧无信号；控制覆盖不足只限制已测部分。备用边界不是备用前景拟合，也不是独立观测。',
        ['针对依赖结论的位置查原生剖面/孔径；已有真实替代前景才比较；不虚构模型。']),
      _card('D12','同观测的普通解释比较','R14 R41',['3','4','6'],
        ['ordinary.polar_geometry','ordinary.projected_patterns','ordinary.candidate_foreground_colour_context','reliability.visibility','shape.component_geometric_fits'],
        '与实际主要观测有关的普通环、旋臂、邻源投影或减除残留。',
        '逐项比较哪个解释更好解释这些同一观测；具体可比的支持/矛盾优先于泛称都可能。候选与前景的条件颜色差可提供分离线索，但星系自身蓝环也可异色，前景模型颜色误差尚未标定。',
        '若有核+圆包层、与前景盘延续的形态、处理依赖等实际依据，可支持相应普通解释；不能因为标签是C就补一个故事。',
        '普通环未被排除不自动构成强竞争；反过来未检查也不能说排除。拟合参数更多的模型RMS更小，不能单独证明更科学。相位趋势没有显著性标定。',
        ['有可改变比较的现有测量才补查；本数据不能区分就明确具体未决，而非重跑整层。'],sources=[PHYSICS,CONTAMINANTS,PROJECT]),
      _card('D13','组合取舍及疑点作用范围','R22 R27 R35 R36 R38 R39',['2','3','4','6'],
        ['all_applicable_question_facts','hypothesis_member_sets','specific_issues_and_dependencies'],
        '比较两套或多套方案，或判断是否值得加入额外成员。',
        '优先能解释主要可靠特征且受到较少实际矛盾的方案；额外成员必须说明增加了哪项支持，不能只按数目或排序分数取胜。',
        '同一个事实重复出现在几条规则中不能加票；局部矛盾不能全局否决；更完整成员组不必比已足够强的单弧更高等级。',
        '两套都合理可共同保留；候选池不完整时可以引用已有成员提出新方案。',
        ['new_scenarios提出改变，引用实际成员；或candidate_batch回访。B无需一套专门的B组合。']),
      _card('D14','什么时候查、查完改哪里','R10 R20 R35 R37 R40 R41 R56',['2','3','4','5','6'],
        ['specific_unresolved_question','affected_hypothesis_and_members','available_tool','possible_outcome_changes'],
        '有现有工具可回答、结果可能改变具体比较的疑问。',
        '请求应写明对象、问题、读哪个量、不同结果分别影响哪套解释；返回后引用实际标量并更新有关节点。',
        '不能为了走流程补测，不能重复请求同一数据期待答案变化，也不能仅因预算停止就认为证据充分。',
        '知识库不足、科学边界未校准和数据不可辨是不同问题；其中前两种不是加测像素就能补齐。',
        ['同请求读缓存；新位置/方向/路径才测；改成员自动重测精确组。'],
        boundary_gap_handling='not_a_pixel_measurement_gap',same_request_action='reuse_cache',query_is_mandatory_every_case=False),
      _card('D15','按主要解释综合ABC','R21 R27 R36 R38 R39 R42 R43',['6'],
        ['investigated_hypotheses','actual_support','critical_issues','ordinary_comparison','measurement_limits'],
        '已完成适用问题检查；允许留下当前数据解决不了的具体疑问。',
        'A方向：主要形态清楚且可靠、整体解释有力，未决不动摇主要依据。B方向：已有实际透镜支持，但具体关键疑点限制主要解释。C方向：仍像透镜但支持说服力不足，或同一观测有实际依据的普通解释仍有竞争力。',
        '不得仅因少颜色/光谱/物理模型或像很宽判B，不得因未达A/B条件就自动C。独立有力单弧不被额外成员未知拖低。',
        '技术失败或没有实际可检查证据应单列未决；这些等级是视觉置信度，不是物理真伪认证。具体强弱边界仍需校准。',
        ['LLM给出等级建议、主要路线、实际数值依据、关键疑点和邻级区别；程序核验；随后在固定整链上校准。'],
        sources=[EUCLID,PROJECT],no_A_B_match_implies_C=False,missing_colour_implies_B=False,wide_structure_implies_B=False,
        independent_primary_route_survives_optional_issue=True),
    ]
    result=dict(version=VERSION,cards=cards,ABC_boundaries_calibrated=False,
                machine_learning_role='propose_and_rank_not_certify_or_grade',
                knowledge_role='Source-backed science plus explicit project operational criteria; neither LLM prior knowledge nor these instructions alone certify accuracy.',
                rule_usage='Same facts guide proposal, verification and final interpretation; not three independent votes.')
    assert_blind(result);return result


QUESTION_CARDS=dict(signal=['D01'],shape=['D04','D05','D09'],fragments=['D02','D03'],
                    layout=['D06','D07','D08','D09','D13'],colour=['D10'],reliability=['D11'],ordinary=['D12'])


def bind_handbook(packet):
    rows=[]
    for h in packet['scenarios']:
        rows.append(dict(id=h['id'],members=deepcopy(h['members']),
            questions=[dict(id=q['id'],applicable=q['applicable'],card_ids=QUESTION_CARDS[q['id']],fact_ids=deepcopy(q['fact_ids'])) for q in h['questions']]))
    result=dict(version=VERSION,hypotheses=rows,comparison_cards=['D13'],query_cards=['D14'],terminal_rating_cards=['D15'])
    assert_blind(result);return result
