"""Scientific clauses bound to numerical nodes; never a total-score grader."""
from copy import deepcopy
from itertools import combinations
import math
from pathlib import Path
import re
from .measurement_cache import _no_grades
from .joint_hypothesis_facts import linear_lens_hypothesis,colour_information

VERSION='node_bound_scientific_rules_v1'
ROOT=Path(__file__).resolve().parents[3]
SHAPE_FIELDS=dict(length_psf=1,coverage_percent=1,elongation=1,tangent_median_deg=-1,bend_psf=1)
SOURCES={
 'SUGOHI':dict(url='https://arxiv.org/html/1704.01585v3',meaning='Member colour sets and restricted lens/non-lens comparison; HSC numerical selection cuts are NOT transferred.'),
 'ARCFINDER':dict(url='https://arxiv.org/abs/astro-ph/0607547',meaning='Resolved elongated structure and local orientations; no new discovery/training here.'),
 'EUCLID':dict(url='https://arxiv.org/html/2503.15324v1',meaning='Expert visual confidence and later physical modelling are distinct; not our empirical cuts.'),
 'AIC':dict(url='https://www.statsmodels.org/stable/_modules/statsmodels/regression/linear_model.html',meaning='AIC=-2logL+2k. Conditional common-integrated-SED vs independent-SED comparison, not physical source identity.'),
 'PROJECT':dict(url='docs/20261030_rule_layer/ABC具体科学规则_未量化草案_CN.md',meaning='Accepted project scientific clauses and rating objective; numerical boundaries require sample checks.')}
NODES={
 'N4.signal':dict(title='信号和测法可靠性',rules=['R10','R37']),
 'N4.arc':dict(title='同一段弧的角度、覆盖、长度和弯曲',rules=['R13','R15','R23','R38']),
 'N4.ring':dict(title='环向结构、亮段与真实缺口',rules=['R12']),
 'N4.geometry':dict(title='成员布局及不同源分区',rules=['R11','R16','R17','R18','R19','R20','R22','R24','R25','R26','R35','R42']),
 'N4.colour':dict(title='颜色适用性和同源方案的条件检验',rules=['R28','R29','R30','R31','R32','R33']),
 'N4.origin':dict(title='原图、前景依赖与普通解释',rules=['R14','R34','R40','R41']),
 'N8.evidence':dict(title='汇总同一解释的证据，等待综合判断',rules=['R21','R27','R36','R39','R43','R56'])}
QUANTITIES={
 'length_psf':dict(unit='PSF_FWHM',definition='Stored positive same-component path polyline length / frozen PSF FWHM.'),
 'coverage_percent':dict(unit='percent_of_360_deg_of_this_path',definition='Projected angular sweep of this continuous path /360*100; not whole-ring occupancy, not source completeness.'),
 'tangent_median_deg':dict(unit='degree',definition='Median local axial misalignment with reference-centred tangent, over PSF-scale path baselines;0 tangent,90 radial.'),
 'elongation':dict(unit='ratio',definition='Same path length / max(observed same-component thickness,PSF); footprint-dependent, not intrinsic source axis ratio.'),
 'bend_psf':dict(unit='PSF_FWHM',definition='Saved leave-block straight-line prediction RMS /PSF, same positive path.'),
 'curve_line_gain':dict(unit='PSF_squared_normalized_geometric_loss_difference',definition='Saved line prediction error minus fixed-reference-circle prediction error, divided byPSF²; positive favours this circle, not lens identity.'),
 'conditional_snr':dict(unit='conditional_sigma_proxy',definition='Fixed VIS morphology joint-source coefficient /sqrt(native covariance plus spatial-sensitivity proxy); not certified pure-source SNR.'),
 'surface_signal':dict(unit='conditional_visibility_descriptor',definition='Conditional SNR/sqrt(footprint area/Gaussian-equivalent PSF beam area).'),
 'source_plane_scatter':dict(unit='PSF_FWHM',definition='Restricted SIS/SIS+shear centroid source-plane predictive scatter; light centre is fixed reference, not certified mass centre.'),
 'colour_delta_AIC':dict(unit='conditional_AIC_difference',definition='chi²-2*nominal_dof common integrated SED minus independent integrated SEDs; requires fixed covariance, no source-part proof.'),
 'colour_information':dict(unit='nominal_noise_power_fraction',definition='max(0,1-1/q²) when q>1, else0; descriptive excess signal power, not probability.'),
 'ordinary_loss_difference':dict(unit='held_pixel_standardized_squared_residual_sum',definition='Minimum line/ring/point/foreground loss minus LOCAL arc loss on the same saved context; SIS is whole-system diagnostic only.')}

GAPS={
 'N4.signal':('缺异常像素贡献和实际污染/误差校准，现有条件信号不独立认证真实源。','用固定原区域的坏像素贡献与已知噪声/注入对照检验误差代理；不重做发现器。'),
 'N4.arc':('经验条件只由对象ABC弱关联标定，不是每条弧的真值；短弧、径向和近圆环分开解释。','检查同一路线条件的留组关联、适用率和反例；实际无区分力时补独立普通起源比较。'),
 'N4.ring':('当前路径角覆盖不是整环真实亮段占据，不能由一条路径认证闭环。','在固定原像素上量方位占据并集、逐缺口对比和灵敏度；与普通环形态/颜色关系对照。'),
 'N4.geometry':('成员对应、像身份、fold/cusp拓扑和不同源共同系统尚无验证；简单质心拟合只提供布局描述。','用已知对应的受控透镜映射检验算子，再核对真实普通构型；分别比较碎片、不同像和邻源。'),
 'N4.colour':('固定VIS形状的综合颜色不认证对应源部分；缺少真实源对应及另一可靠测光对照。','核对所比孔径对应范围；用实际误差水平的同色/异色受控数值对照检验条件模型，再比较可靠替代测光。'),
 'N4.origin':('普通模型族仅含直条/圆环/点/前景导数，尚不能完整排除盘、旋臂、相互作用和邻源。','对同一范围增加相关普通结构的预测比较，同时检查已判对A是否被误伤；原图形态与模型敏感性另查。'),
 'N8.evidence':('未完成按构型的科学ABC合同和实际LLM整链校准；不继承coherent08总分线为本体法则。','先引用各节点实际支持/反对/未知，由LLM比较完整解释；随后在训练/检查组评估整体ABC。')}
TASKS={
 'N4.signal':'说明拟用信号测到了什么，哪些噪声、前景混合或缺测会限制当前解释；不能只因亮就认透镜。',
 'N4.arc':'解释同一路线长度、角覆盖、切向和弯曲是否共同支持弧形；逐项引用条件和未达项，短/径向结构另留分支。',
 'N4.ring':'区分测到的局部环向路径、未测方位和真实断口；比较普通环，不把路径覆盖当整环闭合。',
 'N4.geometry':'比较当前成员是同像碎片、同源不同像、不同源同系统还是邻源；不能把单位数量或简单拟合当物理像数。',
 'N4.colour':'在当前源分区内解释条件颜色相容/张力与测量局限；不能拿不同拟定源之间的颜色冲突否决同一系统。',
 'N4.origin':'明确哪些普通解释实际比较过、哪些仍未检查；说明这些比较如何作用于当前方案。',
 'N8.evidence':'综合同一解释内的支持、反对、未知与竞争者，提出下一具体查询或收口理由；当前接口不自行生成ABC。'}

SPECIFIC_REQUIREMENTS={
 'R10':'补同孔径异常像素贡献和真实前景污染对照；当前能交出条件信号及联合弧条件中的信号界。',
 'R11':'按具体源组报告方位差、半径比和SIS预测散差；用构型参照验证偏离范围，不能直接等半径切分。',
 'R12':'补固定区域的方位占据并集、每一缺口的带符号信号及灵敏度；不从单一路径推整环覆盖。',
 'R14':'补同位置盘/旋臂与残留模式比较，不以核距或像素接触认定起源。',
 'R16':'补近邻两成员的可比子结构及镜像/碎片对照；距离/PSF本身不确认fold。',
 'R17':'补三成员对应与弧亮结对照；同侧三块数目本身不确认cusp。',
 'R18':'分别量径向/切向结构与可比源特征；确认不同源方案是否有共同系统依据。',
 'R19':'补PSF紧致性和恒星/星系亮结竞争；当前几何坐标不认证多像。',
 'R20':'区分同像碎片与独立像，量真实接续/缺口并检查重复像素，不因合并增加像数。',
 'R22':'核查所选成员及未参与的重要结构是否挑战同一解释；不能借另一组的最佳值。',
 'R24':'用已知对应的近邻多像控制例检验联合条件，再检查真实案例及碎片反例。',
 'R25':'补两侧成员对应和普通邻源的同像素比较；不要求完全对置或相同半径。',
 'R26':'核对跨方位成员的实际源对应及重复来源；不能只以跨度或成员数计强证据。',
 'R28':'核对固定VIS形状测光的孔径对应、前景污染、有效波段和协方差适用性。',
 'R29':'当前可比共同倍率SED；还要确认比较的确是可比源部分，不能直接认证物理同源。',
 'R30':'使用真实NIR误差检验弱颜色的误差模型；零信息不作强佐证，重复查询不增加信息。',
 'R31':'每次比较绑定当前源组和成员；跨源组只描述差异，不作为同源冲突。',
 'R32':'保留共同综合SED的条件张力；进一步检验对应部分/颜色梯度及可靠测光，才确定物理同源作用。',
 'R33':'补另一套已保存且可靠的测光分解同孔径对照；当前仅一套条件模板，不能写成已稳定。',
 'R34':'补同一位置原图中延展形态/轮廓的实际支持，局部原图信号数值不能替代。',
 'R35':'保留同像碎片/不同像的替代分组，检验不同分组如何改变依赖像数的解释。',
 'R36':'明确新增颜色/对应/原图证据是否给原解释新信息；需做逐项证据作用校准。',
 'R37':'噪声代理、条件模型失败和科学缺像分别检验，不能将测不出当不存在。',
 'R38':'先交同段弧形联合条件，再比较相关普通解释；不要求物理质量拟合才准视觉A。',
 'R39':'补完整解释的竞争与可靠冲突作用，个别数值高不能直接解释为A级。',
 'R40':'在已有替代前景模型上量同位置弧形和颜色变化；名义误差统计不能认证形态保留。',
 'R41':'补与当前结构相关的普通盘/旋臂/邻源比较，已有圆环/直条胜负不是穷尽排除。',
 'R42':'识别重复碎片、亮点和未对应成员，检验弱证据叠加是否只是重复来源。',
 'R43':'在节点证据和分支流程固定后再标定ABC；coherent08总分线只保留为历史对照。',
 'R56':'统一路径覆盖、占据覆盖、成员跨度的名称与分母；保留分辨率、孔径、坐标和版本。'}


def catalogue():
    path=ROOT/'docs/20261030_rule_layer/ABC具体科学规则_未量化草案_CN.md';text=path.read_text('utf8');rules={}
    for m in re.finditer(r'(?m)^#{2,3} (R\d{2})｜([^\n]+)',text):
        end=re.search(r'(?m)^#{2,3} ',text[m.end():]);body=text[m.end():m.end()+end.start() if end else len(text)].strip();uid=m[1]
        node=next(k for k,n in NODES.items() if uid in n['rules']);gap,action=GAPS[node]
        if node=='N4.arc':status='explicit_joint_empirical_candidate'
        elif node in ('N4.signal','N4.colour','N4.origin'):status='executable_conditional_subtests'
        elif node in ('N4.geometry','N4.ring'):status='measured_descriptors_missing_identity_validation'
        else:status='interpretation_contract_final_calibration_pending'
        if uid in ('R14','R33','R34','R40'):status='partial_measurement_required_comparison_missing'
        fields=list(SHAPE_FIELDS) if node=='N4.arc' else ['conditional_snr','surface_signal'] if node=='N4.signal' else ['colour_delta_AIC','colour_information'] if node=='N4.colour' else ['source_plane_scatter'] if node=='N4.geometry' else ['ordinary_loss_difference'] if node=='N4.origin' else ['coverage_percent'] if node=='N4.ring' else []
        rules[uid]=dict(id=uid,title=m[2],scientific_clause=body,nodes=[node],quantity_ids=fields,status=status,llm_task=TASKS[node],gap=gap,next_measurement=SPECIFIC_REQUIREMENTS.get(uid,action),
            parameter_policy='Shape inequalities have training-observation donors; mathematical comparisons have named definitions; no total-score/grade thresholds imported.',
            sources=['PROJECT',*(['ARCFINDER'] if node in ('N4.arc','N4.ring') else ['SUGOHI'] if node!='N8.evidence' else ['EUCLID']),*(['AIC'] if node=='N4.colour' else [])],
            physical_identity_certified=False)
    assert set(rules)=={f'R{i:02d}' for i in range(10,44)}|{'R56'}
    old=(ROOT/'docs/20261028_backend_design/旧规则继承与重构清单_CN.md').read_text('utf8');legacy={}
    for line in old.splitlines():
        if re.match(r'^\|R\d{2}\|',line):
            parts=line.split('|');uid=parts[1];legacy[uid]=dict(theme=parts[2],inherit=parts[3],revision=parts[4],original_node=parts[5],disposition='scientific_card' if uid in rules else 'frozen_visual_or_process_contract_no_forced_physical_threshold')
    assert len(legacy)==58
    return dict(version=VERSION,rules=rules,legacy=legacy,nodes=deepcopy(NODES),quantities=deepcopy(QUANTITIES),sources=deepcopy(SOURCES),final_ABC_available=False)


def _finite(v):return v is not None and math.isfinite(v)


def validate_hypothesis(scene,hypothesis):
    _no_grades(scene);_no_grades(hypothesis)
    def reject(v):
        if isinstance(v,dict):
            if {str(k).lower() for k in v}&{'grade','label','truth','rating','expert_label','old_grade','abc'}:raise ValueError('Target/judgement field forbidden in node input')
            for x in v.values():reject(x)
        elif isinstance(v,list):
            for x in v:reject(x)
    reject(scene);reject(hypothesis)
    if set(hypothesis)-{'id','members','source_groups','reason'}:raise ValueError('Unexpected hypothesis fields; no target or grade allowed')
    if not isinstance(hypothesis.get('id'),str) or not hypothesis['id']:raise ValueError('Registered hypothesis ID required')
    members=hypothesis.get('members');groups=hypothesis.get('source_groups');known={o['id'] for o in scene['observations']}|{u['id'] for u in scene['units']}
    if not isinstance(members,list) or not members or any(not isinstance(i,str) for i in members) or len(set(members))!=len(members) or not set(members)<=known:raise ValueError('Unknown/duplicate observed-unit members, including unmapped old local sampling IDs')
    if not isinstance(groups,list) or not groups or any(not isinstance(g,list) or not g or any(not isinstance(i,str) for i in g) for g in groups):raise ValueError('Explicit nonempty source partition required')
    flat=[i for g in groups for i in g]
    if len(flat)!=len(set(flat)) or set(flat)!=set(members):raise ValueError('Source groups must partition these exact members')
    return hypothesis


def fixed_arc_conditions(shape):
    keys=('length_psf','coverage_percent','elongation','tangent_median_deg','bend_psf','curve_line_gain')
    if shape.get('shape_status')!='measured' or not all(_finite(shape.get(k)) for k in keys):return None
    return shape['length_psf']>=1 and shape['elongation']>1 and shape['tangent_median_deg']<45 and shape['curve_line_gain']>0


def empirical_arc_condition(shape,profile,unit):
    if unit.get('role')=='observed_hypothesis':return dict(state='outside_calibration_domain',reason='Added observed proposals are not the native-unit empirical calibration universe',failed=[],missing=[])
    if not profile or profile.get('fit_status')!='fitted':return dict(state='unknown',reason='No fitted empirical candidate profile',failed=[],missing=[])
    values={**shape,'conditional_snr':unit.get('conditional_snr')};thresholds=profile['thresholds'];missing=[k for k in thresholds if not _finite(values.get(k))]
    if shape.get('shape_status')!='measured' or missing or fixed_arc_conditions(shape) is None:return dict(state='unknown',failed=[],missing=missing or ['same_path_curvature_or_direction'])
    failed=[k for k,t in thresholds.items() if (values[k]>t if k=='tangent_median_deg' else values[k]<t)]
    if fixed_arc_conditions(shape) is not True:failed.append('resolved_tangential_curvature_preconditions')
    if 'conditional_snr' in thresholds and not values['conditional_snr']>0:failed.append('positive_conditional_source')
    return dict(state='not_met' if failed else 'met',failed=failed,missing=[],values={k:values[k] for k in thresholds},thresholds=thresholds,
        scope='Same-route joint condition, object-label association only, not a per-region truth label or ABC grade.')


def support_overlap(scene,a,b):
    """Unknown aperture intersection is not evidence of independent support."""
    pairs={frozenset(p['members']):p.get('aperture_overlap') for p in scene.get('geometry_pairs',[])}
    direct=pairs.get(frozenset((a,b)))
    if direct is True:return 'known_overlap'
    if direct is False:return 'known_disjoint'
    units={u['id']:u for u in scene['units']}
    if a not in units or b not in units:return 'unknown'
    left=set(units[a]['input_members']);right=set(units[b]['input_members'])
    if left&right:return 'shared_parent_unresolved'
    cross=[pairs.get(frozenset((x,y))) for x in left for y in right]
    if any(v is True for v in cross):return 'known_overlap'
    return 'known_disjoint' if cross and all(v is False for v in cross) else 'unknown'


def evaluate_node(scene,hypothesis,node_id,profile=None):
    validate_hypothesis(scene,hypothesis)
    if node_id not in NODES:raise ValueError('Unknown scientific node')
    units={u['id']:u for u in scene['units']};chosen=[units[i] for i in hypothesis['members'] if i in units];details={};states={}
    details['support_dependencies']=[dict(members=[a,b],support_overlap=support_overlap(scene,a,b)) for a,b in combinations(hypothesis['members'],2)]
    default='unknown';node=NODES[node_id]
    if node_id=='N4.signal':
        threshold=profile.get('thresholds',{}).get('conditional_snr') if profile else None
        details['units']=[dict(id=u['id'],conditional_snr=u.get('conditional_snr'),surface_signal=u.get('surface_signal'),positive_conditional_mean=u.get('conditional_snr')>0 if _finite(u.get('conditional_snr')) else None,
            joint_arc_signal_boundary=threshold,component_met=u['conditional_snr']>=threshold if threshold is not None and _finite(u.get('conditional_snr')) else None,
            scope='This signal boundary belongs to the joint same-path arc condition; never a standalone source/lens truth detector.') for u in chosen]
        default='partial_measurement' if any(_finite(u.get('conditional_snr')) for u in chosen) else 'unknown'
    elif node_id in ('N4.arc','N4.ring'):
        details['units']=[dict(id=u['id'],**u['shape'],empirical_condition=empirical_arc_condition(u['shape'],profile,u)) for u in chosen]
        measured=[u for u in chosen if u['shape'].get('shape_status')=='measured'];default='partial_measurement' if measured else 'unknown'
        if node_id=='N4.arc':
            states.update(R13='conditional_morphology_support' if any(fixed_arc_conditions(u['shape']) is True for u in chosen) else default,
                R15='measured_direction' if measured else 'unknown')
            checks=[x['empirical_condition']['state'] for x in details['units']]
            states['R23']='experimental_condition_met' if 'met' in checks else 'unknown' if any(c in ('unknown','outside_calibration_domain') for c in checks) or not checks else 'experimental_not_met'
            states['R38']='requires_competitor_interpretation' if measured else 'unknown'
    elif node_id=='N4.geometry':
        groups=[]
        for ids in hypothesis['source_groups']:
            ready=all(i in units and units[i].get('role')!='T' for i in ids)
            shared=any(support_overlap(scene,a,b)!='known_disjoint' for a,b in combinations(ids,2)) if ready else True
            result=linear_lens_hypothesis([units[i]['centroid_relative_xy'] for i in ids],scene['psf_width_px']) if ready and len(ids)>=2 and not shared else dict(status='unknown',reason='one unit, unavailable representative, or potentially shared support')
            pairs=[]
            if ready:
                for a,b in combinations(ids,2):
                    x,y=units[a]['centroid_relative_xy'],units[b]['centroid_relative_xy'];r1,r2=math.hypot(*x),math.hypot(*y)
                    cosine=(x[0]*y[0]+x[1]*y[1])/(r1*r2) if r1*r2>0 else None
                    pairs.append(dict(members=[a,b],distance_psf=math.dist(x,y)/scene['psf_width_px'],azimuth_difference_deg=math.degrees(math.acos(max(-1.,min(1.,cosine)))) if cosine is not None else None,radius_ratio=max(r1,r2)/min(r1,r2) if min(r1,r2)>0 else None))
            groups.append(dict(members=ids,geometry=result,pair_descriptors=pairs,overlap_or_shared_parent_unresolved=shared))
        details['source_groups']=groups;default='partial_mathematical_comparison' if any(g['geometry']['status']=='measured' for g in groups) else 'unknown'
        details['different_sources_common_system_tested']=False
    elif node_id=='N4.colour':
        pair_map={frozenset(p['members']):p for p in scene['colour_pairs']};comparisons=[];attempts=0
        for ids in hypothesis['source_groups']:
            for a,b in combinations(ids,2):
                attempts+=1;p=pair_map.get(frozenset((a,b)));overlap=support_overlap(scene,a,b);shared=overlap!='known_disjoint'
                good=p is not None and not shared and p.get('state')=='measured_conditional_SED_residual' and not p.get('scale_near_search_boundary')
                delta=p['chi2_total']-2*p['nominal_dof'] if good else None;information=colour_information(p.get('colour_precision')) if good else None
                state='unknown' if not good else 'uninformative_colour' if not information else 'conditional_tension' if delta>0 else 'conditional_support' if delta<0 else 'no_preference'
                comparisons.append(dict(members=[a,b],claimed_source_group=ids,state=state,support_overlap=overlap,delta_AIC_common_minus_independent=delta,colour_information=information,precision=p.get('colour_precision') if p else None,
                    chi2=p.get('chi2_total') if p else None,nominal_dof=p.get('nominal_dof') if p else None,corresponding_source_parts_confirmed=False))
        details['pairs']=comparisons;default='conditional_measurement' if any(p['delta_AIC_common_minus_independent'] is not None for p in comparisons) else 'unknown'
        states['R32']='conditional_tension' if any(p['state']=='conditional_tension' for p in comparisons) else 'not_applicable' if not attempts else 'conditional_support' if comparisons and all(p['state']=='conditional_support' for p in comparisons) else 'unknown'
        states['R33']='missing_alternative_photometry_comparison';states['R31']='source_scope_checked'
    elif node_id=='N4.origin':
        comparisons=[]
        for u in chosen:
            losses=u.get('losses',{});names=('arc','line','ring','point','foreground')
            if not all(_finite(losses.get(k)) for k in names):continue
            gain=min(losses[k] for k in names[1:])-losses['arc'];comparisons.append(dict(id=u['id'],losses={k:losses[k] for k in names},local_arc_over_ordinary=gain,
                preferred='local_arc' if gain>0 else 'restricted_ordinary_model',whole_system_SIS_loss_diagnostic_only=losses.get('sis'),full_ordinary_origin_family_covered=False))
        details['units']=comparisons;default='partial_predictive_comparison' if comparisons else 'unknown'
        states.update(R34='original_morphology_check_incomplete',R40='alternative_foreground_shape_comparison_incomplete')
    else:
        default='evidence_interpretation_required';details['required_scientific_nodes']=list(NODES)[:-1]
        details['rating_policy']='No total-score profile imported. A complete scientific interpretation and end-to-end calibration remain required.'
    results={uid:dict(state=states.get(uid,default),parameter_source=profile.get('id') if profile and (node_id=='N4.arc' or uid=='R10') else 'named_mathematical_definition_or_pending',rule_complete=False) for uid in node['rules']}
    return dict(version=VERSION,node_id=node_id,hypothesis_id=hypothesis['id'],scope_members=hypothesis['members'],source_groups=hypothesis['source_groups'],results=results,details=details,
        observation_count=len(scene['observations']),local_observation_count=scene['local_observation_count'],untouched_observation_ids=[o['id'] for o in scene['observations'] if o['id'] not in hypothesis['members']],
        known_limits=scene['known_limits'],llm_task=TASKS[node_id],remaining_requirement=GAPS[node_id][0],next_measurement=GAPS[node_id][1],physical_image_count=None,common_lens_system_confirmed=False,final_ABC=None)


class NodeRuleSession:
    """Append-only proposals and node calls; no LLM or ABC decision embedded."""
    def __init__(self,scene,profile=None):
        from .measurement_cache import digest
        self.scene=deepcopy(scene);self.profile=deepcopy(profile);self.hypotheses={};self.events=[];self.facts_sha256=digest(scene);self.catalogue=catalogue()

    def register(self,hypothesis):
        validate_hypothesis(self.scene,hypothesis)
        if hypothesis['id'] in self.hypotheses:raise ValueError('Use a fresh hypothesis ID when changing a partition; old evidence is retained')
        self.hypotheses[hypothesis['id']]=deepcopy(hypothesis)
        return hypothesis['id']

    def call(self,request):
        if set(request)!={'node_id','hypothesis_id'} or request['hypothesis_id'] not in self.hypotheses:raise ValueError('Registered node request required')
        result=evaluate_node(self.scene,self.hypotheses[request['hypothesis_id']],request['node_id'],self.profile)
        self.events.append(dict(sequence=len(self.events)+1,facts_sha256=self.facts_sha256,request=deepcopy(request),result=deepcopy(result)))
        return result

    def input_for(self,node_id,hypothesis_id):
        evidence=self.call(dict(node_id=node_id,hypothesis_id=hypothesis_id));ids=NODES[node_id]['rules']
        cards={i:deepcopy(self.catalogue['rules'][i]) for i in ids};quantities={q:self.catalogue['quantities'][q] for c in cards.values() for q in c['quantity_ids']}
        parameters={k:deepcopy(self.profile[k]) for k in ('id','thresholds','status','scope') if self.profile and k in self.profile}
        return dict(node_id=node_id,scientific_question=NODES[node_id]['title'],rule_cards=cards,quantities=quantities,empirical_parameters=parameters,
            evidence=evidence,llm_task=TASKS[node_id],sources=deepcopy(SOURCES),permitted_response='Interpret cited conditions for this hypothesis; support/tension/unknown or a concrete follow-up. No pixel edits, facts changes, identity certification or final ABC in this first interface.')

    def comparison_context(self,left,right):
        if left==right or left not in self.hypotheses or right not in self.hypotheses:raise ValueError('Two registered alternatives required')
        ledger={uid:{e['request']['node_id']:e['result'] for e in self.events if e['request']['hypothesis_id']==uid} for uid in (left,right)}
        return deepcopy(dict(hypotheses=[self.hypotheses[left],self.hypotheses[right]],node_evidence=ledger,
            missing_node_answers={uid:[n for n in NODES if n!='N8.evidence' and n not in ledger[uid]] for uid in ledger},
            llm_question='逐套比较已测支持、条件张力、普通解释和未知；说明选择左/右/未决的理由和引用，或提出具体补测。不同源方案不自动获得共同透镜系统证明。',
            all_events_retained=len(self.events),final_ABC=None))
