"""Executable, member-scoped expert-visual ABC rules. No labels or API client."""
from dataclasses import asdict, dataclass
from itertools import combinations, product
import math

from .numeric_scene_contract import assert_blind

VERSION='operational_abc_20261030_v1'
RANK={'UNKNOWN':-1,'C':0,'B':1,'A':2}


@dataclass(frozen=True)
class ABCProfile:
    strong_coverage_deg: float=90.
    strong_length_psf: float=3.
    strong_width_psf: float=1.75
    strong_snr: float=7.
    signal_snr: float=4.
    basic_coverage_deg: float=10.
    basic_length_psf: float=1.5
    basic_axis_ratio: float=1.5
    basic_tangent_deg: float=35.
    strong_tangent_deg: float=25.
    local_tangential_min: float=.67
    raw_snr: float=3.
    raw_control_min: float=.5
    raw_positive_min: float=.5
    continuity_min: float=.7
    radius_ratio_max: float=3.
    multi_min_separation_deg: float=30.
    ring_coverage_deg: float=180.
    compact_snr: float=12.

    def __post_init__(self):
        for name,value in asdict(self).items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid profile parameter: '+name)
        if self.strong_coverage_deg>360 or self.ring_coverage_deg>360:
            raise ValueError('Angular coverage exceeds a circle')
        for name in ('raw_control_min','raw_positive_min','continuity_min','local_tangential_min'):
            if getattr(self,name)>1:raise ValueError('Invalid fraction: '+name)


def profile_grid():
    # Frozen finite rules, not a learned classifier or an object-specific score.
    return [ABCProfile(strong_coverage_deg=c,strong_length_psf=l,strong_width_psf=w,strong_snr=s,
                       raw_control_min=q,raw_snr=v)
            for c,l,w,s,q,v in product((30.,60.,90.),(2.,3.),(1.5,2.5),(7.,12.),(.25,.5),(1.5,3.))]


def _ge(value,threshold):return value is not None and value>=threshold
def _le(value,threshold):return value is not None and value<=threshold
def _angle(a,b):return abs((a-b+180)%360-180)


def _conditions(region,p):
    checks=[]
    def check(rule,quantity,value,op,threshold):
        passed=(_ge(value,threshold) if op=='>=' else _le(value,threshold))
        checks.append(dict(rule=rule,member=region['id'],quantity=quantity,value=value,
            operator=op,threshold=threshold,state='unknown' if value is None else 'pass' if passed else 'fail'))
        return passed
    # Every predicate is evaluated, including failed/unknown prerequisites.
    signal=check('R10','integrated_snr',region.get('integrated_snr'),'>=',p.signal_snr)
    positive=check('R10','residual_positive_fraction',region.get('residual_positive_fraction'),'>=',.5)
    coverage=check('R15','occupied_deg',region.get('occupied_deg'),'>=',p.basic_coverage_deg)
    length=check('R15','length_psf',region.get('length_psf'),'>=',p.basic_length_psf)
    elong=check('R15','axis_ratio',region.get('axis_ratio'),'>=',p.basic_axis_ratio)
    tangent=check('R15','tangent_misalignment_deg',region.get('tangent_misalignment_deg'),'<=',p.basic_tangent_deg)
    local=check('R13','local_tangential_fraction',region.get('local_tangential_fraction'),'>=',p.local_tangential_min)
    local_count=check('R13','local_shape_count',region.get('local_shape_count'),'>=',2)
    radial=check('R13','radial_fractional_width',region.get('radial_fractional_width'),'<=',.5)
    width=check('R23','width_psf',region.get('width_psf'),'<=',p.strong_width_psf)
    visible_snr=check('R34','raw_contrast_snr',region.get('raw_contrast_snr'),'>=',p.raw_snr)
    control=check('R34','control_coverage',region.get('control_coverage'),'>=',p.raw_control_min)
    raw_positive=check('R34','raw_positive_fraction',region.get('raw_positive_fraction'),'>=',p.raw_positive_min)
    strong_signal=check('R23','integrated_snr',region.get('integrated_snr'),'>=',p.strong_snr)
    strong_coverage=check('R23','occupied_deg',region.get('occupied_deg'),'>=',p.strong_coverage_deg)
    strong_length=check('R23','length_psf',region.get('length_psf'),'>=',p.strong_length_psf)
    continuous=check('R23','coverage_fraction',region.get('coverage_fraction'),'>=',p.continuity_min)
    strong_axis=check('R23','axis_ratio',region.get('axis_ratio'),'>=',3.)
    strong_tangent=check('R23','tangent_misalignment_deg',region.get('tangent_misalignment_deg'),'<=',p.strong_tangent_deg)
    ring_coverage=check('R12/R27','occupied_deg',region.get('occupied_deg'),'>=',p.ring_coverage_deg)
    compact_signal=check('R19/R20','integrated_snr',region.get('integrated_snr'),'>=',p.compact_snr)
    compact_width=check('R19/R20','width_psf',region.get('width_psf'),'<=',1.5)
    compact_length=check('R19/R20','length_psf',region.get('length_psf'),'<=',2.5)
    compact_axis=check('R19/R20','axis_ratio',region.get('axis_ratio'),'<=',2.)
    disc=(_ge(region.get('core_overlap_fraction'),.25) and _ge(region.get('radial_fractional_width'),.55)
          and _le(region.get('local_tangential_fraction'),.34))
    admitted=region['role'] in ('B','W') and region.get('measurement_status')=='measured'
    weak=admitted and signal and positive and coverage and length and not disc and ((elong and tangent) or (local and local_count and radial))
    visible=visible_snr and control and raw_positive
    strong=weak and visible and strong_signal and strong_coverage and strong_length and width and continuous and ((local and local_count and radial) or (strong_axis and strong_tangent))
    ring=(admitted and signal and positive and visible and strong_signal and width and radial and
          local and local_count and continuous and ring_coverage)
    compact=admitted and signal and positive and visible and compact_signal and compact_width and compact_length and compact_axis
    return dict(weak=weak,strong=strong,ring=ring,compact=compact,visible=visible,
                strong_signal=strong_signal,disc_risk=disc,checks=checks)


def _hypotheses(regions,psf,proposals,max_hypotheses):
    by={r['id']:r for r in regions};eligible=[r for r in regions if r['role'] in ('B','W') and r.get('measurement_status')=='measured']
    result=[dict(kind='arc_or_partial_ring',members=[r['id']]) for r in eligible]
    def add(kind,ids):
        candidate=dict(kind=kind,members=sorted(ids))
        if candidate not in result and len(result)<max_hypotheses:result.append(candidate)
    # Optional numeric proposals use the same measured members and rules.
    for proposal in proposals:
        if set(proposal)!={'kind','members'} or proposal['kind'] not in {'arc_or_partial_ring','multiple_arcs','compact_quad'}:
            raise ValueError('Invalid hypothesis proposal')
        ids=proposal['members']
        if not isinstance(ids,list) or not 1<=len(ids)<=4 or len(set(ids))!=len(ids) or not set(ids)<=set(by):raise ValueError('Unknown/repeated proposal members')
        if any(by[i]['role']=='T' for i in ids):raise ValueError('T joint shape cannot be a lens-image proposal')
        if proposal['kind']=='arc_or_partial_ring' and len(ids)!=1:raise ValueError('An arc description must have one measured structure')
        if proposal['kind']=='multiple_arcs' and len(ids) not in (2,3):raise ValueError('Multiple arcs need 2 or 3 members')
        if proposal['kind']=='compact_quad' and len(ids)!=4:raise ValueError('Quad requires 4 members')
        add(proposal['kind'],ids)
    # Ranking only bounds combination expansion; all observations/singles remain.
    candidates=sorted(eligible,key=lambda r:(-(r.get('integrated_snr') or 0),r['id']))[:16]
    def candidate_groups(count,kind):
        for group in combinations(candidates,count):
            radii=[r.get('radius_px') for r in group]
            if any(x is None or x<=0 for x in radii) or max(radii)/min(radii)>3:continue
            positions=[r['centroid_relative_xy'] for r in group]
            if any(math.dist(a,b)<psf for a,b in combinations(positions,2)):continue
            yield kind,[r['id'] for r in group]
    # Round-robin preserves an opportunity for each route under one budget.
    # Enumerating every pair/triple first could otherwise eliminate all quads.
    pending=[iter(candidate_groups(count,kind)) for count,kind in ((2,'multiple_arcs'),(3,'multiple_arcs'),(4,'compact_quad'))]
    while pending and len(result)<max_hypotheses:
        live=[]
        for iterator in pending:
            value=next(iterator,None)
            if value is not None:
                add(*value);live.append(iterator)
            if len(result)>=max_hypotheses:break
        pending=live
    return result


def analyse_scene(source,profile=None,*,proposals=(),max_hypotheses=256):
    """Rule-agent inference: numerical observations in, ABC and rule trace out."""
    assert_blind(source)
    def reject_targets(value):
        if isinstance(value,dict):
            if set(value)&{'catalogue_grade','reference','expert_score','legacy_grade','metadata_rule_grade','catalogue_empirical_rule_grade','predicted_grade'}:
                raise ValueError('Expert targets/previous grades cannot enter inference')
            for child in value.values():reject_targets(child)
        elif isinstance(value,list):
            for child in value:reject_targets(child)
    reject_targets(source)
    if source.get('schema')!='frozen_abc_facts_v1':raise ValueError('Unsupported ABC measurement schema')
    p=profile or ABCProfile();regions=source['regions'];psf=source['psf_fwhm_px']
    if not _ge(psf,1e-6):raise ValueError('Positive PSF required')
    if len({r['id'] for r in regions})!=len(regions):raise ValueError('Duplicate region')
    if any(r['role'] not in ('B','W','T') for r in regions):raise ValueError('Unknown observation role')
    nonnegative=('radius_px','occupied_deg','span_deg','longest_run_deg','length_psf','width_psf',
        'radial_fractional_width','axis_ratio','tangent_misalignment_deg','local_shape_count','pixel_count')
    fractions=('residual_positive_fraction','coverage_fraction','local_tangential_fraction','raw_positive_fraction','control_coverage','core_overlap_fraction')
    for region in regions:
        for key in nonnegative+fractions:
            value=region.get(key)
            if value is None:continue
            if isinstance(value,bool) or not isinstance(value,(int,float)) or value<0 or (key in fractions and value>1):raise ValueError('Invalid measurement domain: '+key)
            if key in ('occupied_deg','span_deg','longest_run_deg') and value>360:raise ValueError('Invalid angular extent')
        if region.get('axis_ratio') is not None and region['axis_ratio']<1:raise ValueError('Axis ratio must be >=1')
        if not isinstance(region.get('centroid_relative_xy'),list) or len(region['centroid_relative_xy'])!=2:raise ValueError('Native centroid required')
        if not isinstance(region.get('position_angle_deg'),(int,float)) or not 0<=region['position_angle_deg']<360:raise ValueError('Invalid position angle')
    if type(max_hypotheses) is not int or max_hypotheses<max(1,len(regions)):raise ValueError('Hypothesis budget must retain singles')
    by={r['id']:r for r in regions};conditions={r['id']:_conditions(r,p) for r in regions if r['role']!='T'}
    proposals=list(proposals)
    if len(proposals)>32:raise ValueError('At most 32 optional proposals')
    for proposal in proposals:
        if isinstance(proposal,dict) and proposal.get('kind') in ('multiple_arcs','compact_quad'):
            for member in proposal.get('members',[]):
                if member in by and not _ge(by[member].get('radius_px'),1e-12):raise ValueError('Multiple-member radius must be positive')
    hypotheses=_hypotheses(regions,psf,proposals,max_hypotheses)
    evaluated=[]
    for index,h in enumerate(hypotheses,1):
        ids=h['members'];members=[by[i] for i in ids];cc=[conditions[i] for i in ids]
        checks=[c for entry in cc for c in entry['checks']];opposition=[]
        unknowns=['source_colour_not_available','physical_image_and_source_identity_unconfirmed']
        if any(r.get('raw_contrast_snr') is None or r.get('control_coverage') is None for r in members):unknowns.append('raw_visibility_unavailable')
        if any(c['disc_risk'] for c in cc):opposition.append('foreground_disc_like_observed_shape')
        scoped_conflict=any(c.get('applicable') is True and c.get('status')=='conflict' and len(c.get('members',[]))>=2 and set(c['members'])<=set(ids) for c in source.get('colour_relations',[]))
        if scoped_conflict:opposition.append('reliable_colour_conflict_in_this_same_source_hypothesis')
        basic=False;strong=False;support=[]
        if h['kind']=='arc_or_partial_ring':
            basic=cc[0]['weak'] or cc[0]['ring'];strong=cc[0]['strong'] or cc[0]['ring']
            if basic:support.append('R13/R15：存在可测的延展、切向形态')
            if strong:support.append('R23/R34/R36：覆盖、长度、厚度与同成员原图佐证达到当前A级条件')
            if cc[0]['ring']:support.append('R12/R27：部分环形态成立；未声称物理闭合')
        else:
            angles=sorted(r['position_angle_deg'] for r in members)
            separations=[_angle(a,b) for a,b in combinations(angles,2)]
            radii=[r['radius_px'] for r in members];ratio=max(radii)/min(radii)
            coverage=sum(r.get('occupied_deg') or 0 for r in members)
            distinct=all(math.dist(a['centroid_relative_xy'],b['centroid_relative_xy'])>=psf for a,b in combinations(members,2))
            def joint(rule,quantity,value,op,threshold):
                passed=_ge(value,threshold) if op=='>=' else _le(value,threshold)
                checks.append(dict(rule=rule,member=','.join(ids),quantity=quantity,value=value,operator=op,threshold=threshold,state='pass' if passed else 'fail'))
                return passed
            distance_psf=min(math.dist(a['centroid_relative_xy'],b['centroid_relative_xy'])/psf for a,b in combinations(members,2))
            joint('R22','minimum_centroid_distance_psf',distance_psf,'>=',1.)
            if h['kind']=='multiple_arcs':
                joint('R22','radius_ratio',ratio,'<=',p.radius_ratio_max)
                joint('R22/R25/R26','member_coverage_sum_deg',coverage,'>=',p.strong_coverage_deg)
                joint('R25/R26','member_angular_separation_deg',max(separations) if len(ids)==2 else min(separations),'>=',100. if len(ids)==2 else p.multi_min_separation_deg)
                basic=all(c['weak'] for c in cc) and distinct and ratio<=p.radius_ratio_max
                layout=(len(ids)==2 and max(separations)>=100.) or (len(ids)==3 and min(separations)>=p.multi_min_separation_deg)
                strong=basic and layout and coverage>=p.strong_coverage_deg and all(c['visible'] and c['strong_signal'] for c in cc)
                if basic:support.append('R15/R22：同一候选组合内有多段可测切向形态')
                if strong:support.append('R25/R26/R36：对置或分布布局成立，成员分别在原图可见')
            else:
                gaps=[(angles[(i+1)%4]-angles[i])%360 for i in range(4)]
                joint('R19/R20','radius_ratio',ratio,'<=',2.)
                joint('R19/R20','minimum_angular_gap_deg',min(gaps),'>=',30.)
                joint('R19/R20','maximum_angular_gap_deg',max(gaps),'<=',150.)
                joint('R19/R20','compact_member_count',sum(c['compact'] for c in cc),'>=',4)
                basic=all(c['compact'] for c in cc) and distinct and min(gaps)>=30. and max(gaps)<=150. and ratio<=2.
                strong=basic
                if basic:support.append('R19/R20：四个分离、原图可见的紧致成员具有分布式布局')
        if scoped_conflict:strong=False
        grade='A' if strong else 'B' if basic else 'C'
        evaluated.append(dict(id=f'H{index:03d}',**h,grade=grade,checks=checks,support=support,opposition=opposition,unknowns=unknowns,
            route_results=dict(basic_arc_members=all(c['weak'] for c in cc),same_members_raw_visible=all(c['visible'] for c in cc),
                single_strong_arc=len(cc)==1 and cc[0]['strong'],partial_ring=len(cc)==1 and cc[0]['ring'],
                supported_basic_route=bool(basic),supported_A_route=bool(strong)),physical_identity_confirmed=False))
    usable=any(r.get('measurement_status')=='measured' for r in regions)
    selected=max(evaluated,key=lambda h:(RANK[h['grade']],-len(h['members']),-int(h['id'][1:])),default=None)
    grade=selected['grade'] if selected else 'C' if usable else 'UNKNOWN'
    return dict(rule_version=VERSION,profile=asdict(p),scene_id=source['scene_id'],grade=grade,
        selected_hypothesis_id=selected['id'] if selected else None,hypotheses=evaluated,
        observations=[dict(id=r['id'],role=r['role'],pixel_count=r['pixel_count'],measurement_status=r['measurement_status']) for r in regions],
        local_observation_count=source.get('local_observation_count',0),
        known_limits=list(source.get('known_limits',[])),stop_reason='candidate_budget_reached' if len(evaluated)>=max_hypotheses else 'bounded_candidate_rules_complete',
        hypothesis_budget=max_hypotheses,combination_expansion_top_members=16,
        LLM_calls=0,grade_meaning='expert_visual_confidence_candidate',
        summary_cn=('有较强、成套的透镜状形态与同成员原图佐证。' if grade=='A' else '有透镜状形态，但未达到当前A级条件。' if grade=='B' else '当前保留观测未形成足够的透镜状支持。' if grade=='C' else '没有可用于本规则的有效测量。'))


def rule_rows(p):
    return [
        dict(id='R10',name='成员信号',condition=f'该成员残差名义SNR≥{p.signal_snr}，残差正像素比例≥0.5。',effect='信号前提；不单独给等级'),
        dict(id='R13/R15',name='B级基础弧形',condition=f'B/W候选占据角≥{p.basic_coverage_deg}°、投影弧向长度≥{p.basic_length_psf}×PSF；轴比≥{p.basic_axis_ratio}且切向错位≤{p.basic_tangent_deg}°，或至少2扇区的切向比例≥{p.local_tangential_min}且径向相对宽≤0.5；信号合格且不满足盘风险三条件。',effect='满足提供B基础'),
        dict(id='R23',name='A级单弧形态',condition=f'在基础弧上，占据角≥{p.strong_coverage_deg}°、投影弧向长度≥{p.strong_length_psf}×PSF、径向厚度≤{p.strong_width_psf}×PSF、名义SNR≥{p.strong_snr}、占据/包围跨度≥{p.continuity_min}；局部切向合格或轴比≥3且全局切向错位≤{p.strong_tangent_deg}°。',effect='再满足R34同成员可见性，可A'),
        dict(id='R12/R27',name='A级部分环形态',condition=f'占据角≥{p.ring_coverage_deg}°、径向相对宽≤0.5，至少2合格扇区、局部切向比例≥{p.local_tangential_min}、占据/跨度≥{p.continuity_min}；厚度、强信号和原图可见性同A级要求。',effect='可A；不要求或声称闭合'),
        dict(id='R22/R25/R26',name='A级多弧布局',condition=f'2或3成员分别满足基础弧、强信号和原图可见性；成员分离至少1×PSF；半径比≤{p.radius_ratio_max}；成员占据角之和≥{p.strong_coverage_deg}°；双成员方位差≥100°，或三成员任意两方位差≥{p.multi_min_separation_deg}°。',effect='可A；是候选分组，不确认同源'),
        dict(id='R19/R20',name='A级紧致四成员',condition=f'4成员各名义SNR≥{p.compact_snr}且原图可见；宽≤1.5×PSF、投影弧向长度≤2.5×PSF、轴比≤2；两两分离≥1×PSF、半径比≤2、相邻方位间隙30—150°。',effect='可A；其他邻源不改变这4成员的条件'),
        dict(id='R34/R36',name='同成员原图佐证',condition=f'同成员原图径向控制对比名义SNR≥{p.raw_snr}、控制覆盖≥{p.raw_control_min}、正对比像素比例≥{p.raw_positive_min}。',effect='本版A级必需；缺测保留B形态支持'),
        dict(id='R14',name='盘状风险',condition='同成员核区重叠≥0.25、径向相对宽≥0.55且局部切向比例≤0.34同时成立。',effect='该成员不能作为本版弧形支持'),
        dict(id='R28—R32',name='可靠同源颜色冲突',condition='颜色测量适用且明确冲突的成员对，均属于当前同源解释。当前冻结缓存尚无适用源颜色，实际为未知。',effect='仅该同源组合不能A；不压低其他单弧方案'),
        dict(id='R39/R43',name='统一ABC',condition='按每套完整候选分别评估：任一A级路线及其必要佐证成立→A；否则基础弧/布局成立→B；有效观测但以上均未成立→C；无有效测量→UNKNOWN。',effect='不依赖旧首次命中顺序；标签不参与运行'),
    ]


class AutomaticABCWorkflow:
    """Automatic program agent using a read-only source and a frozen rule profile."""
    def __init__(self,source,profile=None):
        self.source=source;self.profile=profile or ABCProfile()

    def run(self,order,*,proposals=()):
        facts,_private=self.source.load(order)
        result=analyse_scene(facts,self.profile,proposals=proposals)
        result['events']=[dict(stage='measure_frozen_regions',tool='whole_region_geometry_and_raw_visibility',
            regions=len(facts['regions']),new_foreground_fits=0),
            dict(stage='evaluate_candidate_systems',candidates=len(result['hypotheses']),rule_version=VERSION),
            dict(stage='publish_ABC',result=result['grade'],selected=result['selected_hypothesis_id'])]
        result['measurements']=facts
        return result
