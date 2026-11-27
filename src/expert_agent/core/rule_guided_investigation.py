"""Original investigation loop with explicit science cards and optional queries."""
from copy import deepcopy
import json
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from .unified_scientific_adapter import UnifiedScienceAdapter
from .scientific_decision_handbook import decision_handbook,bind_handbook
from .grouped_science_investigation import check_query
from .numeric_scene_contract import assert_blind
from ..vision.candidate_science_features import aggregate_photometry,colour_features

VERSION='rule_guided_investigation_20261103_v1'


def _request_key(q):
    return json.dumps(dict(tool=q['tool'],arguments=q['arguments'],members=sorted(q['target_members'])),sort_keys=True)


class RuleGuidedAdapter(UnifiedScienceAdapter):
    def __init__(self,context,**kwargs):
        self.require_image_reviews=kwargs.pop('require_image_reviews',False)
        kwargs.pop('scheduled_question',None)
        super().__init__(context,scheduled_question=None,**kwargs)
        self.prompt+='\n必须实际使用scientific_handbook中的科学判断卡。先判断已有证据支持什么、与什么矛盾，再比较方案；不是把可用性检查当全部科学判断。followup_options仅为可执行选项，不是每例必须补测。若现有证据已足以比较，可以finish；若知识/评级边界未校准，不反复补同一像素。可以按D02/D03/D13提出新拼法，程序将重新测量。调查阶段不写ABC，结束后另由同一对象流程的综合评级步骤读取本次调查结果。'

    def build_packet(self,source,sid,registry):
        packet=super().build_packet(source,sid,registry)
        # Legacy geometry marks a drawn segment as "not detected signal";
        # that is NOT a negative path measurement. Preserve archived records,
        # but expose the correct tri-state semantics to this runtime.
        def geometry_status(value):
            if isinstance(value,dict):
                if 'connection_is_detected_signal' in value:
                    value['connection_is_detected_signal']=None
                    value['connection_signal_status']='not_measured_by_endpoint_geometry'
                for child in list(value.values()):geometry_status(child)
            elif isinstance(value,list):
                for child in value:geometry_status(child)
        for f in packet['facts'].values():
            geometry_status(f['values'])
            if f['category']=='ordinary':
                f['values']['spiral_test']='projected_geometry_and_phase_measured_only_not_identity_test'
                f['values']['geometric_fit_comparison_is_model_selection']=False
                f['values']['candidate_foreground_colour_context']=self.source_colour_context(f['scope_members'])
        assert_blind(packet);return packet

    def source_colour_context(self,atoms):
        photo=aggregate_photometry(self.atomic,{'G':atoms}) if self.atomic.get('bands') else dict(region_ids=['G'],bands={})
        source=colour_features(photo,'G');bands=photo['bands'];foreground=[];contrast=[]
        vis=bands.get('VIS',{}).get('foreground_aperture_flux',[None])[0]
        for i,name in enumerate(('NIR_Y','NIR_J','NIR_H')):
            other=bands.get(name,{}).get('foreground_aperture_flux',[None])[0]
            value=float(-2.5*np.log10(vis/other)) if vis is not None and other is not None and vis>0 and other>0 else None
            foreground.append(value);src=source['magnitudes'][i]
            contrast.append(src-value if src is not None and value is not None else None)
        return dict(source_colour=source,foreground_model_colour_magnitudes=foreground,
            source_minus_foreground_colour_mag=contrast,foreground_colour_nominal_errors=None,
            different_physical_object_confirmed=False,
            scope='Exact current aperture under fixed foreground controls; model colour uncertainty uncalibrated. Different colours are a clue, not proof against intrinsic blue rings or proof of lensing.')

    def followups(self,packet,tools,replies):
        offered=[];seen={_request_key(r['request']) for r in replies.values()};done=set()
        for h in packet['scenarios']:
            for image in h['images']:
                atoms=image['atoms'];group=tuple(sorted(atoms))
                if group in done:continue
                done.add(group)
                mask=np.logical_or.reduce([self.context['masks'][a] for a in atoms]);labels,n=ndimage.label(mask,np.ones((3,3)))
                if n>1 and 'measure_path' in tools:
                    pairs=[]
                    for i in range(1,n+1):
                        aa=np.argwhere(labels==i)[:,::-1]
                        for j in range(1,i):
                            bb=np.argwhere(labels==j)[:,::-1];distance,index=cKDTree(bb).query(aa);k=int(np.argmin(distance))
                            pairs.append((float(distance[k]),aa[k],bb[index[k]]))
                    _,a,b=min(pairs,key=lambda x:x[0]);points=[a-self.context['center'],b-self.context['center']]
                    q=dict(id='QOption'+str(len(offered)+1),tool='measure_path',arguments=dict(vertices=[dict(x=float(p[0]),y=float(p[1])) for p in points]),
                           question='这两段之间的具体请求路径是否测到延展响应？',hypothesis_id=h['id'],target_members=sorted(atoms),
                           discriminates='正响应仅支持这条局部路径；无响应限制连续发光，不自动否定同一分段像。')
                    self._offer(q,packet,tools,seen,offered,'D03',
                                '支持该具体连接路径，但不证明整弧连续或同源。','不计间隙为已观测长度；比较分段像或拆分解释。')
                if 'local_profile' in tools:
                    samples=self.additional(atoms)['profiles']['samples']
                    for sample in samples:
                        q=dict(id='QOption'+str(len(offered)+1),tool='local_profile',
                               arguments=dict(relative_xy=sample['relative_xy'],direction_xy=sample['normal_direction_xy']),
                               question='该实际位置原图与残差的峰、宽度及噪声扰动稳定性是否支持所用形态？',
                               hypothesis_id=h['id'],target_members=sorted(atoms),
                               discriminates='核查组分位数未展示的逐点原生剖面和噪声稳定性；差异只作用于依赖该位置的形态。')
                        if self._offer(q,packet,tools,seen,offered,'D11',
                                       '该点形态得到局部可靠性支持；不外推整个候选像。','定位原图混光或分辨率依赖；不自动改成B或否定整例。'):break
                if len(offered)>=8:return offered[:8]
        return offered

    @staticmethod
    def _offer(q,packet,tools,seen,offered,card,positive,negative):
        key=_request_key(q)
        if key in seen:return False
        try:check_query(q,packet,tools)
        except ValueError:return False
        seen.add(key);offered.append(dict(card_id=card,request=q,if_signal_present=positive,
                                         if_signal_absent_or_unresolved=negative,
                                         optional=True,independent_evidence_added=0))
        return True

    def public_payload(self,packet,stage,registry,tools,replies,prior_claims):
        payload=super().public_payload(packet,stage,registry,tools,replies,prior_claims)
        payload['scientific_handbook']=decision_handbook()
        payload['question_card_bindings']=bind_handbook(packet)
        atomic={}
        for atom in self.context['masks']:
            g=self.group([atom]);shape=g['shape']
            atomic[atom]=dict(relative_xy=g['footprint']['centroid_relative_xy'],
                              nominal_snr=g['signal']['nominal_residual_snr'],
                              angular_projection_deg=shape['angular_projection_deg'],
                              radial_width_psf=shape['radial_90_10_width_psf'],
                              tangent_median_deg=shape['local_tangent_angle_median_deg'],
                              pixels=g['footprint']['pixels'],physical_identity_established=False)
        payload['atomic_observations']=atomic
        payload['followup_options']=self.followups(packet,tools,replies)
        payload['query_policy']=dict(mandatory_every_case=False,same_request='reuse_cache',
            required_reason='具体疑问、作用成员、结果可能改变哪项判断；不得用知识边界缺口触发无意义重测。',
            options_are_not_exhaustive=True,unshown_candidates_retained=True)
        if self.require_image_reviews:
            images={i['id']:i for h in packet['scenarios'] for i in h['measured_images']}
            payload['independent_image_candidates']=[dict(image_id=gid,members=i['atoms'],
                fact_ids=[gid+':'+c for c in ('signal','shape','reliability','ordinary')]) for gid,i in images.items()]
            payload['output_contract']['image_reviews']=[dict(image_id='actual image ID',
                morphology='tangential_arc|segmented_ring|compact_or_unresolved|round_core_envelope|radial|undetermined',
                lensing_support='strong|moderate|weak|undetermined',fact_ids=['this image actual signal and shape fact IDs'],
                reason='单独评该幅像的延展、弯曲、横宽、信号和可靠性；不要因在几个方案重复出现就默认主弧')]
            payload['output_requirements']+=' 每幅独特候选像恰好一条image_reviews，至少引用本幅signal和shape实际事实。先逐幅判断，再比较组合。出现在更多方案里不是更像透镜；角投影不等于弧长，不按大角覆盖或高SNR自动选主像。联合方案中的某幅也能独立承担主要路线。'
            payload['response_schema']['required']=list(payload['output_contract'])
        assert_blind(payload);return payload

    def validate_assessment(self,o,packet,replies,tools,prior_claims=()):
        if not self.require_image_reviews:return super().validate_assessment(o,packet,replies,tools,prior_claims)
        images={i['id']:i for h in packet['scenarios'] for i in h['measured_images']}
        reviews=o.get('image_reviews')
        if not isinstance(reviews,list) or len(reviews)!=len(images) or {r.get('image_id') for r in reviews}!=set(images):
            raise ValueError('Every actual image candidate needs an independent image review before comparing combinations')
        for r in reviews:
            if set(r)!={'image_id','morphology','lensing_support','fact_ids','reason'}:raise ValueError('Independent image review fields required')
            gid=r['image_id'];required={gid+':signal',gid+':shape'}
            allowed={gid+':'+c for c in ('signal','shape','reliability','ordinary')}
            if not required<=set(r['fact_ids']) or not set(r['fact_ids'])<=allowed or not r['reason']:raise ValueError('Image review must cite this actual image signal and shape')
            if r['morphology'] not in ('tangential_arc','segmented_ring','compact_or_unresolved','round_core_envelope','radial','undetermined') or r['lensing_support'] not in ('strong','moderate','weak','undetermined'):
                raise ValueError('Known qualitative morphology and support required, not a physical certification')
        o.pop('image_reviews')
        try:return super().validate_assessment(o,packet,replies,tools,prior_claims)
        finally:o['image_reviews']=reviews
