"""B workflow science integration. Suggestions are not injected human answers."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from expert_agent.autonomous_visual.tools import spec,ToolRegistry
from expert_agent.autonomous_visual.algorithms import file_sha
from .attachment_active.tools import ActiveTools
from .pipeline.tools import TEXT,IDS
from .multiband import ColourContext,render_rgb


def scene_relation(rows,psf):
    shared=set()
    for i,a in enumerate(rows):
        for b in rows[i+1:]:shared|=set(a['members'])&set(b['members'])
    radii=[r['fit']['radius_px'] for r in rows]
    return dict(systems=[r['system_id'] for r in rows],shared_members=sorted(shared),
        radial_scale_separation_psf=float((max(radii)-min(radii))/psf),
        interpretation='Same foreground with separate background-source hypotheses; compare multi-source and one-source alternatives.',
        source_planes_confirmed=False,physical_confirmation=False,
        limitation='Two fitted radii do not establish distinct source redshifts; foreground wings, radial images and morphology can mimic scales.')


class ScienceTools(ActiveTools):
    # User-approved temporary policy; upstream validation and revisits remain.
    review_enabled=False
    def __init__(self,state,bundle,lane,raw_path=None,foreground_method='traditional',fresh_foreground=False):
        super().__init__(state,bundle,lane)
        self.colour=ColourContext(raw_path,state.directory/'colour') if raw_path else None
        if self.colour:
            self.colour.foreground_galaxy=bundle.get('foreground_geometry')
            # Source mask is strictly from this fresh/hash-bound pixel archive.
            private=bundle.get('private_cache',{})
            if private.get('arrays_path'):
                if file_sha(private['arrays_path'])!=private['arrays_sha256']:raise ValueError('Fresh pixel archive changed')
                with np.load(private['arrays_path'],allow_pickle=False) as z:
                    if 'source_mask' in z.files:state.arrays['source_mask']=z['source_mask'].astype(bool)
        self.foreground_method=foreground_method;self.fresh_foreground=fresh_foreground
        self.foreground_quality=bundle.get('foreground_quality')
        self.input_bundle_sha256=file_sha(Path(bundle['bundle_file'])) if bundle.get('bundle_file') else None
        self.rgb_version=None;self.scene_rows=[];self.colour_receipts={}

    def definitions(self,node):
        ds=super().definitions(node)
        if self.colour:
            ds.append(spec('measure_colour','按当前S精确支持复用已配准多波段/PSF与前景敏感性颜色工具，未知不是不一致。完整测量保存磁盘。',{'structures':IDS,'reason':TEXT}))
        if node in ('system','review'):
            ds.append(spec('explain_scene','记录同一前景下2至3个分别成源H的场景解释；可检验双尺度，不把两个源合成同一H。',
                {'systems':{'type':'array','items':TEXT,'minItems':2,'maxItems':3,'uniqueItems':True},'reason':TEXT}))
        return ds

    def prompt(self,node):
        return super().prompt(node)+'''\n科学整链协议：RGB来自真正H/J/VIS波段（R/G/B），S彩色轮廓不代表天文颜色；原生PSF不同，定量比较用measure_colour。缺颜色/低SNR不作反证。比较必要成员时优先调用颜色一次，不重复同一版本同一组。
visual先核对原图连续前景与残差候选：peak_investigation_hints仅定位可能混合的S；遇到紧致峰连着弧/附着支架，要选择其他可信S作references调用investigate_arc并比较Q，或写明不调查的具体原因。不要只用target自身小块拟合。未确定污染可分开保留，不必自动维持混合。
system先比较整个前景周围构型，再考虑删成员；优先级只是待查顺序不是正确率。distributed_quad不依赖同圆；局部弱像可保留为不确定工作假设，不要求红移才保留。若近/远弧分别有切向支持，尝试分别提出两个H并explain_scene；不是硬要求等半径，也不能因两圈外观就确认双源平面。中央连续大亮斑与前景重合要对照原图并测foreground，不能按编号或位置直接删除。
最终H会由程序对当前像素自动测量并调用已有ExpertWorkflow评级；模型不投ABC票。允许多个方案，但系统收尾必须逐项说清为何保留/拒绝/暂缓，不能用物理未确认代替形态方案比较。'''

    def _hints(self):
        hints=[];psf=self._psf();a=self.s.arrays
        for sid in sorted(self.s.active):
            m=self.s.masks[sid]
            if m.sum()<2*psf**2:continue
            smooth=ndi.gaussian_filter(np.nan_to_num(a['residual']),max(.5,psf/3))
            y,x=np.unravel_index(np.where(m,smooth,-np.inf).argmax(),m.shape)
            if np.hypot(x-self.s.center[0],y-self.s.center[1])<1.5*psf:continue
            hints.append(dict(target=sid,point=[int(x),int(y)],pixels=int(m.sum()),
                query='Inspect compact peak and attached support; other trusted S may constrain arc. Not confirmed contamination.'))
        return sorted(hints,key=lambda h:-h['pixels'])[:3]

    def packet(self,node):
        p=super().packet(node)
        if node=='visual':p['text']['peak_investigation_hints']=self._hints()
        if self.colour:
            if self.rgb_version!=self.s.version:
                ys,xs=np.where(np.logical_or.reduce([self.s.masks[k] for k in self.s.active])) if self.s.active else (np.array([150]),np.array([150]))
                bounds=[max(0,int(xs.min())-12),max(0,int(ys.min())-12),min(300,int(xs.max())+13),min(300,int(ys.max())+13)]
                self.rgb=render_rgb(self.colour.bands,self.directory/f'RGB_V{self.s.version:04d}.png',bounds,4)
                self.rgb_eid=self.s.evidence('multiband_RGB',dict(view=self.rgb,bands=self.colour.audit['bands'],
                    meaning='Native band colours; not segmentation display colours or calibrated colour relations')) if self.rgb else None
                self.rgb_version=self.s.version
            p['text']['multiband']=dict(status=self.colour.audit['status'],bands=self.colour.audit['bands'],quantitative_tool='measure_colour')
            if self.rgb:
                p['images'].append(self.rgb['path']);p['evidence_ids'].append(self.rgb_eid)
                p['text']['RGB_view']=dict(evidence=self.rgb_eid,bounds=self.rgb['bounds'],channel_bands=self.rgb['channel_bands'],meaning=self.rgb['meaning'])
            # Pin compact colour receipts instead of flooding the prompt with full photometry.
            current=[eid for key,eid in self.colour_receipts.items() if key[0]==self.s.version][-2:]
            p['evidence_ids']=list(dict.fromkeys(p['evidence_ids']+current))
            p['text']['colour_measurements']=[dict(evidence=eid,**self.s.receipts[eid]['value']) for eid in current]
        if node in ('system','review'):
            rows=self.global_rows
            p['text']['geometry_investigation_order']=[dict(system_id=r['system_id'],family=r['family'],members=r['members'],
                angular_coverage_deg=r['angular_coverage_deg'],median_band_distance_psf=float(np.median([r['memberships'][k]['distance_psf'] for k in r['members']]))) for r in rows[:7]]
            # Same source membership in different geometry families isn't two sources.
            pairs=[]
            for i,a in enumerate(rows):
                for b in rows[i+1:]:
                    if set(a['members'])&set(b['members']):continue
                    relation=scene_relation([a,b],self._psf())
                    if relation['radial_scale_separation_psf']>=1:pairs.append(relation)
            p['text']['separate_radial_scale_investigations']=pairs[:3]
            p['text']['scene_explanations']=[r for r in self.scene_rows if r['mask_version']==self.s.version]
        self.offered_evidence=p['evidence_ids'];p['text']['available_evidence_now']=p['evidence_ids']
        return p

    def execute(self,node,name,args):
        if name not in ('measure_colour','explain_scene'):return super().execute(node,name,args)
        ds=next(d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name)
        ToolRegistry._validate(args,ds)
        if name=='measure_colour':
            if not set(args['structures'])<=self.s.active:raise ValueError('Colour requires current active S')
            key=(self.s.version,tuple(sorted(args['structures'])))
            if key in self.colour_receipts:
                eid=self.colour_receipts[key];return dict(status='reused',evidence=eid,result=self.s.receipts[eid]['value'])
            if sum(k[0]==self.s.version for k in self.colour_receipts)>=2:raise ValueError('Two colour apertures sets per mask version; reuse measured evidence')
            self.colour.protected_support=np.logical_or.reduce(list(self.s.masks.values()))
            result=self.colour.measure(self.s.arrays,{k:self.s.masks[k] for k in args['structures']},self.s.center,self._psf(),self.foreground_method)
            receipt=self.return_evidence('multiband_colour',self.colour.brief(result));self.colour_receipts[key]=receipt['evidence'];return receipt
        from .global_consensus import assess
        rows=[]
        for hid in args['systems']:
            if hid not in self.s.relations['systems']:raise ValueError('Unknown current H')
            ids={sid for iid in self.s.relations['systems'][hid] for sid in self.s.relations['images'][iid]}
            rows.append(dict(system_id=hid,**assess({k:self.s.masks[k] for k in self.s.active},self.s.center,self._psf(),sorted(ids))))
        relation=scene_relation(rows,self._psf())
        if relation['shared_members']:raise ValueError('Two-source explanation cannot reuse the same source pixels; compare as competing H instead')
        relation.update(reason=args['reason'],mask_version=self.s.version);self.scene_rows.append(relation)
        from expert_agent.core.llm_client import atomic_json
        atomic_json(self.s.directory/'scene_explanations.json',self.scene_rows)
        return self.return_evidence('scene_explanation',relation)

    def finalize_grade(self,grading,complete):
        from .live_closure import finalize
        return finalize(self,grading,complete)
