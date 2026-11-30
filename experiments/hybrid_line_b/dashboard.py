"""Offline, source-bound HTML reader. Never starts an experiment or edits a sealed run."""
from __future__ import annotations
import argparse
import base64
from datetime import datetime,timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
from PIL import Image
from .process_records import project_stage
from .reading_guide import annotate,foreground_story,RECOMMENDED,CLOSURE_ROOT,CLOSURE_ROOTS,CLOSURE_RECOMMENDED
from .selection_view import summarize as selection_summary
from .run_timeline import run_timeline
from .shadow_grading import display_payload
import numpy as np
from expert_agent.core.llm_client import atomic_json

UI=Path(__file__).with_name('dashboard_ui')
TITLES={'input':'输入','foreground':'前景处理','visual':'结构识别','stitch':'碎片拼接',
        'system':'系统组合','review':'争议复核','grade':'评级入口'}
OUTPUT='B线流程总览.html'


def read(path,default=None):
    p=Path(path)
    return json.loads(p.read_text(encoding='utf-8-sig')) if p.is_file() else default


def sha(raw):return hashlib.sha256(raw).hexdigest()


def fingerprint(lane):
    lane=Path(lane);files={}
    for prefix in ('src','scripts','experiments'):
        if not (lane/prefix).exists():continue
        for p in sorted((lane/prefix).rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.py','.json','.js','.css','.html'} and '__pycache__' not in p.parts:
                files[p.relative_to(lane).as_posix()]=sha(p.read_bytes())
    return {'fingerprint':sha(json.dumps(files,sort_keys=True).encode()),'files':files}


def require_approved(lane,release):
    if not release or release.get('fingerprint')!=fingerprint(lane)['fingerprint']:
        raise ValueError('源码变化尚未批准同步；批准后运行 更新B线流程总览.cmd。原展示与实验记录保留。')


class Images:
    def __init__(self,lane,asset_dir=None):
        self.lane=Path(lane).resolve();self.values={}
        self.asset_dir=Path(asset_dir).resolve() if asset_dir is not None else None
        if self.asset_dir is not None:
            if not self.asset_dir.is_relative_to(self.lane):raise ValueError('Dashboard assets must stay in B workspace')
            self.asset_dir.mkdir(parents=True,exist_ok=True)
    def add(self,raw,label,seen=False,caption=''):
        if not raw.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Only actual PNG observations supported')
        key=sha(raw)
        if key not in self.values:
            with Image.open(io.BytesIO(raw)) as image:
                size=image.size;image.verify()
            if self.asset_dir is None:
                src='data:image/png;base64,'+base64.b64encode(raw).decode()
            else:
                path=self.asset_dir/(key+'.png')
                if not path.is_file() or sha(path.read_bytes())!=key:
                    temporary=path.with_suffix('.png.tmp');temporary.write_bytes(raw);temporary.replace(path)
                src=path.relative_to(self.lane).as_posix()
            self.values[key]={'src':src,
                              'width':size[0],'height':size[1]}
        return {'image_id':key,'label':label,'seen_by_model':seen,'caption':caption}
    def file(self,path,label,seen=False,caption=''):
        path=Path(path).resolve()
        if not path.is_relative_to(self.lane):raise ValueError('Dashboard images must be inside B lane')
        if not path.is_file():return None
        return self.add(path.read_bytes(),label,seen,caption)


def unique_images(images):
    out=[];keys=set()
    for image in images:
        if image and image['image_id'] not in keys:keys.add(image['image_id']);out.append(image)
    return out


def _image_info(state):
    result={};diagnostic_keys=set()
    for eid,receipt in state.get('receipts',{}).items():
        value=receipt.get('value',{})
        if not isinstance(value,dict):continue
        for kind,view in [('view',value.get('view')),('原图',value.get('raw')),('结构叠加',value.get('overlay'))]:
            if not isinstance(view,dict) or not view.get('sha256'):continue
            plane={'raw':'原图','flux':'原图','residual':'传统残差','rms':'RMS'}.get(value.get('plane',view.get('plane')),kind)
            bounds=view.get('bounds')
            if view['sha256'] not in diagnostic_keys:result[view['sha256']]=(plane,('原生区域 '+str(bounds) if bounds else '原生图像'))
            if receipt.get('kind')=='deblend_diagnostic' and value.get('geometry'):
                g=value['geometry'];refs=value.get('references',g.get('reference_ids',[]))
                methods=[p.get('method','未记录') for p in value.get('proposals',[])]
                track={'circle':'圆形','line':'直线','quadratic':'二次曲线'}.get(g.get('selected_track'),'未确定')
                result[view['sha256']]=('弧段参照与分区诊断',f"黄色轮廓=参照{refs}拟合的{track}轨迹带边界，不是真实弧或临界线。生成于视觉调查V{receipt.get('version','?')}；当前回合可能仅复用此图。有效性：{g.get('status','未记录')}；待查点位于参照外推方向：{g.get('point_outside_observed_track','未记录')}。绘制完整圈不代表全圈有观测支持，不能直接按圈删像素。Q候选方法：{methods}；seeded_residual_watershed指亮度分水岭，不是沿黄圈切割。")
                diagnostic_keys.add(view['sha256'])
    return result


def _rounds(run,node,store,state):
    rounds=[];labels=_image_info(state)
    directories=sorted((p for p in (run/'nodes').glob('*_'+node) if p.is_dir()),key=lambda p:int(p.name.split('_')[0]))
    for directory in directories:
        for request in sorted(directory.glob('request_*.json.gz')):
            number=int(request.stem.split('_')[-1].split('.')[0])
            reply=read(directory/f'reply_{number:02d}.json',{})
            journal=directory/'process.jsonl'
            executions=[json.loads(line) for line in journal.read_text(encoding='utf8').splitlines()] if journal.exists() else []
            # New records identify the exact action; old runs intentionally have no timings.
            for action in reply.get('actions',[]):
                match=next((e for e in executions if e.get('call_number')==number and e.get('operation')==action.get('name') and e.get('arguments')==action.get('arguments') and e.get('result')==action.get('result')),None)
                if match:
                    action['execution']={k:match[k] for k in ('version_before','version_after','seconds','timestamp')}
                    executions.remove(match)
            payload=json.loads(gzip.decompress(request.read_bytes()));images=[]
            blocks=[b for message in payload.get('messages',[]) for b in (message.get('content') if isinstance(message.get('content'),list) else [])]
            version=None
            for block in blocks:
                if block.get('type')=='text':
                    try:version=json.loads(block['text']).get('current',{}).get('mask_version')
                    except (ValueError,AttributeError):pass
            index=0
            for block in blocks:
                if block.get('type')!='image_url':continue
                url=block['image_url']['url']
                if not url.startswith('data:image/png;base64,'):raise ValueError('Unexpected external model image')
                raw=base64.b64decode(url.split(',',1)[1],validate=True);key=sha(raw)
                label,caption=labels.get(key,('原图' if index==0 else '结构叠加' if index==1 else '局部观察','来自该次实际请求'))
                if version is not None:caption+=' · 回合Mask V'+str(version).zfill(4)
                image=store.add(raw,label,bool(reply),caption)
                if not reply:
                    image['exposure_status']='unknown'
                    image['caption']+=' · 请求附图；未收到本回合模型响应，无法确认消费'
                images.append(image);index+=1
            rounds.append({'number':len(rounds)+1,'attempt':directory.name,'call':number,'images':images,'mask_version':version,
                'text':reply.get('reply',{}).get('content') or '', 'actions':reply.get('actions',[]),
                'metadata':{k:reply.get('metadata',{}).get(k) for k in ('usage','estimated_cost_rmb','finish_reason')},
                'status':'recorded' if reply else 'no_reply'})
    return rounds


def _stage(node,run,state,store):
    saved=state.get('nodes',{}).get(node,{})
    rounds=_rounds(run,node,store,state)
    status=saved.get('status') or ('bounded_stop' if rounds else 'not_run')
    policy=read(run/'workflow.json',{}).get('review',{}) if node=='review' else {}
    if policy.get('status')=='disabled' and not rounds:
        status='disabled';saved={'reason':policy['reason']}
    images=unique_images([im for r in rounds for im in r['images']])
    # These exact-union pictures were produced by the algorithms, but were not sent
    # by NodeTools. Never label them as images the LLM consumed.
    generated=[]
    if node in ('stitch','system'):
        for p in sorted((run/'tools').glob('algorithms_V*/'+('stitch' if node=='stitch' else 'system')+'_*.png')):
            version=p.parent.name.split('_')[-1]
            historical=int(version[1:])!=state['version']
            generated.append(store.file(p,'拼接候选并集' if node=='stitch' else '系统候选示意',False,
                version+(' · 历史版本' if historical else ' · 当前版本')+' · 程序真实产物 · 候选不代表确认 · 本轮未发送给LLM'))
    images=unique_images(generated+images)
    return {'id':node,'title':TITLES[node],'status':status,'summary':saved.get('reason','本节点未保存结束判断。' if rounds else '本次未执行该节点。'),
        'uncertainties':saved.get('uncertainties',[]),'claims':[{**c,'historical':c.get('version')!=state['version']} for c in state.get('claims',[]) if c.get('node')==node],
        'images':images,'rounds':rounds,'kind':'agent','poster':(images[0] if images else None)}


def mask_inspector(run,state,bundle,store):
    archive=run/'masks'/f"V{state['version']:04d}.npz"
    context=bundle.get('private_context',{})
    if not archive.exists() or not context:return None
    path=Path(context['path']).resolve()
    if not path.is_relative_to(store.lane) or sha(path.read_bytes())!=context['sha256']:
        raise ValueError('Mask display raw context binding changed')
    from .mask_views import render_views
    with np.load(path,allow_pickle=False) as z:flux=z['data'].copy();center=z['center'].copy()
    with np.load(archive,allow_pickle=False) as z:masks={k:z[k].copy() for k in z.files}
    rendered=render_views(flux,masks,state['active'],center)
    version='V'+str(state['version']).zfill(4)
    def encode(views,subject):
        out={}
        for scope,values in views.items():
            out[scope]={'bounds':values['bounds'],'scale':values['scale']}
            for mode in ('raw','outline','fill','support'):
                stream=io.BytesIO();values[mode].save(stream,format='PNG')
                label=f'{subject} · '+{'raw':'原图','outline':'独立轮廓','fill':'半透明填充','support':'精确像素支持'}[mode]
                out[scope][mode]=store.add(stream.getvalue(),label,False,
                    version+' · 新增查看用增强图；模型当时未见 · 原生区域 '+str(values['bounds']))
        return out
    result={k:v for k,v in rendered.items() if k not in ('all','structures')}
    result['version']=version;result['all']=encode(rendered['all'],'全部结构')
    result['structures']=[{**{k:v for k,v in row.items() if k!='views'},'views':encode(row['views'],row['id'])} for row in rendered['structures']]
    return result


def foreground_views(bundle,store):
    """Post-run display only: signed residual/RMS from the bound native arrays."""
    context=bundle.get('private_context',{})
    if not context:return []
    path=Path(context['path']).resolve()
    if not path.is_relative_to(store.lane) or sha(path.read_bytes())!=context['sha256']:
        raise ValueError('Foreground display context binding changed')
    result=[]
    with np.load(path,allow_pickle=False) as archive:
        if not {'residual','rms'}<=set(archive.files):return []
        residual=archive['residual'];rms=archive['rms']
        valid=np.isfinite(residual)&np.isfinite(rms)&(rms>0)
        snr=np.divide(residual,rms,out=np.zeros_like(residual,dtype=float),where=valid)
        value=np.clip(snr/5,-1,1)
        rgb=np.full((*value.shape,3),245.,dtype=float)
        rgb[:,:,0]-=np.maximum(-value,0)*195
        rgb[:,:,1]-=np.abs(value)*195
        rgb[:,:,2]-=np.maximum(value,0)*195
        rgb[~valid]=[140,140,140]
        stream=io.BytesIO();Image.fromarray(np.flipud(rgb.astype('uint8'))).save(stream,format='PNG')
        result.append(store.add(stream.getvalue(),'红蓝残差 / 观测RMS',False,
            '事后按已绑定像素重绘；非拟合重跑 · 红正蓝负 · 固定±5 RMS截断 · 灰色无效 · 原生左下原点 · 并非包含模型误差的完整显著性'))
    return result


def collect_data(lane,dataset=None,*,asset_dir=None):
    lane=Path(lane).resolve();store=Images(lane,asset_dir);runs=[];roots={};totals={}
    base=lane/'outputs/hybrid_line_b';report_root=Path(dataset).resolve() if dataset is not None else None
    if dataset is not None:
        dataset=Path(dataset).resolve()
        if not dataset.is_relative_to(lane):raise ValueError('Run report must stay in B workspace')
        base=dataset.parent;paths=dataset.glob('runs/*/state.json')
    else:paths=base.glob('*/runs/*/state.json') if base.exists() else []
    for state_path in sorted(paths):
        state=read(state_path,{})
        if not {'version','active','relations'}<=set(state):continue
        run=state_path.parent;root=run.parent.parent
        if root not in roots:
            seal=read(root/'predictions_sealed.json')
            if seal is not None:
                actual={str(p.relative_to(root)):sha(p.read_bytes()) for p in sorted((root/'runs').rglob('*')) if p.is_file()}
                if actual!=seal:raise ValueError('封存运行记录发生变化，拒绝刷新展示')
            summary=read(root/'summary.json',{})
            roots[root]={'summary':summary,'evaluation':read(root/'evaluation.json',[])}
        dataset=roots[root];name=run.name;case=name.split('_')[0]
        stats=next((r for r in dataset['summary'].get('runs',[]) if r['run']==name),{})
        binding=read(run/'input_binding.json',{});original=binding.get('original',{})
        bundle_path=original.get('bundle_path')
        if bundle_path:
            path=Path(bundle_path).resolve()
            if not path.is_relative_to(lane) or not path.is_file() or sha(path.read_bytes())!=original.get('bundle_sha256'):
                raise ValueError('输入证据bundle与实跑绑定不一致')
        bundle=read(bundle_path,{}) if bundle_path else {}
        inputs=[];foreground=[]
        for entry in bundle.get('images',[]):
            kind=entry['image_type']
            if kind not in ('VIS','RMS','foreground','residual','multiband_rgb') or entry.get('status')!='available':continue
            path=Path(entry['png_path']).resolve()
            if not path.is_relative_to(lane):raise ValueError('Input PNG must be inside B lane')
            raw=Path(path).read_bytes()
            if sha(raw)!=entry['sha256']:raise ValueError('Input image changed: '+kind)
            image=store.file(path,{'VIS':'原始VIS','RMS':'观测RMS','foreground':'传统前景模型','residual':'传统扣光残差','multiband_rgb':'真实多波段RGB · H/J/VIS'}[kind],False,
                             '已核验缓存 · '+str(entry.get('metadata',{}).get('stretch','')))
            (inputs if kind in ('VIS','RMS','multiband_rgb') else foreground).append(image)
        stages=[{'id':'input','title':TITLES['input'],'status':'verified' if inputs else 'not_run','kind':'program',
                 'summary':'原始300×300 VIS_FLUX / VIS_RMS；原生像素坐标与输入哈希核验。','images':inputs,'rounds':[], 'uncertainties':[],'claims':[]},
                {'id':'foreground','title':TITLES['foreground'],'status':'reused' if foreground else 'not_run','kind':'program',
                 'summary':'复用已核验的传统前景拟合，本轮未重新拟合。方法：'+original.get('foreground_method','未记录'),
                 'images':foreground,'rounds':[],'uncertainties':[],'claims':[]}]
        stages[1]['images']=foreground_views(bundle,store)+stages[1]['images']
        stages.extend(_stage(node,run,state,store) for node in ('visual','stitch','system','review'))
        next(s for s in stages if s['id']=='system')['scene_explanations']=read(run/'scene_explanations.json',[])
        study_root=base/'global_consensus_20261128_final'
        study=read(study_root/'results.json',{}).get('cases',{}).get(case)
        if study and study['input_sha256']==original.get('bundle_sha256'):
            note={'C007':'程序能提出围绕中心的成员子集，远处干扰不进入该方案；仍含弱小块，尚未验证最终LLM选择。',
                  'C005':'程序提出不含S3的外圈候选，但没有证明其余8块属于一个完整系统；部分候选仍含S3。',
                  'C250':'完整四像方案已登记且固定呈现；旧LLM只选S1/S4，新的选择收益尚未实跑验证。'}
            next(s for s in stages if s['id']=='system')['global_consensus_study']=dict(
                note=note[case],report_uri=(study_root/'index.html').as_uri()+'#'+case,
                candidates=[dict(family=q['family'],members=q['members'],image=store.file(study_root/q['preview'],
                    '离线程序候选：'+','.join(q['members']),False,'绿=本方案成员；橙=方案外，未删除。黄线仅形态拟合，非临界线。')) for q in study['candidates']])
        extra_root=base/'target_geometry_review_20261127'
        extra=read(extra_root/'results.json',{}).get('cases',{}).get(case)
        if root.name in CLOSURE_ROOTS and extra and extra['input_sha256']==original.get('bundle_sha256'):
            notes={'C007':'新增前景相对位置/光模型重叠事实；未自动删除旧结构。',
                'C005':'本次人工反馈要求排S3、其余8块保留，另存人工分支；旧模型输出未改，后续组合尚未重跑。',
                'C009':'额外传统重拟合：中心只移0.34px，局部略好但外围诊断变差；未自动采用。',
                'C250':'程序已提出S1/S2/S3/S4非等半径四像调查提示；尚无新的LLM验证。'}
            section=dict(report_uri=(extra_root/'index.html').as_uri(),note=notes.get(case,''),actor='offline_program_or_user_feedback_not_LLM')
            if case=='C009':section['image']=store.file(extra_root/'C009_residual_comparison.png','额外传统重拟合：固定±5RMS残差对照',False,'事后独立试验，非旧运行步骤；未自动采用，不表示前景已合格。')
            next(s for s in stages if s['id']==('foreground' if case=='C009' else 'visual'))['target_review']=section
        if root.name=='scoped_handoff_retry_20261126' and name=='C104_r1':
            from .peak_shape.view import attachment
            shape_study=attachment(lane,case,original.get('raw_fits_sha256'),store)
            if shape_study:next(s for s in stages if s['id']=='visual')['offline_shape_study']=shape_study
            from .arc_attachments.view import attachment as attachment_study
            connections=attachment_study(lane,case,original.get('raw_fits_sha256'),store)
            if connections:next(s for s in stages if s['id']=='visual')['offline_attachment_study']=connections
        for stage in stages:
            if stage['id'] in ('stitch','system'):
                stage['selection_summary']=selection_summary(stage['id'],state,stage['rounds'])
        next(s for s in stages if s['id']=='system')['upstream_selection_summary']=next(s for s in stages if s['id']=='stitch')['selection_summary']
        inspection=mask_inspector(run,state,bundle,store)
        if inspection:
            visual=next(s for s in stages if s['id']=='visual')
            visual['mask_inspector']=inspection;visual['poster']=inspection['all']['local']['outline']
            # Baseline and excluded pieces stay visible; neither is a new model input.
            history=[]
            for archive in sorted((run/'masks').glob('V*.npz')):
                with np.load(archive,allow_pickle=False) as z:
                    masks={k:z[k].copy() for k in z.files}
                context=bundle['private_context']
                with np.load(context['path'],allow_pickle=False) as z:flux=z['data'].copy();center=z['center'].copy()
                from .mask_views import render_views
                rendered=render_views(flux,masks,sorted(masks),center,
                    include_structures=False,scopes=('local',),modes=('outline',))
                stream=io.BytesIO();rendered['all']['local']['outline'].save(stream,format='PNG')
                history.append(store.add(stream.getvalue(),archive.stem+' · 全部子结构（含退出项）',False,
                    '历史精确支持；包含未激活子结构，不等同当前透镜候选。当前激活：'+', '.join(state['active'])))
            visual['images']=unique_images(history+visual['images'])
            for stage in stages:
                selection=stage.get('selection_summary',{})
                for i,row in enumerate(selection.get('selected',[]),1):
                    if not row['resolved']:continue
                    ids=sorted({sid for group in row['groups'] for sid in group})
                    if not set(ids)<=set(state['active']):continue
                    from .mask_views import render_views
                    selected=render_views(flux,masks,ids,center,
                        include_structures=False,scopes=('local',),modes=('outline',))['all']['local']['outline']
                    stream=io.BytesIO();selected.save(stream,format='PNG')
                    row['image']=store.add(stream.getvalue(),f'保留方案{i} · '+row['label'],False,
                        f"V{state['version']:04d} · 按当前版本已保存选择重绘，模型当时未见；不是新增选择或质量确认")
        grade=read(run/'grading_input.json')
        rule_root=base/'rule_grade2_20261128'
        shadow_path=rule_root/root.name/(name+'.json')
        if (run/'shadow_grade.json').exists():
            shadow_path=run/'shadow_grade.json';rule_root=root
        shadow=read(shadow_path)
        correction=read(root/'grading_corrections.json',{}).get(name)
        evidence_base=run if shadow and shadow.get('same_run') else rule_root
        if correction:
            corrected=Path(correction['path']).resolve()
            if not corrected.is_relative_to(lane) or sha(corrected.read_bytes())!=correction['sha256']:raise ValueError('Grading correction changed')
            shadow=read(corrected);evidence_base=corrected.parent
        if shadow:
            if shadow.get('input_bundle_sha256')!=original.get('bundle_sha256') or shadow.get('mask_version')!=state['version']:
                raise ValueError('Shadow rule result input/version mismatch')
            reference=read(rule_root/'reference_grades.json',{}).get(case,{})
            if reference.get('input_bundle_sha256')==original.get('bundle_sha256'):
                if reference.get('program_sample_id',reference.get('object_id'))!=bundle.get('sample_id') or sha(Path(reference['source']).read_bytes())!=reference['source_sha256'] or ('raw_fits_sha256' in reference and reference['raw_fits_sha256']!=original.get('raw_fits_sha256')):
                    raise ValueError('Expert catalogue reference identity/hash mismatch')
                shadow['official_grade']=reference
            shadow['raw_band_availability']=read(rule_root/'raw_band_audit.json',{}).get(case,{})
            for h in shadow.get('per_hypothesis',[]):
                target=evidence_base/h['evidence_file']
                if h.get('evidence_sha256') and sha(target.read_bytes())!=h['evidence_sha256']:raise ValueError('Current grading evidence changed')
                h['evidence_uri']=target.as_uri()
            if shadow.get('same_run') or shadow.get('post_run_correction'):
                shadow['raw_band_availability']=read(run/'colour/band_audit.json',{})
        stages.append({'id':'grade','title':TITLES['grade'],
            'status':'shadow_graded' if shadow else ('awaiting_calibration' if grade else 'not_run'),'kind':'program',
            'summary':('已生成B线独立shadow评级；正式等级与B线评级分开显示。' if shadow else
                       ('已保存证据综合输入。正式ABC尚未校准。' if grade else '本次未形成评级输入。')),
            'images':[],'rounds':[],'claims':[],'uncertainties':[], 'grade':grade,
            'shadow_grade':shadow,
            'official_grade':shadow.get('official_grade',{'status':'not_loaded'}) if shadow else {'status':'not_loaded'},
            'grade_display':display_payload(shadow) if shadow else None})
        for stage in stages:stage.setdefault('poster',next(iter(stage['images']),None))
        for stage in stages:stage['process']=project_stage(stage)
        fg_capture=run/'program/foreground/foreground_process.json'
        replay=False
        replay_dir=lane/'outputs/hybrid_line_b/foreground_repro_audit_20261126'/case
        replay_eligible=(root.name=='joint_arc_20261126' and RECOMMENDED.get(case)==name) or (root.name in CLOSURE_ROOTS and CLOSURE_RECOMMENDED.get(case)==name)
        if replay_eligible and (replay_dir/'result.json').exists():
            proof=read(replay_dir/'result.json');protocol=read(replay_dir/'protocol.json')
            if protocol['raw_sha256']!=original.get('raw_fits_sha256'):
                if root.name not in CLOSURE_ROOTS:raise ValueError('Frozen replay input mismatch')
                proof={}
            if sha(Path(protocol['raw']).read_bytes())!=protocol['raw_sha256']:
                raise ValueError('Frozen replay raw FITS changed')
            if proof.get('status')=='completed' and (replay_dir/'foreground_process.json').exists():
                fg_capture=replay_dir/'foreground_process.json';replay=True
        stages[1]['foreground_story']=foreground_story(None)
        if fg_capture.exists():
            captured=json.loads(fg_capture.read_text(encoding='utf8'),parse_constant=lambda value:None)
            stages[1]['foreground_story']=foreground_story(captured)
            stages[1]['foreground_story']['is_replay']=replay
            stages[1]['foreground_story']['is_reused_audit']=replay and root.name in CLOSURE_ROOTS
            arrays=fg_capture.with_name('foreground_arrays.npz')
            if not arrays.is_file() or sha(arrays.read_bytes())!=captured.get('arrays_sha256'):
                raise ValueError('Foreground process arrays changed')
            stages[1]['status']='fit_recorded' if captured['status']=='completed' else 'fit_failed'
            stages[1]['summary']='本轮显式执行传统前景拟合，采集状态：'+captured['status']+'；数值成功不代表扣光科学质量已确认。优化器未覆盖的内部更新仍未记录。'
            if binding.get('human_guidance') and not original.get('fresh_foreground'):
                stages[1]['status']='reused'
                stages[1]['summary']='人工版本复用同一FITS已绑定的前景模型与残差，本次未重新拟合。下列候选记录来自原版本，仅供对照。'
                stages[1]['foreground_story']['is_reused_audit']=True
                stages[1]['foreground_story']['explanation']='继承原版本已采集的前景拟合记录；不是本次人工重算重新拟合或新增观测。'
            if replay:
                stages[1]['status']='frozen_replay_verified' if all(proof['comparisons'][k]['exact'] for k in ('data','rms','model','residual')) else 'frozen_replay_different'
                stages[1]['summary']='原LLM实验复用旧缓存；本页另附后补冷启动验证：按11月14日冻结前景配置重新读取原始FITS计算，模型与残差'+('逐像素相同。' if stages[1]['status']=='frozen_replay_verified' else '与缓存不同。')+'这是新核验，不是旧运行当时的历史；重现不等于科学质量已合格。'
                if root.name in CLOSURE_ROOTS:
                    stages[1]['summary']='本批复用旧前景缓存；附上同一原始输入的既有冻结前景核验。核验不是本批重新拟合，不能当作本轮拟合过程或科学质量合格证明。'
                stages[1]['foreground_story']['reproduction']=proof
            for image in stages[1]['images']:
                image['caption']='原输入缓存／事后查看图，非此次新拟合输出 · '+image['caption']
            stages[1]['process']=[dict(id='fit:'+str(i),operation='拟合候选记录 '+row['candidate_id'],
                status='numerically_succeeded' if row.get('success') else 'failed_or_preview',
                source=str(fg_capture.relative_to(lane)),result=row)
                for i,row in enumerate(captured['candidates'])]
            with np.load(arrays,allow_pickle=False) as archive:
                for row,entry in zip(captured['candidates'],stages[1]['process']):
                    entry['images']=[]
                    for plane in ('model','residual'):
                        key=(row.get(plane) or {}).get('key')
                        if not key or key not in archive:continue
                        values=archive[key];finite=np.isfinite(values)
                        if values.ndim!=2 or not finite.any():continue
                        if plane=='model':
                            lo,hi=np.percentile(values[finite],[1,99.5])
                            normalized=np.clip((values-lo)/max(float(hi-lo),1e-12),0,1)
                            rgb=np.repeat((normalized*255)[:,:,None],3,axis=2)
                            stretch=f'灰度线性 p1={lo:.6g}, p99.5={hi:.6g}'
                        else:
                            # All candidates use observed RMS if available; otherwise
                            # explicitly label a flux display, never call it SNR.
                            if 'rms' in archive and archive['rms'].shape==values.shape:
                                rms=archive['rms'];finite&=np.isfinite(rms)&(rms>0)
                                normalized=np.clip(np.divide(values,rms,out=np.zeros_like(values,dtype=float),where=finite)/5,-1,1)
                                stretch='红正蓝负，残差/观测RMS固定±5'
                            else:
                                limit=max(float(np.percentile(np.abs(values[finite]),99.5)),1e-12)
                                normalized=np.clip(values/limit,-1,1)
                                stretch=f'红正蓝负，原始残差通量±{limit:.6g}，不是SNR'
                            rgb=np.full((*values.shape,3),245.)
                            rgb[:,:,0]-=np.maximum(-normalized,0)*195
                            rgb[:,:,1]-=np.abs(normalized)*195
                            rgb[:,:,2]-=np.maximum(normalized,0)*195
                        rgb[~finite]=140
                        stream=io.BytesIO();Image.fromarray(np.flipud(np.nan_to_num(rgb).astype('uint8'))).save(stream,format='PNG')
                        entry['images'].append(store.add(stream.getvalue(),row['candidate_id']+' · '+plane,False,
                            '真实采集数组的查看图 · '+stretch+' · 候选记录顺序不等同优化器时间顺序'))
            stages[1]['process'].append(dict(id='fit:coverage',operation='过程采集范围',status='recorded',
                source=str(fg_capture.relative_to(lane)),result={k:v for k,v in captured.items() if k!='candidates'}))
        recognition_path=original.get('recognition_process_path')
        if recognition_path:
            recognition_path=Path(recognition_path).resolve()
            if not recognition_path.is_relative_to(lane) or sha(recognition_path.read_bytes())!=original.get('recognition_process_sha256'):
                raise ValueError('Recognition process binding changed')
            recognition=read(recognition_path)
            recognition_arrays=recognition_path.with_name('recognition_arrays.npz')
            if not recognition_arrays.is_file() or sha(recognition_arrays.read_bytes())!=recognition.get('arrays_sha256'):
                raise ValueError('Recognition process arrays changed')
            visual=next(s for s in stages if s['id']=='visual')
            visual['process'][0]=dict(id='visual:replay',operation='旧网络实际重放记录',status='recorded',
                source=str(recognition_path.relative_to(lane)),result=recognition)
        evaluated=next((r for r in dataset['evaluation'] if r.get('run')==name),{}) if isinstance(dataset['evaluation'],list) else {}
        reference=[]
        for suffix,label in (('.png','最终Mask与人工局部参考'),('_zoom.png','人工对照局部放大')):
            image=store.file(root/'comparison'/(name+suffix),label,False,'封存后本地评价 · 模型未见人工图 · 红=程序，绿=人工partial，黄=重合')
            if image:reference.append(image)
        for p in sorted((root/'comparison').glob(name+'_Q*_not_applied.png')):
            image=store.file(p,p.stem.split('_')[-3]+' 未采用方案与人工参考',False,
                '封存后候选审计；没有被LLM应用，不是最终Mask。compact不等于无关天体。')
            if image:reference.append(image)
        controls=[]
        explanation=store.file(root/'explanations'/(name+'_before_after.png'),'本轮初始与最终结构对照',False,
            '封存后由精确Mask重绘；颜色区分结构，不等于物理身份。union相同也可能发生拆分。')
        if explanation:next(s for s in stages if s['id']=='visual')['images'].insert(0,explanation)
        for p in sorted((root/'verified_controls/controls').glob('*/diagnostic.png')):
            control=store.file(p,p.parent.name,False,'已知几何合成工具对照；峰位置由程序给定，无LLM自主发现；见实验报告的弧损伤统计。')
            if control:controls.append(control)
        runs.append({'id':root.relative_to(base).as_posix()+'::'+name,'name':name,'case':case,'timeline':run_timeline(run),
            'case_note':({'C104':'实际拆为5与88像素两块，均保留；模型把子结构编号/大小解释反了。未证明亮斑分离改善，未选首选系统。',
                          'C030':'推荐r4：跨弧段参照有137/97像素，两次几何达到工具门槛；Mask未变，无人工像素参考。',
                          'C048':'参照有61像素，但待查点处于参照轨迹外推区；Mask未变，保留3个竞争系统。',
                          'C250':'推荐r4：小结构参照仍不稳定/外推；未强制分离，Mask未变，保留4个竞争系统。',
                          'C006':'推荐r3：借S5/S6得到63参照像素，仍为外推；Mask未变，7个系统备选尚缺区分力。'}.get(case,'')) if dataset['summary'].get('target')=='reference_guided_whole_chain' else stats.get('file',''),
            'original_name':stats.get('file',''),
            'target':dataset['summary'].get('target','node_workflow'),
            'dataset':root.relative_to(base).as_posix(),'protocol':read(run/'executed_protocol.json',{}).get('revision',stats.get('protocol',{}).get('revision','initial_unlabelled')),
            'stats':stats.get('statistics',dict(calls=stats.get('model_calls',0),cost_rmb=stats.get('estimated_RMB',0)) if stats.get('human_assisted') else {}),'version':state['version'],'workflow_completed':stats.get('workflow_completed',False),
            'stages':stages,'reference':{'images':reference,'evaluation':evaluated,'controls':controls},
            'warning':('人工辅助版本：采用用户修订的像素或关系；原自动结果保留，不计入自动准确率。' if stats.get('human_assisted') else '')+'各修订协议不同；r1/r2不代表同条件重复。节点结束不等于科学正确。',
            'revisits':state.get('revisits',[]),'selected':grade.get('preferred_systems',[]) if grade else [],
            'runtime_sources':{p.replace('\\','/'):h for p,h in read(run/'executed_sources.json',{}).items()},'sealed':(root/'predictions_sealed.json').is_file()})
    # Manual batches may have no state (no detections, preparation failure or
    # unstarted inputs). Keep those outcomes without inventing scientific work.
    batch_roots=[report_root] if report_root is not None else list(base.glob('*/'))
    for root in batch_roots:
        summary=read(root/'summary.json',{})
        if not isinstance(summary,dict) or summary.get('target')!='manual_fits_batch':continue
        rows={r['run']:r for r in summary.get('runs',[])}
        for index,item in enumerate(read(root/'protocol.json',{}).get('inputs',[]),1):
            name=f'C{index:03d}_r1';identity=root.relative_to(base).as_posix()+'::'+name
            if any(r['id']==identity for r in runs):continue
            row=rows.get(name,{});status=row.get('status','not_started')
            label={'no_structure':'未检出结构','failed':'失败','not_started':'尚未运行','incomplete':'未完成'}.get(status,status)
            original=item.get('original_name',row.get('file',Path(item.get('path','')).name))
            runs.append(dict(id=identity,name=name,case=name.split('_')[0],original_name=original,
                case_note=original+' · '+label+' '+row.get('error',''),target='manual_fits_batch',
                dataset=root.relative_to(base).as_posix(),protocol='manual_fits_batch',stats={},version=None,
                workflow_completed=False,stages=[dict(id=node,title=title,status='not_run',kind='program',
                    summary=label+'；无该节点执行记录。',images=[],rounds=[],process=[],claims=[],uncertainties=[])
                    for node,title in TITLES.items()],reference=dict(images=[],evaluation=[],controls=[]),
                warning=label,revisits=[],selected=[],runtime_sources={},sealed=(root/'predictions_sealed.json').is_file(),
                outcome=status))
    for dataset in roots.values():
        total=dataset['summary'].get('total',{})
        for key,value in (total.items() if isinstance(total,dict) else []):
            if isinstance(value,(int,float)):totals[key]=totals.get(key,0)+value
    annotate(runs)
    return {'schema':'b_dashboard_v1','runs':runs,'images':store.values,'totals':totals,
            'generated_at':datetime.now(timezone.utc).isoformat(),'source':'只读真实运行记录；本页不运行模型。'}


def render_html(data,release):
    # Escaping '<' is required even inside a non-executing JSON script element.
    payload=json.dumps({'data':data,'release':release},ensure_ascii=False,allow_nan=False).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    javascript=(UI/'canvas.js').read_text(encoding='utf8')+'\n'+(UI/'app.js').read_text(encoding='utf8')
    css=(UI/'style.css').read_text(encoding='utf8')+'\n'+(UI/'glass.css').read_text(encoding='utf8')
    import os
    page=(UI/'index.html').read_text(encoding='utf8').replace('/* INLINE_CSS */',css).replace('/* INLINE_JS */',javascript).replace('DASHBOARD_JSON',payload)
    port=int(os.environ.get('LENSAGENT_HUMAN_UI_PORT','8769'))
    page=page.replace('http://127.0.0.1:8769','http://127.0.0.1:'+str(port))
    return page.replace('http://127.0.0.1:8768','http://127.0.0.1:'+str(int(os.environ.get('LENSAGENT_IMPORT_UI_PORT','8768'))))


def publish(lane,approve=False):
    lane=Path(lane).resolve();out=lane/'outputs/hybrid_line_b/dashboard';out.mkdir(parents=True,exist_ok=True)
    release=read(out/'approved_view.json')
    if not approve:require_approved(lane,release)
    current=fingerprint(lane)
    if approve:release={**current,'approved_at':datetime.now(timezone.utc).isoformat(),
                        'meaning':'批准同步展示源码；不代表旧结果重跑或科学验收'}
    # Keep large historical pages below browser string limits. Per-case
    # collect_data calls still embed their images for standalone reports.
    data=collect_data(lane,asset_dir=out/'assets');html=render_html(data,release)
    for p in (out/'index.html',lane/OUTPUT):
        if p.parent==out:
            local={**data,'images':{key:{**value,'src':'assets/'+Path(value['src']).name} for key,value in data['images'].items()}}
            page=render_html(local,release)
        else:page=html
        temporary=p.with_suffix('.html.tmp');temporary.write_text(page,encoding='utf8');temporary.replace(p)
    for path,target in ((out/'backend.html','index.html'),(lane/'B线详细后端.html',OUTPUT)):
        redirect='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="color-scheme" content="dark"><meta http-equiv="refresh" content="0;url='+target+'#backend"><title>LensAgent · 详细后端</title><body style="background:#0c0f15;color:#dfe7f5;font-family:system-ui"><a style="color:inherit" href="'+target+'#backend">进入详细后端</a></body></html>'
        temporary=path.with_suffix('.html.tmp');temporary.write_text(redirect,encoding='utf8');temporary.replace(path)
    if approve:atomic_json(out/'approved_view.json',release)
    result={'status':'updated','entry':str(lane/OUTPUT),'fingerprint':release['fingerprint'],
            'runs':len(data['runs']),'unique_images':len(data['images']),'bytes':len(html.encode()),
            'image_storage':'local_content_addressed_png','api_calls':0}
    atomic_json(out/'records_index.json',{'schema':'b_process_index_v1','generated_at':data['generated_at'],
        'runs':[dict(id=r['id'],protocol=r['protocol'],sealed=r['sealed'],stages=[dict(id=s['id'],status=s['status'],process=s['process']) for s in r['stages']]) for r in data['runs']]})
    atomic_json(out/'build.json',result);return result


def sync_if_approved(lane):
    try:return publish(lane)
    except ValueError as exc:return {'status':'waiting_approval','reason':str(exc),'api_calls':0}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--approve',action='store_true');args=parser.parse_args()
    print(json.dumps(publish(Path(__file__).resolve().parents[2],args.approve),ensure_ascii=False))
