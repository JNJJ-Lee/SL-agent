"""Bounded native tool-calling loop. Imports only raw tools and API transport."""
from pathlib import Path
import json
import time
from experiments.llm_first_arc_discovery.core import MaskStore, write_json, sha
from expert_agent.visual_workflow.client import image_block

PROMPT='''你是强引力透镜候选的视觉调查员。本实验只提供原始Euclid VIS_FLUX和VIS_RMS，没有前景扣光或预先候选。自主发现可见弧状/延展结构和可能的紧致对应像，比较普通星系、前景结构、噪声等解释；不输出ABC，不把形态当物理确认，不补画推测的环。
模型直接报精确坐标的合成测试未通过，所以先使用全图固定Txy网格辅助粗定位：Txy覆盖原始[x*50,y*50,(x+1)*50,(y+1)*50)，两个数字均0..5；这是均匀坐标格，不是候选列表。可先view指定tiles:["T22","T32"]取得准确裁剪，再在局部图上圈选；或propose region={kind:"tiles",tiles:["T22"]}生成明确粗ROI，之后必须检查精修，不可将整个网格当精确弧Mask。所有后续几何仍是近似提案，程序只保证栅格化坐标一致，不保证视觉提案准确。
坐标合同：原始300x300数组mask[y,x]，x向右、y向上；左下像素中心(0,0)，右上(299,299)。所有工具点、多边形顶点用原始像素中心坐标，不是PNG像素。框/裁剪是整数半开区间[x0,y0,x1,y1)，边界可为300。PNG左上为显示原点，显示翻转y且放大。每张图都有精确bounds、scale、强度拉伸；图内网格数字是原始x/y坐标。观察裁剪时仍须返回全图坐标。
先从图像自主定位；可先view放大。propose创建粗区域（不是已精确分割），提供形态及依据reason、竞争解释alternatives、不确定性uncertainty。程序生成R编号和像素Mask，工具反馈叠加图。用返回图检查是否圈到原来看到的结构，必要时主动改圈；不因程序成功就认为科学正确。可以一个多边形圈一个完整的弯曲可见结构；多个独立结构分别提案。不要先全图阈值当作发现。
工具arc_action：
view: bounds可选(默认全图), plane flux/rms, stretch asinh/linear, scale整数1..12, grid可选。只看原始观测。
propose: region={kind:polygon,points:[[x,y],...]}，或{kind:box,bounds:[x0,y0,x1,y1]}，或{kind:point,point:[x,y],radius:数值}；须reason/alternatives/uncertainty。
refine: candidate_id, operation replace/threshold/grow/dilate/erode/open/close, parameters。replace用region重圈；threshold用k(0..20)、可选bounds和seed；grow必须seed；局部阈值为ROI边框中位数+k*RMS，seed必须真在阈值以上，不会自动吸附；无bounds时ROI为当前mask。前景明亮或ROI紧贴结构时边框基准会严重偏高，可保留几何圈选并记录不确定，不必强用阈值。形态操作iterations为1..3，有丢弱光/填桥风险，必须有理由。raw_flux/RMS含前景不是弧源SNR。
measure: candidate_id，测当前Mask原始像素；不会评估正确率。
union: candidate_ids，生成几何并集并将父候选标记superseded，不代表同源。
split: candidate_id，仅按8连通分量拆分；无法切开接触结构时可重新提出多边形并撤销旧候选。
withdraw: candidate_id,reason；finish: reason总结证据、竞争解释和局限，可无候选结束。
每会话最多8次模型响应、16次工具操作。可一次返回多个独立提案或操作，尽量留下一轮观察修改结果。最后一轮应finish。不要求用遍工具。允许未决与没有足够证据。输出中文依据。所有操作会留痕。
'''

TOOLS=[{'type':'function','function':{'name':'arc_action','description':'Read raw images or operate only on regions you proposed; all coordinates native 300x300.',
 'parameters':{'type':'object','properties':{
 'action':{'type':'string','enum':['view','propose','refine','measure','union','split','withdraw','finish']},
 'region':{'type':'object','description':'polygon points, box bounds or point+radius in native coordinates'},
 'candidate_id':{'type':'string'},'candidate_ids':{'type':'array','items':{'type':'string'}},
 'operation':{'type':'string'},'parameters':{'type':'object'},
 'bounds':{'type':'array','items':{'type':'integer'}},'tiles':{'type':'array','items':{'type':'string'}},'scale':{'type':'integer'},'plane':{'type':'string','enum':['flux','rms']},
 'stretch':{'type':'string','enum':['asinh','linear']},'grid':{'type':'boolean'},
 'reason':{'type':'string'},'alternatives':{'type':'string'},'uncertainty':{'type':'string'}},'required':['action']}}}]


def public_receipt(value):
    if isinstance(value,list): return [public_receipt(v) for v in value]
    if isinstance(value,dict): return {k:public_receipt(v) for k,v in value.items() if k not in {'path','raw_fits','mask_npy','mask_fits','raw_sha256'}}
    return value


class Discovery:
    def __init__(self,scene,root,client,max_calls=8,max_tools=16,max_seconds=900):
        self.root=Path(root)
        if self.root.exists(): raise FileExistsError('run directory already exists; preserve original and use new run ID')
        self.root.mkdir(parents=True); self.scene=scene; self.client=client
        self.store=MaskStore(scene,self.root/'masks'); self.max_calls=max_calls; self.max_tools=max_tools; self.max_seconds=max_seconds
        self.model_calls=0; self.tool_calls=0; self.views=[]; self.metadata=[]; self.status='running'; self.summary=None
        self.reviewed_versions=set()
        write_json(self.root/'input_binding.json',scene.provenance)
        (self.root/'prompt.txt').write_text(PROMPT,encoding='utf8'); write_json(self.root/'tools.json',TOOLS)

    def event(self,value):
        with (self.root/'events.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps({'elapsed_seconds':round(time.monotonic()-self.started,3),**value},ensure_ascii=False,allow_nan=False)+'\n')

    def view(self,**kwargs):
        p=self.root/'views'/f'view_{len(self.views)+1:03d}.png'
        r=self.scene.render(p,**kwargs); self.views.append(r); write_json(self.root/'views.json',self.views)
        return r

    def execute(self,a):
        if self.tool_calls>=self.max_tools: raise ValueError('tool_limit')
        self.tool_calls+=1; action=a['action']; reason=a.get('reason','')
        if action=='view':
            if 'tiles' in a:
                from experiments.llm_first_arc_discovery.core import rasterize
                import numpy as np
                yy,xx=np.where(rasterize({'kind':'tiles','tiles':a['tiles']},(300,300)))
                a={**a,'bounds':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]}
                a.setdefault('scale',min(12,900//max(a['bounds'][2]-a['bounds'][0],a['bounds'][3]-a['bounds'][1])))
            v=self.view(**{k:a[k] for k in ('bounds','stretch','plane','scale','grid') if k in a})
            return v,[v]
        if action=='propose': r=self.store.propose(a['region'],reason,a.get('alternatives',''),a.get('uncertainty',''))
        elif action=='refine':
            params=dict(a.get('parameters',{}))
            if 'region' in a:
                if 'region' in params and params['region']!=a['region']: raise ValueError('conflicting region aliases')
                params['region']=a['region']
            r=self.store.refine(a['candidate_id'],a['operation'],params,reason)
        elif action=='measure': return self.store.measurements(self.store.mask(a['candidate_id'])),[]
        elif action=='union': r=self.store.union(a['candidate_ids'],reason)
        elif action=='split': r=self.store.split(a['candidate_id'],reason)
        elif action=='withdraw': return self.store.withdraw(a['candidate_id'],reason),[]
        elif action=='finish':
            if not reason.strip(): raise ValueError('finish requires scientific summary and uncertainties')
            pending=[r['version'] for r in self.store.candidates.values() if r['status']=='active' and r['version'] not in self.reviewed_versions]
            if pending: raise ValueError('visual review required for final versions: '+','.join(pending))
            self.status='completed'; self.summary=reason
            return {'status':'completed','active_candidates':[c for c,r in self.store.candidates.items() if r['status']=='active']},[]
        else: raise ValueError('unknown action')
        records=r if isinstance(r,list) else [r]
        views=[]
        for rec in records:
            views.append(rec['overlay'])
            bounds=rec['measurements']['bounds']; x0,y0,x1,y1=bounds
            bounds=[max(0,x0-8),max(0,y0-8),min(300,x1+8),min(300,y1+8)]
            scale=min(9,max(1,900//max(bounds[2]-bounds[0],bounds[3]-bounds[1])))
            views.append(self.view(bounds=bounds,scale=scale,mask=self.store.mask(rec['candidate_id']),grid=True))
        return r,views

    @staticmethod
    def image_content(views,text):
        content=[{'type':'text','text':text}]
        for v in views:
            content.extend([{'type':'text','text':json.dumps(public_receipt(v),ensure_ascii=False)},image_block(v['path'])])
        return content

    def run(self):
        self.started=time.monotonic()
        initial=[self.view(tiles=True),self.view(stretch='linear'),
                 self.view(bounds=[75,75,225,225],scale=6,grid=True),self.view(plane='rms',stretch='linear')]
        messages=[{'role':'system','content':PROMPT},{'role':'user','content':self.image_content(initial,'请独立观察这个匿名300x300原始天文视场，自主提出并调查可能的透镜结构。没有候选列表。') }]
        bad=0; no_progress=0
        try:
            for turn in range(1,self.max_calls+1):
                if time.monotonic()-self.started>self.max_seconds: self.status='time_limit'; break
                if self.tool_calls>=self.max_tools: self.status='tool_limit'; break
                if turn==self.max_calls: messages.append({'role':'user','content':'这是最后一次模型响应，请根据已观察证据finish，保留不确定性。'})
                write_json(self.root/f'request_{turn:02d}.json',{'messages':messages,'tools':TOOLS})
                self.model_calls+=1
                message,meta=self.client.complete(messages,tools=TOOLS)
                sent_hashes={im['sha256'] for im in meta.get('images',[])}
                # Mock fixtures do not certify visual review; tests use actual sent image hashes.
                for record in self.store.history:
                    if record['overlay']['sha256'] in sent_hashes: self.reviewed_versions.add(record['version'])
                self.metadata.append(meta); write_json(self.root/f'response_{turn:02d}.json',{'message':message,'metadata':meta})
                self.event({'kind':'model_response','turn':turn,'metadata':meta}); messages.append(message)
                calls=message.get('tool_calls') or []
                if not calls:
                    no_progress+=1
                    messages.append({'role':'user','content':'请使用arc_action实际执行所需操作或finish。纯文字不会生成Mask。'})
                    if no_progress>=2: self.status='no_progress_stop'; break
                    continue
                no_progress=0; result_views=[]
                for call in calls:
                    args={}
                    try:
                        if self.status=='completed': raise ValueError('already_finished')
                        if call['function']['name']!='arc_action': raise ValueError('unknown tool')
                        args=json.loads(call['function']['arguments']); result,images=self.execute(args)
                        bad=0; result_views+=images
                        self.event({'kind':'tool','id':call['id'],'arguments':args,'result':result})
                    except (ValueError,KeyError,TypeError,IndexError) as e:
                        bad+=1; result={'error':str(e),'no_change':'failed operation did not create a new candidate version'}
                        self.event({'kind':'tool_error','id':call['id'],'arguments':args,'result':result})
                    messages.append({'role':'tool','tool_call_id':call['id'],'content':json.dumps(public_receipt(result),ensure_ascii=False)})
                write_json(self.root/'candidates.json',self.store.candidates)
                if self.status=='completed': break
                if bad>=2: self.status='invalid_operation_stop'; break
                if result_views:
                    messages.append({'role':'user','content':self.image_content(result_views,'以下为实际工具生成的图像。红线是当前Mask边界，并非真实弧像标签；请核查位置、污染和范围，再自主决定下一步。')})
            if self.status=='running': self.status='call_limit'
        except Exception as e:
            self.status='provider_or_runtime_error'
            code=str(e) if type(e).__module__.startswith('expert_agent') else type(e).__name__
            self.event({'kind':'failure','error_code':code,'metadata':getattr(e,'metadata',{})})
            self.summary={'error_code':code}
        result=dict(status=self.status,summary=self.summary,model_calls=self.model_calls,tool_calls=self.tool_calls,
            elapsed_seconds=time.monotonic()-self.started,candidates=self.store.candidates,history=self.store.history,
            metadata=self.metadata,estimated_cost_rmb=sum(m.get('estimated_cost_rmb',0) for m in self.metadata),
            mask_origin='LLM region rasterized/refined by deterministic tools; no old model or human masks',
            prompt_sha256=sha(self.root/'prompt.txt'),tools_sha256=sha(self.root/'tools.json'))
        result['visually_reviewed_versions']=sorted(self.reviewed_versions)
        write_json(self.root/'result.json',result)
        return result
