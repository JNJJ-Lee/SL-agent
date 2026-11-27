"""Prepare local bindings, synthetic visual capability probe, and bounded live runs."""
from pathlib import Path
import argparse
import json
import platform
import time
import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw
from experiments.llm_first_arc_discovery.core import RawScene, View, write_json, sha, tile_guide
from experiments.llm_first_arc_discovery.runtime import Discovery, PROMPT, TOOLS
from expert_agent.visual_workflow.client import VisionClient, VisionConfig, image_block
from expert_agent.core.llm_client import config_root, has_key, BudgetLedger

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/llm_first_arc_discovery_20261126'
CASES=['C006','C048','C104','C250']


def read(p): return json.loads(Path(p).read_text(encoding='utf8'))


def protected():
    roots=['src/expert_agent','docs/knowledge_base/M2_0_20261125','outputs/M2_0_20261125']
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for d in roots for p in (ROOT/d).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'inference_manifest.json').exists(): raise FileExistsError('prepared input already exists')
    records=[]; refs=[]
    for alias in CASES:
        base=ROOT/'outputs/local_structure_annotation_20261103/drawings'/alias
        docs=[(p,read(p)) for p in base.glob('*.json')]; parents={r.get('parent_revision') for p,r in docs}
        heads=[(p,r) for p,r in docs if r['revision'] not in parents]
        if len(heads)!=1: raise ValueError('ambiguous reference head')
        p,r=heads[0]; binding=r['binding']
        s=RawScene.load(binding['original_path'],binding['original_sha256'])
        records.append({'alias':alias,'raw_fits':s.provenance['raw_fits'],'raw_sha256':s.provenance['raw_sha256']})
        refs.append(dict(alias=alias,path=str(p.resolve()),sha256=sha(p),status=r['status'],scope=r['scope'],
            unlabeled_pixels=r['unlabeled_pixels'],objects=[{k:o[k] for k in ('id','kind','extent')} for o in r['objects']],
            coordinate_system=r['coordinate_system'],original_sha256=binding['original_sha256'],local_only=True))
        s.render(OUT/'previews'/f'{alias}_raw.png',grid=True)
    write_json(OUT/'inference_manifest.json',{'schema':'raw_fits_only_v1','cases':records})
    write_json(OUT/'evaluation_private'/'reference_manifest.json',{'references':refs,'never_sent_to_model':True,'not_full_arc_ground_truth':True})
    write_json(OUT/'protected_before.json',protected())
    import scipy,astropy,PIL,skimage
    write_json(OUT/'environment.json',dict(python=platform.python_version(),versions={m.__name__:m.__version__ for m in [np,scipy,astropy,PIL,skimage]},key_available=has_key(),
        configured_model='deepseek-flash',endpoint='https://api.deepseek.com/chat/completions',new_total_budget_rmb=20,
        official_sources=['https://api-docs.deepseek.com/guides/vision/','https://api-docs.deepseek.com/quick_start/pricing/'],
        official_checked_date='2026-11-26',price_usd_per_million_peak={'input':.30,'output':1.20},exchange_estimate=7.5,safety_factor=1.2))
    config=VisionConfig(enabled=True,budget_rmb=20,experiment_id='llm-first-arc-discovery-20261126',max_calls=8,max_output_tokens=4096)
    config.save(OUT/'budget')
    write_json(OUT/'protocol.json',dict(cases=CASES,repeats=['C006','C250'],max_model_calls_per_session=8,max_tool_calls_per_session=16,
        max_seconds_per_session=900,total_budget_rmb=20,expected_cost_rmb=[1,6],
        input_manifest_sha256=sha(OUT/'inference_manifest.json'),source={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')},
        reference_feedback_during_discovery=False,fee_basis='peak rates, all input treated cache miss, 7.5 CNY/USD estimate and 20% margin; not provider invoice'))
    print(json.dumps({'prepared':CASES,'key_available':has_key(),'budget_rmb':20}))


def client():
    return VisionClient(VisionConfig.load(OUT/'budget'),root=OUT/'budget',credentials_root=config_root())


def probe(attempt=1,grid=False,tiles=False):
    root=OUT/('capability_probe' if attempt==1 else f'capability_probe_attempt{attempt}')
    root.mkdir(exist_ok=False)
    # Native y-up array; PNG flips exactly once. Answers stay local, never in request.
    a=np.zeros((300,300,3),np.uint8); yy,xx=np.indices((300,300))
    a[(xx-68)**2+(yy-219)**2<=9**2]=[255,80,40]
    a[54:97,188:231]=[40,200,255]
    full=Image.fromarray(np.flipud(a)).resize((900,900),Image.Resampling.NEAREST)
    crop=Image.fromarray(np.flipud(a[160:260,20:120])).resize((800,800),Image.Resampling.NEAREST)
    if grid:
        for im,bounds,scale in [(full,(0,0,300,300),3),(crop,(20,160,120,260),8)]:
            draw=ImageDraw.Draw(im); v=View(bounds,scale); x0,y0,x1,y1=bounds
            for x in range(((x0+24)//25)*25,x1,25):
                u,_=v.to_display(x,y0); draw.line([(u,0),(u,im.height-1)],fill=(70,100,100)); draw.text((u+2,2),str(x),fill='yellow')
            for y in range(((y0+24)//25)*25,y1,25):
                _,vv=v.to_display(x0,y); draw.line([(0,vv),(im.width-1,vv)],fill=(70,100,100)); draw.text((2,vv+2),str(y),fill='yellow')
    if tiles: full=tile_guide(full)
    full.save(root/'full.png')
    crop.save(root/'crop.png')
    prompt='''视觉与坐标校验。图1是300x300原始像素放大3倍的全图；图2是同一图像原始范围[x0=20,y0=160,x1=120,y1=260)裁剪后放大8倍。原始x向右、y向上，像素中心0..299；PNG从左上显示。仅从像素判断，不要编造。返回JSON：{"full_circle_center":[x,y],"crop_circle_center_native":[x,y],"blue_rectangle_bounds":[x0,y0,x1,y1],"description":"实际看到的形状"}。框使用原始整数半开边界。所有坐标都在300x300原图上。'''
    if grid: prompt+=' 图内网格黄色数字标原始坐标，每25原始像素一格；网格只是坐标尺，没有标注物体位置。'
    if tiles:
        prompt='''只从图像识别固定网格。图1是原始300x300的全图；图2是同一图原始[20,160,120,260)放大。Txy为全图均匀50x50坐标格，x向右y向上，每格左上角有编号，不是对象候选。请返回JSON：{"orange_center_tile":"Txy","blue_center_tile":"Txy","same_orange_in_crop":true,"description":"观察到的形状"}。按形状中心所属格选编号，不要精确估计点坐标。'''
    messages=[{'role':'user','content':[{'type':'text','text':prompt},image_block(root/'full.png'),image_block(root/'crop.png')]}]
    write_json(root/'request.json',{'messages':messages})
    start=time.monotonic()
    try:
        message,meta=client().complete(messages)
        write_json(root/'response.json',{'message':message,'metadata':meta})
        content=message['content'].strip()
        if content.startswith('```'): content=content.split('\n',1)[1].rsplit('```',1)[0]
        answer=json.loads(content); center=np.array([68,219])
        if tiles:
            errors=None; iou=None
            passed=answer.get('orange_center_tile')=='T14' and answer.get('blue_center_tile')=='T41' and answer.get('same_orange_in_crop') is True
        else:
            errors=[float(np.linalg.norm(np.asarray(answer[k],float)-center)) for k in ['full_circle_center','crop_circle_center_native']]
            b=np.asarray(answer['blue_rectangle_bounds'],float); true=np.array([188,54,231,97])
            inter=np.maximum(0,np.minimum(b[2:],true[2:])-np.maximum(b[:2],true[:2])).prod()
            union=np.maximum(0,b[2:]-b[:2]).prod()+43*43-inter; iou=float(inter/union) if union>0 else 0
            passed=max(errors)<=5 and iou>=.6
        result=dict(status='passed' if passed else 'failed_localization',point_errors_native_pixels=errors,rectangle_iou=iou,mode='coarse_tile_selection' if tiles else 'numeric_localization',
            answer=answer,metadata=meta,grid=grid,elapsed_seconds=time.monotonic()-start,
            limitation='one synthetic two-view smoke test; not astronomical segmentation accuracy or general coordinate reliability')
    except Exception as e:
        result=dict(status='failed',error_code=str(e) if type(e).__module__.startswith('expert_agent') else type(e).__name__,metadata=getattr(e,'metadata',{}))
    write_json(root/'result.json',result)
    if result['status']=='passed': write_json(OUT/'capability_gate.json',{'result_path':str((root/'result.json').relative_to(OUT)),'result_sha256':sha(root/'result.json')})
    print(json.dumps(result,ensure_ascii=True))


def check_inference_freeze(root,protocol):
    root=Path(root)
    if (root/'predictions_sealed.json').exists(): raise ValueError('batch sealed; use a new protocol and output directory')
    if sha(root/'inference_manifest.json')!=protocol['input_manifest_sha256']: raise ValueError('inference manifest changed')


def live(alias,repeat):
    gate=read(OUT/'capability_gate.json'); gate_path=OUT/gate['result_path']
    if sha(gate_path)!=gate['result_sha256'] or read(gate_path)['status']!='passed': raise ValueError('visual localization gate not passed')
    protocol=read(OUT/'protocol.json')
    check_inference_freeze(OUT,protocol)
    for name,digest in protocol['source'].items():
        if Path(name).name.startswith('test_'): continue
        if sha(ROOT/name)!=digest: raise ValueError('frozen experiment source changed: '+name)
    row=next(r for r in read(OUT/'inference_manifest.json')['cases'] if r['alias']==alias)
    scene=RawScene.load(row['raw_fits'],row['raw_sha256'])
    r=Discovery(scene,OUT/'runs'/f'{alias}_r{repeat}',client()).run()
    print(json.dumps({k:r[k] for k in ['status','model_calls','tool_calls','elapsed_seconds','estimated_cost_rmb']},ensure_ascii=True),flush=True)


def seal():
    if (OUT/'predictions_sealed.json').exists(): raise FileExistsError('existing prediction seal must not be overwritten')
    files={str(p.relative_to(OUT)):sha(p) for d in [OUT/'runs',*OUT.glob('capability_probe*')] for p in d.rglob('*') if p.is_file()}
    write_json(OUT/'predictions_sealed.json',{'files':files,'reference_evaluation_started':False})
    before=read(OUT/'protected_before.json'); after=protected()
    write_json(OUT/'isolation_verification.json',{'protected_count':len(before),'changed':[p for p,h in before.items() if after.get(p)!=h],
        'new_protected_files':sorted(set(after)-set(before)), 'raw_inputs':[{'alias':r['alias'],'hash_matches':sha(r['raw_fits'])==r['raw_sha256']} for r in read(OUT/'inference_manifest.json')['cases']]})
    print(json.dumps({'sealed_files':len(files),'protected_changed':sum(after.get(p)!=h for p,h in before.items())}))


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['prepare','probe','live','seal']); ap.add_argument('--case',choices=CASES); ap.add_argument('--repeat',type=int,choices=[1,2],default=1); ap.add_argument('--attempt',type=int,default=1); ap.add_argument('--grid',action='store_true'); ap.add_argument('--tiles',action='store_true')
    args=ap.parse_args()
    if args.mode=='prepare': prepare()
    elif args.mode=='probe': probe(args.attempt,args.grid,args.tiles)
    elif args.mode=='live': live(args.case,args.repeat)
    else: seal()
