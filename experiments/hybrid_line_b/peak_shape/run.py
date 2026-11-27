"""Offline real-pixel study. All proposals are saved; no LLM, truth lookup or promotion."""
from expert_agent.portable_fonts import portable_font
import json,hashlib,sys,importlib.metadata
from pathlib import Path
import numpy as np
from astropy.io import fits
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi
from expert_agent.autonomous_visual.evidence import load_context
from experiments.hybrid_line_b.joint_arc.geometry import investigate
from .tools import analyse

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def preview(arrays,target,study,path):
    y,x=np.where(target);x0=max(0,int(x.min())-7);x1=min(target.shape[1],int(x.max())+8);y0=max(0,int(y.min())-7);y1=min(target.shape[0],int(y.max())+8)
    scale=max(2,min(10,400//max(x1-x0,y1-y0)));font=portable_font('C:/Windows/Fonts/msyh.ttc',14)
    raw=arrays['data'][y0:y1,x0:x1];finite=np.isfinite(raw);lo,hi=np.percentile(raw[finite],[1,99.5]);den=max(float(hi-lo),1e-12)
    def panel(plane,masks):
        a=np.clip((np.nan_to_num(plane[y0:y1,x0:x1],nan=lo)-lo)/den,0,1);g=np.uint8(np.arcsinh(20*a)/np.arcsinh(20)*255)
        rgb=np.repeat(np.flipud(g)[:,:,None],3,axis=2);rgb=np.repeat(np.repeat(rgb,scale,0),scale,1)
        for mask,color in masks:
            edge=mask&~ndi.binary_erosion(mask,np.ones((3,3)));e=np.repeat(np.repeat(np.flipud(edge[y0:y1,x0:x1]),scale,0),scale,1);rgb[e]=color
        return Image.fromarray(rgb)
    panels=[('原始图+旧Mask（蓝）',panel(arrays['data'],[(target,(70,170,255))]))]
    for p in study['candidates']:
        panels.append((p['id']+' 留存绿/亮斑候选橙/新增粉',panel(arrays['data'],[(p['arc'],(70,220,150)),(p['compact'],(255,165,65)),(p['recovery'],(235,90,190))])))
    if study['fits']['residual'] is not None and study['fits']['residual']['measurement']['success']:panels.append(('局部成分扣除假设图（非新观测）',panel(arrays['data']-study['fits']['residual']['component'],[])))
    w,h=panels[0][1].size;cols=3;rows=(len(panels)+cols-1)//cols
    canvas=Image.new('RGB',(cols*w,rows*(h+38)+40),(25,29,34));d=ImageDraw.Draw(canvas)
    for i,(title,im) in enumerate(panels):
        px=(i%cols)*w;py=(i//cols)*(h+38);canvas.paste(im,(px,py+38));d.text((px+5,py+8),title,font=font,fill='white')
    d.text((6,canvas.height-30),f'原生范围[{x0},{y0},{x1},{y1}] y向上；分区候选，不确认污染或真实弧恢复',font=font,fill='white');canvas.save(path)

def save_case(root,name,arrays,target,point,psf,track,extrapolated,blocked=None,truth=None):
    out=root/name;out.mkdir(exist_ok=False)
    a=analyse(arrays,target,point,psf,distance_map=track,extrapolated=extrapolated,blocked=blocked)
    planes=dict(data=arrays['data'],rms=arrays['rms'],residual=arrays['residual'],original=target)
    summary=dict(case=name,status=a['status'],extrapolated=extrapolated,point=point,PSF=psf,contamination_confirmed=False,
        fits={k:v['measurement'] if v is not None else None for k,v in a['fits'].items()},candidates=[],API_calls=0)
    for key,value in a['fits'].items():
        if value is not None:planes[key+'_compact_model']=value['component'];planes[key+'_conditional_background']=value['background']
    for i,p in enumerate(a['candidates']):
        tag='Q'+str(i+1);counts=p['counts'];row=dict(id=tag,contour_sigma=p['contour_sigma'],counts=counts)
        if truth is not None:
            row['synthetic']=dict(arc_dominant_pixels_assigned_compact=int((truth['arc']&p['compact']).sum()),
                compact_dominant_pixels_in_compact=int((truth['compact']&p['compact']).sum()),
                recovery_true_arc_dominant=int((p['recovery']&truth['arc']).sum()),recovery_outside_known_arc=int((p['recovery']&~truth['arc']).sum()))
        for key in ('arc','compact','recovery'):
            mask=p[key];planes[tag+'_'+key]=mask
            fp=out/(tag+'_'+key+'.fits');fits.PrimaryHDU(mask.astype('uint8')).writeto(fp)
            with fits.open(fp,memmap=False) as hdul:assert np.array_equal(hdul[0].data,mask)
        for t,m in p['recovery_sensitivity'].items():planes[tag+'_recovery_'+t]=m
        for t,m in p['ambiguous_overlap'].items():planes[tag+'_ambiguous_overlap_'+t]=m
        for t,m in p['recovery_amplitude_sensitivity'].items():planes[tag+'_amplitude_'+t]=m
        assert not (p['arc']&p['compact']).any() and np.array_equal(p['arc']|p['compact'],target)
        summary['candidates'].append(row)
    np.savez_compressed(out/'arrays.npz',**planes);preview(arrays,target,a,out/'preview.png')
    summary['arrays_sha256']=sha(out/'arrays.npz');summary['preview_sha256']=sha(out/'preview.png');write(out/'summary.json',summary)
    return summary

def main():
    lane=Path(__file__).resolve().parents[3];root=lane/'outputs/hybrid_line_b/peak_shape_20261127_final';root.mkdir(exist_ok=False)
    manifest=json.loads((lane/'outputs/hybrid_line_b/scoped_handoff_retry_20261126/inputs_manifest.json').read_text(encoding='utf8'))
    row=next(r for r in manifest['cases'] if r['case']=='C104');assert sha(row['bundle_path'])==row['bundle_sha256']
    bundle=json.loads(Path(row['bundle_path']).read_text(encoding='utf8'));ctx=load_context(bundle)
    raw=next(Path(p) for p,h in manifest['source_files'].items() if h==row['raw_fits_sha256'] and str(p).lower().endswith('.fits'))
    assert sha(raw)==row['raw_fits_sha256']
    with fits.open(raw,memmap=False) as hdul:
        assert np.array_equal(hdul['VIS_FLUX'].data,ctx['arrays']['data'],equal_nan=True)
        assert np.array_equal(hdul['VIS_RMS'].data,ctx['arrays']['rms'],equal_nan=True)
    paths=list(Path(__file__).parent.glob('*.py'))+[lane/p for p in ('experiments/hybrid_line_b/joint_arc/tools.py','experiments/hybrid_line_b/joint_arc/geometry.py','experiments/hybrid_line_b/arc_deblend/geometry.py','experiments/hybrid_line_b/scoped_handoff/tools.py','experiments/llm_first_arc_discovery/core.py','src/expert_agent/autonomous_visual/evidence.py')]
    sources={str(p.relative_to(lane)):sha(p) for p in paths}
    for rel,h in sources.items():
        dest=root/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((lane/rel).read_bytes());assert sha(dest)==h
    masks={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
    target=masks['S1'];refs=masks['S2']|masks['S3'];other=np.logical_or.reduce([m for s,m in masks.items() if s!='S1'])
    geometry=investigate(target,refs,[151,162],ctx['arrays'],ctx['psf'])
    write(root/'protocol.json',dict(raw_fits_sha256=row['raw_fits_sha256'],bundle_sha256=row['bundle_sha256'],
        target='S1',references=['S2','S3'],point=[151,162],geometry=geometry['geometry'],
        methods='bounded local Gaussian+affine background, soft_l1; fixed contour sigma1/1.5/2; raw and residual conditional signal thresholds2/3/4; amplitude0.8/1.0/1.2 stress sweep (not confidence interval)',
        sources=sources,raw_path=str(raw),raw_fits_verified=True,
        python=sys.version,packages={k:importlib.metadata.version(k) for k in ('numpy','scipy','astropy','Pillow')},
        no_reference_loaded=True,API_calls=0,old_mask_modified=False,scientific_acceptance=None))
    rows=[save_case(root,'C104',ctx['arrays'],target,[151,162],ctx['psf'],geometry.get('distance_map'),True,other)]
    yy,xx=np.indices((64,64));radius=np.hypot(xx-32,yy-28);arc=10*np.exp(-.5*((radius-15)/1.1)**2)*(yy>28)
    peak=35*np.exp(-.5*(((xx-34)/1.4)**2+((yy-46)/1.8)**2))
    for name,component,intrinsic in [('synthetic_overlap',peak,False),('intrinsic_arc_knot',peak,True),('clean_arc',np.zeros_like(peak),True)]:
        signal=arc+component;data=signal+np.random.default_rng(271127).normal(0,.3,signal.shape);m=signal>6
        truth=dict(arc=(signal>1) if intrinsic else ((arc>component)&(arc>1)),compact=np.zeros(m.shape,bool) if intrinsic else ((component>=arc)&(component>1)))
        rows.append(save_case(root,name,dict(data=data,residual=data,rms=np.ones(m.shape)),m,[34,46],3.5,abs(radius-15),True,truth=truth))
    with np.load(root/'synthetic_overlap/arrays.npz',allow_pickle=False) as a,np.load(root/'intrinsic_arc_knot/arrays.npz',allow_pickle=False) as b:
        assert np.array_equal(a['data'],b['data'])
    write(root/'summary.json',dict(cases=rows,API_calls=0,cost_RMB=0,all_fits_readback_verified=True,control_pair_identical_pixels=True,
        limitation='Synthetic truth only. C104 no confirmed full pixel truth; multiple fits/contours do not establish unrelated source identity. Raw and residual same exposure. Recovery is conditional and RMS omits model uncertainty.'))
    cards=''.join('<h2>'+r['case']+'</h2><img style="width:100%;max-width:1200px" src="'+r['case']+'/preview.png"><pre>'+json.dumps(r,ensure_ascii=False,indent=2)+'</pre>' for r in rows)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>亮斑形状与条件恢复</title><body style="font:15px system-ui;background:#f5f5f7;color:#243341;max-width:1250px;margin:30px auto"><h1>形状分区与条件恢复：离线工具候选</h1><p>橙色不是已确认污染；粉色不是已确认恢复弧。两块均保留，不修改旧Mask；0次模型调用。原图与残差同曝光相关。</p><p>污染叠加与弧上亮结对照使用完全相同的像素，因此形状工具无法单独判断物理归属。干净弧也会被拟合成一个成分，且触及拟合参数边界。不能把切分候选直接作为污染排除。</p>'+cards,encoding='utf8')
    print(json.dumps(dict(root=str(root),real=rows[0]),ensure_ascii=False))
if __name__=='__main__':main()
