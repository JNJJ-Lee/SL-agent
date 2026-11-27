"""Frozen-input offline trial, never a DeepSeek run or automatic mask update."""
from expert_agent.portable_fonts import portable_font
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from astropy.io import fits
from PIL import Image,ImageDraw,ImageFont
from expert_agent.autonomous_visual.evidence import load_context
from .tools import analyse

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def preview(arrays,target,compact,study,path):
    y,x=np.where(target);x0=max(0,int(x.min())-6);x1=min(target.shape[1],int(x.max())+7);y0=max(0,int(y.min())-6);y1=min(target.shape[0],int(y.max())+7)
    raw=arrays['data'][y0:y1,x0:x1];lo,hi=np.percentile(raw[np.isfinite(raw)],[1,99.5]);g=np.uint8(np.arcsinh(20*np.clip((raw-lo)/max(hi-lo,1e-9),0,1))/np.arcsinh(20)*255)
    scale=max(2,min(12,360//max(g.shape)));font=portable_font('C:/Windows/Fonts/msyh.ttc',14)
    from scipy import ndimage as ndi
    def panel(masks):
        rgb=np.repeat(np.flipud(g)[:,:,None],3,2);rgb=np.repeat(np.repeat(rgb,scale,0),scale,1)
        for mask,color in masks:
            edge=mask&~ndi.binary_erosion(mask,np.ones((3,3)))
            e=np.repeat(np.repeat(np.flipud(edge[y0:y1,x0:x1]),scale,0),scale,1);rgb[e]=color
        return Image.fromarray(rgb)
    green=(70,220,150);orange=(255,165,65);pink=(235,90,190)
    panels=[('原图 + 旧Mask（蓝）',panel([(target,(70,170,255))])),
        ('只分亮斑：橙 / 余部：绿',panel([(target&~compact,green),(compact,orange)]))]
    if study.get('candidates'):
        for q in study['candidates']:
            title=('仅按形态' if q['method']=='morphology_only' else '偏离且弱信号')+f" {q['width_psf']}PSF；移出{q['counts']['attachment']}px"
            panels.append((title,panel([(q['kept'],green),(q['compact'],orange),(q['attachment'],pink)])))
    w,h=panels[0][1].size;out=Image.new('RGB',(3*w,2*(h+40)+45),(25,29,34));d=ImageDraw.Draw(out)
    for i,(title,im) in enumerate(panels):
        px=i%3*w;py=i//3*(h+40);d.text((px+4,py+10),title,font=font,fill='white');out.paste(im,(px,py+40))
    d.text((5,out.height-33),'粉=附着部分候选，橙=亮斑候选；都单独保存，不证明噪声，不回写旧Mask。',font=font,fill='white');out.save(path)

def save(root,name,arrays,target,compacts,refs,point,psf,background=None,truth=None):
    directory=root/name;directory.mkdir();rows=[]
    planes={k:np.asarray(arrays[k]) for k in ('data','residual','rms')};planes.update(original=target,references=refs)
    nominal=None
    for contour,compact in compacts.items():
        study=analyse(arrays,target,compact,refs,point,psf,background=background)
        if contour=='1.5':nominal=(compact,study)
        row=dict(contour_sigma=contour,status=study['status'],geometry_external=study['geometry_external'],geometry_joint=study.get('geometry_joint'),
            unaffected_target_pixels=study.get('unaffected_target_pixels'),background_source=study.get('background_source'),candidates=[])
        for i,q in enumerate(study['candidates']):
            tag='shape'+contour+'_Q'+str(i+1)
            r=dict(id=tag,method=q['method'],width_psf=q['width_psf'],counts=q['counts'],contamination_confirmed=False)
            for key in ('kept','compact','attachment','geometry_disagreement'):
                planes[tag+'_'+key]=q[key];fp=directory/(tag+'_'+key+'.fits');fits.PrimaryHDU(q[key].astype('uint8')).writeto(fp)
                with fits.open(fp,memmap=False) as hdul:assert np.array_equal(hdul[0].data,q[key])
            assert np.array_equal(q['kept']|q['compact']|q['attachment'],target)
            assert sum(int(q[k].sum()) for k in ('kept','compact','attachment'))==int(target.sum())
            if truth is not None:
                r['synthetic_only']=dict(real_signal_in_attachment=int((q['attachment']&truth).sum()),
                    real_signal_in_compact=int((q['compact']&truth).sum()),non_source_pixels_in_attachment=int((q['attachment']&~truth).sum()))
            row['candidates'].append(r)
        for key in ('distance_external','distance_joint','nominal_pixel_snr','nominal_coherent_snr','raw_contrast_snr','raw_coherent_snr','training'):
            if key in study:planes['shape'+contour+'_'+key]=study[key]
        rows.append(row)
    if nominal is None:nominal=(next(iter(compacts.values())),study)
    preview(arrays,target,*nominal,directory/'preview.png')
    np.savez_compressed(directory/'arrays.npz',**planes)
    result=dict(case=name,variants=rows,preview_sha256=sha(directory/'preview.png'),arrays_sha256=sha(directory/'arrays.npz'),
        API_calls=0,nominal_display_contour='1.5 fixed in advance; not selected using reference truth',all_parts_retained=True)
    write(directory/'summary.json',result);return result

def main(name):
    lane=Path(__file__).resolve().parents[3];base=lane/'outputs/hybrid_line_b';old=base/'peak_shape_20261127_final'
    if not name.replace('_','').isalnum():raise ValueError('Simple output name required')
    root=base/name;root.mkdir(exist_ok=False)
    protocol=json.loads((old/'protocol.json').read_text(encoding='utf8'));prior=json.loads((old/'C104/summary.json').read_text(encoding='utf8'))
    assert sha(old/'C104/arrays.npz')==prior['arrays_sha256']
    manifest=json.loads((base/'scoped_handoff_retry_20261126/inputs_manifest.json').read_text(encoding='utf8'));row=next(r for r in manifest['cases'] if r['case']=='C104')
    assert sha(row['bundle_path'])==row['bundle_sha256']
    bundle=json.loads(Path(row['bundle_path']).read_text(encoding='utf8'));ctx=load_context(bundle)
    masks={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
    assert sha(protocol['raw_path'])==protocol['raw_fits_sha256']
    with np.load(old/'C104/arrays.npz',allow_pickle=False) as a:
        arrays={k:a[k].copy() for k in ('data','rms','residual')};target=a['original'].copy();bg=a['data_conditional_background'].copy()
        assert np.array_equal(target,masks['S1'])
        compacts={c:a[q+'_compact'].copy() for c,q in [('1.0','Q1'),('1.5','Q2'),('2.0','Q3')]}
    with fits.open(protocol['raw_path'],memmap=False) as hdul:
        assert np.array_equal(hdul['VIS_FLUX'].data,arrays['data'],equal_nan=True)
        assert np.array_equal(hdul['VIS_RMS'].data,arrays['rms'],equal_nan=True)
    psf=prior['PSF'];assert psf==ctx['psf']
    rows=[save(root,'C104',arrays,target,compacts,masks['S2']|masks['S3'],protocol['point'],psf,bg)]
    # Fixed synthetic controls: masks are deliberately constructed, not detector outputs.
    y,x=np.indices((64,64));ring=(abs(np.hypot(x-32,y-30)-15)<1.2)&(y>=30)
    compact=(x-32)**2+(y-51)**2<5;bridge=(abs(x-32)<2)&(y>=45)&(y<=51)
    target=(ring&(x>=23)&(x<=41))|compact|bridge;refs=ring&~target
    for case,strong,intrinsic in [('noise_bridge',False,False),('intrinsic_knot_same_pixels',False,True),('bright_real_branch',True,True),('clean_arc',False,True)]:
        clean=case=='clean_arc';signal=ring*8.+(0 if clean else compact*15.+bridge*(10. if strong else .1))
        data=signal+np.random.default_rng(271127).normal(0,1.,ring.shape)
        m=target if not clean else ring&(x>=23)&(x<=41)
        comp=compact if not clean else m&(abs(x-32)<3)
        truth=(ring|(compact if intrinsic and not clean else False)|(bridge if strong else False))
        rows.append(save(root,case,dict(data=data,residual=data,rms=np.ones(ring.shape)),m,{'1.5':comp},ring&~m,[32,51] if not clean else [32,45],3.,np.zeros(ring.shape),truth))
    # A broader gap tests whether compact PSF wings cause a conservative abstention.
    compact=(x-32)**2+(y-58)**2<5;bridge=(abs(x-32)<2)&(y>=45)&(y<=58)
    target=(ring&(x>=23)&(x<=41))|compact|bridge
    signal=ring*8.+compact*15.+bridge*.1
    data=signal+np.random.default_rng(271127).normal(0,1.,ring.shape)
    rows.append(save(root,'long_noise_bridge',dict(data=data,residual=data,rms=np.ones(ring.shape)),target,{'1.5':compact},ring&~target,[32,58],3.,np.zeros(ring.shape),ring))
    sources={str(p.relative_to(lane)):sha(p) for p in list(Path(__file__).parent.glob('*.py'))+[lane/'experiments/hybrid_line_b/joint_arc/geometry.py',lane/'experiments/hybrid_line_b/arc_deblend/geometry.py']}
    for rel,h in sources.items():
        dest=root/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((lane/rel).read_bytes());assert sha(dest)==h
    write(root/'protocol.json',dict(raw_fits_sha256=protocol['raw_fits_sha256'],prior_arrays_sha256=prior['arrays_sha256'],
        source_protocol_sha256=sha(old/'protocol.json'),raw_FITS_verified=True,sources=sources,API_calls=0,cost_RMB=0,old_mask_modified=False,
        nominal_contour=1.5,width_psf=[1.,1.5],point=protocol['point'],psf=psf,
        signal_rule='off both reference tracks, residual/raw contrast <2 nominal RMS AND PSF-scale coherent SNR<3 in both. No calibration, no noise proof.',
        fit_guard='compact mask plus PSF-radius query disc; other target support included in sensitivity fit, external fit remains separate',
        note='No neural model or LLM called. Synthetic labels evaluated after candidates; manually constructed masks are not detection performance.'))
    write(root/'summary.json',dict(cases=rows,API_calls=0,cost_RMB=0,scientific_accuracy=None))
    cards=''
    for r in rows:
        cards+='<h2>'+r['case']+'</h2><img src="'+r['case']+'/preview.png"><table><tr><th>亮斑范围</th><th>弧带半宽</th><th>试法</th><th>亮斑/附着/保留 像素</th><th>两轨迹意见不一致</th></tr>'
        for v in r['variants']:
            for q in v['candidates']:
                c=q['counts'];cards+=f"<tr><td>{v['contour_sigma']}</td><td>{q['width_psf']} PSF</td><td>{'仅按形态' if q['method']=='morphology_only' else '偏离且弱信号'}</td><td>{c['compact']} / {c['attachment']} / {c['kept']}</td><td>{c['geometry_disagreement']}</td></tr>"
        cards+='</table><details><summary>完整测量与合成真值损伤</summary><pre>'+json.dumps(r,ensure_ascii=False,indent=2)+'</pre></details>'
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>弧主干与附着结构调查</title><style>body{font:16px system-ui;background:#f5f5f7;color:#243341;max-width:1250px;margin:30px auto;padding:16px}img{width:100%;max-width:1050px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:left}pre{white-space:pre-wrap}</style><h1>能否剪掉“戒指托”？</h1><p>这是事后离线工具试验，0次LLM、0元；未改旧Mask，未选定方案。图中橙=亮斑候选，粉=附着部分候选，绿=保留支持。所有部分单独保存，颜色不是物理身份。</p><p>仅按形态：在两种参考轨迹的弧带外提出剪除候选。偏离且弱信号：还要求单像素和PSF尺度下的名义信号均弱。1/1.5 PSF半宽和1/1.5/2亮斑轮廓为固定敏感性试验，不是训练得到的可靠阈值；外推仍未被证明。原图和残差同曝光，非独立证据。</p><p>主图固定展示1.5亮斑轮廓；表内保留全部。粉色越少不等于越正确，绿线顺滑也不能证明是真实弧。合成对照的Mask人为构造；不提供真实样本准确率。</p>'+cards,encoding='utf8')
    print(json.dumps(dict(root=str(root),counts=[v['candidates'] for v in rows[0]['variants']]),ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='arc_attachments_20261127');main(parser.parse_args().name)
