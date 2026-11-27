"""Offline acceptance on existing inputs. Never imports a client or human labels."""
from expert_agent.portable_fonts import portable_font
import json,time,html
from pathlib import Path
import numpy as np
from astropy.io import fits
from PIL import Image,ImageDraw,ImageFont
from expert_agent.autonomous_visual.algorithms import file_sha
from expert_agent.core.llm_client import atomic_json
from .arc_deblend.run import workspace
from .attachment_active.tools import ActiveTools
from .global_tools import brief,review_closeout
from .global_consensus import stitch_scope


def picture(state,row,path):
    union=np.logical_or.reduce([state.masks[k] for k in state.active]);y,x=np.where(union)
    cx,cy=state.center;bounds=[max(0,int(min(x.min(),cx-25))-5),max(0,int(min(y.min(),cy-25))-5),
        min(300,int(max(x.max(),cx+25))+6),min(300,int(max(y.max(),cy+25))+6)]
    base=state.scene.render(path.with_name(path.stem+'_raw.png'),bounds=bounds,scale=6,grid=True)
    image=Image.open(base['path']).convert('RGB');a=np.array(image);x0,y0,x1,y1=bounds
    for sid in state.active:
        m=state.masks[sid][y0:y1,x0:x1]
        # translucent exact pixels; two colors denote membership, never certainty.
        mm=np.repeat(np.repeat(np.flipud(m),6,0),6,1)
        color=np.array([55,210,170] if sid in row['members'] else [240,150,65])
        a[mm]=(.45*a[mm]+.55*color).astype('uint8')
    image=Image.fromarray(a);d=ImageDraw.Draw(image);font=portable_font('C:/Windows/Fonts/arial.ttf',14)
    def display(x,y):return ((x-x0)*6,(y1-1-y)*6)
    for sid in state.active:
        yy,xx=np.where(state.masks[sid]);xy=display(float(xx.mean()),float(yy.mean()))
        d.text(xy,sid,font=font,fill='white',stroke_width=1,stroke_fill='black')
    px,py=display(cx,cy);d.line((px-6,py,px+6,py),fill='cyan',width=2);d.line((px,py-6,px,py+6),fill='cyan',width=2)
    if row['family']=='arc_band':
        f=row['fit'];t=np.linspace(0,2*np.pi,361);pa=np.radians(f['angle_deg']);u=f['radius_px']*np.cos(t);v=f['radius_px']*f['axis_ratio']*np.sin(t)
        xs=cx+u*np.cos(pa)-v*np.sin(pa);ys=cy+u*np.sin(pa)+v*np.cos(pa)
        d.line([display(x,y) for x,y in zip(xs,ys)],fill=(255,235,90),width=1)
    image.save(path)


def main():
    lane=Path(__file__).resolve().parents[2];base=lane/'outputs/hybrid_line_b';out=base/'global_consensus_20261128_final'
    out.mkdir(exist_ok=False);start=time.monotonic()
    manifest=json.loads((base/'attachment_active_20261127/inputs_manifest.json').read_text(encoding='utf8'))
    historical=json.loads((base/'attachment_active_20261127/combined_summary.json').read_text(encoding='utf8'))
    sources={str(p.relative_to(lane)):file_sha(p) for p in (Path(__file__),Path(__file__).with_name('global_consensus.py'),Path(__file__).with_name('global_tools.py'),Path(__file__).parent/'attachment_active/tools.py')}
    report=dict(API_calls=0,paid_RMB=0,new_samples=0,sources=sources,method='uncalibrated morphology candidate search, not lens modeling',cases={})
    sections=[]
    for case in ('C007','C005','C250'):
        row=next(r for r in manifest['cases'] if r['case']==case)
        if file_sha(row['bundle_path'])!=row['bundle_sha256']:raise ValueError('Frozen bundle changed')
        root=out/case;state,old=workspace(lane,row,root);tools=ActiveTools(state,old.bundle,lane)
        packet=tools.packet('system');candidates=tools.global_candidates()
        # This is a PROGRAM view of an offline packet, not an LLM request.
        atomic_json(root/'offline_packet.json',dict(text=packet['text'],images=packet['images'],not_sent_to_LLM=True))
        oldrow=next(r for r in historical['cases'] if r['case']==case)
        oldstate=json.loads((base/oldrow['dataset']/'runs'/oldrow['run']/'state.json').read_text(encoding='utf8'))
        selected=oldrow['evaluation']['system']['final_ids'];relations=oldstate['relations']
        members={h:[s for i in ii for s in relations['images'][i]] for h,ii in relations['systems'].items()}
        audit=review_closeout(candidates,selected,[],members)
        old_iids=oldrow['evaluation']['stitch']['final_ids']
        checks={i:stitch_scope(state.masks,state.center,tools._psf(),relations['images'][i]) for i in old_iids if len(relations['images'][i])>1}
        records=[];cards=[]
        for n,c in enumerate(candidates,1):
            pic=root/f'proposal_{n:02d}.png';picture(state,c,pic)
            support=np.logical_or.reduce([state.masks[s] for s in c['members']]);header=fits.Header();header['BUNIT']='mask'
            fits.PrimaryHDU(support.astype('uint8'),header).writeto(root/f'proposal_{n:02d}.fits')
            with fits.open(root/f'proposal_{n:02d}.fits') as hdus:
                assert np.array_equal(hdus[0].data,support)
            record={**c,'preview':str(pic.relative_to(out)),'mask':str((root/f'proposal_{n:02d}.fits').relative_to(out))}
            records.append(record)
            label=f"{n}. {c['family']} · {' + '.join(c['members'])}"
            cards.append(f'<article><h3>{html.escape(label)}</h3><a href="{record["preview"]}"><img src="{record["preview"]}"></a><p>本方案之外：{html.escape(", ".join(c["outside_members"])) or "无"}。未删除这些结构。</p><p>方位覆盖{c["angular_coverage_deg"]:.1f}°；中心扰动支持率{c["stability"]["center_support_fractions"]}。这是内部敏感性检查。</p><a href="{record["mask"]}">原生300×300成员Mask</a></article>')
        report['cases'][case]=dict(input_sha256=row['bundle_sha256'],candidates=records,
            old_selected_members={h:members[h] for h in selected},old_decision_audit=audit,
            old_stitch_checks=checks,
            old_reason=oldstate['nodes']['system']['reason'],new_LLM_selection=None,
            no_mask_changes=True,all_original_supports_retained=True)
        sections.append(f'<section id="{case}"><h2>{case}</h2><p>新程序生成{len(records)}个构型候选；未送给LLM。绿为本方案成员，橙为本方案之外。细黄线仅形态拟合，非临界线。</p><p>旧LLM所选成员：{html.escape(str(report["cases"][case]["old_selected_members"]))}</p><p>旧决定按新比较记录要求检查：{audit["status"]}，仍缺逐方案比较，不丢旧选择。</p><div class="grid">{"".join(cards)}</div></section>')
    report['seconds']=time.monotonic()-start
    atomic_json(out/'results.json',report)
    page='<!doctype html><meta charset="utf-8"><title>B线整体构型离线检验</title><style>body{font:15px system-ui;background:#f4f6f8;color:#233342;margin:32px}section{margin-top:40px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}article{background:white;padding:16px;border-radius:16px}img{width:100%;max-height:360px;object-fit:contain}h3{font-size:15px}a{color:#237c92}p{line-height:1.6}</style><h1>整体找成员：离线程序检验</h1><p>仅重用C007、C005、C250。0次API、0元。未重拟合前景，未改变旧预测，未读取人工参考来生成方案。本页是新程序候选，不是新LLM选择或正确率。</p>'+''.join(sections)
    (out/'index.html').write_text(page,encoding='utf8')
    print(json.dumps({k:[dict(family=r['family'],members=r['members']) for r in v['candidates']] for k,v in report['cases'].items()},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
