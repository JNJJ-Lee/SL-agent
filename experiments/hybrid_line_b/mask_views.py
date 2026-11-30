"""Presentation-only exact-mask views. Never feeds generated views back into a run."""
from expert_agent.portable_fonts import portable_font
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageFont

PALETTE=((64,170,255),(255,171,65),(164,126,255),(74,205,169),
         (239,125,171),(210,203,87),(145,187,211),(221,150,100))


def support_bitmap(mask,bounds,scale):
    x0,y0,x1,y1=bounds
    a=np.flipud(np.asarray(mask,bool)[y0:y1,x0:x1]).astype(np.uint8)*255
    return Image.fromarray(a).convert('RGB').resize(((x1-x0)*scale,(y1-y0)*scale),Image.Resampling.NEAREST)


def _font(size):return portable_font('C:/Windows/Fonts/arial.ttf',size)


def _panel(grey,masks,selected,colors,bounds,scale,mode,center):
    x0,y0,x1,y1=bounds
    raw=np.flipud(grey[y0:y1,x0:x1]);rgb=np.repeat(raw[:,:,None],3,axis=2)
    image=Image.fromarray(rgb).resize(((x1-x0)*scale,(y1-y0)*scale),Image.Resampling.NEAREST)
    pixels=np.asarray(image).copy();visible=[]
    for sid in selected:
        mask=masks[sid][y0:y1,x0:x1]
        if not mask.any():continue
        visible.append(sid)
        full=np.asarray(support_bitmap(masks[sid],bounds,scale))[:,:,0]>0
        # A one-native-pixel interior boundary; no underlying mask dilation.
        boundary=mask&~ndi.binary_erosion(mask,structure=np.ones((3,3)),border_value=0)
        edge=np.asarray(support_bitmap(boundary,(0,0,boundary.shape[1],boundary.shape[0]),scale))[:,:,0]>0
        if mode=='fill':pixels[full]=(.45*pixels[full]+.55*np.asarray(colors[sid])).astype(np.uint8)
        if mode!='raw':
            halo=ndi.binary_dilation(edge,iterations=1)&~edge
            pixels[halo]=[15,18,23];pixels[edge]=colors[sid]
    if mode=='raw':visible=[]
    image=Image.fromarray(pixels)
    # Legend and leaders occupy display space only. The native crop is unchanged.
    sidebar=165 if visible else 0;top=27;bottom=25
    canvas=Image.new('RGB',(image.width+sidebar,image.height+top+bottom),(27,30,35));canvas.paste(image,(0,top))
    draw=ImageDraw.Draw(canvas);font=_font(13);small=_font(11)
    draw.text((8,7),f'x [{x0}, {x1})   y [{y0}, {y1})   |   native y up',fill=(225,229,235),font=small)
    draw.text((8,top+image.height+7),'Exact pixel support / nearest-neighbor display',fill=(170,180,192),font=small)
    for i,sid in enumerate(visible):
        yy,xx=np.where(masks[sid]);cx=float(xx.mean());cy=float(yy.mean())
        native_x=(cx-x0+.5)*scale-.5;native_y=(y1-.5-cy)*scale-.5+top
        ly=top+18+i*max(39,min(64,(image.height-25)//max(len(visible),1)))
        right=image.width+12;color=colors[sid]
        draw.line((native_x,native_y,image.width+4,ly+7,right,ly+7),fill=color,width=1)
        draw.rectangle((right,ly,right+10,ly+10),fill=color)
        draw.text((right+17,ly-2),sid,fill=color,font=font)
        draw.text((right+17,ly+16),f'{int(masks[sid].sum())} px',fill=(190,196,207),font=small)
    return canvas


def render_views(flux,masks,active,center,*,include_structures=True,
                 scopes=('full','local'),modes=('raw','outline','fill','support')):
    flux=np.asarray(flux,float);h,w=flux.shape
    clean={};union=np.zeros(flux.shape,bool)
    for sid in sorted(active,key=lambda s:int(s[1:])):
        m=np.asarray(masks[sid])
        if m.shape!=flux.shape or not np.isin(m,[0,1]).all() or not m.any():raise ValueError('Invalid native mask')
        m=m.astype(bool)
        if np.any(m&union):raise ValueError('Mask overlap')
        union|=m;clean[sid]=m
    valid=np.isfinite(flux)
    if not valid.any():raise ValueError('No valid raw pixels')
    lo,hi=np.percentile(flux[valid],[1,99.7]);hi=max(float(hi),float(lo)+1e-12)
    grey=np.uint8(np.arcsinh(20*np.clip((np.nan_to_num(flux,nan=lo)-lo)/(hi-lo),0,1))/np.arcsinh(20)*255)
    colors={sid:PALETTE[(int(sid[1:])-1)%len(PALETTE)] for sid in clean}
    if union.any():
        yy,xx=np.where(union);cx=(xx.min()+xx.max()+1)/2;cy=(yy.min()+yy.max()+1)/2
        size=max(44,int(max(xx.max()-xx.min()+1,yy.max()-yy.min()+1))+24);size=min(max(h,w),size)
        x0=max(0,min(w-size,int(cx-size/2)));y0=max(0,min(h-size,int(cy-size/2)))
        local=[x0,y0,min(w,x0+size),min(h,y0+size)]
    else:local=[0,0,w,h]
    def views(ids):
        out={}
        for scope,bounds in [('full',[0,0,w,h]),('local',local)]:
            if scope not in scopes:continue
            size=max(bounds[2]-bounds[0],bounds[3]-bounds[1]);scale=min(8,max(1,640//size))
            out[scope]={'bounds':bounds,'scale':scale,
                **{mode:_panel(grey,clean,ids,colors,bounds,scale,mode,center) for mode in ('raw','outline','fill') if mode in modes}}
            if 'support' in modes:
                mask=np.logical_or.reduce([clean[sid] for sid in ids]) if ids else np.zeros(flux.shape,bool)
                out[scope]['support']=support_bitmap(mask,bounds,scale)
        return out
    structures=[]
    for sid,mask in clean.items():
        if not include_structures:break
        yy,xx=np.where(mask)
        structures.append(dict(id=sid,color=list(colors[sid]),pixels=int(mask.sum()),
            bounds=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],views=views([sid])))
    return dict(structures=structures,all=views(list(clean)),local_bounds=local,
        coordinate='array[y,x], native lower-left; display y reversed',
        stretch=dict(percentile=[1,99.7],lo=float(lo),hi=float(hi),transform='asinh(20*normalized)/asinh(20)',scope='same full-image valid pixels for all panels'),
        mask_pixels_changed=False,presentation_only=True)
