"""Raw-aligned diagnostic panels; curve and split proposals are explicitly annotations."""
from expert_agent.portable_fonts import portable_font
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi


def diagnostic(state,sid,result,path):
    mask=state.masks[sid];yy,xx=np.where(mask);h,w=mask.shape
    x0=max(0,int(xx.min())-9);x1=min(w,int(xx.max())+10)
    y0=max(0,int(yy.min())-9);y1=min(h,int(yy.max())+10)
    bounds=[x0,y0,x1,y1];scale=min(10,max(2,520//max(x1-x0,y1-y0)))
    raw=state.scene.render(Path(path).with_name(Path(path).stem+'_raw.png'),bounds=bounds,scale=scale,grid=True)
    base=Image.open(raw['path']).convert('RGB');panels=[]
    def painted(m,color,other=None):
        im=np.asarray(base).copy()
        for mm,c in [(m,color)]+([(other,(255,167,68))] if other is not None else []):
            crop=mm[y0:y1,x0:x1];edge=crop&~ndi.binary_erosion(crop)
            display=np.repeat(np.repeat(np.flipud(edge),scale,axis=0),scale,axis=1)
            im[display]=c
        return Image.fromarray(im)
    point=result['point'];px=(point[0]-x0+.5)*scale-.5;py=(y1-.5-point[1])*scale-.5
    marked=base.copy();d=ImageDraw.Draw(marked);d.ellipse((px-7,py-7,px+7,py+7),outline=(255,190,70),width=2)
    panels.append(('RAW + queried peak',marked));panels.append((sid+' original support',painted(mask,(75,175,255))))
    if 'distance_map' in result:
        geometry=result['geometry'];route=result['distance_map']<=max(geometry['selected_track_width_px']*2,1.)
        route_view=painted(mask,(85,160,240));a=np.asarray(route_view).copy()
        edge=route&~ndi.binary_erosion(route)
        display=np.repeat(np.repeat(np.flipud(edge[y0:y1,x0:x1]),scale,axis=0),scale,axis=1)
        a[display]=[230,210,80]
        panels.append(('MODEL BAND (not observed arc)',Image.fromarray(a)))
    for i,p in enumerate(result['proposals']):
        panels.append((p.get('id','Q'+str(i+1))+' kept GREEN / separated ORANGE',painted(p['kept'],(85,225,145),p['separated'])))
    cols=min(3,len(panels));rows=(len(panels)+cols-1)//cols;pw=base.width;ph=base.height
    canvas=Image.new('RGB',(cols*pw,rows*(ph+30)+35),(24,27,32));draw=ImageDraw.Draw(canvas)
    font=portable_font('C:/Windows/Fonts/arial.ttf',13)
    for i,(title,im) in enumerate(panels):
        x=(i%cols)*pw;y=(i//cols)*(ph+30);canvas.paste(im,(x,y+30));draw.text((x+7,y+8),title,fill='white',font=font)
    draw.text((8,canvas.height-25),f'Native xy crop {bounds}; y up. Geometric proposal, not physical identity.',fill=(190,197,209),font=font)
    canvas.save(path)
    return dict(path=str(Path(path).resolve()),bounds=bounds,scale=scale,kind='geometry_competing_partitions',
                definition='green retained; orange separated; yellow model band only; original pixel data unchanged')
