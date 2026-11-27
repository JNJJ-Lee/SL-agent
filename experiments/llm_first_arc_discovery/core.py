"""Raw FITS, explicit coordinates and deterministic mask operations. No old pipeline imports."""
from expert_agent.portable_fonts import portable_font
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)


def box(bounds, shape=(300,300)):
    if not isinstance(bounds,(list,tuple)) or len(bounds)!=4 or any(type(v) is not int for v in bounds):
        raise ValueError('bounds require four integer pixel edges [x0,y0,x1,y1)')
    x0,y0,x1,y1=bounds; h,w=shape
    if not (0<=x0<x1<=w and 0<=y0<y1<=h): raise ValueError('bounds outside raw array')
    return x0,y0,x1,y1


def point(p,shape):
    h,w=shape
    if not isinstance(p,(list,tuple)) or len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in p):
        raise ValueError('point needs finite x,y')
    if not (0<=p[0]<=w-1 and 0<=p[1]<=h-1): raise ValueError('point outside raw pixel centres')
    return p


def rasterize(region,shape):
    yy,xx=np.indices(shape); kind=region.get('kind')
    if kind=='tiles':
        tiles=region['tiles']
        if shape!=(300,300) or not isinstance(tiles,list) or not 1<=len(tiles)<=36: raise ValueError('tiles require 300x300 and 1..36 tile IDs')
        m=np.zeros(shape,bool)
        for t in tiles:
            if not isinstance(t,str) or len(t)!=3 or t[0]!='T' or t[1] not in '012345' or t[2] not in '012345': raise ValueError('tile ID must be Txy, each digit 0..5')
            x,y=int(t[1])*50,int(t[2])*50; m[y:y+50,x:x+50]=True
        return m
    if kind=='box':
        x0,y0,x1,y1=box(region['bounds'],shape)
        return (xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
    if kind=='point':
        x,y=point(region['point'],shape); r=region['radius']
        if type(r) not in (int,float) or not math.isfinite(r) or not 0<r<=100: raise ValueError('radius must be (0,100]')
        return (xx-x)**2+(yy-y)**2<=r*r
    if kind!='polygon': raise ValueError('region kind must be box, point or polygon')
    pts=region['points']
    if not isinstance(pts,list) or not 3<=len(pts)<=100: raise ValueError('polygon needs 3..100 vertices')
    pts=[point(p,shape) for p in pts]
    area=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(pts,pts[1:]+pts[:1]))
    if abs(area)<1e-8: raise ValueError('degenerate polygon')
    inside=np.zeros(shape,bool); edge=inside.copy()
    for a,b in zip(pts,pts[1:]+pts[:1]):
        vx,vy=b[0]-a[0],b[1]-a[1]
        cross=(xx-a[0])*vy-(yy-a[1])*vx
        edge|=(np.abs(cross)<1e-8)&(xx>=min(a[0],b[0]))&(xx<=max(a[0],b[0]))&(yy>=min(a[1],b[1]))&(yy<=max(a[1],b[1]))
        if vy: inside^=((a[1]>yy)!=(b[1]>yy))&(xx<a[0]+(yy-a[1])*vx/vy)
    return inside|edge


@dataclass(frozen=True)
class View:
    bounds: tuple
    scale: int

    def __post_init__(self):
        box(self.bounds)
        if type(self.scale) is not int or not 1<=self.scale<=12: raise ValueError('scale must be integer 1..12')

    def to_native(self,u,v):
        x0,y0,x1,y1=self.bounds; s=self.scale
        return x0+(u+.5)/s-.5,y1-.5-(v+.5)/s

    def to_display(self,x,y):
        x0,y0,x1,y1=self.bounds; s=self.scale
        return (x-x0+.5)*s-.5,(y1-.5-y)*s-.5


def tile_guide(im):
    """Uniform coordinate guide, independent of image content."""
    im=im.copy(); draw=ImageDraw.Draw(im); s=im.width/300
    font=portable_font('C:/Windows/Fonts/arial.ttf',22)
    for x in range(6):
        for y in range(6):
            left=int(x*50*s); top=int((250-y*50)*s)
            draw.rectangle([left,top,left+50*s-1,top+50*s-1],outline=(80,150,150),width=1)
            draw.rectangle([left+2,top+2,left+46,top+27],fill=(0,0,0))
            draw.text((left+3,top+2),f'T{x}{y}',font=font,fill=(255,255,100))
    return im


@dataclass
class RawScene:
    flux: np.ndarray
    rms: np.ndarray
    header: fits.Header
    provenance: dict

    @property
    def valid(self): return np.isfinite(self.flux)&np.isfinite(self.rms)&(self.rms>0)

    @classmethod
    def load(cls,path,expected_sha=None):
        p=Path(path); digest=sha(p)
        if expected_sha and digest!=expected_sha: raise ValueError('raw FITS hash mismatch')
        with fits.open(p,memmap=False) as hdus:
            a=np.asarray(hdus['VIS_FLUX'].data,dtype=float).copy()
            r=np.asarray(hdus['VIS_RMS'].data,dtype=float).copy()
            header=hdus['VIS_FLUX'].header.copy()
        if a.shape!=(300,300) or r.shape!=a.shape: raise ValueError('requires original 300x300 VIS_FLUX/VIS_RMS')
        if not (np.isfinite(a)&np.isfinite(r)&(r>0)).any(): raise ValueError('no valid science pixels')
        return cls(a,r,header,dict(raw_fits=str(p.resolve()),raw_sha256=digest,shape=list(a.shape),
            accessed_hdus=['VIS_FLUX','VIS_RMS'],native_coordinates='array[y,x], x right, y up; integer pixel centres 0..299'))

    def render(self,path,bounds=(0,0,300,300),stretch='asinh',plane='flux',scale=3,mask=None,grid=False,tiles=False):
        v=View(tuple(bounds),scale); x0,y0,x1,y1=v.bounds
        a={'flux':self.flux,'rms':self.rms}.get(plane)
        if a is None: raise ValueError('only raw flux or rms planes')
        crop=a[y0:y1,x0:x1]; valid=self.valid[y0:y1,x0:x1]
        values=crop[valid]
        if not len(values): raise ValueError('crop has no valid pixels')
        lo,hi=np.percentile(values,[1,99.7 if stretch=='asinh' else 99.95])
        if hi<=lo: hi=lo+1
        z=np.clip((np.nan_to_num(crop,nan=lo)-lo)/(hi-lo),0,1)
        if stretch=='asinh': z=np.arcsinh(20*z)/np.arcsinh(20)
        elif stretch!='linear': raise ValueError('stretch asinh or linear')
        rgb=np.repeat(np.uint8(z*255)[...,None],3,axis=2); rgb[~valid]=[100,0,100]
        if mask is not None:
            m=mask[y0:y1,x0:x1]; boundary=m&~ndi.binary_erosion(m)
            rgb[boundary]=[255,70,60]
        im=Image.fromarray(np.flipud(rgb)).resize(((x1-x0)*scale,(y1-y0)*scale),Image.Resampling.NEAREST)
        if grid:
            draw=ImageDraw.Draw(im)
            for x in range(((x0+24)//25)*25,x1,25):
                u,_=v.to_display(x,y0); draw.line([(u,0),(u,im.height-1)],fill=(70,100,100)); draw.text((u+2,2),str(x),fill='yellow')
            for y in range(((y0+24)//25)*25,y1,25):
                _,vv=v.to_display(x0,y); draw.line([(0,vv),(im.width-1,vv)],fill=(70,100,100)); draw.text((2,vv+2),str(y),fill='yellow')
        if tiles:
            if tuple(bounds)!=(0,0,300,300): raise ValueError('tile guide only on full view')
            im=tile_guide(im)
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); im.save(path)
        return dict(path=str(path.resolve()),sha256=sha(path),bounds=list(bounds),scale=scale,plane=plane,stretch=stretch,
            percentile_limits=[1,99.7 if stretch=='asinh' else 99.95],lo=float(lo),hi=float(hi),asinh_factor=20 if stretch=='asinh' else None,
            grid=grid,tiles=tiles,display_origin='top_left',native_origin='lower_left',invalid_pixels=int((~valid).sum()),
            transform='x=x0+(u+0.5)/scale-0.5; y=y1-0.5-(v+0.5)/scale',mask_overlay=mask is not None)


class MaskStore:
    def __init__(self,scene,root):
        self.scene=scene; self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        self.candidates={}; self.history=[]

    def mask(self,candidate_id):
        if candidate_id not in self.candidates: raise ValueError('unknown candidate ID')
        return np.load(self.root/self.candidates[candidate_id]['mask_npy'],allow_pickle=False).astype(bool)

    def measurements(self,m):
        y,x=np.where(m); f=self.scene.flux[m]; r=self.scene.rms[m]
        return dict(pixels=int(m.sum()),centroid_xy=[float(x.mean()),float(y.mean())] if len(x) else None,
            bounds=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None,
            connected_components=int(ndi.label(m,structure=np.ones((3,3)))[1]),
            raw_flux_sum=float(f.sum()),median_flux=float(np.median(f)) if len(f) else None,
            median_raw_flux_over_rms=float(np.median(f/r)) if len(f) else None,
            rms_quadrature=float(np.sqrt(np.sum(r*r))),foreground_subtracted=False,
            warning='raw flux/RMS includes foreground and background; correlated noise unmodelled; not source/lens significance')

    def _save(self,cid,m,operation,parameters,rationale,alternatives,uncertainty,parents=None):
        m=np.asarray(m,bool)&self.scene.valid
        if not m.any(): raise ValueError('empty mask: keep previous version or withdraw explicitly')
        prev=self.candidates.get(cid); ver=f'V{len(self.history)+1:04d}'; stem=f'{cid}_{ver}'
        np.save(self.root/(stem+'.npy'),m)
        header=self.scene.header.copy(); header['BUNIT']='mask'; header['MASKORIG']='raw VIS_FLUX'
        fits.PrimaryHDU(m.astype(np.uint8),header=header).writeto(self.root/(stem+'.fits'))
        overlay=self.scene.render(self.root/(stem+'.png'),mask=m)
        r=dict(candidate_id=cid,version=ver,parent_version=prev['version'] if prev else None,parents=parents or [],
            operation=operation,parameters=parameters,rationale=rationale,alternatives=alternatives,uncertainty=uncertainty,
            mask_npy=stem+'.npy',mask_fits=stem+'.fits',mask_sha256=sha(self.root/(stem+'.npy')),overlay=overlay,
            measurements=self.measurements(m),status='active',raw_sha256=self.scene.provenance['raw_sha256'])
        write_json(self.root/(stem+'.json'),r); self.candidates[cid]=r; self.history.append(r)
        write_json(self.root/'history.json',self.history)
        return r

    def propose(self,region,rationale,alternatives,uncertainty):
        if len(self.candidates)>=20: raise ValueError('candidate limit 20')
        if not all(isinstance(s,str) and s.strip() for s in [rationale,alternatives,uncertainty]): raise ValueError('proposal needs rationale, alternatives, uncertainty')
        cid=f'R{len(self.candidates)+1:02d}'
        return self._save(cid,rasterize(region,self.scene.flux.shape),'propose',region,rationale,alternatives,uncertainty)

    def refine(self,cid,operation,parameters,rationale='tool refinement'):
        m=self.mask(cid); old=self.candidates[cid]; extra={}
        if old['status']!='active': raise ValueError('candidate withdrawn')
        if operation=='replace': new=rasterize(parameters['region'],m.shape)
        elif operation in ('threshold','grow'):
            roi=rasterize({'kind':'box','bounds':parameters['bounds']},m.shape) if 'bounds' in parameters else m.copy()
            k=parameters['k']
            if type(k) not in (int,float) or not math.isfinite(k) or not 0<=k<=20: raise ValueError('threshold k must be 0..20')
            border=roi&~ndi.binary_erosion(roi); values=self.scene.flux[border&self.scene.valid]
            if not len(values): raise ValueError('no valid local boundary')
            background=float(np.median(values)); new=roi&self.scene.valid&(self.scene.flux>=background+k*self.scene.rms)
            if 'seed' in parameters:
                x,y=point(parameters['seed'],m.shape); x,y=int(round(x)),int(round(y))
                labs,_=ndi.label(new,structure=np.ones((3,3))); n=labs[y,x]
                if not n: raise ValueError('seed below threshold or outside ROI; no silent seed snapping')
                new=labs==n
            elif operation=='grow': raise ValueError('grow requires seed')
            extra=dict(local_boundary_median=background,foreground_fit=False)
        elif operation in ('dilate','erode','open','close'):
            n=parameters.get('iterations',1)
            if type(n) is not int or not 1<=n<=3: raise ValueError('iterations must be 1..3')
            fn={'dilate':ndi.binary_dilation,'erode':ndi.binary_erosion,'open':ndi.binary_opening,'close':ndi.binary_closing}[operation]
            new=fn(m,iterations=n)
        else: raise ValueError('unknown refine operation')
        return self._save(cid,new,operation,{**parameters,**extra},rationale,old['alternatives'],old['uncertainty'])

    def union(self,ids,rationale):
        if len(self.candidates)>=20: raise ValueError('candidate limit 20')
        if not isinstance(ids,list) or len(set(ids))<2: raise ValueError('union needs >=2 distinct candidates')
        parents=[self.candidates[c]['version'] for c in ids if c in self.candidates]
        if any(self.candidates.get(c,{}).get('status')!='active' for c in ids): raise ValueError('union requires active IDs')
        m=np.logical_or.reduce([self.mask(c) for c in ids]); cid=f'R{len(self.candidates)+1:02d}'
        r=self._save(cid,m,'union',{'ids':ids},rationale,'union is geometric, not proof of common source','unknown',parents)
        for c in ids: self.candidates[c]={**self.candidates[c],'status':'superseded'}
        return r

    def split(self,cid,rationale):
        if self.candidates.get(cid,{}).get('status')!='active': raise ValueError('split requires active candidate')
        old=self.candidates[cid]; labs,n=ndi.label(self.mask(cid),structure=np.ones((3,3)))
        if not 2<=n<=8 or len(self.candidates)+n>20: raise ValueError('connected split requires 2..8 components and <=20 total candidates')
        results=[]
        for i in range(1,n+1):
            new_id=f'R{len(self.candidates)+1:02d}'
            results.append(self._save(new_id,labs==i,'connected_split',{'source':cid,'component':i},rationale,old['alternatives'],old['uncertainty'],[old['version']]))
        self.candidates[cid]={**old,'status':'superseded'}
        return results

    def withdraw(self,cid,reason):
        if cid not in self.candidates: raise ValueError('unknown candidate ID')
        self.candidates[cid]={**self.candidates[cid],'status':'withdrawn','withdrawal_reason':reason}
        return {'candidate_id':cid,'status':'withdrawn','reason':reason}
