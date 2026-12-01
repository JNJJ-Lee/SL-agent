import math
import numpy as np

def islands(mask):
    unseen={tuple(v) for v in np.argwhere(mask)};n=0
    while unseen:
        stack=[unseen.pop()];n+=1
        while stack:
            y,x=stack.pop()
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    if (y+dy,x+dx) in unseen:unseen.remove((y+dy,x+dx));stack.append((y+dy,x+dx))
    return n

def gaussian(a,sigma):
    r=max(1,int(math.ceil(sigma*4)));t=np.arange(-r,r+1);k=np.exp(-t*t/(2*sigma*sigma));k/=k.sum()
    out=a
    for axis in (0,1):
        pads=[(0,0),(0,0)];pads[axis]=(r,r)
        out=np.apply_along_axis(lambda row:np.convolve(row,k,mode='valid'),axis,np.pad(out,pads,mode='reflect'))
    return out

def pixel_facts(a,mask,center,psf):
    valid=mask&np.isfinite(a['residual'])&np.isfinite(a['rms'])&(a['rms']>0)
    if not valid.any():raise ValueError('No valid primary support')
    snr=np.divide(a['residual'],a['rms'],out=np.zeros_like(a['residual'],dtype=float),where=np.isfinite(a['rms'])&(a['rms']>0))
    pos=np.maximum(a['residual'][valid],0);total=float(pos.sum());n=len(pos);top=max(1,int(math.ceil(.1*n)))
    concentration=float(np.sort(pos)[-top:].sum()/total) if total>0 else None
    model=np.abs(a['model'][valid]);denom=float(np.sum(model+a['rms'][valid]));relative=total/denom if denom>0 else None
    yy,xx=np.where(valid);r=np.hypot(xx-center[0],yy-center[1]);theta=np.degrees(np.arctan2(yy-center[1],xx-center[0]))%360
    bins=sorted(set((theta[r>=max(1.,psf/2)]//5).astype(int).tolist()))
    fill=gap=None
    if len(bins)>=2:
        gaps=np.diff(np.r_[bins,bins[0]+72]);largest=int(np.argmax(gaps));envelope=72-int(gaps[largest])+1
        fill=min(1.,len(bins)/envelope);inside=np.delete(gaps,largest);gap=float(max(0,int(inside.max())-1)/envelope) if len(inside) else 0.
    smooth=gaussian(snr,max(.5,psf/2.355));pad=np.pad(smooth,1,mode='edge');local=np.ones(mask.shape,bool)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dy or dx:local&=smooth>pad[1+dy:1+dy+mask.shape[0],1+dx:1+dx+mask.shape[1]]
    candidates=np.argwhere(local&valid&(smooth>2.));kept=[]
    for y,x in sorted(candidates.tolist(),key=lambda q:float(smooth[q[0],q[1]]),reverse=True):
        if all(math.hypot(y-py,x-px)>=psf for py,px in kept):kept.append((y,x))
        if len(kept)>=12:break
    eff=total*total/float(np.square(pos).sum())/psf**2 if np.square(pos).sum()>0 else None
    return dict(positive_fraction=float(np.mean(snr[valid]>1)),strong_fraction=float(np.mean(snr[valid]>3)),
        negative_fraction=float(np.mean(snr[valid]<-1)),top_flux_fraction=concentration,foreground_relative_arc_contrast=relative,
        angular_fill=fill,interior_gap_fraction=gap,island_count=islands(valid),psf_peaks=len(kept),effective_area_psf=eff,
        valid_pixels=int(valid.sum()),pixel_count=int(mask.sum()))
