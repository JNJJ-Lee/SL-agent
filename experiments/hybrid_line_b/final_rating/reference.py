import math,json
import numpy as np

def finite(v):
    return v is not None and isinstance(v,(int,float,np.number)) and math.isfinite(float(v))

def median(values):
    vals=[float(v) for v in values if finite(v)]
    return float(np.median(vals)) if vals else None

def cross_edge(mask):
    p=np.pad(mask,1,mode='constant')
    center=p[1:-1,1:-1]
    neighbours=[center,p[:-2,1:-1],p[2:,1:-1],p[1:-1,:-2],p[1:-1,2:]]
    return np.logical_or.reduce(neighbours)&~np.logical_and.reduce(neighbours)

def gaussian(data,sigma=.6):
    extent=max(1,int(math.ceil(4*sigma)))
    x=np.arange(-extent,extent+1);k=np.exp(-.5*(x/sigma)**2);k/=k.sum()
    for axis in (0,1):
        pads=[(0,0),(0,0)];pads[axis]=(extent,extent)
        padded=np.pad(data,pads,mode='reflect')
        data=np.apply_along_axis(lambda row:np.convolve(row,k,mode='valid'),axis,padded)
    return data

def pixel_facts(arrays,mask,center):
    res=np.asarray(arrays['residual'],dtype=float);rms=np.asarray(arrays['rms'],dtype=float)
    yy,xx=np.indices(mask.shape);core=np.hypot(xx-center[0],yy-center[1])<=6.5
    valid=np.isfinite(res)&np.isfinite(rms)&(rms>0)
    snr=np.divide(res,rms,out=np.zeros_like(res),where=valid)
    clean=np.where(core|~valid,0.,snr)
    gy,gx=np.gradient(gaussian(clean));grad=np.hypot(gx,gy)
    signal=mask&~core&valid
    edge=cross_edge(mask)&~core&valid
    integral=mask&valid
    return dict(peak_snr=float(snr[signal].max()) if signal.any() else None,
        integrated_snr=float(res[integral].sum()/np.sqrt(np.square(rms[integral]).sum())) if integral.any() and valid[mask].all() else None,
        edge_gradient=float(np.percentile(grad[edge],90)) if edge.any() else None,
        core_overlap=float(core[mask].mean()) if mask.any() else None,
        valid_mask_pixels=int(integral.sum()),noncore_signal_pixels=int(signal.sum()),edge_pixels=int(edge.sum()))

def aggregate_colors(documents,images):
    members={s for im in images for s in im['members']}
    contrasts={s:[] for s in members};fg_records=[];pair_records=[];pair_seen=set();fg_seen=set()
    for doc in documents:
        audit=doc.get('relationship_audit',{})
        for e in audit.get('candidate_vs_foreground',[]):
            s=e.get('candidate')
            if s not in members or e.get('evidence_tier')!='high_confidence':continue
            sig=json.dumps(e,sort_keys=True)
            if sig in fg_seen:continue
            fg_seen.add(sig);pd=e.get('per_band_diagnostics',{})
            vals={b:pd.get(b,{}).get('magnitude_difference') for b in ('VIS','NIR_Y','NIR_J','NIR_H')}
            score=None;dmag=None;norm=None
            if all(finite(v) for v in vals.values()):
                vector=[float(vals['VIS'])-float(vals[b]) for b in ('NIR_Y','NIR_J','NIR_H')]
                norm=float(np.linalg.norm(vector));dmag=vector[-1]
                if e.get('status')=='distinct_from_foreground':score=min(1.,norm/2.5)
                elif e.get('status')=='indistinguishable_from_foreground':score=0.
            contrasts[s].append(score)
            fg_records.append(dict(member=s,status=e.get('status'),score=score,color_distance=norm,dmag_vis_h=dmag))
        for e in audit.get('component_pairs',[]):
            a,b=e.get('first'),e.get('second')
            if e.get('evidence_tier')!='high_confidence' or not {a,b}<=members:continue
            cross=any(a in x['members'] and b in y['members'] for i,x in enumerate(images) for j,y in enumerate(images) if i!=j)
            if not cross:continue
            sig=json.dumps(e,sort_keys=True)
            if sig in pair_seen:continue
            pair_seen.add(sig)
            status=e.get('status');score=1. if status=='consistent_with_achromatic_scaling' else (0. if status in ('strongly_inconsistent','inconsistent_with_achromatic_scaling','inconsistent') else None)
            pair_records.append(dict(first=a,second=b,status=status,score=score))
    member_scores={s:median(v) for s,v in sorted(contrasts.items())}
    image_scores={im['id']:median([member_scores[s] for s in im['members']]) for im in images}
    pair_scores=[r['score'] for r in pair_records if r['score'] is not None]
    consistency=0. if 0. in pair_scores else (1. if 1. in pair_scores else None)
    return dict(color_contrast=median(list(image_scores.values())),color_consistency=consistency,
        coverage=dict(measured_members=sum(v is not None for v in member_scores.values()),total_members=len(members),
            measured_images=sum(v is not None for v in image_scores.values()),total_images=len(images),member_scores=member_scores,image_scores=image_scores),
        foreground_relations=fg_records,cross_image_relations=pair_records,
        conflict=0. in pair_scores)
