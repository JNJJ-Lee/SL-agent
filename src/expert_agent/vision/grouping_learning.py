"""Observable relationship learning and bounded proposals, never ABC.

No annotations/grades/files are read by inference. Relevance is an operational
selection recommendation, not a declaration that an object is physically noise.
"""
from itertools import combinations
import hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree

ATOM_NAMES=('log_area_psf2','centroid_radius_psf','median_radius_psf','radial_90_10_psf',
 'angular_span_deg','axis_ratio','tangential_alignment_abs','extent_major_psf',
 'residual_sum_diagonal_snr','mean_residual_over_rms','median_residual_over_rms',
 'negative_residual_fraction','mean_raw_over_rms','residual_to_absolute_raw_flux',
 'compactness_covariance','components')
PAIR_NAMES=('closest_distance_psf','centroid_distance_psf','median_radius_difference_psf',
 'centroid_azimuth_difference_deg','log_area_ratio_abs','axis_ratio_difference_abs',
 'mean_residual_snr_difference_abs','radial_width_difference_psf',
 'nearest_endpoint_axial_min_deg','nearest_endpoint_axial_max_deg','nearest_endpoint_facing_min_deg',
 'nearest_endpoint_facing_max_deg','nearest_baseline_complete','nearest_partition_constraint')


def reference_targets(record):
    assigned={a:g['id'] for g in record['fragments']['image_groups'] for a in g['atoms']}
    split=set(record.get('needs_split_atoms',[]))
    unrelated=(set(record['fragments']['unknown_atoms'])|set(record['fragments']['excluded_atoms']))-split
    relevance={a['id']:(1 if a['id'] in assigned else 0 if a['id'] in unrelated else None) for a in record['binding']['atoms']}
    pairs={}
    for a,b in combinations(sorted(relevance),2):
        if a in split or b in split:pairs[a,b]=None
        elif a in assigned and b in assigned:pairs[a,b]=int(assigned[a]==assigned[b])
        elif (a in assigned and b in unrelated) or (b in assigned and a in unrelated):pairs[a,b]=0
        else:pairs[a,b]=None  # Two unwanted fragments may belong to one unwanted galaxy.
    return dict(relevance=relevance,pairs=pairs,unrelated=sorted(unrelated),needs_split=sorted(split))


def fold_map(groups,n=5):
    values=sorted(set(groups),key=lambda x:hashlib.sha256(('grouping-20261102|'+x).encode()).hexdigest())
    return {g:i%n for i,g in enumerate(values)}


def describe_atom(mask,arrays,center,psf):
    from scipy.ndimage import label
    yy,xx=np.where(mask);xy=np.column_stack((xx,yy)).astype(float)
    if not len(xy) or not np.isfinite(psf) or psf<=0:raise ValueError('Nonempty exact support and positive captured PSF required')
    radial=np.linalg.norm(xy-np.asarray(center),axis=1);centroid=xy.mean(axis=0);offset=centroid-center
    centered=xy-centroid;cov=centered.T@centered/len(xy);values,vectors=np.linalg.eigh(cov)
    values=np.maximum(values,0.)  # covariance is PSD; remove negative roundoff only
    axis=np.sqrt(values[0]/values[-1]) if values[-1]>0 else np.nan
    alignment=abs(float(vectors[:,-1]@np.array([-offset[1],offset[0]])/np.linalg.norm(offset))) if np.linalg.norm(offset)>0 and values[-1]>values[0] else np.nan
    angles=np.sort(np.degrees(np.arctan2(xy[:,1]-center[1],xy[:,0]-center[0]))%360)
    span=max(0.,360-float(np.max(np.diff(np.r_[angles,angles[0]+360]))))
    residual=np.asarray(arrays['residual'])[mask];rms=np.asarray(arrays['rms'])[mask];raw=np.asarray(arrays['data'])[mask]
    if not np.isfinite(np.r_[residual,rms,raw]).all() or np.any(rms<=0):raise ValueError('Invalid science at selected pixels')
    totalraw=float(np.abs(raw).sum());_,components=label(mask,np.ones((3,3)))
    return np.array([np.log1p(len(xy)/psf**2),np.linalg.norm(offset)/psf,np.median(radial)/psf,
        (np.quantile(radial,.9)-np.quantile(radial,.1))/psf,span,axis,alignment,
        4*np.sqrt(max(values[-1],0))/psf,float(residual.sum()/np.sqrt((rms*rms).sum())),
        np.mean(residual/rms),np.median(residual/rms),np.mean(residual<0),np.mean(raw/rms),
        float(residual.sum()/totalraw) if totalraw>0 else np.nan,
        len(xy)/(np.pi*4*np.sqrt(max(np.prod(values),0))) if np.prod(values)>0 else np.nan,components],float)


def describe_pair(mask_a,mask_b,fa,fb,center,psf,geometry):
    ca=np.argwhere(mask_a)[:,::-1].mean(axis=0);cb=np.argwhere(mask_b)[:,::-1].mean(axis=0)
    da=ca-center;db=cb-center
    angle=np.degrees(np.arccos(np.clip(float(da@db)/(np.linalg.norm(da)*np.linalg.norm(db)),-1,1))) if np.linalg.norm(da)*np.linalg.norm(db)>0 else np.nan
    endpoints=geometry['endpoint_pairs'];nearest=[]
    if endpoints:
        distance=min(p['distance_px'] for p in endpoints);nearest=[p for p in endpoints if p['distance_px']==distance]
    axial=[p['tangent_axial_difference_deg'] for p in nearest if p['tangent_axial_difference_deg'] is not None]
    facing=[(p['a_outward_to_connection_deg']+p['b_outward_to_connection_deg'])/2 for p in nearest if p['a_outward_to_connection_deg'] is not None and p['b_outward_to_connection_deg'] is not None]
    return np.array([geometry['minimum_pixel_center_distance_psf'],np.linalg.norm(ca-cb)/psf,abs(fa[2]-fb[2]),angle,
        abs(np.log(mask_a.sum()/mask_b.sum())),abs(fa[5]-fb[5]),abs(fa[9]-fb[9]),abs(fa[3]-fb[3]),
        min(axial) if axial else np.nan,max(axial) if axial else np.nan,min(facing) if facing else np.nan,max(facing) if facing else np.nan,
        float(all(p['a_baseline_reached'] and p['b_baseline_reached'] for p in nearest)) if nearest else np.nan,
        float(any(p['a_partition_cut_status']!='not_present_in_support' or p['b_partition_cut_status']!='not_present_in_support' for p in nearest)) if nearest else np.nan])


def _design(x,median,scale):
    x=np.asarray(x,float);miss=~np.isfinite(x);z=(np.where(miss,median,x)-median)/scale
    return np.column_stack((np.ones(len(x)),z,miss.astype(float)))


def fit(x,y,groups,reg):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if not len(y):raise ValueError('No supervised examples')
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    filled=np.where(np.isfinite(x),x,median);scale=filled.std(axis=0);scale[scale==0]=1.
    model=dict(median=median.tolist(),scale=scale.tolist(),regularization=float(reg),constant=float(y[0]) if len(set(y))==1 else None)
    if model['constant'] is not None:return model
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True);weights=1./counts[inverse]
    for value in (0,1):weights[y==value]*=.5/weights[y==value].sum()
    z=_design(x,median,scale)
    def objective(w):
        logits=z@w;p=expit(logits)
        loss=float(weights@(np.logaddexp(0,logits)-y*logits)+reg/2*(w[1:]@w[1:]))
        gradient=z.T@(weights*(p-y));gradient[1:]+=reg*w[1:]
        return loss,gradient
    result=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'gtol':1e-7})
    if not result.success:raise ValueError('Relation fit did not converge: '+result.message)
    model['weights']=result.x.tolist();return model


def predict(model,x):
    x=np.asarray(x,float)
    if model['constant'] is not None:return np.full(len(x),model['constant'],float)
    return expit(_design(x,model['median'],model['scale'])@np.asarray(model['weights']))


def best_cut(y,scores):
    y=np.asarray(y,int);scores=np.asarray(scores,float)
    if len(set(y))<2:return .5
    order=np.argsort(scores);s=scores[order];v=y[order]
    points=np.r_[0,np.where(np.diff(s)>0)[0]+1,len(s)]
    pos=np.r_[0,np.cumsum(v)];neg=np.r_[0,np.cumsum(1-v)]
    ba=((pos[-1]-pos[points])/pos[-1]+neg[points]/neg[-1])/2
    best=points[np.flatnonzero(ba==ba.max())[len(np.flatnonzero(ba==ba.max()))//2]]
    return float(np.nextafter(s[0],-np.inf) if best==0 else np.nextafter(s[-1],np.inf) if best==len(s) else (s[best-1]+s[best])/2)


def metrics(y,scores,cut):
    y=np.asarray(y,int);p=np.asarray(scores)>=cut
    tp=int(np.sum(p&(y==1)));fp=int(np.sum(p&(y==0)));fn=int(np.sum(~p&(y==1)));tn=int(np.sum(~p&(y==0)))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/(tp+fn) if tp+fn else None,negative_recall=tn/(tn+fp) if tn+fp else None,
        accuracy=(tp+tn)/len(y) if len(y) else None,
        balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None)


def select(x,y,groups):
    x=np.asarray(x,float);y=np.asarray(y,int);groups=np.asarray(groups)
    folds=fold_map(list(groups),3);results=[]
    for reg in (.0001,.001,.01,.1):
        scores=np.zeros(len(y))
        for fold in set(folds.values()):
            test=np.array([folds[g]==fold for g in groups]);train=~test
            if not train.any():scores[test]=np.mean(y);continue
            scores[test]=predict(fit(x[train],y[train],groups[train],reg),x[test])
        cut=best_cut(y,scores);m=metrics(y,scores,cut)
        results.append(dict(reg=reg,cut=cut,quality=m['balanced_accuracy'] if m['balanced_accuracy'] is not None else m['accuracy']))
    chosen=max(results,key=lambda r:(r['quality'],r['reg']))
    return chosen,results


def propose(ids,pair_scores,cut,*,supports=None):
    ids=sorted(ids);pool={tuple([i]) for i in ids};partitions=[]
    for criterion in ('mean','minimum'):
        groups=[(i,) for i in ids]
        while len(groups)>1:
            candidates=[]
            for i,j in combinations(range(len(groups)),2):
                union=tuple(sorted(groups[i]+groups[j]))
                if supports is not None:
                    pixels=[a for k in union for a in supports[k]]
                    if len(pixels)!=len(set(pixels)):continue
                values=[pair_scores.get(tuple(sorted((a,b))),0.) for a,b in combinations(union,2)]
                score=float(np.mean(values) if criterion=='mean' else min(values))
                candidates.append((score,union,i,j))
            if not candidates:break
            score,union,i,j=max(candidates)
            if score<cut:break
            pool.add(union);groups=[g for k,g in enumerate(groups) if k not in (i,j)]+[union]
        partitions.append(sorted(groups))
    return dict(candidates=sorted(pool,key=lambda v:(len(v),v)),partitions=partitions,
        method='mean_and_minimum_whole_group_linkage; candidate only, no physical assertion')


def set_target(proposed,accepted,excluded):
    p=set(proposed);a=[set(v) for v in accepted]
    if any(p==v for v in a):return 1
    if any(p<v for v in a):return None
    if p&set(excluded):return 0
    return 0 if a else None


def set_features(ids,features,psf_centroids):
    values=np.array([features[i] for i in ids]);centers=np.array([psf_centroids[i] for i in ids])
    separation=[float(np.linalg.norm(a-b)) for a,b in combinations(centers,2)]
    return np.r_[len(ids),np.nanmean(values,axis=0),np.nanmax(values,axis=0),
        np.std(values[:,2]),max(separation) if separation else 0.]


def candidate_target(proposed_images,accepted_images):
    proposed=[set(v) for v in proposed_images]
    for accepted in accepted_images:
        if {frozenset(v) for v in proposed}=={frozenset(v) for v in accepted}:return 1
    def fits(index,remaining):
        if index==len(proposed):return True
        return any(proposed[index]<=set(v) and fits(index+1,remaining[:j]+remaining[j+1:]) for j,v in enumerate(remaining))
    if any(fits(0,list(v)) for v in accepted_images):return None
    return 0


def ranking_statistics(image_members,atom_scores,fragment_scores):
    atoms={a for image in image_members for a in image}
    relevance=[atom_scores[a] for a in atoms]
    links=[fragment_scores[tuple(sorted((a,b)))] for image in image_members for a,b in combinations(image,2)]
    return [float(np.mean(relevance)),float(min(relevance)),float(np.mean(links)) if links else np.nan,min(links) if links else np.nan]


def system_features_from_members(images,context,atom_scores,fragment_scores):
    masks={str(i):np.logical_or.reduce([context['masks'][a] for a in members]) for i,members in enumerate(images)}
    features={i:describe_atom(m,context['arrays'],context['center'],context['psf']) for i,m in masks.items()}
    centroids={i:np.argwhere(m)[:,::-1].mean(axis=0)/context['psf'] for i,m in masks.items()}
    return np.r_[set_features(list(masks),features,centroids),ranking_statistics(images,atom_scores,fragment_scores)]


def infer(nodes,pairs,context,models):
    """Label-blind ②③ proposals over existing masks. No grade is returned."""
    from .group_relation_measurements import pair_geometry
    ids=sorted(nodes);x=np.array([nodes[i] for i in ids],float)
    relevance=predict(models['relevance']['model'],x)
    observed_scores={i:float(p) for i,p in zip(ids,relevance,strict=True)}
    keys=sorted(pairs)
    probabilities=predict(models['fragments']['model'],np.array([pairs[k] for k in keys],float)) if keys else []
    scores={k:float(p) for k,p in zip(keys,probabilities,strict=True)}
    retained=[i for i in ids if observed_scores[i]>=models['relevance']['cut']]
    all_proposals=propose(ids,scores,models['fragments']['cut'])
    primary=propose(retained,scores,models['fragments']['cut']) if retained else dict(candidates=[],partitions=[[],[]])
    partitions=[]
    for part in primary['partitions']+all_proposals['partitions']:
        if part not in partitions:partitions.append(part)
    masks=context['masks'];psf=context['psf'];center=np.asarray(context['center']);systems={}
    # Every registered image alternative is available downstream, including
    # intermediate merges. Alternative images may overlap, system members may not.
    image_pool=all_proposals['candidates']
    for number,partition in enumerate([image_pool]):
        images={f'G{i+1}':tuple(members) for i,members in enumerate(partition)}
        union_masks={i:np.logical_or.reduce([masks[a] for a in members]) for i,members in images.items()}
        features={i:describe_atom(m,context['arrays'],center,psf) for i,m in union_masks.items()}
        centroids={i:np.argwhere(m)[:,::-1].mean(axis=0)/psf for i,m in union_masks.items()}
        system_keys=list(combinations(sorted(images),2));sx=[]
        system_keys=[(a,b) for a,b in system_keys if not set(images[a])&set(images[b])]
        for a,b in system_keys:
            xy_a=np.argwhere(union_masks[a]);xy_b=np.argwhere(union_masks[b])
            geometry=dict(minimum_pixel_center_distance_psf=float(cKDTree(xy_b).query(xy_a)[0].min()/psf),endpoint_pairs=[])
            sx.append(describe_pair(union_masks[a],union_masks[b],features[a],features[b],center,psf,geometry)[:8])
        sp=predict(models['system_pairs']['model'],np.array(sx)) if sx else []
        system_scores={k:float(p) for k,p in zip(system_keys,sp,strict=True)}
        proposed=propose(list(images),system_scores,models['system_pairs']['cut'],supports=images)['candidates']
        proposed=set(proposed)|{k for k,p in system_scores.items() if p>=models['system_pairs']['cut']}
        if not proposed:continue
        proposed=sorted(proposed)
        vectors=[np.r_[set_features(p,features,centroids),ranking_statistics([images[i] for i in p],observed_scores,scores)] for p in proposed]
        set_scores=predict(models['system_sets']['model'],np.array(vectors))
        for members,p,vector in zip(proposed,set_scores,vectors,strict=True):
            nested=tuple(sorted(images[i] for i in members));entry=dict(images=[list(v) for v in nested],
                atoms=sorted({a for v in nested for a in v}),ranking_score=float(p),
                ranking_features=vector.tolist(),
                above_training_selected_cut=bool(p>=models['system_sets']['cut']),partition=number,
                source='learned_relations_over_observed_pixels',physical_lens_confirmed=False)
            if nested not in systems or p>systems[nested]['ranking_score']:systems[nested]=entry
    return dict(atom_relevance_scores=observed_scores,recommended_atoms=retained,
        sidelined_atoms=[i for i in ids if i not in retained],observations_deleted=False,
        recommended_partition=primary['partitions'][0],image_candidates=[list(g) for g in all_proposals['candidates']],
        partitions=[[list(g) for g in part] for part in partitions],
        system_candidates=sorted(systems.values(),key=lambda s:(-s['ranking_score'],s['images'])),
        scores_are_ABC_probabilities=False,ABC_executed=False,
        limitations=['Sidelined observations remain queryable and in alternative partitions.',
                    'Missing colour and local width/path validation still limit scientific investigation.'])
