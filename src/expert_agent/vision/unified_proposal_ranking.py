"""Lightweight nonlinear priorities and exact-membership candidate features.

This supervised model ranks grouping hypotheses. It does NOT classify ABC or
produce a physical lens probability. Tree split candidates come from training
measurements; depth/rounds are computational model-selection parameters.
"""
from collections import defaultdict
import math
import warnings
import numpy as np
from .candidate_science_features import CANDIDATE_FEATURE_NAMES,PAIR_COLOUR_NAMES,pair_colour_features

VERSION='unified_proposal_priority_20261102_v1'


def _encode(x,medians):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=len(medians):raise ValueError('Proposal feature schema mismatch')
    return np.column_stack([np.where(np.isfinite(x),x,medians),~np.isfinite(x)])


def _tree_predict(tree,x):
    if 'leaf' in tree:return np.full(len(x),tree['leaf'])
    left=x[:,tree['feature']]<tree['threshold'];out=np.empty(len(x))
    out[left]=_tree_predict(tree['left'],x[left]);out[~left]=_tree_predict(tree['right'],x[~left])
    return out


def fit_priority(x,y,groups,*,rounds=64,depth=2,feature_names=None):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)!=len(y) or len(y)!=len(groups) or not len(y) or not np.isfinite(y).all():raise ValueError('Aligned finite proposal supervision required')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);medians=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
    medians=np.nan_to_num(medians,nan=0.);z=_encode(x,medians)
    bycase=defaultdict(lambda:defaultdict(list))
    for i,(g,label) in enumerate(zip(groups,y)):bycase[g][float(label)].append(i)
    weight=np.zeros(len(y))
    for classes in bycase.values():
        for ids in classes.values():weight[ids]=1/(len(bycase)*len(classes)*len(ids))
    cuts=[np.unique(np.quantile(z[:,f],np.linspace(0,1,17)[1:-1])) for f in range(z.shape[1])]
    cuts=[a[(a>np.min(z[:,f]))&(a<np.max(z[:,f]))] if np.min(z[:,f])!=np.max(z[:,f]) else np.array([]) for f,a in enumerate(cuts)]
    # Include a midpoint for binary features if quantiles landed on endpoints.
    for f,a in enumerate(cuts):
        if not len(a) and np.min(z[:,f])!=np.max(z[:,f]):cuts[f]=np.array([(np.min(z[:,f])+np.max(z[:,f]))/2])
    encoded=np.column_stack([np.searchsorted(a,z[:,f],side='right') for f,a in enumerate(cuts)]).astype(np.uint8)
    initial=float(weight@y/weight.sum());prediction=np.full(len(y),initial);trees=[];rng=np.random.default_rng(20261102)
    shrink=.1;min_leaf=max(2,int(math.sqrt(len(bycase))))
    def build(ids,residual,level):
        w=weight[ids];total=w.sum();target=float(w@residual[ids]);leaf=dict(leaf=target/total if total else 0.)
        if level==0 or len(ids)<2*min_leaf:return leaf
        features=rng.permutation(z.shape[1])[:min(32,z.shape[1])];best=None;best_gain=-np.inf
        for f in features:
            if not len(cuts[f]):continue
            b=encoded[ids,f];n=len(cuts[f])+1
            counts=np.bincount(b,minlength=n);cw=np.cumsum(np.bincount(b,weights=w,minlength=n))[:-1]
            cy=np.cumsum(np.bincount(b,weights=w*residual[ids],minlength=n))[:-1]
            rows=np.cumsum(counts)[:-1];valid=(rows>=min_leaf)&((len(ids)-rows)>=min_leaf)&(cw>0)&((total-cw)>0)
            if not valid.any():continue
            gain=np.full(len(cw),-np.inf);gain[valid]=cy[valid]**2/cw[valid]+(target-cy[valid])**2/(total-cw[valid])-target**2/total
            split=int(np.argmax(gain))
            if gain[split]>best_gain:best_gain=float(gain[split]);best=(int(f),split)
        if best is None or (level==1 and best_gain<=1e-15):return leaf
        f,split=best;left=ids[encoded[ids,f]<=split]
        right=ids[encoded[ids,f]>split]
        return dict(feature=f,threshold=float(cuts[f][split]),left=build(left,residual,level-1),right=build(right,residual,level-1))
    for _ in range(rounds):
        tree=build(np.arange(len(y)),y-prediction,depth);trees.append(tree);prediction+=shrink*_tree_predict(tree,z)
    return dict(version=VERSION,input_features=x.shape[1],feature_names=list(feature_names) if feature_names is not None else None,
                medians=medians.tolist(),initial=initial,shrinkage=shrink,trees=trees,depth=depth,
                physical_probability=False,ABC_model=False,training_groups=sorted(set(groups)),
                training_rows=len(y),weighting='Equal objects, equal available preference classes within object')


def predict_priority(model,x,*,feature_names=None,rounds=None):
    if feature_names is not None and model.get('feature_names')!=list(feature_names):raise ValueError('Proposal feature order mismatch')
    z=_encode(x,np.asarray(model['medians']));out=np.full(len(z),model['initial'])
    for tree in model['trees'][:rounds]:out+=model['shrinkage']*_tree_predict(tree,z)
    return out


PAIR_NAMES=('azimuth_separation_deg','radius_difference_psf','centroid_separation_psf',
            'log_area_ratio','extent_difference_psf','radial_width_difference_psf','tangent_difference_deg')+PAIR_COLOUR_NAMES
ROLE_NAMES=('minimum_azimuth_gap_deg','maximum_azimuth_gap_deg','centroid_azimuth_span_deg',
            'azimuth_gap_std_deg','opposite_to_longest_deg','extent_ratio','radius_ratio')
SYSTEM_FEATURE_NAMES=('image_count',)+tuple(f'{s}_{n}' for s in ('mean','maximum','minimum') for n in CANDIDATE_FEATURE_NAMES)+tuple(f'{s}_{n}' for s in ('mean','maximum','minimum') for n in PAIR_NAMES)+ROLE_NAMES


class CandidateScene:
    def __init__(self,groups,center_psf,atomic_photometry):
        if any(set(g)&{'reference','expert_grade','grade','label'} for g in groups):raise ValueError('Answers forbidden in runtime candidate features')
        self.groups=groups;self.images=[tuple(g['atoms']) for g in groups];self.index={tuple(sorted(g)):i for i,g in enumerate(self.images)}
        self.values=np.array([g['features'] for g in groups],float);self.center=np.array(center_psf,float)
        if self.values.shape[1]!=len(CANDIDATE_FEATURE_NAMES):raise ValueError('Candidate feature schema mismatch')
        self.xy=np.array([g['centroid_psf'] for g in groups],float);self.offset=self.xy-self.center
        self.radius=np.linalg.norm(self.offset,axis=1);self.angles=np.degrees(np.arctan2(self.offset[:,1],self.offset[:,0]))%360
        self.area=np.array([g['footprint_pixels'] for g in groups]);self.photo=atomic_photometry
        atoms=sorted({a for g in self.images for a in g});ix={a:i for i,a in enumerate(atoms)}
        self.bits=[sum(1<<ix[a] for a in g) for g in self.images];self.pairs={};self.cache={};self.feature_names=SYSTEM_FEATURE_NAMES

    def state(self,images):return tuple(sorted(self.index[tuple(sorted(g))] for g in images))

    def pair(self,a,b):
        key=tuple(sorted((a,b)))
        if key in self.pairs:return self.pairs[key]
        denominator=self.radius[a]*self.radius[b]
        angle=float(np.degrees(np.arccos(np.clip(self.offset[a]@self.offset[b]/denominator,-1.,1.)))) if denominator>0 else np.nan
        f,g=self.values[a],self.values[b]
        colour=pair_colour_features(self.photo,self.images[a],self.images[b]) if self.photo.get('bands') else [0,None,None,None,None]
        result=np.array([angle,abs(self.radius[a]-self.radius[b]),np.linalg.norm(self.xy[a]-self.xy[b]),
                         abs(math.log(self.area[a]/self.area[b])),abs(f[7]-g[7]),abs(f[3]-g[3]),
                         abs(f[25]-g[25]),*colour],float)
        self.pairs[key]=result;return result

    def features(self,states):
        todo=defaultdict(list)
        for state in states:
            if state not in self.cache:todo[len(state)].append(state)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            for size,items in todo.items():
                for state in items:
                    used=0
                    for i in state:
                        if used&self.bits[i]:raise ValueError('Candidate images overlap in observed atoms')
                        used|=self.bits[i]
                ix=np.array(items,int);values=self.values[ix]
                matrix=[np.full(len(ix),size),np.nanmean(values,axis=1),np.nanmax(values,axis=1),np.nanmin(values,axis=1)]
                roles=[];pair_rows=[]
                for state in items:
                    pairs=[self.pair(a,b) for j,a in enumerate(state) for b in state[j+1:]]
                    if pairs:
                        p=np.array(pairs);pair_rows.append(np.r_[np.nanmean(p,axis=0),np.nanmax(p,axis=0),np.nanmin(p,axis=0)])
                    else:pair_rows.append(np.full(3*len(PAIR_NAMES),np.nan))
                    angles=np.sort(self.angles[list(state)]);gaps=np.diff(np.r_[angles,angles[0]+360])
                    extent=self.values[list(state),7];r=self.radius[list(state)];longest=state[int(np.nanargmax(extent))]
                    opposites=[self.pair(longest,i)[0] for i in state if i!=longest]
                    roles.append([float(gaps.min()),float(gaps.max()),float(360-gaps.max()),float(np.std(gaps)),
                                  float(np.nanmax(opposites)) if opposites else np.nan,
                                  float(np.max(extent)/np.min(extent)) if np.min(extent)>0 else np.nan,
                                  float(r.max()/r.min()) if r.min()>0 else np.nan])
                result=np.column_stack([*matrix,np.array(pair_rows),np.array(roles)])
                if result.shape[1]!=len(SYSTEM_FEATURE_NAMES):raise ValueError('Whole-system feature order mismatch')
                self.cache.update(zip(items,result))
        output=np.array([self.cache[s] for s in states],float)
        if len(self.cache)>50000:self.cache.clear()
        return output

    def score(self,states,model):
        scores=[]
        for i in range(0,len(states),1024):scores.extend(predict_priority(model,self.features(states[i:i+1024]),feature_names=self.feature_names))
        return np.array(scores)


def expand_states(frontier,bits):
    proposed=set()
    for state in frontier:
        used=0
        for i in state:used|=bits[i]
        for i,bit in enumerate(bits):
            if not used&bit:proposed.add(tuple(sorted((*state,i))))
    return sorted(proposed)
