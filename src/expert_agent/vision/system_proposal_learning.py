"""Whole-system proposal priorities, not science confirmation or ABC.

Pair scores are measured inputs, never admission gates. Runtime APIs accept
only measured images, numeric models and computational budgets; no references.
"""
from collections import defaultdict
from itertools import combinations
import warnings

import numpy as np

from . import grouping_learning as base
from .grouping_ranker import fit_rank

FEATURE_NAMES=(['image_count']+[f'mean_{n}' for n in base.ATOM_NAMES]+[f'max_{n}' for n in base.ATOM_NAMES]
    +['image_radius_std','max_centroid_separation_psf','mean_atom_relevance','minimum_atom_relevance',
      'mean_within_image_score','minimum_within_image_score']
    +[f'{stat}_between_image_{n}' for stat in ('mean','minimum','maximum') for n in base.PAIR_NAMES[:8]]
    +['mean_between_image_score','minimum_between_image_score','maximum_between_image_score',
      'minimum_centroid_radius_psf','maximum_centroid_radius_psf','centroid_radius_range_psf',
      'maximum_centroid_azimuth_gap_deg','centroid_azimuth_span_deg','minimum_centroid_azimuth_gap_deg'])


def canonical(images):
    return tuple(sorted(tuple(sorted(g)) for g in images))


def proposal_target(images, accepted, needs_split):
    if {a for g in images for a in g} & set(needs_split):
        return None
    value=base.candidate_target(images,accepted)
    return 2 if value==1 else 1 if value is None else 0


def training_subset(rows, per_class=16):
    """Resource-bound training only; validation keeps the full natural bank."""
    grouped=defaultdict(list)
    for row in rows:grouped[row['case_id'],row['y']].append(row)
    result=[]
    for (_,label),examples in sorted(grouped.items()):
        if label==2:
            result.extend(examples);continue
        sizes=defaultdict(list)
        for row in examples:sizes[len(row['id'])].append(row)
        for size in sizes:
            sizes[size].sort(key=lambda r:(-r.get('priority',0.),canonical(r['id'])))
        chosen=[]
        while len(chosen)<per_class and any(sizes.values()):
            for size in sorted(sizes):
                if sizes[size] and len(chosen)<per_class:chosen.append(sizes[size].pop(0))
        result.extend(chosen)
    return result


def budget_quality(rows,scores,expected_counts,*,budgets=(3,5,10,20,40)):
    bycase=defaultdict(list)
    for row,score in zip(rows,scores):
        if not row.get('injection_only',False):bycase[row['case_id']].append((row,float(score)))
    ranked={case:sorted(values,key=lambda p:(-p[1],canonical(p[0]['id']))) for case,values in bycase.items()}
    curve={}
    for budget in budgets:
        fractions=[sum(r['y']==2 for r,_ in ranked.get(case,[])[:budget])/total for case,total in expected_counts.items()]
        curve[str(budget)]=float(np.mean(fractions)) if fractions else 0.
    return float(np.mean(list(curve.values()))),curve


def choose_proposal_rank(rows,expected_counts):
    folds=base.fold_map([r['group'] for r in rows],3)
    selected_rows=training_subset(rows);selection=[]
    for reg in (.0001,.001,.01,.1):
        predictions=np.full(len(rows),.5)
        for fold in sorted(set(folds.values())):
            train=[r for r in selected_rows if folds[r['group']]!=fold]
            ids=[i for i,r in enumerate(rows) if folds[r['group']]==fold]
            if train:
                model=fit_rank(train,reg)
                predictions[ids]=base.predict(model,np.array([rows[i]['x'] for i in ids],float))
        quality,curve=budget_quality(rows,predictions,expected_counts)
        selection.append(dict(reg=reg,mean_budget_coverage=quality,budget_curve=curve))
    choice=max(selection,key=lambda r:(r['mean_budget_coverage'],r['reg']))
    return dict(model=fit_rank(selected_rows,choice['reg']),selection=selection,
                training_groups=sorted({r['group'] for r in rows}),examples=len(rows),
                fitted_examples=len(selected_rows),complete=sum(r['y']==2 for r in rows),
                partial=sum(r['y']==1 for r in rows),incompatible=sum(r['y']==0 for r in rows),
                selection_objective='Object-balanced complete-system coverage at budgets 3/5/10/20/40; natural candidates only',
                validation_scope='Conditional on outer-training upstream and proposal bank; not fully nested stacking.',
                physical_probability=False,ABC_executed=False)


def bounded_search(image_ids,support_bits,score,*,width):
    if width<1:raise ValueError('Positive computational budget required')
    ids=sorted(set(image_ids));frontier=[(i,) for i in ids];pool=set(frontier)
    sizes=[];evaluated=0;depth=1
    while frontier:
        proposals=set()
        for state in frontier:
            used=0
            for i in state:used|=support_bits[i]
            for i in ids:
                if not used & support_bits[i]:proposals.add(tuple(sorted((*state,i))))
        if not proposals:break
        proposals=sorted(proposals)
        values=score(proposals);evaluated+=len(proposals)
        if len(values)!=len(proposals) or not np.isfinite(values).all():raise ValueError('Invalid whole-system priorities')
        frontier=[state for state,_ in sorted(zip(proposals,values),key=lambda p:(-p[1],p[0]))[:width]]
        pool.update(frontier);sizes.append(len(frontier));depth+=1
    return dict(candidates=sorted(pool,key=lambda s:(len(s),s)),frontier_sizes=sizes,
                evaluated_extensions=evaluated,depth=depth,width=width,
                stop_reason='no_legal_extension',pair_score_gate=False)


def merge_ranked_queue(legacy,candidates,images,score):
    mapping={tuple(g):i for i,g in enumerate(images)}
    old={canonical(row['images']) for row in legacy}
    states={tuple(sorted(mapping[g] for g in key)) for key in old}
    states.update(candidates);states=sorted(states)
    values=score(states)
    result=[dict(images=[list(g) for g in canonical(images[i] for i in state)],ranking_score=float(value),
                 source='legacy_retained' if canonical(images[i] for i in state) in old else 'whole_score_beam',
                 physical_lens_confirmed=False) for state,value in zip(states,values)]
    return sorted(result,key=lambda r:(-r['ranking_score'],r['images']))


class SystemScene:
    """Measured candidate-image descriptors in PSF-normalized coordinates.

    Extra image descriptors may be present for training reference vectors, but
    search receives an explicit runtime image-id subset that excludes them.
    """
    def __init__(self,info,center_psf,atom_relevance,fragment_scores,atom_pairs,pair_model):
        self.info=info;self.images=[tuple(i['members']) for i in info]
        self.index={g:i for i,g in enumerate(self.images)}
        self.descriptors=np.array([r['features'] for r in info],float)
        self.centroids=np.array([r['centroid'] for r in info],float)
        self.center=np.array(center_psf,float);self.atoms=sorted(atom_relevance)
        atom_index={a:i for i,a in enumerate(self.atoms)}
        self.support_bits=[sum(1<<atom_index[a] for a in members) for members in self.images]
        self.relevance_sum=np.array([sum(atom_relevance[a] for a in g) for g in self.images])
        self.atom_count=np.array([len(g) for g in self.images])
        self.relevance_min=np.array([min(atom_relevance[a] for a in g) for g in self.images])
        links=[[fragment_scores[a,b] for a,b in combinations(g,2)] for g in self.images]
        self.fragment_sum=np.array([sum(p) for p in links]);self.fragment_count=np.array([len(p) for p in links])
        self.fragment_min=np.array([min(p) if p else np.nan for p in links])
        n=len(info);self.pair_vectors=np.full((n,n,8),np.nan);keys=[];vectors=[]
        self.separation=np.linalg.norm(self.centroids[:,None,:]-self.centroids[None,:,:],axis=2)
        offsets=self.centroids-self.center
        self.angles=np.degrees(np.arctan2(offsets[:,1],offsets[:,0]))%360
        self.angles[np.linalg.norm(offsets,axis=1)==0]=np.nan
        for a,b in combinations(range(n),2):
            if self.support_bits[a]&self.support_bits[b]:continue
            fa=self.descriptors[a];fb=self.descriptors[b];da=offsets[a];db=offsets[b]
            denom=np.linalg.norm(da)*np.linalg.norm(db)
            angle=np.degrees(np.arccos(np.clip(da@db/denom,-1,1))) if denom>0 else np.nan
            closest=min(atom_pairs[tuple(sorted((i,j)))][0] for i in self.images[a] for j in self.images[b])
            vector=np.array([closest,self.separation[a,b],abs(fa[2]-fb[2]),angle,
                             abs(np.log(info[a]['area']/info[b]['area'])),abs(fa[5]-fb[5]),abs(fa[9]-fb[9]),abs(fa[3]-fb[3])])
            self.pair_vectors[a,b]=self.pair_vectors[b,a]=vector;keys.append((a,b));vectors.append(vector)
        self.pair_scores=np.full((n,n),np.nan)
        probabilities=base.predict(pair_model,np.array(vectors)) if vectors else []
        for (a,b),value in zip(keys,probabilities):self.pair_scores[a,b]=self.pair_scores[b,a]=value
        self._cache={}

    def ids(self,images):return tuple(sorted(self.index[g] for g in canonical(images)))

    def features(self,states):
        missing=defaultdict(list)
        for state in states:
            if state not in self._cache:missing[len(state)].append(state)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            for size,items in missing.items():
                for state in items:
                    used=0
                    for i in state:
                        if used & self.support_bits[i]:raise ValueError('An observed atom cannot occur twice')
                        used|=self.support_bits[i]
                ix=np.array(items,int);values=self.descriptors[ix]
                shape=np.column_stack([np.full(len(ix),size),np.nanmean(values,axis=1),np.nanmax(values,axis=1),np.std(values[:,:,2],axis=1)])
                if size>1:
                    a,b=np.triu_indices(size,1);left=ix[:,a];right=ix[:,b]
                    separation=self.separation[left,right].max(axis=1)
                    between=self.pair_vectors[left,right];prob=self.pair_scores[left,right]
                    pair_stats=np.column_stack([np.nanmean(between,axis=1),np.nanmin(between,axis=1),np.nanmax(between,axis=1),
                                                np.mean(prob,axis=1),np.min(prob,axis=1),np.max(prob,axis=1)])
                else:
                    separation=np.zeros(len(ix));pair_stats=np.full((len(ix),27),np.nan)
                count=self.fragment_count[ix].sum(axis=1)
                within=np.divide(self.fragment_sum[ix].sum(axis=1),count,out=np.full(len(ix),np.nan),where=count>0)
                relation=np.column_stack([self.relevance_sum[ix].sum(axis=1)/self.atom_count[ix].sum(axis=1),
                                          self.relevance_min[ix].min(axis=1),within,np.nanmin(self.fragment_min[ix],axis=1)])
                radii=values[:,:,1];radius_stats=np.column_stack([radii.min(axis=1),radii.max(axis=1),np.ptp(radii,axis=1)])
                angle=np.sort(self.angles[ix],axis=1);gaps=np.diff(np.column_stack([angle,angle[:,0]+360]),axis=1)
                angular=np.column_stack([gaps.max(axis=1),360-gaps.max(axis=1),gaps.min(axis=1)])
                result=np.column_stack([shape,separation,relation,pair_stats,radius_stats,angular])
                assert result.shape[1]==len(FEATURE_NAMES)
                self._cache.update({state:row for state,row in zip(items,result)})
        return np.array([self._cache[state] for state in states],float)

    def scorer(self,model):
        return lambda states:base.predict(model,self.features(states)) if states else np.array([])
