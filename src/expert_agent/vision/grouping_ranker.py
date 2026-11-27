"""Within-object preference ranking: complete > valid partial > incompatible.

Partial candidates are useful explanations, never relabelled as non-lenses.
Output is a candidate priority, not a calibrated physical probability.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .grouping_learning import _design,fold_map,predict,best_cut


def preference_pairs(rows):
    bycase=defaultdict(list)
    for i,row in enumerate(rows):bycase[row['case_id']].append(i)
    a=[];b=[]
    for ids in bycase.values():
        for i in ids:
            for j in ids:
                if rows[i]['y']>rows[j]['y']:a.append(i);b.append(j)
    return np.array(a,int),np.array(b,int)


def fit_rank(rows,reg):
    x=np.array([r['x'] for r in rows],float)
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    filled=np.where(np.isfinite(x),x,median);scale=filled.std(axis=0);scale[scale==0]=1.
    z=_design(x,median,scale);a,b=preference_pairs(rows)
    model=dict(median=median.tolist(),scale=scale.tolist(),regularization=float(reg),constant=None,
        method='within_object_logistic_preference',partial_is_nonlens_label=False)
    if not len(a):model['constant']=.5;return model
    difference=z[a]-z[b]
    groups=np.array([rows[i]['case_id'] for i in a]);_,idx,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weights=1./counts[idx];weights/=weights.sum()
    def objective(w):
        margin=difference@w
        return float(weights@np.logaddexp(0,-margin)+reg/2*(w@w)),difference.T@(-weights*expit(-margin))+reg*w
    result=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'gtol':1e-7})
    if not result.success:raise ValueError('Preference ranking did not converge: '+result.message)
    model['weights']=result.x.tolist();return model


def reciprocal_rank(rows,scores):
    order=sorted(range(len(rows)),key=lambda i:(-scores[i],tuple(tuple(v) for v in rows[i].get('id',[[str(i)]]))))
    return next((1./rank for rank,i in enumerate(order,1) if rows[i]['y']==2),0.)


def choose_rank(rows):
    folds=fold_map([r['group'] for r in rows],3);records=[]
    for reg in (.0001,.001,.01,.1):
        scores=np.zeros(len(rows))
        for fold in set(folds.values()):
            train=[r for r in rows if folds[r['group']]!=fold]
            indices=[i for i,r in enumerate(rows) if folds[r['group']]==fold]
            if not train:scores[indices]=.5;continue
            model=fit_rank(train,reg)
            scores[indices]=predict(model,np.array([rows[i]['x'] for i in indices],float))
        rr=[]
        for case in {r['case_id'] for r in rows}:
            ids=[i for i,r in enumerate(rows) if r['case_id']==case]
            positive=[i for i in ids if rows[i]['y']==2]
            if positive:
                rr.append(reciprocal_rank([rows[i] for i in ids],[scores[i] for i in ids]))
        cut=best_cut([r['y']==2 for r in rows],scores)
        records.append(dict(reg=reg,cut=cut,mean_reciprocal_rank=float(np.mean(rr)) if rr else 0.))
    choice=max(records,key=lambda r:(r['mean_reciprocal_rank'],r['reg']))
    return dict(model=fit_rank(rows,choice['reg']),cut=choice['cut'],selection=records,
        training_groups=sorted({r['group'] for r in rows}),examples=len(rows),
        reference_complete=sum(r['y']==2 for r in rows),valid_partial=sum(r['y']==1 for r in rows),incompatible=sum(r['y']==0 for r in rows),
        inner_validation_scope='Conditional ranker selection; upstream models fitted on this outer training set. Outer test objects remain unseen.')
