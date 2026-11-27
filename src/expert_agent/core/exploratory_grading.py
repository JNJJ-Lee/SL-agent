"""Small reproducible supervised baselines; never the official grader."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

GRADES = ('C','B','A')


def fit_preprocessor(x):
    x=np.asarray(x,float);medians=[]
    for column in x.T:
        valid=column[np.isfinite(column)];medians.append(float(np.median(valid)) if len(valid) else 0.)
    filled=np.where(np.isfinite(x),x,medians)
    means=filled.mean(axis=0);scales=filled.std(axis=0);scales[scales==0]=1.
    encoded=np.concatenate(((filled-means)/scales,~np.isfinite(x)),axis=1)
    keep=np.flatnonzero(encoded.std(axis=0)>1e-12)
    return {'medians':medians,'means':means.tolist(),'scales':scales.tolist(),'keep':keep.tolist(),
            'all_missing_training_columns':np.flatnonzero(~np.isfinite(x).any(axis=0)).tolist()}


def transform(x, prep):
    x=np.asarray(x,float);filled=np.where(np.isfinite(x),x,prep['medians'])
    values=np.concatenate(((filled-prep['means'])/prep['scales'],~np.isfinite(x)),axis=1)
    return values[:,prep['keep']]


def kernel(a,b,gamma):
    distances=np.maximum(0.,(a*a).sum(axis=1)[:,None]+(b*b).sum(axis=1)[None,:]-2*a@b.T)
    return np.exp(-gamma*distances)


def ordinal_probabilities(x,beta,thresholds):
    cdf=expit(np.asarray(thresholds)[None,:]-x@np.asarray(beta)[:,None])
    return np.diff(np.column_stack((np.zeros(len(x)),cdf,np.ones(len(x)))),axis=1)


def fit_model(x,scores,grades,family,parameters):
    prep=fit_preprocessor(x);z=transform(x,prep);y=np.asarray(scores,float)
    alpha=parameters['alpha'];model={'family':family,'parameters':parameters,'preprocessor':prep}
    if family=='ridge':
        mean=float(y.mean());beta=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-mean))
        model.update(mean=mean,beta=beta.tolist())
    elif family=='rbf_kernel':
        gamma=parameters['gamma_scale']/max(z.shape[1],1);mean=float(y.mean())
        weights=np.linalg.solve(kernel(z,z,gamma)+alpha*np.eye(len(z)),y-mean)
        model.update(mean=mean,gamma=gamma,training_vectors=z.tolist(),weights=weights.tolist())
    elif family=='ordinal':
        observed=[g for g in GRADES if g in grades];indices=np.array([observed.index(g) for g in grades]);m=len(observed)-1;p=z.shape[1]
        class_means=[float(y[indices==j].mean()) for j in range(len(observed))]
        if m==0:model.update(beta=np.zeros(p).tolist(),thresholds=[],classes=observed,class_means=class_means,converged=True)
        else:
            cumulative=np.array([np.mean(indices<=j) for j in range(m)])
            initial_tau=np.log(cumulative/(1-cumulative))
            initial=np.r_[np.zeros(p),initial_tau[0],np.log(np.expm1(np.diff(initial_tau)))]
            def unpack(v):
                raw=v[p:];tau=np.r_[raw[0],raw[0]+np.cumsum(np.logaddexp(0.,raw[1:]))]
                return v[:p],tau
            def objective(v):
                beta,tau=unpack(v);cdf=expit(tau[None,:]-z@beta[:,None]);density=cdf*(1-cdf)
                probs=np.diff(np.column_stack((np.zeros(len(z)),cdf,np.ones(len(z)))),axis=1)
                prob=np.maximum(probs[np.arange(len(z)),indices],1e-15)
                upper=np.where(indices<m,density[np.arange(len(z)),np.minimum(indices,m-1)],0.)
                lower=np.where(indices>0,density[np.arange(len(z)),np.maximum(indices-1,0)],0.)
                deta=(upper-lower)/prob
                dbeta=z.T@deta+alpha*beta
                dtau=np.array([np.sum(((indices==j+1)-(indices==j).astype(int))*density[:,j]/prob) for j in range(m)])
                draw=np.r_[dtau.sum(),np.array([dtau[j:].sum()*expit(v[p+j]) for j in range(1,m)])]
                return float(-np.log(prob).sum()+alpha*(beta@beta)/2),np.r_[dbeta,draw]
            result=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-10})
            if not result.success:raise ValueError('Ordinal optimization failed: '+str(result.message))
            beta,tau=unpack(result.x);model.update(beta=beta.tolist(),thresholds=tau.tolist(),classes=observed,class_means=class_means,
                                                 converged=True,iterations=int(result.nit))
    else:raise ValueError('Unknown exploratory model')
    return model


def predict_model(model,x):
    z=transform(x,model['preprocessor'])
    if model['family']=='ridge':return model['mean']+z@np.asarray(model['beta'])
    if model['family']=='rbf_kernel':return model['mean']+kernel(z,np.asarray(model['training_vectors']),model['gamma'])@np.asarray(model['weights'])
    return ordinal_probabilities(z,model['beta'],model['thresholds'])@np.asarray(model['class_means'])


def metrics(rows):
    """Classification includes UNKNOWN; scores report conditional coverage."""
    confusion={g:{p:0 for p in ('A','B','C','UNKNOWN')} for g in ('A','B','C')}
    for row in rows:confusion[row['catalogue_grade']][row['predicted_grade']]+=1
    per_class={};recalls=[];f1s=[];precisions=[]
    for g in ('A','B','C'):
        tp=confusion[g][g];support=sum(confusion[g].values());predicted=sum(confusion[h][g] for h in confusion)
        precision=tp/predicted if predicted else None;recall=tp/support if support else None
        f1=2*tp/(support+predicted) if support+predicted else None
        per_class[g]={'precision':precision,'recall':recall,'f1':f1,'support':support}
        if support:recalls.append(recall);precisions.append(precision or 0.);f1s.append(f1 or 0.)
    scored=[r for r in rows if r.get('predicted_score') is not None]
    residual=np.array([r['predicted_score']-r['expert_score'] for r in scored]);truth=np.array([r['expert_score'] for r in scored]);pred=np.array([r['predicted_score'] for r in scored])
    score={'count':len(scored),'coverage':len(scored)/len(rows) if rows else None,
           'MAE':float(np.mean(np.abs(residual))) if len(residual) else None,
           'RMSE':float(np.sqrt(np.mean(residual**2))) if len(residual) else None,
           'Spearman':float(spearmanr(truth,pred).statistic) if len(scored)>1 and np.std(truth)>0 and np.std(pred)>0 else None,
           'residual_quantiles':{str(q):float(np.quantile(residual,q)) for q in (0,.1,.25,.5,.75,.9,1)} if len(residual) else {}}
    unknown=sum(confusion[g]['UNKNOWN'] for g in confusion)
    return {'count':len(rows),'confusion_matrix':confusion,'overall_accuracy':sum(confusion[g][g] for g in confusion)/len(rows) if rows else None,
            'balanced_accuracy':float(np.mean(recalls)) if recalls else None,'macro_precision':float(np.mean(precisions)) if precisions else None,
            'macro_recall':float(np.mean(recalls)) if recalls else None,'macro_f1':float(np.mean(f1s)) if f1s else None,
            'macro_definition':'classes present in true cohort; undefined precision counted as zero only in macro summary',
            'per_class':per_class,'A_to_B':confusion['A']['B'],'B_to_A':confusion['B']['A'],
            'C_to_A':confusion['C']['A'],'C_to_B':confusion['C']['B'],'UNKNOWN_count':unknown,'UNKNOWN_rate':unknown/len(rows) if rows else None,
            'score':score,'X_evaluation':'unavailable because no labelled X samples were supplied.'}
