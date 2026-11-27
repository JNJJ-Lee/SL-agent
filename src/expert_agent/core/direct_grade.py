"""Direct ABC exploration. No score regression and no score-to-grade mapping."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, expit
from .exploratory_grading import fit_preprocessor, transform, ordinal_probabilities

CLASSES=('C','B','A')


def fit_classifier(x,grades,family,parameters):
    prep=fit_preprocessor(x);z=transform(x,prep);yi=np.array([CLASSES.index(g) for g in grades]);onehot=np.eye(3)[yi]
    n,p=z.shape;model={'family':family,'parameters':parameters,'preprocessor':prep,'classes':CLASSES}
    if family=='logistic':
        design=np.column_stack((np.ones(n),z));alpha=parameters['alpha']
        def objective(raw):
            w=raw.reshape(p+1,3);prob=softmax(design@w,axis=1)
            loss=-np.log(np.maximum(prob[np.arange(n),yi],1e-15)).sum()+alpha*(w[1:]**2).sum()/2
            grad=design.T@(prob-onehot);grad[1:]+=alpha*w[1:]
            return loss,grad.ravel()
        fitted=minimize(objective,np.zeros((p+1)*3),jac=True,method='L-BFGS-B',options={'maxiter':1000})
        if not fitted.success:raise ValueError(str(fitted.message))
        model['weights']=fitted.x.reshape(p+1,3).tolist()
    elif family=='ordinal':
        alpha=parameters['alpha'];observed=[g for g in CLASSES if g in grades];indices=np.array([observed.index(g) for g in grades]);m=len(observed)-1
        if not m:raise ValueError('Ordinal training requires more than one observed grade')
        cumulative=np.array([np.mean(indices<=j) for j in range(m)]);tau=np.log(cumulative/(1-cumulative))
        initial=np.r_[np.zeros(p),tau[0],np.log(np.expm1(np.diff(tau)))]
        def unpack(v):return v[:p],np.r_[v[p],v[p]+np.cumsum(np.logaddexp(0.,v[p+1:]))]
        def objective(v):
            beta,tau=unpack(v);cdf=expit(tau[None,:]-z@beta[:,None]);density=cdf*(1-cdf)
            probs=np.diff(np.column_stack((np.zeros(n),cdf,np.ones(n))),axis=1);prob=np.maximum(probs[np.arange(n),indices],1e-15)
            upper=np.where(indices<m,density[np.arange(n),np.minimum(indices,m-1)],0.)
            lower=np.where(indices>0,density[np.arange(n),np.maximum(indices-1,0)],0.)
            dbeta=z.T@((upper-lower)/prob)+alpha*beta
            dt=np.array([np.sum(((indices==j+1).astype(int)-(indices==j).astype(int))*density[:,j]/prob) for j in range(m)])
            raw=np.r_[dt.sum(),[dt[j:].sum()*expit(v[p+j]) for j in range(1,m)]]
            return float(-np.log(prob).sum()+alpha*(beta@beta)/2),np.r_[dbeta,raw]
        result=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':1000})
        if not result.success:raise ValueError(str(result.message))
        beta,tau=unpack(result.x);model.update(beta=beta.tolist(),thresholds=tau.tolist(),observed_classes=observed)
    elif family=='gradient_boosting':
        # Multi-output squared-gradient trees fitted to multinomial log-loss
        # residuals; depth/min leaf are fixed, not fitted to the eight C labels.
        prior=(onehot.sum(axis=0)+.5)/(n+1.5);initial=np.log(prior);logits=np.tile(initial,(n,1));trees=[]
        masks=[];splits=[]
        for col in range(p):
            for t in np.unique(np.quantile(z[:,col],np.linspace(.1,.9,9))):
                masks.append(z[:,col]<=t);splits.append((col,float(t)))
        all_masks=np.asarray(masks,float)
        def tree(indices,residual,depth):
            values=residual[indices];leaf={'value':values.mean(axis=0).tolist()}
            if depth==0 or len(indices)<20:return leaf
            tests=all_masks[:,indices];counts=tests.sum(axis=1);right=len(indices)-counts;valid=(counts>=10)&(right>=10)
            sums=tests@values;total=values.sum(axis=0)
            gain=(sums*sums).sum(axis=1)/np.maximum(counts,1)+((total-sums)**2).sum(axis=1)/np.maximum(right,1)-(total*total).sum()/len(indices)
            gain[~valid]=-np.inf;best=int(np.argmax(gain))
            if gain[best]<=0:return leaf
            col,t=splits[best];left=z[indices,col]<=t
            return {'column':col,'threshold':t,'left':tree(indices[left],residual,depth-1),'right':tree(indices[~left],residual,depth-1)}
        for _ in range(parameters['trees']):
            fitted=tree(np.arange(n),onehot-softmax(logits,axis=1),2);trees.append(fitted)
            logits+=parameters['learning_rate']*tree_predict(fitted,z)
        model.update(initial_logits=initial.tolist(),trees=trees)
    else:raise ValueError('Unsupported direct-grade family')
    return model


def tree_predict(tree,z):
    if 'value' in tree:return np.tile(tree['value'],(len(z),1))
    result=np.empty((len(z),3));mask=z[:,tree['column']]<=tree['threshold']
    result[mask]=tree_predict(tree['left'],z[mask]);result[~mask]=tree_predict(tree['right'],z[~mask]);return result


def predict_probabilities(model,x):
    z=transform(x,model['preprocessor'])
    if model['family']=='logistic':return softmax(np.column_stack((np.ones(len(z)),z))@np.asarray(model['weights']),axis=1)
    if model['family']=='ordinal':
        prob=ordinal_probabilities(z,model['beta'],model['thresholds']);full=np.zeros((len(z),3))
        for j,g in enumerate(model['observed_classes']):full[:,CLASSES.index(g)]=prob[:,j]
        return full
    logits=np.tile(model['initial_logits'],(len(z),1))
    for tree in model['trees']:logits+=model['parameters']['learning_rate']*tree_predict(tree,z)
    return softmax(logits,axis=1)


def classification_metrics(rows):
    from .exploratory_grading import metrics
    result=metrics(rows);result.pop('score')
    ab=metrics([r for r in rows if r['catalogue_grade'] in {'A','B'}]);ab.pop('score')
    result['AB_primary_metrics']=ab
    return result


def infer_grade_rows(model,x,ids,gradability):
    """Inference requires no catalogue entry, only evidence sufficiency."""
    x=np.asarray(x,float);usable=[j for j,oid in enumerate(ids) if gradability[oid]['gradable']]
    probabilities=dict(zip(usable,predict_probabilities(model,x[usable]).tolist())) if usable else {}
    return [{'id_str':oid,'predicted_grade':CLASSES[int(np.argmax(probabilities[j]))] if j in probabilities else 'UNKNOWN',
             'grade_probabilities':{label:probabilities[j][CLASSES.index(label)] if j in probabilities else None for label in ('A','B','C')},
             'gradability':gradability[oid]} for j,oid in enumerate(ids)]
