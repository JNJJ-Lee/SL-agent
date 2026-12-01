import math
import numpy as np

CONFIGS=('arc','segmented_arc','observed_segmented_arc','multiple')

COMMON=('peak_snr','integrated_snr','edge_gradient','core_overlap','radial_prominence','radial_sharpness','annular_prominence','annular_sharpness','color_contrast','color_consistency')

ARC=('arc_morphology','angle','length','width','alignment','local_tangential','foreground_fraction','raw_contrast','raw_positive')

MULTI=('first_shape','second_shape','multi_layout','radius_compatibility','multi_span','multi_separation')

NUMERIC=COMMON+ARC+MULTI

POSITIVE={'radial_prominence','radial_sharpness','annular_prominence','annular_sharpness',
    'arc_morphology','angle','length','width','alignment','local_tangential','raw_positive',
    'first_shape','second_shape','multi_layout','radius_compatibility','multi_span','multi_separation'}

PRODUCTS=(('shape_x_radial','arc_morphology','radial_prominence'),('shape_x_annular','arc_morphology','annular_prominence'),
 ('radial_visible_x_sharp','radial_prominence','radial_sharpness'),('annular_visible_x_sharp','annular_prominence','annular_sharpness'),
 ('alignment_x_length','alignment','length'),('narrowness_x_foreground','width','foreground_fraction'),
 ('signal_x_foreground','integrated_snr','foreground_fraction'),('layout_x_color','multi_layout','color_consistency'))

HINGES={'angle':(.25,.5,.75),'length':(.5,1.,1.5),'radial_prominence':(.2,.4,.6),'annular_prominence':(.2,.4,.6),'foreground_fraction':(.3,.5,.7)}

def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)

def validate(c):
    if not isinstance(c,dict) or set(c)!={'configuration',*NUMERIC}:raise ValueError('Only declared numeric observations allowed; labels/identity/old decisions forbidden')
    if c['configuration'] not in CONFIGS:raise ValueError('Unknown observation configuration')
    if any(c[k] is not None and not finite(c[k]) for k in NUMERIC):raise ValueError('Finite numeric observation or explicit None required')

def applicable(c,k):return k in COMMON or k in (MULTI if c['configuration']=='multiple' else ARC)

def transformed(k,v):
    if v is None:return None
    if k in ('peak_snr','integrated_snr','edge_gradient','raw_contrast'):return math.copysign(math.log1p(abs(v)),v)
    if k in ('angle','multi_span'):return min(2.,max(0.,v/180.))
    if k=='length':return min(3.,max(0.,v/6.))
    if k=='multi_separation':return min(3.,max(0.,v/3.))
    if k=='width':return 1-min(1.5,max(0.,v/.8))
    return min(2.,max(-1.,v))

def fit_transform(contexts):
    for c in contexts:validate(c)
    stats={}
    for group in ('arc','multiple'):
        stats[group]={}
        for k in NUMERIC:
            values=[transformed(k,c[k]) for c in contexts if ('multiple' if c['configuration']=='multiple' else 'arc')==group and applicable(c,k) and c[k] is not None]
            if k.startswith('color_'):center,scale=.5,.5
            else:center=float(np.median(values)) if values else 0.;scale=max(.1,float(np.std(values))) if values else 1.
            stats[group][k]=dict(center=center,scale=scale,observed=len(values))
    return dict(stats=stats,missing='zero centered contribution; no missing flags',version='config_facts_v1')

def named_values(c,transform,basis):
    validate(c)
    if basis not in ('shared','gated','joint'):raise ValueError('Unknown fixed evidence basis')
    group='multiple' if c['configuration']=='multiple' else 'arc';stats=transform['stats'][group]
    values={'intercept':1.}
    for config in CONFIGS[1:]:values['configuration='+config]=float(c['configuration']==config)
    for k in NUMERIC:
        prefix='common:' if k in COMMON else 'multiple:' if k in MULTI else 'arc:'
        v=transformed(k,c[k]) if applicable(c,k) else None
        values[prefix+k]=0. if v is None else max(-4.,min(4.,(v-stats[k]['center'])/stats[k]['scale']))
    if basis in ('gated','joint'):
        # Main shared term + separate arc/multiple deviations; fine representation
        # still shares statistical strength instead of training four tiny models.
        for g in ('arc','multiple'):
            for k in COMMON:
                values['gate='+g+':'+k]=values['common:'+k] if group==g else 0.
    if basis=='joint':
        for name,first,second in PRODUCTS:
            valid=applicable(c,first) and applicable(c,second) and c[first] is not None and c[second] is not None
            values['joint:'+name]=max(0.,transformed(first,c[first]))*max(0.,transformed(second,c[second])) if valid else 0.
        for k,knots in HINGES.items():
            for t in knots:
                # Difference from the imputation center makes unknown exactly neutral.
                v=transformed(k,c[k]) if applicable(c,k) else None;center=stats[k]['center']
                values[f'hinge:{k}@{t:g}']=max(0.,v-t)-max(0.,center-t) if v is not None else 0.
        for kind in ('prominence','sharpness'):
            a,b=c['radial_'+kind],c['annular_'+kind]
            values['joint:direction_difference_'+kind]=abs(a-b) if a is not None and b is not None else 0.
    return values

def design(contexts,transform,basis):
    vv=[named_values(c,transform,basis) for c in contexts]
    names=list(vv[0]);return names,np.array([[v[k] for k in names] for v in vv],dtype=float)
