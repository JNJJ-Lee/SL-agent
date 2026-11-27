"""Bounded morphology hypotheses. No labels, learned rankers or mask editing.

An ellipse describes an investigation band, NOT a critical curve or lens model.
All thresholds below specify uncalibrated search resolution, never probabilities.
"""
from itertools import combinations
import hashlib,json
import numpy as np
from scipy.spatial import cKDTree

FAMILIES=('arc_band','distributed_quad','other_configuration')
LIMITATIONS=('Same-exposure morphology only; no source identity or lens confirmation. '
              'Off-band means outside this explanation, not noise. Central/radial images and '
              'multiple source planes need competing hypotheses. Geometry stability is internal, not validation.')


def _points(masks,center,psf):
    c=np.asarray(center,float)
    if c.shape!=(2,) or not np.isfinite(c).all() or not np.isfinite(psf) or psf<=0:
        raise ValueError('Finite xy center and positive PSF required')
    points={};shape=None
    for sid,m in sorted(masks.items()):
        a=np.asarray(m)
        if a.ndim!=2 or not np.isin(a,[0,1]).all():raise ValueError('Binary 2D masks required')
        if shape is not None and a.shape!=shape:raise ValueError('Masks must share pixel grid')
        shape=a.shape;y,x=np.where(a)
        if len(x):points[sid]=np.column_stack([x,y]).astype(float)
    return points,c


def _span(points,c):
    if not points:return 0.
    a=np.sort(np.mod(np.arctan2(np.array(points)[:,1]-c[1],np.array(points)[:,0]-c[0]),2*np.pi))
    return float(np.degrees(2*np.pi-np.diff(np.r_[a,a[0]+2*np.pi]).max()))


def _rho(p,c,q,pa):
    t=np.radians(pa);v=p-c;u=v[:,0]*np.cos(t)+v[:,1]*np.sin(t);w=-v[:,0]*np.sin(t)+v[:,1]*np.cos(t)
    rho=np.hypot(u,w/q)
    grad=np.sqrt(u*u+w*w/q**4)/np.maximum(rho,1e-9)
    return rho,np.maximum(grad,1.)


def _fits(points,c,psf):
    # Per-structure medians give a 116-pixel blob no more votes than another S.
    for q in (1.,.85,.7,.55):
        for pa in ([0.] if q==1 else range(0,180,15)):
            radial={k:_rho(p,c,q,pa) for k,p in points.items()}
            for radius in sorted({float(np.median(r[0])) for r in radial.values()}):
                if radius<1.5*psf:continue
                distances={k:float(np.median(abs(r-radius)/g)/psf) for k,(r,g) in radial.items()}
                yield dict(center_xy=c.tolist(),axis_ratio=q,angle_deg=float(pa),radius_px=radius,band_halfwidth_psf=.65),distances


def _quality(p,psf):return float(min(1.,np.sqrt(len(p))/psf))


def _best(points,c,psf):
    rows=list(_fits(points,c,psf))
    if not rows:return None
    return min(rows,key=lambda row:(np.median(list(row[1].values()))+.25*np.mean(np.minimum(list(row[1].values()),4)),1-row[0]['axis_ratio']))[0]


def _membership(points,c,psf,fit):
    result={}
    for k,p in points.items():
        rho,g=_rho(p,c,fit['axis_ratio'],fit['angle_deg']);d=abs(rho-fit['radius_px'])/g/psf
        v=p.mean(0)-c
        # Tangential orientation is unreliable for unresolved or nearly round S.
        tangent=None
        if len(p)>=3:
            vals,vecs=np.linalg.eigh(np.cov(p.T))
            if vals[-1]>0 and vals[0]/vals[-1]<.7 and np.linalg.norm(v)>0:
                tangent=float(abs(np.dot(vecs[:,-1],[-v[1],v[0]])/np.linalg.norm(v)))
        result[k]=dict(distance_psf=float(np.median(d)),band_fraction=float(np.mean(d<=.65)),
                       radius_px=float(np.linalg.norm(v)),pixels=len(p),tangential_alignment=tangent,
                       resolved_weight=_quality(p,psf))
    return result


def assess(masks,center,psf,members,family='arc_band',fit=None):
    points,c=_points(masks,center,psf)
    if family not in FAMILIES or not members or len(members)!=len(set(members)) or not set(members)<=points.keys():
        raise ValueError('Distinct nonempty current members and supported family required')
    chosen={k:points[k] for k in sorted(members)}
    if fit is None:fit=_best(chosen,c,psf)
    if fit is None:
        fit=dict(center_xy=c.tolist(),axis_ratio=1.,angle_deg=0.,radius_px=0.,band_halfwidth_psf=.65)
    measured=_membership(points,c,psf,fit)
    centroids=[p.mean(0) for p in chosen.values()]
    angles=np.sort([np.arctan2(v[1]-c[1],v[0]-c[0])%(2*np.pi) for v in centroids])
    gaps=np.degrees(np.diff(np.r_[angles,angles[0]+2*np.pi]))
    stable=[]
    for dx,dy in [(0,0),(.5,0),(-.5,0),(0,.5),(0,-.5)]:
        cc=c+np.array([dx,dy])*psf
        mm=_membership(chosen,cc,psf,fit)
        stable.append(float(np.mean([v['distance_psf']<=.65 for v in mm.values()])))
    loo={}
    if family=='arc_band' and len(chosen)>=4:
        for key in chosen:
            other={k:p for k,p in chosen.items() if k!=key};held=_best(other,c,psf)
            if held:loo[key]=_membership({key:chosen[key]},c,psf,held)[key]['distance_psf']
    return dict(family=family,members=sorted(members),outside_members=sorted(set(points)-set(members)),
        fit=fit,memberships=measured,angular_coverage_deg=_span(centroids,c),max_angular_gap_deg=float(gaps.max()),
        stability=dict(center_tests=5,center_support_fractions=stable,leave_one_distance_psf=loo),
        fit_meaning='Morphological band; never a lens critical curve. Quad does not require this band fit.',
        physical_confirmation=False,limitations=LIMITATIONS)


def discover(masks,center,psf,max_candidates=8):
    points,c=_points(masks,center,psf);groups={}
    for fit,dist in _fits(points,c,psf):
        ids=tuple(k for k in points if dist[k]<=.65)
        if len(ids)<3:continue
        span=_span([points[k].mean(0) for k in ids],c)
        if span<90:continue
        score=sum(_quality(points[k],psf) for k in ids)*(span/360)/(1+np.mean([dist[k] for k in ids]))
        if ids not in groups or groups[ids][0]<score:groups[ids]=(score,fit)
    over=sum(len(ids)>16 for ids in groups)
    ranked=[]
    for ids in sorted(groups,key=lambda ids:(-groups[ids][0],ids)):
        if len(ids)>16:continue  # Explicit registry capacity, never truncate members.
        if any(len(set(ids)&set(previous))/len(set(ids)|set(previous))>.8 for previous in ranked):continue
        ranked.append(ids)
        if len(ranked)==4:break
    candidates=[assess(masks,center,psf,list(ids),fit=groups[ids][1]) for ids in ranked]
    quads=[]
    # Computational budget: deterministic nearest32, no trained/source labels.
    near=sorted(points,key=lambda k:(np.linalg.norm(points[k].mean(0)-c),k))[:32]
    for ids in combinations(near,4):
        v=np.array([points[k].mean(0)-c for k in ids]);r=np.linalg.norm(v,axis=1)
        if r.min()<psf:continue
        ang=np.sort(np.arctan2(v[:,1],v[:,0])%(2*np.pi));g=np.degrees(np.diff(np.r_[ang,ang[0]+2*np.pi]))
        if g.max()>=170 or g.min()<20:continue
        score=sum(_quality(points[k],psf) for k in ids)*g.min()/g.max()
        quads.append((score,sorted(ids)))
    for _,ids in sorted(quads,key=lambda x:(-x[0],x[1]))[:3]:candidates.append(assess(masks,center,psf,ids,'distributed_quad'))
    for row in candidates:
        row['proposal_id']='G_'+hashlib.sha256(json.dumps([row['family'],row['members']],sort_keys=True).encode()).hexdigest()[:12]
    return dict(candidates=candidates[:max_candidates],auto_excluded=[],merge_groups=[],physical_confirmation=False,
        search=dict(axis_ratios=[1,.85,.7,.55],PA_step_deg=15,band_halfwidth_psf=.65,quad_structure_cap=32,
                    registered_members_cap=16,over_capacity_groups=over),limitations=LIMITATIONS)


def compare(a,b):
    changed=sorted(set(a['members'])^set(b['members']))
    def summary(row):
        return {k:row[k] for k in ('system_id','family','members','fit','angular_coverage_deg','max_angular_gap_deg') if k in row}
    return dict(added=sorted(set(b['members'])-set(a['members'])),removed=sorted(set(a['members'])-set(b['members'])),
        alternatives=[summary(a),summary(b)],changed_member_count=len(changed),
        changed_members={k:dict(in_first=a['memberships'][k],in_second=b['memberships'][k]) for k in changed[:8]},
        detail_limit=8,not_a_probability=True,
        instruction='Compare whole configurations and each changed member. Weak/compact is uncertainty, not positive contradiction. Off-band alone rejects membership in this band, not physical lens identity.')


def stitch_scope(masks,center,psf,members):
    points,c=_points(masks,center,psf)
    if not set(members)<=points.keys():raise ValueError('Unknown stitch members')
    span=_span([points[k].mean(0) for k in members],c)
    gaps=[float(cKDTree(points[a]).query(points[b],k=1)[0].min()/psf) for a,b in combinations(members,2)]
    return dict(centroid_span_deg=span,nearest_pair_gap_psf=min(gaps) if gaps else None,
        requires_local_continuation=bool(span>120 and gaps and min(gaps)>1),
        warning='Global common ring/system geometry does not establish one image. Inspect local endpoints and continuation; opposite images may belong to one H while remaining separate I.',
        automatic_rejection=False)
