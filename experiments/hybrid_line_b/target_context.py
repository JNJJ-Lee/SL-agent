"""Target-relative facts and bounded non-circular investigation hints, not classification."""
from itertools import combinations
import numpy as np

SOURCES=['https://doi.org/10.1088/0004-637X/807/2/138','https://academic.oup.com/mnras/article/445/1/694/986039']
CONFIGURATIONS={
 'double':'Two images may lie on different sides at unequal distances. No equal-radius requirement.',
 'fold':'A close image pair may straddle a critical curve; other images may be faint. Proximity alone does not prove common source.',
 'cusp':'Three nearby images, possibly merged into an arc, plus a more isolated counterimage; image centroids need not lie on a circle.',
 'cross':'Four images distributed around the deflector, often at unequal radii for elliptical/sheared potentials.',
 'ring':'Extended ring or partial arcs; circularity is an optional morphology description, not a universal lens criterion.'}

def describe(masks,center,psf,arrays=None):
    center=np.asarray(center,float)
    if center.shape!=(2,) or not np.isfinite(center).all() or not np.isfinite(psf) or psf<=0:return dict(status='invalid_center',structures={},configuration_hints=[],auto_excluded=[])
    rows={};vectors={}
    profile=None
    if arrays is not None:
        model=np.asarray(arrays['model'],float);data=np.asarray(arrays['data'],float)
        yy,xx=np.indices(model.shape);radius=np.hypot(xx-center[0],yy-center[1]);outside=(radius>40)&np.isfinite(model)
        sky=float(np.median(model[outside])) if outside.any() else 0.
        weight=np.where(np.isfinite(model)&(radius<50),np.maximum(model-sky,0),0)
        order=np.argsort(radius.ravel());cumulative=np.cumsum(weight.ravel()[order])
        if cumulative[-1]>0:
            r80=float(radius.ravel()[order][min(len(order)-1,int(np.searchsorted(cumulative,.8*cumulative[-1])))])
            profile=dict(model_light_radius80_px=r80,meaning='Conditional traditional model light extent, not Einstein radius or exclusion boundary.')
    for sid,m in sorted(masks.items()):
        y,x=np.where(np.asarray(m,bool))
        if not len(x):continue
        xy=np.column_stack([x,y]);v=xy.mean(0)-center;r=np.hypot(x-center[0],y-center[1]);vectors[sid]=v
        rows[sid]=dict(centroid_xy=xy.mean(0).tolist(),offset_xy=v.tolist(),centroid_radius_px=float(np.linalg.norm(v)),
            radial_extent_px=[float(r.min()),float(r.max())],position_angle_deg=float(np.degrees(np.arctan2(v[1],v[0]))%360),
            overlap_psf_core_fraction=float(np.mean(r<=psf)),
            warning='Core overlap may be foreground leakage OR genuine central-image/source overlap; investigate before exclusion.')
        if profile:
            flux=float(np.sum(data[y,x]));rows[sid]['inside_model_light80_fraction']=float(np.mean(r<=r80))
            rows[sid]['model_to_raw_flux_ratio']=float(np.sum(model[y,x])/flux) if flux>0 else None
            rows[sid]['model_dependence_warning']='Model may be wrong; ratios are measured fit dependence, not foreground probability.'
    hints=[]
    for a,b in combinations(rows,2):
        u,v=vectors[a],vectors[b];den=np.linalg.norm(u)*np.linalg.norm(v)
        if den and np.dot(u,v)/den<-.5:
            hints.append(dict(family='opposite_pair',members=[a,b],meaning='Target-relative double/counterimage investigation; no radius equality or physical confirmation.'))
    # Four-member hypotheses are bounded geometry prompts, never confidence ranks.
    for ids in combinations(rows,4):
        ang=np.sort([rows[k]['position_angle_deg'] for k in ids]);gaps=np.diff(np.r_[ang,ang[0]+360])
        if gaps.max()<180:
            hints.append(dict(family='distributed_quad',members=list(ids),meaning='Investigate cross/fold/cusp alternatives, including merged images; not a circular-ring test.'))
        if len(hints)>=20:break
    return dict(status='measured',center_xy=center.tolist(),center_status='selected light center; mass-center agreement not established',foreground_profile=profile,psf_px=psf,structures=rows,configuration_hints=hints[:20],auto_excluded=[],
        family_library=CONFIGURATIONS,sources=SOURCES,
        limitation='Search priorities only; no calibrated radius cutoff, purity score or automatic A/B grade. Verify target identity, foreground and source morphology separately.')
