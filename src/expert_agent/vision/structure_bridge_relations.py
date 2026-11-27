"""Alternative spatial units and unresolved connection measurements.

All supplied support pixels survive. A proposed split is not a physical image
count. Smooth-correction measurements do not veto a bridge or a weak arc.
"""
from __future__ import annotations
import numpy as np
from .structure_expression import decompose_support,signal_map

PARAMETERS=dict(sigma_psf=.5,peak_distance_psf=.75,prominence=4.,saddle_fraction=.5,edge_fraction=0.,edge_floor=-1e6)

def connection_measurement(residual,rms,foreground_prediction,foreground_uncertainty,xy,tangent,psf_fwhm):
    residual=np.asarray(residual,float);rms=np.asarray(rms,float)
    if residual.shape!=rms.shape or np.shape(foreground_prediction)!=residual.shape:raise ValueError('Matching arrays required')
    vector=np.array(tangent,float,copy=True);norm=np.linalg.norm(vector)
    if norm<=0 or not np.isfinite(norm) or psf_fwhm<=0:raise ValueError('Finite nonzero tangent and positive PSF required')
    vector/=norm;y,x=np.indices(residual.shape);dx=x-xy[0];dy=y-xy[1]
    along=dx*vector[0]+dy*vector[1];across=-dx*vector[1]+dy*vector[0]
    sigma=max(.5,psf_fwhm/2.355)
    def strip(offset):
        kernel=np.exp(-.5*((along/sigma)**2+((across-offset)/(sigma*.65))**2));return kernel/kernel.sum()
    center=strip(0.);sides=(strip(1.5*psf_fwhm)+strip(-1.5*psf_fwhm))/2;weight=center-sides
    correction=np.asarray(foreground_prediction,float);raw=float(np.sum(weight*residual));nuisance=float(np.sum(weight*correction))
    error=float(np.sqrt(np.sum(np.square(weight*rms))))
    bound=float(np.sum(abs(weight)*np.asarray(foreground_uncertainty))) if foreground_uncertainty is not None else None
    return dict(status='measured_unresolved',xy=list(map(float,xy)),
        original_cross_ridge_flux=raw,predicted_foreground_cross_ridge_flux=nuisance,corrected_cross_ridge_flux=raw-nuisance,
        nominal_diagonal_noise=error,foreground_error_bound=bound,
        corrected_nominal_snr=(raw-nuisance)/error if error>0 else None,
        foreground_error_semantics='L1 upper bound from per-pixel prediction errors, not independent-error sum',
        physical_grouping='unresolved',decision='not_made',correlated_noise_calibrated=False)

def propose_units(residual,rms,support,center_xy,psf_fwhm):
    result=decompose_support(residual,rms,support,center_xy,psf_fwhm,PARAMETERS)
    np.testing.assert_array_equal(result['arrays']['structure_signal_labels']>0,np.asarray(support,bool))
    result.update(schema='structure_connection_hypotheses_v1',physical_image_count=None,
        spatial_unit_count=len(result['parts']),all_support_pixels_preserved=True,
        limitations=['Spatial units can be knots of the same arc or distinct objects.','All edges remain unresolved; no split or merge is a lens verdict.'])
    return result

def relation_saddles(result,residual,psf_fwhm):
    """Actual saddle locations on adjacent maximin basins, no painted gap."""
    labels=result['arrays']['structure_basin_labels'];support=labels>0
    score=result['arrays']['structure_signal_coordinate']
    best={};h,w=labels.shape
    for y,x in zip(*np.where(support)):
        for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
            yy,xx=y+dy,x+dx
            if not (0<=yy<h and 0<=xx<w and support[yy,xx]):continue
            a,b=sorted((int(labels[y,x]),int(labels[yy,xx])))
            if a==b:continue
            value=min(score[y,x],score[yy,xx])
            if (a,b) not in best or value>best[a,b][0]:best[a,b]=(value,[(x+xx)/2,(y+yy)/2])
    return best
