import math
import numpy as np
from .contracts import assess
from . import facts as facts_core

PIXEL_SCHEMA={'positive_fraction','strong_fraction','negative_fraction','top_flux_fraction','foreground_relative_arc_contrast','angular_fill','interior_gap_fraction','island_count','psf_peaks','effective_area_psf','valid_pixels','pixel_count'}

def unit(v,scale=1.):return None if v is None else min(1.,max(0.,v/scale))

def product(a,b):return None if a is None or b is None else a*b

def maximum(values):
    known=[v for v in values if v is not None];return max(known) if known else None

def minimum(values):return None if any(v is None for v in values) else min(values)

def complement(v):return None if v is None else 1-v

def compile_roles(obs,evidence_set):
    if set(obs) not in ({'base','pixels','witness','dependency_loss'},{'base','pixels','witness','dependency_loss','native_hints'}):raise ValueError('Only measured role inputs allowed')
    if evidence_set not in ('base','pixel','native'):raise ValueError('Unknown predeclared evidence set')
    b=obs['base'];facts_core.validate(b);pixel=obs['pixels'];cfg=b['configuration'];arc=cfg!='multiple'
    if set(pixel)!=PIXEL_SCHEMA:raise ValueError('Only measured pixel descriptors allowed')
    if any(v is not None and not facts_core.finite(v) for v in pixel.values()):raise ValueError('Finite pixel measurement required')
    if 'native_hints' in obs:
        if set(obs['native_hints'])!={'internal_reduced_chi2','cross_reduced_chi2'} or any(v is not None and (not facts_core.finite(v) or v<0) for v in obs['native_hints'].values()):raise ValueError('Finite nonnegative native diagnostic required')
    if not facts_core.finite(obs['dependency_loss']) or not 0<=obs['dependency_loss']<=1:raise ValueError('Measured dependency loss required')
    w=assess(obs['witness'])
    if cfg!=obs['witness']['configuration']:raise ValueError('Witness must describe same primary interpretation')
    rpres=unit(b['radial_prominence'],.6);apres=unit(b['annular_prominence'],.6);rsharp=unit(b['radial_sharpness'],.6);asharp=unit(b['annular_sharpness'],.6)
    vis=maximum([minimum([rpres,rsharp]),minimum([apres,asharp])])
    p=dict(arc_shape=unit(b['arc_morphology']) if arc else 0.,arc_extent=unit(b['angle'],180.) if arc else 0.,
        arc_resolution=unit(b['length'],6.) if arc else 0.,arc_alignment=unit(b['alignment']) if arc else 0.,local_tangential=unit(b['local_tangential']) if arc else 0.,
        multi_anchor=unit(b['first_shape']) if not arc else 0.,multi_joint=unit(b['second_shape']) if not arc else 0.,
        multi_layout=unit(b['multi_layout']) if not arc else 0.,multi_radius=unit(b['radius_compatibility']) if not arc else 0.,
        multi_span=unit(b['multi_span'],180.) if not arc else 0.,multi_separation=unit(b['multi_separation'],3.) if not arc else 0.,
        raw_presence=maximum([rpres,apres]),raw_edge_definition=maximum([rsharp,asharp]),raw_visibility=vis,
        color_contrast=unit(b['color_contrast']),color_consistency=unit(b['color_consistency']),
        signal_detectability=unit(math.log1p(max(0.,b['peak_snr'])) if b['peak_snr'] is not None else None,math.log(21.)),
        original_signal=unit(b['raw_contrast'],10.) if arc else 0.,
        visible_despite_foreground=product(vis,unit(b['foreground_fraction'])) if arc else 0.)
    risk=dict(weak_member_dependency=unit(obs['dependency_loss']),
        profile_direction_disagreement=unit(abs(b['radial_prominence']-b['annular_prominence'])) if b['radial_prominence'] is not None and b['annular_prominence'] is not None else None,
        blended_without_clear_visibility=product(unit(b['foreground_fraction']),complement(vis)) if arc else 0.)
    context={'fragmented_observation':float(cfg=='segmented_arc'),'observed_union':float(cfg=='observed_segmented_arc'),'multiple_observation':float(not arc)}
    if evidence_set in ('pixel','native'):
        p.update(coherent_positive_flux=unit(pixel['positive_fraction']),contrast_to_foreground=unit(pixel['foreground_relative_arc_contrast']))
        risk.update(negative_flux_fraction=unit(pixel['negative_fraction']),
            gapped_low_visibility=product(unit(pixel['interior_gap_fraction']),complement(vis)) if arc else 0.,
            concentrated_low_visibility=product(unit(pixel['top_flux_fraction']),complement(vis)) if arc else 0.,
            disconnected_low_visibility=product(unit(math.log1p(max(0,pixel['island_count']-1)),math.log(10)),complement(vis)) if arc else 0.)
        context.update(effective_area=unit(math.log1p(pixel['effective_area_psf']) if pixel['effective_area_psf'] is not None else None,math.log(21)),
            psf_peak_pattern=unit(math.log1p(pixel['psf_peaks']),math.log(9)) if arc else 0.,
            pixel_flux_concentration=unit(pixel['top_flux_fraction']) if arc else 0.,actual_angular_fill=unit(pixel['angular_fill']) if arc else 0.)
    if evidence_set=='native':
        h=obs.get('native_hints',{})
        if set(h)!={'internal_reduced_chi2','cross_reduced_chi2'}:raise ValueError('Native hints must have two numeric diagnostic fields')
        internal=h['internal_reduced_chi2'];cross=h['cross_reduced_chi2']
        p.update(native_internal_compatibility=None if internal is None else 1/(1+max(0,internal)),
            native_cross_compatibility=None if cross is None else 1/(1+max(0,cross)))
        # A high residual is uncertainty in a conditional measurement, never a hard veto.
        risk.update(native_internal_tension=None if internal is None else max(0,internal-1)/(1+max(0,internal)),
            native_cross_tension=None if cross is None else max(0,cross-1)/(1+max(0,cross)))
    for group in (p,risk,context):
        if any(v is not None and (not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v)) for v in group.values()):raise ValueError('Finite measured roles/None required')
    return dict(positive=p,uncertainty=risk,context=context,witness=w)

def sigmoid(z):
    z=np.asarray(z);return np.exp(-np.logaddexp(0.,-z))

def decide(candidate,confidence,valid_A_route,candidate_threshold,A_threshold):
    # These regions are explicitly nested, not competing grade-emitting rules.
    return 'C' if candidate<candidate_threshold else 'A' if valid_A_route and confidence>=A_threshold else 'B'
