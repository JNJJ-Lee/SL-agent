"""Read-only bridge from frozen all100 observations to existing numeric tools."""
from copy import deepcopy
import hashlib
import json
import math
import numpy as np

from ..core.numeric_scene_contract import assert_blind
from ..core.uncertain_observation_graph import validate_query
from ..vision.visual_observation_record import _support_geometry, array_hash, context_digest, verify_binding, measure_request
from .uncertain_scene_tools import execute_graph_request


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _graph_numeric_binding(graph):
    return _digest({k:graph[k] for k in ('measurements','units','source_contract','psf_fwhm_px')})


def _model_bindings(models):
    return [dict(plane_hash=array_hash(m['model']),selected_primary=m['selected_primary'],quality=m.get('quality',{})) for m in (models or [])]


BOUNDARY_KEYS = ('structure_original_pixel_mask', 'structure_pixel_probability', 'structure_pixel_mask')


def _boundary_bindings(boundary_arrays, shape):
    """Only native-frame, explicitly supplied boundary planes may be queried."""
    if boundary_arrays is None:
        return {}
    allowed = set(BOUNDARY_KEYS) | {'structure_boundary_retained_mask'}
    if not isinstance(boundary_arrays, dict) or not set(BOUNDARY_KEYS) <= set(boundary_arrays) or set(boundary_arrays) - allowed:
        raise ValueError('Boundary context needs original support, score and current mask')
    for name, value in boundary_arrays.items():
        value = np.asarray(value)
        if value.shape != tuple(shape) or value.ndim != 2:
            raise ValueError('Boundary arrays must match the native science frame')
        if name != 'structure_pixel_probability' and not np.isin(value, (0, 1)).all():
            raise ValueError('Boundary masks must be binary')
    original = np.asarray(boundary_arrays['structure_original_pixel_mask'], bool)
    current = np.asarray(boundary_arrays['structure_pixel_mask'], bool)
    score = np.asarray(boundary_arrays['structure_pixel_probability'])
    if np.any(current & ~original) or not np.isfinite(score[original]).all() or np.any((score[original] < 0) | (score[original] > 1)):
        raise ValueError('Boundary masks/scores do not match original ML support')
    retained = boundary_arrays.get('structure_boundary_retained_mask')
    if retained is not None and np.any(np.asarray(retained, bool) & ~current):
        raise ValueError('Boundary retained pixels must belong to current mask')
    return {name: array_hash(value) for name, value in boundary_arrays.items()}


def prepare_tool_context(arrays, center, psf, graph, coordinate_context, foreground_models=None, boundary_arrays=None):
    raw,rms,model,residual,pool=arrays
    if psf!=graph['psf_fwhm_px']:raise ValueError('PSF binding mismatch')
    if not np.allclose(raw-model,residual,rtol=1e-9,atol=1e-12):raise ValueError('Subtraction binding mismatch')
    domain=np.ones(raw.shape,bool)
    if 'analysis_offset_xy' in coordinate_context:
        x,y=coordinate_context['analysis_offset_xy'];h,w=coordinate_context['analysis_shape_yx']
        if x<0 or y<0 or x+w>raw.shape[1] or y+h>raw.shape[0]:raise ValueError('Analysis domain outside native array')
        domain[:]=False;domain[y:y+h,x:x+w]=True
    private=dict(raw=raw.copy(),rms=rms.copy(),model=model.copy(),residual=residual.copy(),
                 legacy_pool=pool.copy(),domain=domain)
    record=dict(schema='frozen_BWT_readonly_tool_context_v1',center_xy=list(center),shape=list(raw.shape),
        psf_fwhm_px=psf,coordinate_context=deepcopy(coordinate_context),alternative_foreground_keys=[],
        units={mid:dict(relative_xy=deepcopy(m['relative_xy']),orientation={'direction_deg':None},
                       discovery_origins=['frozen_BWT_local_measurement']) for mid,m in graph['measurements'].items()})
    record['support_geometry']=_support_geometry(record,private)
    record['binding']={k:array_hash(v) for k,v in private.items()}
    record['context_sha256']=context_digest(record)
    origin_index={mid:dict(source_unit_id=m['retained_source_reference'].split('.')[2],
                          source_local_id=m['retained_source_reference'].split('.')[4]) for mid,m in graph['measurements'].items()}
    record['readonly_bindings']=dict(graph_numeric_digest=_graph_numeric_binding(graph),
        cached_scene_digest=_digest(graph['retained_numeric_observation']),index_digest=_digest(origin_index),
        foreground_models=_model_bindings(foreground_models),exposure_group=graph['source_contract']['exposure_group'])
    if boundary_arrays is not None:
        record['readonly_bindings']['boundary_arrays'] = _boundary_bindings(boundary_arrays, raw.shape)
    record['backend_context_digest']=_digest(dict(native_context=record['context_sha256'],
        arrays=record['binding'],readonly=record['readonly_bindings']))
    verify_binding(record,private)
    return record,private


def _validate(request, graph):
    if len(graph['probes'])>=graph['tools']['maximum_requests_per_round']:
        raise ValueError('Backend request budget exhausted')
    if request.get('tool') not in ('measure_path', 'boundary_comparison'):
        validate_query(request,graph);return
    if set(request)!={'id','tool','arguments','question','uncertainty_id'}:raise ValueError('Query schema mismatch')
    if not isinstance(request['id'],str) or not request['id'] or '.' in request['id'] or request['id'] in graph['probes']:
        raise ValueError('Repeated or invalid query ID')
    if request['uncertainty_id'] not in graph['uncertainties'] or not request['question'].strip():raise ValueError('Unbound question')
    args=request['arguments']
    if request['tool'] == 'boundary_comparison':
        _validate_boundary_arguments(args, graph['psf_fwhm_px'])
        assert_blind(request)
        return
    if set(args)!={'vertices'} or not isinstance(args['vertices'],list) or not 2<=len(args['vertices'])<=64:
        raise ValueError('Finite bounded path required')
    vertices=[]
    for point in args['vertices']:
        if set(point)!={'x','y'} or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in point.values()):
            raise ValueError('Finite XY vertices required')
        xy=[point['x'],point['y']]
        if math.hypot(*xy)>60:raise ValueError('Path outside bounded query radius')
        vertices.append(xy)
    if sum(math.dist(a,b) for a,b in zip(vertices,vertices[1:]))>256*graph['psf_fwhm_px']:
        raise ValueError('Path budget exceeded')
    assert_blind(request)


def _validate_boundary_arguments(args, psf):
    if not isinstance(args, dict) or set(args) != {'method', 'relative_xy', 'radius_px'}:
        raise ValueError('Boundary comparison accepts only a frozen method and bounded region')
    if args['method'] not in ('fixed', 'original'):
        raise ValueError('Boundary comparison method must be fixed or original')
    point, radius = args['relative_xy'], args['radius_px']
    if not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) or not -60 <= v <= 60 or not math.isfinite(v) for v in point) or math.hypot(*point) > 60:
        raise ValueError('Boundary comparison needs a bounded native relative position')
    if type(radius) not in (int, float) or not psf <= radius <= 2 * psf or not math.isfinite(radius):
        raise ValueError('Boundary radius must be between one and two PSF FWHM')


def _boundary_summary(mask, retained, arrays, center):
    """Pixel-footprint geometry and signed sums, without a source-flux claim."""
    raw, rms, model, residual, _ = arrays
    yy, xx = np.nonzero(mask)
    n = len(xx)
    result = dict(area_px=n, retained_pixels=None if retained is None else int(np.count_nonzero(retained & mask)),
        centroid_relative_x_px=None, centroid_relative_y_px=None,
        observed_major_extent_px=None, observed_minor_extent_px=None,
        area_over_major_extent_px=None, major_second_moment_sigma_px=None,
        minor_second_moment_sigma_px=None, signed_raw_sum=0.,
        signed_foreground_sum=0., signed_residual_sum=0., nominal_diagonal_noise=0.)
    if not n:
        return result
    points = np.column_stack((xx, yy)).astype(float)
    centroid = points.mean(axis=0)
    centered = points - centroid
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / n)
    major, minor = axes[:, 1], axes[:, 0]
    # Project square pixel footprints as well as their centers (native pixels).
    major_extent = float(np.ptp(points @ major) + np.abs(major).sum())
    minor_extent = float(np.ptp(points @ minor) + np.abs(minor).sum())
    result.update(centroid_relative_x_px=float(centroid[0] - center[0]),
        centroid_relative_y_px=float(centroid[1] - center[1]),
        observed_major_extent_px=major_extent, observed_minor_extent_px=minor_extent,
        area_over_major_extent_px=float(n / major_extent),
        major_second_moment_sigma_px=float(np.sqrt(max(0., eigenvalues[1]))),
        minor_second_moment_sigma_px=float(np.sqrt(max(0., eigenvalues[0]))),
        signed_raw_sum=float(np.sum(raw[mask])), signed_foreground_sum=float(np.sum(model[mask])),
        signed_residual_sum=float(np.sum(residual[mask])),
        nominal_diagonal_noise=float(np.sqrt(np.sum(rms[mask] ** 2))))
    return result


def _boundary_comparison(args, arrays, center, boundary_arrays, domain):
    if boundary_arrays is None:
        return dict(status='unavailable', reason='native_original_score_and_current_boundary_not_bound', not_negative_evidence=True)
    position = np.asarray(center) + args['relative_xy']
    radius = args['radius_px']
    h, w = domain.shape
    if position[0] - radius < 0 or position[1] - radius < 0 or position[0] + radius > w - 1 or position[1] + radius > h - 1:
        return dict(status='unavailable', reason='boundary_region_crosses_native_frame', not_negative_evidence=True)
    yy, xx = np.indices(domain.shape)
    region = (xx - position[0]) ** 2 + (yy - position[1]) ** 2 <= radius ** 2
    if np.any(region & ~domain):
        return dict(status='unavailable', reason='boundary_region_outside_declared_domain', not_negative_evidence=True)
    if any(not np.isfinite(a[region]).all() for a in arrays[:4]) or np.any(arrays[1][region] <= 0):
        return dict(status='unavailable', reason='boundary_region_has_invalid_science_or_noise', not_negative_evidence=True)
    original = np.asarray(boundary_arrays['structure_original_pixel_mask'], bool)
    current = np.asarray(boundary_arrays['structure_pixel_mask'], bool)
    retained_current = boundary_arrays.get('structure_boundary_retained_mask')
    if retained_current is not None:
        retained_current = np.asarray(retained_current, bool)
    if args['method'] == 'fixed':
        from ..vision.structure_boundary import fixed_boundary
        derived = fixed_boundary(boundary_arrays['structure_pixel_probability'], original)
        alternative, retained = derived['mask'], derived['retained']
        method_metadata = deepcopy(derived['metadata'])
    else:
        alternative, retained = original, np.zeros_like(original)
        method_metadata = dict(method='original_ml_support')
    return dict(status='measured', method=args['method'], radius_px=float(radius),
        current=_boundary_summary(current & region, retained_current, arrays, center),
        alternative=_boundary_summary(np.asarray(alternative, bool) & region, np.asarray(retained, bool), arrays, center),
        current_region_mask_sha256=array_hash(current & region),
        alternative_region_mask_sha256=array_hash(np.asarray(alternative, bool) & region),
        method_metadata=method_metadata,
        same_image_variants_independent=False, source_only_flux=False,
        pixel_covariance_included=False, foreground_systematic_error='not_calibrated',
        interpretation_limit='Same native exposure, clipped to requested disk. Signed masked sums are not isolated source flux. Extents project unweighted pixel footprints on covariance axes; area/major extent is a footprint width, not PSF-corrected intrinsic width. Boundary sensitivity does not establish a real arc, common source or lens identity.')


def execute_backend_request(request,graph,arrays,center,psf,cached_scene,index,
                            foreground_models,tool_record,tool_arrays,boundary_arrays=None):
    _validate(request,graph);verify_binding(tool_record,tool_arrays)
    bound=tool_record['readonly_bindings']
    if tool_record['backend_context_digest']!=_digest(dict(native_context=tool_record['context_sha256'],
            arrays=tool_record['binding'],readonly=bound)):raise ValueError('Backend context drift')
    if bound['graph_numeric_digest']!=_graph_numeric_binding(graph):raise ValueError('Observation or exposure drift')
    if bound['cached_scene_digest']!=_digest(cached_scene) or bound['index_digest']!=_digest(index):
        raise ValueError('Unbound cached measurement or origin index')
    if bound['foreground_models']!=_model_bindings(foreground_models):raise ValueError('Unbound foreground alternatives')
    if bound.get('boundary_arrays', {}) != _boundary_bindings(boundary_arrays, arrays[0].shape):
        raise ValueError('Boundary execution provenance drift')
    if list(center)!=tool_record['center_xy'] or psf!=tool_record['psf_fwhm_px']:
        raise ValueError('Coordinate or PSF drift')
    for name,value in zip(('raw','rms','model','residual','legacy_pool'),arrays):
        if array_hash(value)!=tool_record['binding'][name]:raise ValueError('Mismatched execution arrays')
    if request['tool']=='boundary_comparison':
        answer = _boundary_comparison(request['arguments'], arrays, center, boundary_arrays, tool_arrays['domain'])
    elif request['tool']=='measure_path':
        native=dict(tool='measure_path',relative_vertices_xy=[[p['x'],p['y']] for p in request['arguments']['vertices']])
        answer=measure_request(tool_record,tool_arrays,native)
    else:
        # Domain restricts probe centres. Native control annuli still use the
        # bound full science plane, exactly as in the existing aperture tool.
        args=request['arguments']
        if request['tool']=='cached_colour':points=[graph['measurements'][args['measurement_id']]['relative_xy']]
        elif request['tool']=='polar_profile':
            points=[[args['radius_px']*math.cos(t),args['radius_px']*math.sin(t)] for t in np.linspace(0,2*math.pi,361)]
        else:points=[args['relative_xy']]
        for point in points:
            x,y=np.rint(np.asarray(center)+point).astype(int)
            if not(0<=y<tool_arrays['domain'].shape[0] and 0<=x<tool_arrays['domain'].shape[1]) or not tool_arrays['domain'][y,x]:
                return dict(status='unavailable',reason='outside_declared_domain',not_negative_evidence=True)
        answer=execute_graph_request(request,graph,arrays,center,psf,cached_scene,index,foreground_models)
    assert_blind(answer)
    return answer


def append_measurement(graph,request,answer):
    _validate(request,graph);assert_blind(answer)
    result=deepcopy(graph);result.pop('backend',None)
    result['probes'][request['id']]=dict(tool=request['tool'],arguments=deepcopy(request['arguments']),
        question=request['question'],uncertainty_id=request['uncertainty_id'],answer=deepcopy(answer),
        source_mask_modified=False,foreground_modified=False,independent_evidence=False,
        correlation_group=graph['source_contract']['exposure_group'])
    return result


def plan_queries(graph,tool_record):
    """Fixed numeric policy, not LLM requests; no IDs, labels or hand navigation.

    Existing component_walks supplies paths in the runner. Without such a walk,
    a two-point interval is explicitly a proposed chord, not a continuity test.
    """
    if not graph['measurements']:return []
    candidates=graph.get('backend',{}).get('candidate_systems',{})
    primary=next(iter(candidates.values()),{})
    focus=set(primary.get('members',[]))
    walks=tool_record.get('processing_walks',[])
    walks=[w for w in walks if 2<=len(w['relative_vertices_xy'])<=64 and
           all(math.hypot(*p)<=60 for p in w['relative_vertices_xy'])]
    requests=[]
    if walks:
        walk=max(walks,key=lambda w:(len(set(w['members']) & focus),
            sum(math.dist(a,b) for a,b in zip(w['relative_vertices_xy'],w['relative_vertices_xy'][1:]))))
        vertices=walk['relative_vertices_xy']
    else:
        ms=[(k,m) for k,m in graph['measurements'].items() if math.hypot(*m['relative_xy'])<=60]
        if len(ms)<2:vertices=None
        else:
            a,b=max(((a,b) for i,a in enumerate(ms) for b in ms[i+1:]),key=lambda pair:math.dist(pair[0][1]['relative_xy'],pair[1][1]['relative_xy']))
            vertices=[a[1]['relative_xy'],b[1]['relative_xy']]
    if vertices:
        requests.append(dict(id='Q_path',tool='measure_path',arguments=dict(vertices=[dict(x=p[0],y=p[1]) for p in vertices]),
            question='Along this processing walk, what are the signed native contrasts and low or unavailable intervals? A requested path is not a physical curve.',
            uncertainty_id='U_coverage'))
    # Test subtraction sensitivity within the primary proposal, not a bright
    # unrelated core. This is query prioritisation, not a source selection gate.
    measurable=[(mid,m) for mid,m in graph['measurements'].items() if
                m['aperture'].get('status')=='measured' and math.hypot(*m['relative_xy'])<=60 and (not focus or mid in focus)]
    if measurable:
        def sensitivity(item):
            a=item[1]['aperture']
            return abs(a.get('foreground_contrast',0.))/max(1e-30,abs(a.get('residual_contrast',0.))+a.get('nominal_diagonal_noise',0.))
        mid,m=max(measurable,key=sensitivity)
        if graph['tools'].get('foreground_sensitivity_available'):
            requests.append(dict(id='Q_model',tool='foreground_sensitivity',arguments=dict(relative_xy=m['relative_xy']),
                question='At the same subtraction-dependent position, how does signed contrast vary across captured models, without independent voting?',
                uncertainty_id='U_foreground'))
        else:
            requests.append(dict(id='Q_colour',tool='cached_colour',arguments=dict(measurement_id=mid),
                question='Is paired photometry available at this exact retained position, and does foreground mixing leave source colour unknown?',
                uncertainty_id=f'U{list(graph["units"]).index(m["unit_id"])+1:03d}_identity'))
    for q in requests:
        _validate(q,graph);q['planner']='deterministic_numeric_question_policy'
    return requests
