"""Read-only real measurements requested by a numerical scene interpreter."""
from copy import deepcopy
import numpy as np
from ..core.uncertain_observation_graph import validate_query
from ..core.numeric_scene_contract import assert_blind
from ..vision.numeric_scene_measurements import execute_request,aperture_probe


def execute_graph_request(request,graph,arrays,center,psf,cached_scene,index,foreground_models=None):
    validate_query(request,graph);tool=request['tool'];args=request['arguments']
    if tool=='cached_colour':
        bound=index[args['measurement_id']];sample=cached_scene['units'][bound['source_unit_id']]['local_samples'][bound['source_local_id']]
        bands=sample.get('colour',{})
        if not bands:return dict(status='unavailable',reason='no_cached_paired_photometry',not_negative_evidence=True)
        answer=dict(status='measured',bands=deepcopy(bands),new_photometry=False,
            source_colour_established=False,interpretation='Cached same-aperture raw local contrasts; null magnitudes and unavailable bands remain unknown.')
    elif tool=='foreground_sensitivity':
        if not foreground_models:return dict(status='unavailable',reason='alternative_foreground_models_not_captured_for_this_scene',not_negative_evidence=True)
        raw,rms,primary,res,pool=arrays;position=np.array(center)+args['relative_xy'];values=[]
        for i,candidate in enumerate(foreground_models,1):
            model=candidate['model'];a=aperture_probe(raw,rms,model,raw-model,position,psf,pool)
            quality=candidate.get('quality',{})
            values.append(dict(candidate_id=f'ALT{i:02d}',selected_primary=bool(candidate['selected_primary']),
                global_quality_pass=quality.get('quality_pass'),core_residual_unreliable=quality.get('core_residual_unreliable'),aperture=a))
        answer=dict(status='measured',models=values,models_are_independent=False,
            calibrated_error_or_probability=False,source_truth_established=False,
            interpretation='Same native aperture and RMS weights across existing globally-QC-passing models; some have core warnings. Range is sensitivity, not calibrated uncertainty.')
    else:
        native={k:v for k,v in request.items() if k!='uncertainty_id'}
        answer=execute_request(native,*arrays,center,psf)
    assert_blind(answer)
    return answer
