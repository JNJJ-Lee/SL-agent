"""Resolve a model-selected semantic reference inside one actual tool receipt.

No knowledge/measurement is inferred from prose. Ambiguous IDs fail closed;
the event's original result and the model's declared reference remain intact.
"""
import re


IDENTITY_KEYS=('section_id','knowledge_id','image_id','system_id','atom_id','entry_id','id')


def _escape(value):return value.replace('~','~0').replace('/','~1')


def reference_pointer(result,reference):
    if not isinstance(reference,str) or len(reference)>500:raise ValueError('Bounded evidence reference required')
    if reference.startswith('@'):
        locations={}
        def scan(value,path):
            if isinstance(value,dict):
                for key in IDENTITY_KEYS:
                    ident=value.get(key)
                    if isinstance(ident,str) and ident:
                        locations.setdefault(ident,set()).add(path)
                for key,item in value.items():
                    if not (key.startswith('private') or key.endswith('_path') or key in ('path','uri','sample_id')):
                        scan(item,path+'/'+_escape(key))
            elif isinstance(value,list):
                for index,item in enumerate(value):scan(item,path+'/'+str(index))
        scan(result,'')
        requested=reference[1:]
        matching=[ident for ident in locations if requested==ident or requested.startswith(ident+'/')]
        if not matching:raise ValueError('Semantic ID not present in this actual receipt')
        ident=max(matching,key=len);paths=locations[ident]
        if len(paths)!=1:raise ValueError('Semantic ID is ambiguous in this receipt; use an explicit pointer')
        reference=next(iter(paths))+requested[len(ident):]
    if reference and not reference.startswith('/'):raise ValueError('Expected JSON pointer or @actual-ID reference')
    if re.search(r'~(?![01])',reference):raise ValueError('Invalid pointer escape')
    tokens=[t.replace('~1','/').replace('~0','~') for t in reference[1:].split('/')] if reference else []
    value=result;resolved=[];i=0
    while i<len(tokens):
        token=tokens[i]
        if token.startswith('private') or token.endswith('_path') or token in ('path','uri','sample_id'):
            raise ValueError('Private fields are not model-visible evidence')
        if (isinstance(value,dict) and token=='features' and isinstance(value.get('features'),list)
                and i+1<len(tokens) and not re.fullmatch(r'0|[1-9][0-9]*',tokens[i+1])):
            names=value.get('feature_names',[]);name=tokens[i+1]
            if not isinstance(names,list) or names.count(name)!=1:raise ValueError('Unknown or ambiguous feature name')
            index=names.index(name)
            if index>=len(value['features']):raise ValueError('Feature name has no actual value')
            resolved.extend(['features',str(index)]);value=value['features'][index];i+=2;continue
        try:
            if isinstance(value,dict):value=value[token]
            elif isinstance(value,list) and re.fullmatch(r'0|[1-9][0-9]*',token):value=value[int(token)]
            else:raise ValueError('Invalid evidence reference traversal')
        except (KeyError,IndexError):raise ValueError('Referenced result field is absent') from None
        resolved.append(_escape(token));i+=1
    return '/'+ '/'.join(resolved) if resolved else ''


def measurement_semantics(context):
    """Describe existing estimators, not new scientific cuts or measurements."""
    center=context.get('center') if context else None
    psf=context.get('psf') if context else None
    return dict(
        definition_source='vision.grouping_learning.describe_atom; existing estimator unchanged',
        coordinate_context=dict(center_xy=[float(v) for v in center] if center is not None else None,
            psf_fwhm_px=float(psf) if psf is not None else None,
            center_role='working_light_center_not_confirmed_mass_center',
            coordinates='center_xy, centroid_xy and bbox_xyxy use native full-image pixels. Candidate internal centroid (when exposed) is absolute XY divided by PSF, not native pixels. radius_psf is a distance divided by PSF.'),
        tangential_alignment=dict(field_names=['tangential_alignment_abs','tangential_alignment_absolute'],
            formula='abs(dot(mask_major_axis_unit_vector, unit_tangent_about_working_center))',
            endpoint_meanings={'0':'perpendicular_to_tangent','1':'parallel_to_tangent'},
            limitation='Mask-support orientation, not physical magnification direction; no lens threshold. Nearly round support has unstable orientation.'),
        radii=dict(centroid_radius_psf='distance of support centroid from working center / PSF',
            median_radius_psf='median pixel distance from working center / PSF; not centroid distance'),
        angular_span_deg='360 minus largest angular gap of support pixels; not a continuous luminous arc length',
        nominal_residual_snr=dict(field_names=['residual_sum_diagonal_snr','nominal_residual_snr'],
            formula='sum(residual on mask) / sqrt(sum(RMS squared on mask))',
            includes_foreground_systematic_error=False,includes_pixel_covariance=False,
            limitation='This mask-sum quantity differs from local control-subtracted contrast/noise; neither establishes lens identity.'),
        learned_priority='Fragment/system scores rank proposals; not physical probability, same-source confirmation or ABC.')
