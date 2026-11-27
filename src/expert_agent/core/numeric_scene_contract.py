"""Narrow anonymous-packet and claim-reference contract, not scientific grading."""
from __future__ import annotations
import json
import math


def assert_blind(value,forbidden_strings=()):
    forbidden_keys={'image','image_url','base64','pixel_matrix','data','rms','residual','protection','expert_grade','object_id','review_id','input_path','grade'}
    def walk(item):
        if isinstance(item,dict):
            if set(item)&forbidden_keys:raise ValueError('Non-numerical or identity field in blind packet')
            for v in item.values():walk(v)
        elif isinstance(item,list):
            if any(isinstance(v,list) for v in item):raise ValueError('Matrix not permitted in blind packet')
            for v in item:walk(v)
        elif isinstance(item,float) and not math.isfinite(item):raise ValueError('Nonfinite numerical fact')
        elif item is not None and not isinstance(item,(str,int,float,bool)):raise ValueError('Unsupported blind value')
    walk(value)
    encoded=json.dumps(value,ensure_ascii=False,allow_nan=False)
    if any(token and token in encoded for token in forbidden_strings):raise ValueError('Reference identity leaked')
    if '.fits' in encoded or '.npz' in encoded or ':\\' in encoded:raise ValueError('Scientific file path leaked')


def leaf(packet,reference,scene_id):
    bits=reference.split('.')
    if not bits or bits[0]!=scene_id:raise ValueError('Cross-scene reference')
    value=packet['scenes']
    try:
        for bit in bits:value=value[int(bit)] if isinstance(value,list) else value[bit]
    except (KeyError,IndexError,ValueError,TypeError) as exc:raise ValueError('Missing evidence leaf') from exc
    if isinstance(value,(list,dict)):raise ValueError('Exact leaf required')
    return value


def validate_review(review,packet,require_all=True):
    if set(review)!={'scenes'} or not isinstance(review['scenes'],list):raise ValueError('Review schema mismatch')
    seen=set()
    for scene in review['scenes']:
        if set(scene)!={'scene_id','hypotheses','claims','unknowns','requests'}:raise ValueError('Scene review schema mismatch')
        sid=scene['scene_id']
        if sid not in packet['scenes'] or sid in seen:raise ValueError('Unknown or repeated scene')
        seen.add(sid);units=packet['scenes'][sid]['units']
        for h in scene['hypotheses']:
            if set(h)!={'id','members','interpretation','support_refs','limitations'}:raise ValueError('Hypothesis schema mismatch')
            if not set(h['members'])<=set(units):raise ValueError('Unbound hypothesis member')
            for ref in h['support_refs']:leaf(packet,ref,sid)
        for claim in scene['claims']:
            if set(claim)!={'id','text','status','refs'} or claim['status'] not in ('supported','tentative','unknown'):raise ValueError('Claim schema mismatch')
            if not claim['refs']:raise ValueError('Unreferenced claim')
            for ref in claim['refs']:leaf(packet,ref,sid)
        if len(scene['requests'])>2:raise ValueError('Pilot resource limit exceeded')
        ids=set()
        for request in scene['requests']:
            if set(request)!={'id','tool','arguments','question'} or request['id'] in ids:raise ValueError('Request schema mismatch')
            ids.add(request['id'])
            if request['tool'] not in ('aperture_contrast','polar_profile','colour_measurement','local_profile'):raise ValueError('Unsupported tool')
        if not isinstance(scene['unknowns'],list):raise ValueError('Unknown list required')
    if require_all and seen!=set(packet['scenes']):raise ValueError('Review omitted scenes')
    return dict(valid=True,scenes=len(seen),semantics_independently_validated=False)
