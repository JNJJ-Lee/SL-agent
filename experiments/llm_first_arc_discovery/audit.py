"""Post-run evidence audit; no model calls, no mutation of sealed predictions."""
from pathlib import Path
import base64
import hashlib
import json
from collections import Counter
import numpy as np
from astropy.io import fits
from experiments.llm_first_arc_discovery.core import sha,write_json
from experiments.llm_first_arc_discovery.evaluate import sealed_runs
from experiments.llm_first_arc_discovery.run import ROOT,OUT,read,protected


def main():
    seal=read(OUT/'predictions_sealed.json'); names=sealed_runs(OUT,seal)
    assert all(sha(OUT/p)==h for p,h in seal['files'].items())
    protocol=read(OUT/'protocol.json'); manifest=read(OUT/'inference_manifest.json')
    assert sha(OUT/'inference_manifest.json')==protocol['input_manifest_sha256']
    rows={r['alias']:r for r in manifest['cases']}; results=[]; totals=Counter(); frozen=[]
    for p,h in protocol['source'].items():
        snap=OUT/'frozen_runtime_v2'/Path(p).name
        frozen.append({'source':p,'original_snapshot_matches':sha(snap)==h})
    assert all(x['original_snapshot_matches'] for x in frozen)
    for name in sorted(names):
        root=OUT/'runs'/name; result=read(root/'result.json'); binding=read(root/'input_binding.json'); row=rows[name.split('_')[0]]
        assert binding['raw_sha256']==row['raw_sha256'] and binding['raw_fits']==row['raw_fits'] and sha(row['raw_fits'])==row['raw_sha256']
        assert binding['accessed_hdus']==['VIS_FLUX','VIS_RMS']
        views=read(root/'views.json'); allowed={v['sha256'] for v in views}
        allowed.update(v['overlay']['sha256'] for v in result['history'])
        metadata={}; request_count=0
        for req in sorted(root.glob('request_*.json')):
            turn=int(req.stem.split('_')[1]); wire=read(req); request_count+=1
            response=read(root/f'response_{turn:02d}.json'); meta=response['metadata']; metadata[turn]=meta
            body={'model':'deepseek-flash','messages':wire['messages'],'max_tokens':4096,'temperature':0,'stream':False,'thinking':{'type':'disabled'},'tools':wire['tools'],'tool_choice':'auto'}
            actual=hashlib.sha256(json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
            assert actual==meta['request_sha256']
            for msg in wire['messages']:
                if not isinstance(msg.get('content'),list): continue
                for b in msg['content']:
                    if b['type']=='image_url':
                        h=hashlib.sha256(base64.b64decode(b['image_url']['url'].split(',',1)[1],validate=True)).hexdigest()
                        assert h in allowed
                    elif b['type']=='text':
                        assert not any(term in b['text'] for term in ['original_path','expert_grade','reference_mask','local_structure_annotation','New data'])
        created={}; last_turn=0; ops=Counter(); errors=[]
        for line in (root/'events.jsonl').read_text(encoding='utf8').splitlines():
            e=json.loads(line)
            if e['kind']=='model_response': last_turn=e['turn']
            if e['kind']=='tool':
                op=e['arguments']['action']
                if op=='refine': op+=':'+e['arguments']['operation']
                ops[op]+=1
                for v in e['result'] if isinstance(e['result'],list) else [e['result']]:
                    if isinstance(v,dict) and 'version' in v: created[v['version']]=last_turn
            elif e['kind']=='tool_error': errors.append({'turn':last_turn,'arguments':e['arguments'],'error':e['result']['error']})
        reviews=[]
        for v in result['history']:
            a=np.load(root/'masks'/v['mask_npy'],allow_pickle=False)
            b=fits.getdata(root/'masks'/v['mask_fits'])
            assert a.shape==(300,300) and a.dtype==bool and np.array_equal(a,b.astype(bool))
            turns=[t for t,meta in metadata.items() if t>created[v['version']] and v['overlay']['sha256'] in {im['sha256'] for im in meta['images']}]
            reviews.append({'version':v['version'],'created_turn':created[v['version']],'image_consumed_in_later_response_turns':turns})
        active=[v['version'] for v in result['candidates'].values() if v['status']=='active']
        final_reviewed=all(any(r['version']==v and r['image_consumed_in_later_response_turns'] for r in reviews) for v in active)
        totals.update(ops)
        results.append({'run':name,'input_binding_verified':True,'outbound_image_allowlist_verified':True,'exact_request_hashes_verified':request_count,
            'mask_npy_fits_roundtrip_verified':len(result['history']),'operation_counts':dict(ops),'errors':errors,'version_review':reviews,
            'active_final_versions':active,'all_active_final_versions_revisited':final_reviewed if active else None})
    before=read(OUT/'protected_before.json'); after=protected(); changed=[p for p,h in before.items() if after.get(p)!=h]
    assert not changed
    output={'frozen_source':frozen,'sealed_artifacts_verified':len(seal['files']),'all_evaluation_runs_sealed':True,
        'input_manifest_hash_verified':True,'protected_existing_files':len(before),'protected_changes':changed,'runs':results,
        'successful_tool_counts':dict(totals),'current_code_is_postrun_hardened_not_live_validated':True}
    write_json(OUT/'postrun_audit.json',output)
    print(json.dumps({'sealed_artifacts':len(seal['files']),'protected_files':len(before),'operations':dict(totals),
        'final_reviewed':[{r['run']:r['all_active_final_versions_revisited']} for r in results]},ensure_ascii=True))


if __name__=='__main__': main()
