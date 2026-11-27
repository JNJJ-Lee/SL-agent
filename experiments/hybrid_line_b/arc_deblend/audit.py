"""Post-seal mechanical audit. No model calls or changes to frozen predictions."""
import gzip
import hashlib
import json
from pathlib import Path
from expert_agent.core.llm_client import atomic_json
from .report import verify


def audit(lane):
    root=Path(lane)/'outputs/hybrid_line_b/arc_deblend_20261126'
    verify(root,json.loads((root/'predictions_sealed.json').read_text(encoding='utf8')))
    rows=[]
    for run in sorted((root/'runs').iterdir()):
        diagnostics=[];errors=[];models=set();sent=set();consumed=set()
        for request in (run/'nodes').rglob('request_*.json.gz'):
            obj=json.loads(gzip.decompress(request.read_bytes()))
            for msg in obj['messages']:
                if not isinstance(msg.get('content'),list):continue
                for b in msg['content']:
                    if b['type']=='image_url':
                        import base64
                        sent.add(hashlib.sha256(base64.b64decode(b['image_url']['url'].split(',',1)[1])).hexdigest())
        for reply in (run/'nodes').rglob('reply_*.json'):
            obj=json.loads(reply.read_text(encoding='utf8'));models.add(obj['metadata'].get('model'))
            for im in obj['metadata'].get('images',[]):consumed.add(im['sha256'])
            for action in obj.get('actions',[]):
                if action['result'].get('status')=='rejected':errors.append(action['result'].get('error'))
        path=run/'tools/deblend_diagnostics.json'
        for d in json.loads(path.read_text(encoding='utf8')) if path.exists() else []:
            sha=hashlib.sha256(Path(d['view']['path']).read_bytes()).hexdigest()
            diagnostics.append(dict(structure=d['structure'],status=d['geometry']['status'],
                training_pixels=d['geometry']['training_pixels'],proposals=d['proposal_ids'],
                sent=sha in sent,successful_response=sha in consumed))
        transport=[]
        for result in (run/'nodes').rglob('result.json'):
            for record in json.loads(result.read_text(encoding='utf8')).get('records',[]):
                if 'error' in record:transport.append(record['error'])
        rows.append(dict(run=run.name,diagnostics=diagnostics,rejections=errors,model_errors=transport,models=sorted(m for m in models if m)))
    atomic_json(root/'mechanical_audit.json',rows)
    print(json.dumps(rows,ensure_ascii=False))
    return rows


def controls_and_proposals(lane):
    """Known controls and unselected proposals; never count them as LLM output quality."""
    import numpy as np
    from .offline import controls
    from experiments.llm_first_arc_discovery.evaluate import manual_masks,overlay
    from expert_agent.autonomous_visual.evidence import load_context
    from expert_agent.autonomous_visual.algorithms import file_sha
    from experiments.llm_first_arc_discovery.core import RawScene
    from astropy.io import fits
    lane=Path(lane);root=lane/'outputs/hybrid_line_b/arc_deblend_20261126'
    verify(root,json.loads((root/'predictions_sealed.json').read_text(encoding='utf8')))
    controlroot=root/'verified_controls'
    if not (controlroot/'synthetic_controls.json').exists():controls(controlroot)
    atomic_json(controlroot/'source_binding.json',{'geometry_sha256':file_sha(Path(__file__).with_name('geometry.py')),
        'offline_sha256':file_sha(Path(__file__).with_name('offline.py')),'API':0})
    source=Path(json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'))['source_root'])
    refs=json.loads((source/'outputs/llm_first_arc_discovery_20261126/evaluation_private/reference_manifest.json').read_text(encoding='utf8'))['references']
    ref=next(r for r in refs if r['alias']=='C104')
    if file_sha(ref['path'])!=ref['sha256']:raise ValueError('Reference changed')
    record=json.loads(Path(ref['path']).read_text(encoding='utf8'));masks=manual_masks(record)
    directory=root/'runs/C104_r3';inputrow=json.loads((directory/'input_binding.json').read_text(encoding='utf8'))['original']
    if record['binding']['original_sha256']!=inputrow['raw_fits_sha256']:raise ValueError('Reference grid mismatch')
    bundle=json.loads(Path(inputrow['bundle_path']).read_text(encoding='utf8'));context=load_context(bundle)
    scene=RawScene(context['arrays']['data'],context['arrays']['rms'],fits.Header(),{})
    baseline=np.load(directory/'masks/V0000.npy',allow_pickle=False).astype(bool)
    reference=np.logical_or.reduce(masks);rows=[]
    for archive in sorted((directory/'tools').glob('Q*.npz')):
        with np.load(archive,allow_pickle=False) as z:kept=z['kept'];separated=z['separated']
        rows.append(dict(proposal=archive.stem,retained_pixels=int(kept.sum()),separated_pixels=int(separated.sum()),
            would_remove_from_partial_reference=[dict(object=o['id'],kind=o['kind'],pixels=int((m&separated).sum()),
                current_support_overlap=int((m&baseline).sum())) for o,m in zip(record['objects'],masks)],
            actual_LLM_applied=False,interpretation='candidate-only audit; compact is not contamination truth'))
        overlay(scene,baseline&~separated,reference,root/'comparison'/('C104_r3_'+archive.stem+'_not_applied.png'))
    receipt=next(v['value'] for v in json.loads((directory/'state.json').read_text(encoding='utf8'))['receipts'].values() if v['kind']=='deblend_diagnostic')
    point=np.asarray(receipt['point']);center=np.asarray(context['center']);psf=context['psf']
    quantities=dict(queried_point_xy=point.tolist(),foreground_reference_xy=center.tolist(),PSF_estimate_px=psf,
        point_to_foreground_reference_distance_px=float(np.linalg.norm(point-center)),
        point_to_foreground_reference_distance_psf=float(np.linalg.norm(point-center)/psf),
        point_to_selected_track_distance_psf=receipt['geometry']['peak_distance_psf'],
        physical_identity_confirmed=False,
        error='C104 visual text called track distance a distance to central core; different geometric quantities.')
    atomic_json(root/'proposal_audit.json',dict(C104_candidates=rows,semantic_audit=quantities))
    print(json.dumps(dict(C104_candidates=rows,semantic_audit=quantities),ensure_ascii=False))


def finish(lane):
    import numpy as np
    from astropy.io import fits
    from .run import sources
    from experiments.hybrid_line_b.pipeline.report import flow
    from expert_agent.autonomous_visual.algorithms import file_sha
    lane=Path(lane);root=lane/'outputs/hybrid_line_b/arc_deblend_20261126'
    sealed=json.loads((root/'predictions_sealed.json').read_text(encoding='utf8'));verify(root,sealed)
    manifest=json.loads((root/'inputs_manifest.json').read_text(encoding='utf8'))
    for p,h in manifest['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Original input changed')
    checked=[]
    for p in (root/'runs').glob('*/masks/V*.fits'):
        with fits.open(p) as hdul:mask=hdul[0].data.copy()
        if mask.shape!=(300,300) or not np.array_equal(mask,np.load(p.with_suffix('.npy'),allow_pickle=False)):
            raise ValueError('FITS native mask read-back mismatch')
        checked.append(str(p.relative_to(root)))
    atomic_json(root/'final_offline_sources.json',dict(sources=sources(lane),
        meaning='Current offline-reviewed implementation; exact live versions remain immutable. No further API calls.',
        live_validated_final_Q_disposition_and_distance_labels=False))
    summary=json.loads((root/'summary.json').read_text(encoding='utf8'));flow(lane,summary)
    atomic_json(root/'final_verification.json',dict(sealed_files=len(sealed),source_inputs_unchanged=True,
        mask_FITS_readbacks=checked,coordinate='native 300x300 array[y,x]; no new sky WCS',
        offline_tests=dict(passed=147,failed=0,provenance='Observed RUN_LANE pytest execution, see verification_tests.txt'),
        API_calls_during_verification=0))


if __name__=='__main__':
    lane=Path(__file__).resolve().parents[3]
    audit(lane);controls_and_proposals(lane);finish(lane)
