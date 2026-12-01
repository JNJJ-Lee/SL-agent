"""Four known cases, fresh raw-to-end B workflow; one new shared20 RMB ledger."""
import argparse,json,time,contextlib,io,sqlite3
from pathlib import Path
from dataclasses import replace
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json,BudgetLedger
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from expert_agent.autonomous_visual.evidence import load_context
from .portable import prepare_input
from .pipeline.state import Workspace
from .science_tools import ScienceTools
from .environment import open_batch,LaneClient,check
from .joint_arc.run import orchestrate,sources
from .multiband import clean

CASES=('C104','C005','C007','C250')
BATCH='b-live-closure-20261128-01'
ROOT='live_closure_v2_20261128'


def scientific_sources(lane):
    bound=sources(lane)
    for folder in ('src/expert_agent/core','src/expert_agent/agents','src/expert_agent/vision','src/expert_agent/visual_workflow',
                   'src/expert_agent/schemas','src/expert_agent/models','src/expert_agent/knowledge'):
        bound.update({str(p.relative_to(lane)):file_sha(p) for p in (lane/folder).rglob('*')
                      if p.is_file() and p.suffix in ('.py','.json','.md') and '__pycache__' not in p.parts})
    for folder in ('attachment_active','arc_attachments','peak_shape','scoped_handoff','closure_batch','final_rating'):
        bound.update({str(p.relative_to(lane)):file_sha(p) for p in (lane/'experiments/hybrid_line_b'/folder).glob('*.py')})
    return bound


def service_blocked(result):
    return any(e.get('error') in ('connection_error','budget_exhausted','missing_api_key') or str(e.get('error','')).startswith('http_')
               for rs in result.get('nodes',{}).values() for r in rs for e in r.get('records',[]))


def prepare(lane,root):
    manifest_path=root/'inputs_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf8'))
        for r in manifest['cases']:
            if file_sha(r['raw_path'])!=r['raw_fits_sha256'] or file_sha(r['bundle_path'])!=r['bundle_sha256']:raise ValueError('Prepared input drift')
        return manifest
    historical=json.loads((lane/'outputs/hybrid_line_b/attachment_active_20261127/inputs_manifest.json').read_text(encoding='utf8'))
    rows=[];preparation_sources=scientific_sources(lane)
    for case in CASES:
        r=next(r for r in historical['cases'] if r['case']==case)
        raw=next(p for p,h in historical['source_files'].items() if h==r['raw_fits_sha256'] and Path(p).suffix.lower()=='.fits')
        if file_sha(raw)!=r['raw_fits_sha256']:raise ValueError('Raw input changed')
        prep=root/'prepared'/case
        if not (prep/'evidence/bundle.json').exists():
            log=prep/'prepare.log';prep.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                started=time.monotonic();obs,bundle=prepare_input(raw,prep)
                if bundle is None:raise ValueError('No fresh structure support for '+case)
                atomic_json(prep/'preparation.json',dict(seconds=time.monotonic()-started,foreground_method=obs.data_quality.model_method,
                    foreground_model_success=obs.data_quality.model_success,center=obs.nucleus_xy,source='fresh_raw_FITS_not_historical_foreground'))
        bp=prep/'evidence/bundle.json';meta=json.loads((prep/'preparation.json').read_text(encoding='utf8'))
        # Only new input descriptors, never old masks, old observation, old preferred systems or labels.
        rows.append(dict(case=case,raw_path=raw,raw_fits_sha256=r['raw_fits_sha256'],bundle_path=str(bp.resolve()),
            bundle_sha256=file_sha(bp),foreground_method=meta['foreground_method'],fresh_foreground=True,
            prior_bundle_for_evaluation_only=r['bundle_path']))
        print('PREPARED',case,meta['foreground_method'],round(meta['seconds'],1),flush=True)
    manifest=dict(cases=rows,known_development_cases=True,decomposition_network=False,raw_to_end=True,
        preparation_sources=preparation_sources,
        selection='Four previously discussed failure modes; no new sample expansion; no labels or human masks in model inputs')
    atomic_json(manifest_path,manifest);return manifest


def seal_and_reference(root,manifest):
    seal={str(p.relative_to(root)):file_sha(p) for p in sorted((root/'runs').rglob('*')) if p.is_file()}
    atomic_json(root/'predictions_sealed.json',seal)
    refs={}
    for r in manifest['cases']:
        prior=json.loads(Path(r['prior_bundle_for_evaluation_only']).read_text(encoding='utf8'))
        bound=prior['input_bindings'];path=Path(bound['inventory_path'])
        if file_sha(path)!=bound['inventory_sha256']:raise ValueError('Expert reference changed')
        record=next(v for v in json.loads(path.read_text(encoding='utf8'))['records'] if v['case_id']==prior['sample_id'])
        refs[r['case']]=dict(status='loaded',grade=record.get('local_expert_grade'),source=str(path),
            source_sha256=bound['inventory_sha256'],object_id=prior['sample_id'],field='records.local_expert_grade',
            input_bundle_sha256=r['bundle_sha256'],loaded_after_prediction_seal=True,role='expert_catalogue_not_pixel_truth')
    atomic_json(root/'reference_grades.json',refs)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--live',action='store_true');ap.add_argument('--case',choices=CASES)
    ap.add_argument('--retry',action='store_true',help='New immutable attempts under the SAME shared batch budget, never reset failed run')
    ap.add_argument('--repair',action='store_true',help='One repaired case, same raw preparation and budget, new immutable protocol')
    args=ap.parse_args();lane=Path(__file__).resolve().parents[2];root=lane/'outputs/hybrid_line_b'/ROOT;root.mkdir(exist_ok=True)
    prepared_root=root
    if args.retry:
        root=root.with_name('live_closure_retry_20261128');root.mkdir(exist_ok=True)
    if args.repair:
        if args.retry or not args.case:ap.error('--repair requires one --case and cannot combine with --retry')
        prior=root.with_name('live_closure_retry_20261128')/'inputs_manifest.json'
        root=root.with_name('live_closure_fix_20261128');root.mkdir(exist_ok=True)
        if not (root/'inputs_manifest.json').exists():atomic_json(root/'inputs_manifest.json',json.loads(prior.read_text(encoding='utf8')))
    if (root/'predictions_sealed.json').exists():raise ValueError('Batch sealed; never reopen')
    manifest=prepare(lane,root)
    if not args.live:print(json.dumps(dict(cases=CASES,expected_RMB='4-12',hard_cap=20,API_calls=0,credentials=check(lane)['credentials_readable'])));return
    binding=dict(purpose='fresh raw-to-end multiband active visual and existing-rule closure',budget_rmb=20,
        cohort=list(CASES),input_manifest_sha256=file_sha(prepared_root/'inputs_manifest.json'),human_answers_to_model=False)
    base=open_batch(lane,BATCH,binding)
    hashes=scientific_sources(lane)
    prep=manifest.get('preparation_sources',{})
    critical=lambda p:p.startswith('src/expert_agent/') or p in ('experiments/hybrid_line_b/portable.py','experiments/hybrid_line_b/multiband.py')
    if any(critical(p) and hashes.get(p)!=h for p,h in prep.items()):raise ValueError('Raw preparation source drift; new preparation required')
    revision=digest(hashes)[:12];protocol=dict(binding=binding,sources=hashes,revision=revision,actual_input_manifest_sha256=file_sha(root/'inputs_manifest.json'))
    target=root/'protocol.json'
    if target.exists() and json.loads(target.read_text(encoding='utf8'))!=protocol:raise ValueError('Protocol changed after actual execution')
    atomic_json(target,protocol)
    for rel,h in hashes.items():
        dest=root/'executed_sources'/revision/h;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes((lane/rel).read_bytes())
        if file_sha(dest)!=h:raise ValueError('Executed snapshot mismatch')
    results=[];started=time.monotonic()
    for r in manifest['cases']:
        if args.case and r['case']!=args.case:continue
        out=root/'runs'/(r['case']+'_r1')
        if out.exists():continue
        if BudgetLedger(base.config,base.root).used()>=19:break
        bundle=json.loads(Path(r['bundle_path']).read_text(encoding='utf8'));bundle['bundle_file']=r['bundle_path']
        # Older prepared evidence did not carry geometry; extract only the fresh
        # run's foreground observation, never its structure/grade decisions.
        fresh_obs=json.loads((Path(r['bundle_path']).parent.parent/'recognition/observation.json').read_text(encoding='utf8'))
        bundle['foreground_geometry']=fresh_obs.get('foreground_galaxy')
        bundle['foreground_quality']=fresh_obs.get('data_quality')
        ctx=load_context(bundle);masks={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
        with fits.open(r['raw_path'],memmap=False) as h:header=h['VIS_FLUX'].header.copy()
        state=Workspace(out,ctx['arrays'],masks,ctx['center'],header)
        original={k:v for k,v in r.items() if k!='prior_bundle_for_evaluation_only'}
        # Capture was produced during this fresh preparation, not a historical replay.
        import shutil
        shutil.copytree(Path(r['bundle_path']).parent.parent/'program',out/'program')
        atomic_json(out/'input_binding.json',dict(original=original,structure_map={sid:k for sid,k in zip(masks,sorted(ctx['masks']))}))
        atomic_json(out/'executed_sources.json',hashes);atomic_json(out/'executed_protocol.json',dict(revision=revision,protocol=str(target),shared_batch=BATCH))
        tools=ScienceTools(state,bundle,lane,r['raw_path'],r['foreground_method'],True);begin=time.monotonic();cost=BudgetLedger(base.config,base.root).used()
        def client(node):return LaneClient(replace(base.config,max_output_tokens=4096),base.root,credentials_root=base.credentials_root)
        result=None
        try:
            result=orchestrate(state,tools,client,out/'nodes')
            row=dict(case=r['case'],run=out.name,workflow_completed=result['workflow_completed'],version=state.version,
                grade=result.get('shadow_grade',{}).get('shadow_grade'),seconds=time.monotonic()-begin,estimated_RMB=BudgetLedger(base.config,base.root).used()-cost)
        except Exception as exc:
            tools.record_interruption(getattr(state,'active_node','visual'),'tool_error',str(exc)[:500]);state.save()
            atomic_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)[:1200]))
            row=dict(case=r['case'],run=out.name,error=type(exc).__name__,detail=str(exc)[:500],seconds=time.monotonic()-begin)
        results.append(row);atomic_json(out/'run_summary.json',clean(row));print('DONE',json.dumps(row,ensure_ascii=False),flush=True)
        if result and service_blocked(result):break
    all_rows=[json.loads(p.read_text(encoding='utf8')) for p in (root/'runs').glob('*/run_summary.json')]
    with sqlite3.connect(base.root/'budget.sqlite') as db:
        calls=db.execute('select count(*),sum(coalesce(charged,reserved)) from calls').fetchone()
    atomic_json(root/'summary.json',dict(runs=all_rows,API_calls=calls[0],estimated_RMB=calls[1],hard_cap_RMB=20,seconds_this_process=time.monotonic()-started))
    if (len(all_rows)==len(CASES) and not args.case) or args.repair:seal_and_reference(root,manifest)


if __name__=='__main__':main()
