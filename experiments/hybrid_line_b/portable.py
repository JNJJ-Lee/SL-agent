"""New user FITS -> fresh traditional foreground/old recognition -> B workflow."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.evidence import sha,mask_sha,_render_pages
from expert_agent.visual_workflow.evidence import _png,_entry

def observation_bundle(obs,source,out,raw_path=None,*,manual_masks=None,manual_psf=None):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ap=source/'vision_artifacts.npz'
    with np.load(ap,allow_pickle=False) as a:
        # PSF is optional in a user FITS.  VisionPipeline already records the
        # effective FWHM in structure_expression; keep a neutral kernel in the
        # evidence arrays when no image kernel was supplied instead of making
        # the portable entry point fail with a KeyError.
        arrays={k:a[k].copy() for k in ('data','rms','residual','model')}
        arrays['psf']=a['psf'].copy() if 'psf' in a.files else np.ones((1,1),dtype=float)
        labels=a['structure_signal_labels'].copy();full=a['structure_pixel_mask'].astype(bool);domain=a['structure_pixel_domain'].astype(bool)
        probability=a['structure_pixel_probability'].copy()
    if arrays['data'].shape!=(300,300):raise ValueError('B workflow requires native 300x300 cutouts')
    parts=obs.supplementary_diagnostics['structure_expression']['parts']
    if manual_masks is not None:
        masks={k:np.asarray(v,bool).copy() for k,v in manual_masks.items()};psfs={float(manual_psf)}
        full=np.logical_or.reduce(list(masks.values()));domain=domain|full
    else:
        if not parts:raise ValueError('Old recognition found no support; no lens structures fabricated')
        masks={p['id']:labels==p['label'] for p in parts};psfs={float(p['psf_fwhm_px']) for p in parts}
    if len(psfs)!=1:raise ValueError('Inconsistent PSF')
    atoms=out/'atoms.npz';context=out/'context.npz'
    np.savez_compressed(atoms,**masks);np.savez_compressed(context,**arrays,full=full,domain=domain,center=obs.nucleus_xy,psf_fwhm=psfs.pop())
    sid=obs.object_id;op=source/'observation.json';oh=sha(op) if op.exists() else hashlib.sha256(sid.encode()).hexdigest()
    b=dict(schema='autonomous_visual_evidence_v1',sample_id=sid,run_id=out.name,images=[],decomposition_policy='disabled_before_lookup_or_inference',
        private_atoms=dict(path=str(atoms.resolve()),sha256=sha(atoms),sample_id=sid),private_context=dict(path=str(context.resolve()),sha256=sha(context),sample_id=sid),
        private_cache=dict(arrays_path=str(ap.resolve()),arrays_sha256=sha(ap)),
        atom_bindings=dict(observation_sha256=oh,arrays_sha256=sha(ap),boundary_digest=sha(atoms),source_module_sha256=sha(__file__)),
        coordinate_contract=dict(native_origin='lower-left',array_index='[y,x]',coordinates='xy zero-based',source_size_wh=[300,300]),atom_registry=[])
    if manual_masks is not None:b['human_mask_source']='explicit native-pixel correction; not automatic recognition'
    for key,m in masks.items():
        b['atom_registry'].append(dict(atom_id=key,mask_key=key,sample_id=sid,pixels=int(m.sum()),content_sha256=mask_sha(m),source_observation_sha256=oh,source_arrays_sha256=sha(ap)))
    valid=np.isfinite(arrays['data'])&np.isfinite(arrays['rms'])&(arrays['rms']>0);scale=float(np.median(arrays['rms'][valid]))
    for kind,plane in [('VIS',arrays['data']),('RMS',arrays['rms']),('foreground',arrays['model']),('residual',arrays['residual']),('old_structure',probability)]:
        path=out/(kind+'.png');v=np.arcsinh(plane/scale)/4 if kind!='old_structure' else plane
        _png(v,valid,path,-.5 if kind!='old_structure' else 0,2 if kind!='old_structure' else 1)
        b['images'].append(_entry(kind,path,dict(native_origin='lower-left',arrays_sha256=sha(ap),source='fresh user input; no historical inventory')))
    if raw_path:
        from .multiband import load_bands,render_rgb
        bands,audit=load_bands(raw_path);atomic_json(out/'multiband_audit.json',audit)
        rgb=render_rgb(bands,out/'multiband_RGB.png')
        if rgb:b['images'].append(_entry('multiband_rgb',Path(rgb['path']),rgb))
        b['raw_input']=dict(path=str(Path(raw_path).resolve()),sha256=sha(raw_path),bands=audit)
    b['atom_display']=_render_pages(b,masks,out);atomic_json(out/'bundle.json',b)
    b['bundle_file']=str((out/'bundle.json').resolve());return b


def prepare_input(path,root,center=None,*,foreground_override=None,manual_masks=None,manual_psf=None):
    from expert_agent.core.current_visual import current_vision_config
    from expert_agent.vision.pipeline import VisionPipeline
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    # Restore the accepted 2026-11-14 automatic foreground route: learned fit
    # support plus traditional candidate fitting/selection, not decomposition.
    config=current_vision_config(experimental_foreground_pool=True,target_center_xy=center)
    from .process_records import capture_program_foreground
    with capture_program_foreground(root/'program/foreground'):
        options=dict(foreground_override=foreground_override,preserve_structure_models=True) if foreground_override is not None else {}
        obs=VisionPipeline(config).run(Path(path).resolve(),output_dir=root/'recognition',**options)
    atomic_json(root/'recognition/observation.json',obs.model_dump(mode='json'))
    if not obs.supplementary_diagnostics.get('structure_expression',{}).get('parts') and manual_masks is None:
        atomic_json(root/'result.json',dict(status='no_structure',ABC=None,model_called=False));return obs,None
    extra=dict(manual_masks=manual_masks,manual_psf=manual_psf) if manual_masks is not None else {}
    bundle=observation_bundle(obs,root/'recognition',root/'evidence',path,**extra)
    bundle['foreground_geometry']=obs.foreground_galaxy.model_dump(mode='json') if obs.foreground_galaxy else None
    bundle['foreground_quality']=obs.data_quality.model_dump(mode='json')
    atomic_json(root/'evidence/bundle.json',{k:v for k,v in bundle.items() if k!='bundle_file'})
    return obs,bundle

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--live',action='store_true');p.add_argument('--budget-rmb',type=float,default=0);p.add_argument('--center-x',type=float);p.add_argument('--center-y',type=float)
    args=p.parse_args();root=args.output.expanduser().resolve()
    if root.exists() and any(root.iterdir()):p.error('Use a new empty output directory')
    if args.live and not 0<args.budget_rmb<=20:p.error('--live requires --budget-rmb in (0,20]')
    if (args.center_x is None)!=(args.center_y is None):p.error('Supply both center coordinates')
    obs,bundle=prepare_input(args.input.expanduser().resolve(),root,(args.center_x,args.center_y) if args.center_x is not None else None)
    if bundle is None:return
    if not args.live:atomic_json(root/'result.json',dict(status='prepared',model_called=False,next='Pass --live and a positive budget to run DeepSeek'));return
    from astropy.io import fits
    from expert_agent.autonomous_visual.evidence import load_context
    from expert_agent.visual_workflow.client import VisionClient,VisionConfig
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.science_tools import ScienceTools
    from experiments.hybrid_line_b.joint_arc.run import orchestrate
    ctx=load_context(bundle);masks={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
    run=root/'runs/C001_r1'
    with fits.open(args.input,memmap=False) as h:header=h['VIS_FLUX'].header.copy()
    state=Workspace(run,ctx['arrays'],masks,ctx['center'],header)
    import shutil
    shutil.copytree(root/'program',run/'program')
    atomic_json(run/'input_binding.json',dict(original=dict(bundle_path=bundle['bundle_file'],bundle_sha256=sha(bundle['bundle_file']),
        raw_fits_sha256=sha(args.input),foreground_method=obs.data_quality.model_method,fresh_foreground=True)))
    project=Path(__file__).resolve().parents[2];tools=ScienceTools(state,bundle,project,args.input,obs.data_quality.model_method,True)
    cfg=VisionConfig(enabled=True,budget_rmb=args.budget_rmb,max_calls=8,max_output_tokens=4096,experiment_id='portable-B')
    # All nodes and revisits share this output-local budget ledger.
    from .portable_runtime import credentials_root
    credentials=credentials_root(project)
    def client(node):return VisionClient(cfg,root/'llm',credentials_root=credentials)
    from .live_batch import scientific_sources
    source_hashes=scientific_sources(project);atomic_json(run/'executed_sources.json',source_hashes)
    result=orchestrate(state,tools,client,run/'nodes');atomic_json(root/'result.json',result)
    summary=dict(run=run.name,file=args.input.name,workflow_completed=result['workflow_completed'],status='completed' if result['workflow_completed'] else 'incomplete',grade=result.get('shadow_grade',{}).get('shadow_grade'))
    atomic_json(run/'run_summary.json',summary)
    atomic_json(root/'summary.json',dict(target='manual_fits_batch',runs=[summary]))
    atomic_json(root/'predictions_sealed.json',{str(p.relative_to(root)):sha(p) for p in sorted((root/'runs').rglob('*')) if p.is_file()})
    from .dashboard import collect_data,render_html,fingerprint
    preview=render_html(collect_data(project,dataset=root),{**fingerprint(project),'meaning':'本次运行的离线预览；不批准全局源码漂移'})
    (root/'流程.html').write_text(preview,encoding='utf8')

if __name__=='__main__':main()
