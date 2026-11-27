"""New user FITS -> fresh traditional foreground/old recognition -> B workflow."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.evidence import sha,mask_sha,_render_pages
from expert_agent.visual_workflow.evidence import _png,_entry

def observation_bundle(obs,source,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ap=source/'vision_artifacts.npz'
    with np.load(ap,allow_pickle=False) as a:
        # PSF is optional in a user FITS; VisionPipeline records the effective
        # FWHM in structure_expression. Keep a neutral kernel when no image
        # kernel was supplied instead of failing with a KeyError.
        arrays={k:a[k].copy() for k in ('data','rms','residual','model')}
        arrays['psf']=a['psf'].copy() if 'psf' in a.files else np.ones((1,1),dtype=float)
        labels=a['structure_signal_labels'].copy();full=a['structure_pixel_mask'].astype(bool);domain=a['structure_pixel_domain'].astype(bool)
        probability=a['structure_pixel_probability'].copy()
    if arrays['data'].shape!=(300,300):raise ValueError('B workflow requires native 300x300 cutouts')
    parts=obs.supplementary_diagnostics['structure_expression']['parts']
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
    for p in parts:
        m=masks[p['id']];b['atom_registry'].append(dict(atom_id=p['id'],mask_key=p['id'],sample_id=sid,pixels=int(m.sum()),content_sha256=mask_sha(m),source_observation_sha256=oh,source_arrays_sha256=sha(ap)))
    valid=np.isfinite(arrays['data'])&np.isfinite(arrays['rms'])&(arrays['rms']>0);scale=float(np.median(arrays['rms'][valid]))
    for kind,plane in [('VIS',arrays['data']),('RMS',arrays['rms']),('foreground',arrays['model']),('residual',arrays['residual']),('old_structure',probability)]:
        path=out/(kind+'.png');v=np.arcsinh(plane/scale)/4 if kind!='old_structure' else plane
        _png(v,valid,path,-.5 if kind!='old_structure' else 0,2 if kind!='old_structure' else 1)
        b['images'].append(_entry(kind,path,dict(native_origin='lower-left',arrays_sha256=sha(ap),source='fresh user input; no historical inventory')))
    b['atom_display']=_render_pages(b,masks,out);atomic_json(out/'bundle.json',b);return b

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--live',action='store_true');p.add_argument('--budget-rmb',type=float,default=0);p.add_argument('--center-x',type=float);p.add_argument('--center-y',type=float)
    args=p.parse_args();root=args.output.expanduser().resolve()
    if root.exists() and any(root.iterdir()):p.error('Use a new empty output directory')
    if args.live and not 0<args.budget_rmb<=20:p.error('--live requires --budget-rmb in (0,20]')
    if (args.center_x is None)!=(args.center_y is None):p.error('Supply both center coordinates')
    from expert_agent.core.current_visual import current_vision_config
    from expert_agent.vision.pipeline import VisionPipeline
    root.mkdir(parents=True,exist_ok=True)
    config=current_vision_config(foreground_support_model_path=None,target_center_xy=(args.center_x,args.center_y) if args.center_x is not None else None)
    obs=VisionPipeline(config).run(args.input.expanduser().resolve(),output_dir=root/'recognition')
    atomic_json(root/'recognition/observation.json',obs.model_dump(mode='json'))
    if not obs.supplementary_diagnostics.get('structure_expression',{}).get('parts'):
        atomic_json(root/'result.json',dict(status='no_structure',ABC=None,model_called=False));return
    bundle=observation_bundle(obs,root/'recognition',root/'evidence')
    if not args.live:atomic_json(root/'result.json',dict(status='prepared',model_called=False,next='Pass --live and a positive budget to run DeepSeek'));return
    from astropy.io import fits
    from expert_agent.autonomous_visual.evidence import load_context
    from expert_agent.visual_workflow.client import VisionClient,VisionConfig
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    from experiments.hybrid_line_b.joint_arc.run import orchestrate
    ctx=load_context(bundle);masks={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
    state=Workspace(root/'workflow',ctx['arrays'],masks,ctx['center'],fits.Header())
    project=Path(__file__).resolve().parents[2];tools=ActiveTools(state,bundle,project)
    cfg=VisionConfig(enabled=True,budget_rmb=args.budget_rmb,max_calls=8,max_output_tokens=4096,experiment_id='portable-B')
    # All nodes and revisits share this output-local budget ledger.
    def client(node):return VisionClient(cfg,root/'llm')
    result=orchestrate(state,tools,client,root/'workflow/nodes');atomic_json(root/'result.json',result)

if __name__=='__main__':main()
