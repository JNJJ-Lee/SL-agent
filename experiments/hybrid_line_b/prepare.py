"""Prepare a small raw-verified old-recognition cohort, with no decomposition lookup."""
import json
from pathlib import Path
import shutil
from uuid import uuid4
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.runtime import sha
from expert_agent.autonomous_visual.evidence import prepare_case, _row
from expert_agent.vision.structure_support import array_sha
from expert_agent.vision.structure_pixel_selection import load_model, select_pixels
from .environment import validate_bundle

CASES=('C006','C048','C104','C250')
MODELS=('outputs/grouping_learning_20261102/run01/models.json',
        'outputs/system_proposal_learning_20261102/run01/model_all_final.json',
        'outputs/system_proposal_learning_20261102/run01/runtime_numeric_binding.json')
METHODS={'bounded_center_shape_psf_mge_v1','psf_convolved_bounded_grid_double_sersic'}


def prepare(lane):
    lane=Path(lane).resolve()
    source=Path(json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'))['source_root'])
    out=lane/'outputs/hybrid_line_b';out.mkdir(parents=True,exist_ok=True)
    source_bindings={}
    for rel in MODELS:
        origin=source/rel;dest=lane/rel;h=sha(origin)
        if dest.exists() and sha(dest)!=h:raise ValueError('Existing local model differs')
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(origin,dest)
        source_bindings[str(origin)]=h
    model_path=lane/'src/expert_agent/models/structure_pixel_selection.json'
    model,model_hash=load_model(model_path)
    records=[]
    for alias in CASES:
        row,inventory=_row(source,alias)
        op=source/row['observation_path'];ap=source/row['arrays_path']
        obs=json.loads(op.read_text(encoding='utf8'))
        method=obs['data_quality']['model_method']
        if method not in METHODS:raise ValueError('Unverified foreground producer: '+method)
        selection=obs['supplementary_diagnostics']['structure_pixel_selection']
        if selection['model_sha256']!=model_hash:raise ValueError('Old recognition checkpoint mismatch')
        raw=Path(obs['input_path'])
        with np.load(ap,allow_pickle=False) as z:
            arrays={k:z[k].copy() for k in ('data','rms','model','residual','source_protection_weight','psf')}
            prior=z['structure_pixel_probability'].copy()
        for key,h in selection['scientific_input_hashes'].items():
            if key not in arrays or array_sha(arrays[key])!=h:raise ValueError('Recognition input changed: '+key)
        with fits.open(raw,memmap=False) as h:
            if not np.array_equal(h['VIS_FLUX'].data,arrays['data'],equal_nan=True):raise ValueError('Raw flux mismatch')
            if not np.array_equal(h['VIS_RMS'].data,arrays['rms'],equal_nan=True):raise ValueError('Raw RMS mismatch')
        if not np.allclose(arrays['data']-arrays['model'],arrays['residual'],atol=1e-7,rtol=1e-6):
            raise ValueError('Residual is not raw minus traditional foreground')
        response,mask,domain=select_pixels(model,arrays,obs['nucleus_xy'])
        delta=float(np.max(np.abs(response[domain]-prior[domain])))
        if delta>1e-6:raise ValueError('Old recognition replay changed: '+str(delta))
        from .process_records import capture_recognition
        process_dir=out/'program_records'/alias/uuid4().hex
        capture_recognition(process_dir,response,mask,domain,model_hash,selection['scientific_input_hashes'])
        bundle=prepare_case(source,alias,out/'inputs'/alias,include_decomposition=False)
        validate_bundle(bundle)
        for p in (op,ap,raw,inventory):source_bindings[str(p)]=sha(p)
        record=dict(case=alias,bundle_path=str(out/'inputs'/alias/'bundle.json'),
            bundle_sha256=sha(out/'inputs'/alias/'bundle.json'),old_model_sha256=model_hash,
            raw_fits_sha256=sha(raw),foreground_method=method,old_response_max_abs_difference=delta,
            native_raw_equal=True,model_input_hashes_verified=True,decomposition_lookup=False,
            reference_or_grade_loaded=False,development_data=True)
        record['recognition_process_path']=str(process_dir/'recognition_process.json')
        record['recognition_process_sha256']=sha(process_dir/'recognition_process.json')
        records.append(record)
        print('VERIFIED',alias,method,'old-network delta',delta,flush=True)
    result=dict(schema='b_old_recognition_inputs_v1',cases=records,source_files=source_bindings,
                copied_models=list(MODELS),decomposition_network=False,api_calls=0)
    atomic_json(out/'input_manifest.json',result)
    return result


if __name__=='__main__':prepare(Path(__file__).resolve().parents[2])
