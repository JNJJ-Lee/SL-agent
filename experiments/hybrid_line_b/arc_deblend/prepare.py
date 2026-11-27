"""Eight explicit read-only real inputs; no grade, manual drawing or decomposition channel."""
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.evidence import _row,prepare_case
from expert_agent.autonomous_visual.algorithms import file_sha
from expert_agent.vision.structure_pixel_selection import load_model,select_pixels
from expert_agent.vision.structure_support import array_sha
from experiments.hybrid_line_b.environment import validate_bundle
from experiments.hybrid_line_b.prepare import METHODS

CASES=('C104','C006','C030','C008','C048','C120','C200','C250')


def prepare(lane,*,aliases=None,output=None):
    lane=Path(lane).resolve();out=Path(output).resolve() if output is not None else lane/'outputs/hybrid_line_b/arc_deblend_20261126'
    if not out.is_relative_to(lane/'outputs'):raise ValueError('Output must stay inside B outputs')
    source=Path(json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'))['source_root'])
    out.mkdir(parents=True,exist_ok=True)
    if (out/'inputs_manifest.json').exists():
        result=json.loads((out/'inputs_manifest.json').read_text(encoding='utf8'))
        for p,h in result['source_files'].items():
            if file_sha(p)!=h:raise ValueError('Frozen input changed')
        return result
    model_path=lane/'src/expert_agent/models/structure_pixel_selection.json';model,mh=load_model(model_path)
    rows=[];sources={str(model_path):file_sha(model_path)};skipped=[]
    for alias in (CASES if aliases is None else aliases):
        row,inventory=_row(source,alias);op=source/row['observation_path'];ap=source/row['arrays_path']
        obs=json.loads(op.read_text(encoding='utf8'));method=obs['data_quality']['model_method']
        if method not in METHODS:skipped.append(dict(case=alias,reason='unverified traditional method',method=method));continue
        selection=obs['supplementary_diagnostics']['structure_pixel_selection']
        if selection['model_sha256']!=mh:raise ValueError('Old recognition weight differs')
        raw=Path(obs['input_path'])
        with np.load(ap,allow_pickle=False) as z:
            arrays={k:z[k].copy() for k in ('data','rms','model','residual','source_protection_weight','psf')}
            prior=z['structure_pixel_probability'].copy()
        for key,h in selection['scientific_input_hashes'].items():
            if key not in arrays or array_sha(arrays[key])!=h:raise ValueError('Old scientific input changed')
        with fits.open(raw,memmap=False) as hdus:
            for key,plane in [('VIS_FLUX','data'),('VIS_RMS','rms')]:
                if not np.array_equal(hdus[key].data,arrays[plane],equal_nan=True):raise ValueError('Raw plane mismatch')
        if not np.allclose(arrays['data']-arrays['model'],arrays['residual'],rtol=1e-6,atol=1e-7):raise ValueError('Residual producer mismatch')
        probability,mask,domain=select_pixels(model,arrays,obs['nucleus_xy']);delta=float(np.max(abs(probability[domain]-prior[domain])))
        if delta>1e-6:raise ValueError('Old recognition replay changed')
        bundle=prepare_case(source,alias,out/'inputs'/alias,include_decomposition=False);validate_bundle(bundle)
        for p in (op,ap,raw,inventory):sources[str(p)]=file_sha(p)
        rows.append(dict(case=alias,bundle_path=str(out/'inputs'/alias/'bundle.json'),bundle_sha256=file_sha(out/'inputs'/alias/'bundle.json'),
            old_model_sha256=mh,raw_fits_sha256=file_sha(raw),foreground_method=method,old_response_max_abs_difference=delta,
            native_raw_equal=True,model_input_hashes_verified=True,decomposition_lookup=False,
            reference_or_grade_loaded=False,development_data=True,
            selection='explicit development cohort; no class truth inferred from morphology',
            previously_diagnosed=alias=='C104'))
        print('VERIFIED',alias,'atoms',len(bundle['atom_registry']),'delta',delta,flush=True)
    result=dict(cases=rows,skipped=skipped,source_files=sources,case_selection='Fixed caller-provided aliases; no ABC selection' if aliases is not None else '4 prior B examples + historical mixed/fragmented discussion cases + two additional indices; no ABC selection',
        limitations='No guaranteed real clean-arc or on-arc-knot truth. Synthetic controls supply known geometry.',API=0)
    atomic_json(out/'inputs_manifest.json',result);return result


if __name__=='__main__':prepare(Path(__file__).resolve().parents[3])
