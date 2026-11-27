"""Read-only, teacher-free evidence and exact native-coordinate PNG crops.

Arrays are indexed [y,x] with lower-left native origin. PNG row zero is high y.
No manual masks, quality annotations, grades, or teacher planes are accessed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from expert_agent.vision.structure_pixels import crop_slices

IMAGE_TYPES=("VIS","RMS","old_structure","M1_Lens","M1_Source")
ALLOWLIST=("data","rms","model","residual","psf","structure_pixel_probability","structure_pixel_domain")

def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def _path(root,value):
    p=Path(value)
    return p if p.is_absolute() else root/p

def load_observations(bundle):
    """Reload only observational/model products from the hash-bound local cache."""
    binding=bundle["private_cache"]
    path=Path(binding["arrays_path"])
    if _hash(path)!=binding["arrays_sha256"]:
        raise ValueError("observation cache hash changed")
    with np.load(path,allow_pickle=False) as archive:
        return {k:archive[k].copy() for k in ALLOWLIST if k in archive.files}

def _png(array,valid,path,lo,hi):
    normalized=np.clip((np.nan_to_num(array,nan=lo)-lo)/(hi-lo),0,1)
    grey=np.rint(normalized*255).astype(np.uint8)
    rgba=np.stack((grey,grey,grey,valid.astype(np.uint8)*255),axis=-1)
    rgba[~valid,:3]=0
    Image.fromarray(np.flipud(rgba)).save(path)

def _entry(kind,path,metadata):
    return {"image_type":kind,"status":"available","png_path":str(path.resolve()),"sha256":_hash(path),"metadata":metadata}

def _prediction(root,oid):
    # A is the retained baseline. Diagnostic exposure is explicitly training-involved.
    versions=(("m1_core_v02_20261121","fold1"),)
    for version,fold in versions:
        base=root/"outputs"/version
        for group,is_oof in (("OOF",True),("exposed_diagnostics",False)):
            p=base/fold/group/"A"/(oid+".npz")
            if not p.exists():continue
            folds=_json(base/"folds.json") if (base/"folds.json").exists() else []
            fd=next((f for f in folds if f.get("fold")==int(fold[-1])),{})
            held=oid in fd.get("outer_test",[])
            if is_oof and not held:raise ValueError("OOF prediction lacks outer-test fold binding")
            checkpoint=base/fold/"outer/A/last.pt"
            prov={"model_version":version,"condition":"A","fold":int(fold[-1]),"outer_test":held,"training_involved":not held,"prediction_kind":group,"prediction_path":str(p.resolve()),"prediction_sha256":_hash(p),"checkpoint_path":str(checkpoint.resolve()),"checkpoint_sha256":_hash(checkpoint) if checkpoint.exists() else None,"checkpoint_binding":"artifact-location; prediction has no embedded checkpoint digest"}
            manifest=base/"input_manifest.json"
            record=next((r for r in _json(manifest).get("records",[]) if r.get("id")==oid),{}) if manifest.exists() else {}
            prov.update(folds_sha256=_hash(base/"folds.json") if (base/"folds.json").exists() else None,input_manifest_sha256=_hash(manifest) if manifest.exists() else None,input_normalization_scale=record.get("scale"))
            return p,prov
    base=root/"outputs/m1_core_v01_20261121"
    directory=base/"trial_fold0/fold0/Core-I"
    p=directory/"OOF"/(oid+".npz")
    if p.exists():
        folds=_json(base/"folds.json")
        fd=next((f for f in folds if f.get("fold")==0),{})
        if oid not in fd.get("outer_test",[]):raise ValueError("v01 OOF missing outer-test binding")
        checkpoint=directory/"outer/last.pt"
        manifest=base/"input_manifest.json"
        record=next((r for r in _json(manifest).get("records",[]) if r.get("id")==oid),{}) if manifest.exists() else {}
        return p,{"model_version":"m1_core_v01_20261121","condition":"Core-I","fold":0,"outer_test":True,"training_involved":False,"prediction_kind":"OOF_trial_cap20","prediction_array_key":"image","prediction_path":str(p.resolve()),"prediction_sha256":_hash(p),"checkpoint_path":str(checkpoint.resolve()),"checkpoint_sha256":_hash(checkpoint) if checkpoint.exists() else None,"checkpoint_binding":"artifact-location; prediction has no embedded checkpoint digest","folds_sha256":_hash(base/"folds.json"),"input_manifest_sha256":_hash(manifest) if manifest.exists() else None,"input_normalization_scale":record.get("scale")}
    base=root/"outputs/q1_decomposition_v1_expanded_20261120"
    p=base/"predictions"/(oid+".npz")
    if p.exists():
        manifest=_json(base/"manifest.json")
        rec=next((r for r in manifest.get("records",[]) if r.get("id")==oid),{})
        checkpoint=base/"best.pt"
        return p,{"model_version":"Q1_V1_fallback","condition":"V1","fold":None,"outer_test":False,"training_involved":rec.get("split")=="train","original_split":rec.get("split","unknown"),"input_manifest_sha256":_hash(base/"manifest.json"),"input_normalization_scale":rec.get("scale"),"prediction_kind":"fallback_non_OOF","prediction_path":str(p.resolve()),"prediction_sha256":_hash(p),"checkpoint_path":str(checkpoint.resolve()),"checkpoint_sha256":_hash(checkpoint) if checkpoint.exists() else None,"checkpoint_binding":"artifact-location; prediction has no embedded checkpoint digest"}
    return None,None

def _load_m1_runtime(root):
    """Import only the historical architecture/normalization definitions, no data loader."""
    import importlib.util
    path=Path(root)/"experiments/q1_model_supervised_decomposition_v0/pilot.py"
    spec=importlib.util.spec_from_file_location("_visual_workflow_frozen_m1_pilot",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def prepare_m1_predictions(root,bundles,out):
    """Frozen v02/A observational forwards; writes new predictions and provenance only."""
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=root/"outputs/m1_core_v02_20261121"
    checkpoint=base/"fold1/outer/A/last.pt";checkpoint_hash=_hash(checkpoint)
    fold=next(f for f in _json(base/"folds.json") if f["fold"]==1)
    runtime=_load_m1_runtime(root);torch=runtime.torch
    previous_threads=torch.get_num_threads();torch.set_num_threads(4)
    try:
        model=runtime.UNet()
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(state["state_dict"],strict=True)
        model.eval();model.requires_grad_(False)
        records=[]
        for bundle in bundles:
            oid=bundle["sample_id"];destination=out/(oid+".npz");sidecar=destination.with_suffix(".json")
            if destination.exists() or sidecar.exists():raise ValueError("refuse to overwrite existing frozen inference")
            arrays=load_observations(bundle)
            x,scale=runtime.normalize_input(arrays["data"].astype(np.float32),arrays["rms"].astype(np.float32))
            with torch.inference_mode():
                prediction=model(torch.from_numpy(x[None])).cpu().numpy()[0]
            if prediction.shape!=(2,150,150) or not np.isfinite(prediction).all():raise ValueError("invalid frozen M1 output")
            held=oid in fold["outer_test"];trained=oid in fold["outer_train"]
            metadata={"sample_id":oid,"model_version":"m1_core_v02_20261121","condition":"A","fold":1,"outer_test":held,"training_involved":trained,"development_exposure":True,"membership":"outer_test" if held else "outer_train" if trained else "outside_training_manifest","prediction_kind":"observation_only_frozen_forward","checkpoint_path":str(checkpoint.resolve()),"checkpoint_sha256":checkpoint_hash,"checkpoint_binding":"loaded exact state_dict for this forward","input_sha256":bundle["private_cache"]["arrays_sha256"],"input_normalization_scale":float(scale),"normalization":"pilot.normalize_input(float32 VIS,float32 RMS): input-only median RMS; asinh(VIS/scale)/4 and log(RMS/scale)/4; clipped +/-4","mapping":"native_x=model_x+75; native_y=model_y+75; full square [75,75,225,225]","folds_sha256":_hash(base/"folds.json"),"prediction_path":str(destination.resolve()),"inference_only":True}
            np.savez_compressed(destination,prediction=prediction,scale=float(scale),checkpoint_sha256=checkpoint_hash,input_sha256=metadata["input_sha256"])
            metadata["prediction_sha256"]=_hash(destination)
            sidecar.write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8")
            records.append(metadata)
        if _hash(checkpoint)!=checkpoint_hash:raise ValueError("frozen checkpoint hash changed during inference")
        result={"schema":"visual_workflow_frozen_m1_inference_v1","checkpoint_sha256_before":checkpoint_hash,"checkpoint_sha256_after":_hash(checkpoint),"records":records}
        (out/"manifest.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        return result
    finally:
        torch.set_num_threads(previous_threads)

def prepare_evidence(root:Path,object_id:str,out:Path,*,prediction_override:Path|None=None,include_decomposition:bool=True)->dict:
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inventory=root/"outputs/grouping_annotation_20261101/cohort_v1/inventory.json"
    records=_json(inventory)["records"]
    matches=[r for r in records if object_id in (r["case_id"],r.get("review_id"))]
    if len(matches)!=1:raise ValueError("sample missing or ambiguous in verified inventory")
    rec=matches[0];oid=rec["case_id"];cache=_path(root,rec["arrays_path"])
    digest=_hash(cache)
    if digest!=rec["arrays_sha256"]:raise ValueError("verified cache hash mismatch")
    bundle={"schema":"visual_workflow_evidence_v1","sample_id":oid,"images":[],"coordinate_contract":{"native_origin":"lower-left","array_index":"[y,x]","coordinates":"xy; zero-based pixel centers","source_size_wh":[300,300],"png_origin":"top-left","png_mapping":"png_col=x; png_row=299-y; no resize","bbox_convention":"xyxy half-open"},"input_bindings":{"inventory_path":str(inventory.resolve()),"inventory_sha256":_hash(inventory),"arrays_sha256":digest},"private_cache":{"arrays_path":str(cache.resolve()),"arrays_sha256":digest}}
    a=load_observations(bundle)
    for key in ("data","rms"):
        if a[key].shape!=(300,300):raise ValueError("expected native full 300x300 observation")
    valid=np.isfinite(a["data"])&np.isfinite(a["rms"])&(a["rms"]>0)
    if not np.any(valid):raise ValueError("no finite positive-RMS observational pixels")
    scale=float(np.median(a["rms"][valid]))
    common={"sample_id":oid,"pixel_size_wh":[300,300],"native_origin":"lower-left","native_axis_directions":"x increases right; y increases up; PNG rows increase down","dataset_cache_version":"grouping_cohort_v1/current_verified/20261101","source_size_wh":[300,300],"native_bbox_xyxy":[0,0,300,300],"png_to_native":"x=column,y=299-row","invalid_display":"transparent black; unknown, never negative","crop_stretch":"reuse full-frame PNG pixels exactly"}
    def emit(kind,value,domain,stretch,lo,hi,extra=None):
        metadata={**common,"image_type":kind,"evidence_role":"observation" if kind in ("VIS","RMS") else "auxiliary_prediction","stretch":stretch,"display_limits":[float(lo),float(hi)],"valid_pixel_count":int(domain.sum()),**(extra or {})}
        path=out/(oid+"_"+kind+".png");_png(value,domain,path,lo,hi)
        bundle["images"].append(_entry(kind,path,metadata))
    emit("VIS",np.arcsinh(a["data"]/scale)/4,valid,"asinh(raw/median_positive_observation_RMS)/4; fixed range",-.5,2,{"observation_rms_scale":scale})
    rmsvalid=np.isfinite(a["rms"])&(a["rms"]>0)
    log=np.log10(np.where(rmsvalid,a["rms"],scale)/scale)
    lo,hi=np.percentile(log[rmsvalid],[1,99]);hi=max(float(hi),float(lo)+.01)
    emit("RMS",log,rmsvalid,"log10(RMS/median_positive_observation_RMS); fullframe percentiles 1,99",lo,hi)
    if "structure_pixel_probability" in a and "structure_pixel_domain" in a:
        prob=a["structure_pixel_probability"];domain=a["structure_pixel_domain"].astype(bool)&np.isfinite(prob)
        emit("old_structure",prob,domain,"uncalibrated historical network response (cache key probability); fixed range",0,1,{"domain_source":"cached structure_pixel_domain; not human mask","provenance":{"model_version":"historical_cached_structure","arrays_sha256":digest,"checkpoint":"not recorded in evidence cache"}})
    else:bundle["images"].append({"image_type":"old_structure","status":"unavailable","reason":"cached probability/domain missing"})
    if not include_decomposition:
        if prediction_override is not None:
            raise ValueError('Decomposition override forbidden when decomposition is disabled')
        bundle['decomposition_policy']='disabled_before_lookup_or_inference'
        return bundle
    if prediction_override is not None:
        p=Path(prediction_override);prov=_json(p.with_suffix(".json"))
        if prov.get("sample_id")!=oid or prov.get("input_sha256")!=digest:raise ValueError("override sample/input binding mismatch")
        if prov.get("prediction_sha256")!=_hash(p):raise ValueError("override prediction hash mismatch")
        if prov.get("checkpoint_sha256")!=_hash(prov["checkpoint_path"]):raise ValueError("override checkpoint hash mismatch")
    else:
        p,prov=_prediction(root,oid)
    if p:
        with np.load(p,allow_pickle=False) as pred:
            prediction=pred[prov.get("prediction_array_key","prediction")].copy()
            if "outer_test" in pred.files and bool(pred["outer_test"])!=prov["outer_test"]:raise ValueError("prediction fold flag disagrees with folds")
        if prediction.shape!=(2,150,150):raise ValueError("unknown M1 prediction grid")
        for channel,kind in enumerate(("M1_Lens","M1_Source")):
            value=np.zeros((300,300),float);value[75:225,75:225]=prediction[channel]
            domain=np.zeros((300,300),bool);domain[75:225,75:225]=np.isfinite(prediction[channel])
            emit(kind,value,domain,"stored asinh(light/input-only median RMS)/4; fixed teacher-independent range",-.5,2,{"inference_bbox_xyxy":[75,75,225,225],"inference_domain":"entire finite 150x150 model output; no teacher ROI or mask","model_mapping":"native_x=model_x+75; native_y=model_y+75","provenance":prov,"auxiliary_prediction":True})
    else:
        for kind in ("M1_Lens","M1_Source"):bundle["images"].append({"image_type":kind,"status":"unavailable","reason":"no existing baseline prediction; no inference or fabrication"})
    return bundle

def crop_evidence(bundle,image_type,cx,cy,half,out):
    if any(type(v) is not int for v in (cx,cy,half)) or not 1<=half<=64:raise ValueError("crop requires integer center and half in 1..64")
    if cx-half<0 or cy-half<0 or cx+half>=300 or cy+half>=300:raise ValueError("crop bounds would clip source")
    entry=next((e for e in bundle["images"] if e["image_type"]==image_type and e["status"]=="available"),None)
    if entry is None:raise ValueError("image type unavailable")
    path=Path(entry["png_path"])
    if _hash(path)!=entry["sha256"]:raise ValueError("PNG hash changed")
    ys,xs=crop_slices((300,300),(cx,cy),half)
    bbox=[xs.start,ys.start,xs.stop,ys.stop]
    image=Image.open(path);crop=image.crop((xs.start,300-ys.stop,xs.stop,300-ys.start))
    out=Path(out);out.mkdir(parents=True,exist_ok=True);target=out/(bundle["sample_id"]+f"_{image_type}_{cx}_{cy}_{half}.png");crop.save(target)
    return _entry(image_type,target,{**entry["metadata"],"bbox_xyxy":bbox,"source_size_wh":[300,300],"png_to_native":f"x=column+{xs.start}; y={ys.stop-1}-row","parent_png_sha256":entry["sha256"],"pixel_size_wh":[2*half+1,2*half+1],"stretch_reused":True})
