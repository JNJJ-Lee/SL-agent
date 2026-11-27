"""Reference-blind ②③ replay from source-bound scientific arrays.

No review files or expert grades enter the inference functions. Both legacy
and new queues are emitted; the new priority is not scientific confirmation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from itertools import combinations
import argparse
import ast
import hashlib
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts import train_system_proposals_20261102 as training
from scripts.grouping_cohort_20261101 import active_inventory,read,sha
from expert_agent.vision import grouping_learning as base
from expert_agent.vision import system_proposal_learning as system
from expert_agent.vision.group_relation_measurements import pair_geometry


NUMERIC_TRAINING_FUNCTIONS=('observed_scores','legacy_f1','payload_from_observations','scene_from_payload','expand')


def function_ast_sha(path,names):
    tree=ast.parse(Path(path).read_text(encoding='utf8'))
    functions={n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names}
    if set(functions)!=set(names):raise ValueError('Numeric feature assembly function missing')
    return hashlib.sha256(json.dumps(functions,sort_keys=True).encode()).hexdigest()


def compatibility_fingerprint():
    return dict(feature_names=list(system.FEATURE_NAMES),
        numeric_training_ast_sha256=function_ast_sha(Path(training.__file__),NUMERIC_TRAINING_FUNCTIONS),
        numeric_runtime_ast_sha256=function_ast_sha(Path(__file__),('raw_features','infer_context')),
        numeric_modules={str(p.relative_to(ROOT)):sha(p) for p in (Path(base.__file__),Path(system.__file__),
            Path(training.alternatives.__file__),Path(training.old.__file__),
            ROOT/'src/expert_agent/vision/group_relation_measurements.py')})


def check_runtime_binding(bundle,binding,model_sha):
    if bundle['feature_names']!=list(system.FEATURE_NAMES):raise ValueError('Model feature names/order incompatible')
    if binding['model_sha256']!=model_sha:raise ValueError('Model snapshot changed')
    actual=compatibility_fingerprint();expected=dict(binding['fingerprint'])
    # File hashes/feature ASTs stay strict; separators are platform syntax only.
    for fingerprint in (actual,expected):
        fingerprint['numeric_modules']={k.replace('\\','/'):v for k,v in fingerprint['numeric_modules'].items()}
    if expected!=actual:raise ValueError('Numeric feature implementation changed; revalidation required')


def raw_features(context):
    masks=context['masks'];center=context['center'];psf=context['psf']
    nodes={a:base.describe_atom(m,context['arrays'],center,psf) for a,m in masks.items()};pairs=[]
    for a,b in combinations(sorted(masks),2):
        geometry=pair_geometry(masks[a],masks[b],psf_fwhm=psf,center_xy=center,
                               full_support=context['full'],analysis_domain=context['domain'])
        pairs.append(dict(members=[a,b],features=base.describe_pair(masks[a],masks[b],nodes[a],nodes[b],center,psf,geometry)))
    return dict(nodes=nodes,pairs=pairs)


def infer_context(context,upstream,rank_model,*,width):
    if not context['masks']:raise ValueError('No measured support available for proposal generation')
    observations=raw_features(context)
    payload=training.payload_from_observations(observations,context,upstream)
    scene=training.scene_from_payload(payload,upstream['system_pairs']['model'])
    proposed,search=training.expand(payload,scene,rank_model,width)
    legacy={system.canonical(r['images']) for r in payload['legacy_queue']}
    assert legacy <= {system.canonical(r['images']) for r in proposed}
    return dict(schema='whole_system_proposals_v1',image_candidates=payload['runtime_image_groups'],
        measured_images=payload['image_info'],legacy_queue=payload['legacy_queue'],system_candidates=proposed,
        search=search,old_candidates_preserved=True,pair_admission_gate=False,
        reference_files_read=False,expert_grades_used=False,ABC_executed=False,
        score_meaning='Learned proposal priority, not physical lens probability or grade',
        default_policy='Retain legacy queue; whole score guides additional proposals, not an approved replacement of the primary ordering.')


def replay(case_name,*,width=16):
    bundle=read(training.OUT/'model_all_final.json')
    check_runtime_binding(bundle,read(training.OUT/'runtime_numeric_binding.json'),sha(training.OUT/'model_all_final.json'))
    upstream_path=training.SOURCE/'models.json'
    if sha(upstream_path)!=bundle['upstream_models_sha256']:raise ValueError('All-data upstream model drift')
    rows=active_inventory()['records']
    row=next(r for r in rows if r['review_id']==case_name or r['case_id']==case_name)
    # Keep only coordinates/provenance keys needed by the source loader.
    allowed={'case_id','review_id','observation_path','arrays_path','observation_sha256','arrays_sha256',
             'boundary_digest','template_path','template','template_sha256'}
    bound={k:v for k,v in row.items() if k in allowed}
    context=training.old.load_context(bound)
    result=infer_context(context,read(upstream_path)['models'],bundle['ranker']['model'],width=width)
    result.update(case=row['review_id'],binding=dict(observation_sha256=row['observation_sha256'],arrays_sha256=row['arrays_sha256'],
        ranker_sha256=sha(training.OUT/'model_all_final.json'),upstream_sha256=sha(upstream_path),
        runtime_driver_sha256=sha(Path(__file__)),feature_source_sha256=sha(Path(system.__file__))))
    destination=training.OUT/'replays'/f"{row['review_id']}_w{width}.json"
    destination.parent.mkdir(parents=True,exist_ok=True);training.save(destination,result)
    return result,destination


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True)
    parser.add_argument('--width',type=int,choices=(4,16,64),default=16);args=parser.parse_args()
    result,path=replay(args.case,width=args.width)
    print(dict(case=result['case'],image_candidates=len(result['image_candidates']),
               legacy_systems=len(result['legacy_queue']),new_systems=len(result['system_candidates']),
               ABC_executed=False,path=str(path)))


if __name__=='__main__':main()
