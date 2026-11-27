"""③ Whole-system proposal learning on fixed ② observations, never ABC.

Training-case upstream features must be regenerated with THIS outer fold's
models: concatenating other folds' OOF features would leak held-out labels.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from collections import Counter
from itertools import combinations
from pathlib import Path
from shutil import copy2,copytree
import argparse
import hashlib
import json
import sys
import time
import warnings

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts import train_grouping_relations_20261102 as old
from scripts import compare_grouping_proposals_20261102 as comparison
from scripts.grouping_cohort_20261101 import read,sha,active_inventory
from expert_agent.vision import grouping_learning as base
from expert_agent.vision import grouping_comparison as alternatives
from expert_agent.vision import system_proposal_learning as system
from expert_agent.vision.group_relation_measurements import pair_geometry

SOURCE=comparison.SOURCE
PREVIOUS=comparison.OUT
OUT=ROOT/'outputs/system_proposal_learning_20261102/run01'
WIDTHS=(4,16,64)


def save(path,value):old.save(path,value)


def final_fit_signature(outer_signature,full_upstream_sha256):
    return hashlib.sha256(json.dumps(dict(outer=outer_signature,full_upstream=full_upstream_sha256),sort_keys=True).encode()).hexdigest()


def archive_previous_run(directory,archive):
    directory=Path(directory).resolve();archive=Path(archive).resolve()
    if archive==directory or not archive.is_relative_to(directory):raise ValueError('Archive must be inside this experiment')
    archive.mkdir(parents=True,exist_ok=True)
    for path in list(directory.iterdir()):
        if path==archive or path.name.startswith('before_'):continue
        if path.is_dir():copytree(path,archive/path.name,dirs_exist_ok=True)
        else:copy2(path,archive/path.name)


def source_binding():
    files=[Path(__file__),Path(system.__file__),Path(base.__file__),Path(alternatives.__file__),
           Path(old.__file__),ROOT/'src/expert_agent/vision/grouping_ranker.py',
           ROOT/'src/expert_agent/vision/group_relation_measurements.py',
           Path(comparison.__file__),ROOT/'scripts/grouping_cohort_20261101.py',ROOT/'scripts/view_grouping_annotation_20261101.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def observed_scores(obs,models):
    ids=sorted(obs['nodes']);pairs={tuple(p['members']):np.asarray(p['features'],float) for p in obs['pairs']}
    atom={a:float(v) for a,v in zip(ids,base.predict(models['relevance']['model'],[obs['nodes'][a] for a in ids]))}
    keys=sorted(pairs);values=base.predict(models['fragments']['model'],[pairs[k] for k in keys]) if keys else []
    links={k:float(v) for k,v in zip(keys,values)}
    return atom,links,pairs


def legacy_f1(obs,context,models,atom,links,pairs):
    original=base.infer(obs['nodes'],pairs,context,models)
    pool=alternatives.branch_propose(list(obs['nodes']),links,models['fragments']['cut'],width=1)['candidates']
    branch=alternatives.system_candidates(pool,obs['nodes'],pairs,context,models,width=1)
    queue=alternatives.append_alternatives(original['system_candidates'],branch,'images')
    return pool,queue


def payload_from_observations(obs,context,models,*,frozen_legacy=None,extra_images=()):
    atom,links,pairs=observed_scores(obs,models)
    if frozen_legacy is not None:
        pool=sorted({tuple(g['atoms']) for g in frozen_legacy['image_candidates']},key=lambda g:(len(g),g))
        queue=frozen_legacy['system_candidates']
    else:
        pool,queue=legacy_f1(obs,context,models,atom,links,pairs)
    all_images=sorted(set(pool)|{tuple(sorted(g)) for g in extra_images},key=lambda g:(len(g),g))
    info=[]
    for members in all_images:
        mask=np.logical_or.reduce([context['masks'][a] for a in members])
        info.append(dict(members=members,features=base.describe_atom(mask,context['arrays'],context['center'],context['psf']),
                         centroid=np.argwhere(mask)[:,::-1].mean(axis=0)/context['psf'],area=int(mask.sum())))
    return old.clean(dict(image_info=info,runtime_image_groups=pool,center_psf=context['center']/context['psf'],
        atom_relevance=atom,fragment_scores=[dict(members=k,score=v) for k,v in links.items()],
        atom_pairs=[dict(members=k,features=v) for k,v in pairs.items()],legacy_queue=queue,
        no_runtime_reference_inputs=True))


def scene_from_payload(payload,pair_model):
    return system.SystemScene(payload['image_info'],payload['center_psf'],payload['atom_relevance'],
        {tuple(p['members']):p['score'] for p in payload['fragment_scores']},
        {tuple(p['members']):np.array(p['features'],float) for p in payload['atom_pairs']},pair_model)


def accepted(case):
    if case['row']['local_expert_grade']!='A':return []
    groups={g['id']:g['atoms'] for g in case['reference']['fragments']['image_groups']}
    return [system.canonical(groups[i] for i in h['images']) for h in case['reference']['systems']['accepted']]


def case_payload(case,models,fold,signature,*,frozen_legacy=None,training=False):
    path=OUT/f'payload_{fold}'/(case['group']+'.json');path.parent.mkdir(parents=True,exist_ok=True)
    binding=dict(signature=signature,case_id=case['case_id'],observation_sha256=case['row']['observation_sha256'],
                 arrays_sha256=case['row']['arrays_sha256'],upstream_scope=str(fold),training=training)
    if path.exists():
        saved=read(path)
        if saved['binding']==binding:return saved['payload']
    # References may add descriptors ONLY for supervised training vectors.
    extra={g for target in accepted(case) for g in target} if training else set()
    context=old.load_context(case['row'])
    payload=payload_from_observations(case['observations'],context,models,frozen_legacy=frozen_legacy,extra_images=extra)
    if not training:
        assert set(map(tuple,payload['runtime_image_groups']))==set(tuple(i['members']) for i in payload['image_info'])
    save(path,dict(binding=binding,payload=payload));return payload


def supervision(case,scene,queue,*,inject=True):
    targets=accepted(case)
    if not targets:return []
    natural={system.canonical(r['images']):r['ranking_score'] for r in queue}
    candidates=set(natural)|set(targets) if inject else set(natural)
    rows=[]
    for key in sorted(candidates):
        y=system.proposal_target(key,targets,case['reference'].get('needs_split_atoms',[]))
        if y is None:continue
        rows.append(dict(case_id=case['case_id'],group=case['group'],id=key,y=y,
            x=scene.features([scene.ids(key)])[0],priority=natural.get(key,0.),injection_only=key not in natural))
    return old.clean(rows)


def expand(payload,scene,model,width):
    ids=[scene.index[tuple(g)] for g in payload['runtime_image_groups']]
    search=system.bounded_search(ids,scene.support_bits,scene.scorer(model),width=width)
    queue=system.merge_ranked_queue(payload['legacy_queue'],search['candidates'],scene.images,scene.scorer(model))
    return queue,{k:v for k,v in search.items() if k!='candidates'}


def fit_two_stage(cases,models,fold,signature):
    path=OUT/f'model_{fold}.json';rows_path=OUT/f'training_{fold}.json'
    if path.exists() and read(path).get('signature')==signature:
        print('REUSE MODEL',fold,flush=True);return read(path)['final']
    eligible=[c for c in cases if accepted(c)];counts={c['case_id']:len(accepted(c)) for c in eligible}
    rows=[]
    for n,case in enumerate(eligible):
        payload=case_payload(case,models,fold,signature,training=True)
        scene=scene_from_payload(payload,models['system_pairs']['model'])
        rows.extend(supervision(case,scene,payload['legacy_queue']))
        if n%30==0:print('PREPARE TRAIN',fold,n,'rows',len(rows),flush=True)
    initial=system.choose_proposal_rank(rows,counts)
    save(OUT/f'initial_model_{fold}.json',dict(signature=signature,model=initial))
    augmented=[]
    for n,case in enumerate(eligible):
        payload=case_payload(case,models,fold,signature,training=True)
        scene=scene_from_payload(payload,models['system_pairs']['model'])
        queue,_=expand(payload,scene,initial['model'],16)
        augmented.extend(supervision(case,scene,queue))
        if n%30==0:print('AUGMENT TRAIN',fold,n,'rows',len(augmented),flush=True)
    # Same two-stage procedure for every fold. No feedback from its held-out cases.
    final=system.choose_proposal_rank(augmented,counts)
    save(rows_path,dict(initial_rows=rows,augmented_rows=augmented,expected_system_counts=counts,
        source_signature=signature,training_scope='Only this outer training set; upstream and initial generator fitted here. Inner selection conditional on that bank.'))
    save(path,dict(signature=signature,initial=initial,final=final,training_data_sha256=sha(rows_path),
        upstream_training_groups=models['fragments']['training_groups'],feature_names=system.FEATURE_NAMES))
    return final


def evaluate(case,payload,queue,search=None):
    targets=accepted(case);keys=[system.canonical(r['images']) for r in queue]
    ranks=[keys.index(t)+1 if t in keys else None for t in targets]
    pool=set(map(tuple,payload['runtime_image_groups']))
    top_y=system.proposal_target(queue[0]['images'],targets,case['reference'].get('needs_split_atoms',[])) if targets and queue else None
    return dict(case_id=case['case_id'],review_id=case['review_id'],targets=targets,ranks=ranks,
        missing_image_members=sum(not all(g in pool for g in t) for t in targets),
        missing_systems_with_images_present=sum(p is None and all(g in pool for g in t) for p,t in zip(ranks,targets)),
        first_candidate_reference_class=top_y,queue=queue,search=search,
        science_grade_produced=False)


def summarize(rows):
    ranks=[p for r in rows for p in r['ranks']];counts=[len(r['queue']) for r in rows]
    labels=Counter(r['first_candidate_reference_class'] for r in rows if r['targets'])
    return dict(reference_systems=len(ranks),in_pool=sum(p is not None for p in ranks),
        **{f'top{k}':sum(p is not None and p<=k for p in ranks) for k in (1,3,5,10,20,40)},
        candidate_count=sum(counts),median_candidates=float(np.median(counts)),p90_candidates=float(np.quantile(counts,.9)),max_candidates=max(counts),
        missing_images=sum(r['missing_image_members'] for r in rows),missing_system_generation=sum(r['missing_systems_with_images_present'] for r in rows),
        first_complete=labels[2],first_partial=labels[1],first_incompatible=labels[0],
        evaluated_extensions=sum(r['search']['evaluated_extensions'] for r in rows if r['search']))


def changes(baseline,new):
    before={r['case_id']:r for r in baseline};recovered=[];lost=[]
    for row in new:
        old=before[row['case_id']]
        for t,b,a in zip(row['targets'],old['ranks'],row['ranks']):
            item=dict(case=row['review_id'],members=t,new_rank=a,old_rank=b)
            if b is None and a is not None:recovered.append(item)
            if b is not None and a is None:lost.append(item)
    return dict(recovered=recovered,lost=lost)


def assemble(signature):
    folds=[read(OUT/f'fold{f}.json') for f in range(5)]
    assert all(f['signature']==signature for f in folds)
    merged={key:[r for f in folds for r in f['results'][key]] for key in folds[0]['results']}
    summary=dict(conditions={k:summarize(v) for k,v in merged.items()},
        changes={k:changes(merged['R0'],v) for k,v in merged.items() if k!='R0'},
        cases=328,signature=signature,paid_calls=0,ABC_accuracy=None,
        feature_count=len(system.FEATURE_NAMES),new_pair_admission_gate=False,
        original_inputs_modified=False,previous_queues_preserved=True,
        scope='Repeated grouped development evaluation, not independent validation. Inner ranking selection is conditional on the outer-trained upstream and generated bank.',
        fixed_image_pool='F1 (255/272 multi-fragment images); 9 reference systems lack correct images. This run does not repair ②.')
    save(OUT/'summary.json',summary)
    print('SUMMARY',json.dumps(summary['conditions'],ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int);parser.add_argument('--skip-final',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    cases=comparison.cases_from_cache();foldmap=read(SOURCE/'folds.json')['groups'];models=read(SOURCE/'fold_models.json')
    previous={r['case_id']:r for r in read(PREVIOUS/'fallback_queues.json')['results']['F1']}
    protocol=dict(source_files=source_binding(),upstream_models_sha256=sha(SOURCE/'fold_models.json'),
        original_references_sha256=sha(SOURCE/'frozen_references.json'),previous_f1_sha256=sha(PREVIOUS/'fallback_queues.json'),
        folds_sha256=sha(SOURCE/'folds.json'),feature_names=system.FEATURE_NAMES,beam_widths=WIDTHS,
        calibration_budgets=[3,5,10,20,40],training_per_class_cap=16,augmentation_width=16,
        outer_groups=foldmap,no_grade_in_runtime_features=True,pair_scores_are_soft_inputs=True,
        training_upstream='Regenerated per outer fold; other-fold OOF features cannot be concatenated as training input.',
        validation_scope='Inner conditional on outer-train upstream/proposal bank; held-out outer group excluded throughout.',
        paid_calls=0,ABC_executed=False)
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (OUT/'protocol.json').exists() and read(OUT/'protocol.json')!=old.clean(protocol):
        # Never silently mix code versions. Old artifacts are kept for diagnosis.
        archive=OUT/('before_'+sha(OUT/'protocol.json')[:12])
        archive_previous_run(OUT,archive)
    save(OUT/'protocol.json',protocol)
    source_dir=OUT/'executed_sources';source_dir.mkdir(exist_ok=True)
    for relative,h in protocol['source_files'].items():
        p=ROOT/relative;copy2(p,source_dir/p.name);assert sha(source_dir/p.name)==h
    for fold in ([args.fold] if args.fold is not None else range(5)):
        result_path=OUT/f'fold{fold}.json'
        if result_path.exists() and read(result_path).get('signature')==signature:
            print('REUSE FOLD',fold,flush=True);continue
        start=time.perf_counter();upstream=models[str(fold)]
        heldout={g for g,f in foldmap.items() if f==fold}
        for key in ('relevance','fragments','system_pairs','system_sets'):
            assert not heldout & set(upstream[key]['training_groups'])
        training=[c for c in cases if c['group'] not in heldout]
        ranker=fit_two_stage(training,upstream,fold,signature)
        assert not heldout & set(ranker['training_groups'])
        results={k:[] for k in ('R0','R1','R2_w4','R2_w16','R2_w64')}
        for n,case in enumerate(c for c in cases if c['group'] in heldout):
            payload=case_payload(case,upstream,fold,signature,frozen_legacy=previous[case['case_id']])
            scene=scene_from_payload(payload,upstream['system_pairs']['model'])
            results['R0'].append(evaluate(case,payload,payload['legacy_queue']))
            queue=system.merge_ranked_queue(payload['legacy_queue'],[],scene.images,scene.scorer(ranker['model']))
            results['R1'].append(evaluate(case,payload,queue))
            for width in WIDTHS:
                queue,search=expand(payload,scene,ranker['model'],width)
                results[f'R2_w{width}'].append(evaluate(case,payload,queue,search))
            if n%15==0:print('OUTER EVALUATE',fold,n,case['review_id'],flush=True)
        save(result_path,dict(signature=signature,fold=fold,model_sha256=sha(OUT/f'model_{fold}.json'),results=results,
            elapsed_wall_seconds=time.perf_counter()-start,elapsed_scope='End-to-end fold training/evaluation; shared feature caches, not a per-condition speed comparison.'))
        print('FINISH FOLD',fold,round(time.perf_counter()-start,1),flush=True)
    if all((OUT/f'fold{f}.json').exists() and read(OUT/f'fold{f}.json').get('signature')==signature for f in range(5)):
        assemble(signature)
        if not args.skip_final:
            full_upstream_sha=sha(SOURCE/'models.json');upstream=read(SOURCE/'models.json')['models']
            all_signature=final_fit_signature(signature,full_upstream_sha)
            final=fit_two_stage(cases,upstream,'all',all_signature)
            save(OUT/'model_all_final.json',dict(signature=all_signature,outer_signature=signature,ranker=final,upstream_models_sha256=full_upstream_sha,
                feature_names=system.FEATURE_NAMES,scope='All-development runtime model, not held-out evaluation'))


if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Mean of empty slice')
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        main()
