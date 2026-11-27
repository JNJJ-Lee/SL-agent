"""Fixed-input, fixed-group controlled comparison of proposal coverage.

The original run01 is read-only. Comparison outputs are independent and do not
replace the production pipeline or issue grades. No network or LLM calls.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import copy
import hashlib
import inspect
import json
import sys
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts import train_grouping_relations_20261102 as original
from scripts.grouping_cohort_20261101 import read, sha
from expert_agent.vision import grouping_learning as base
from expert_agent.vision import grouping_comparison as experiment

SOURCE = ROOT/'outputs/grouping_learning_20261102/run01'
OUT = ROOT/'outputs/grouping_learning_20261102/comparison01'
CONDITIONS = dict(A='原版：线性关系＋原合并方法', B1='只改搜索：每锚点每层1分支',
                  B4='只改搜索：每锚点每层4分支', B8='只改搜索：每锚点每层8分支',
                  C='只改模型：非线性关系＋原合并方法', D='非线性关系＋4分支搜索',
                  E='B4相同候选池＋整组学习排序')


def save(path, data):
    original.save(path, data)


def runtime_dependency_hashes():
    return dict(imported_training_driver_sha256=sha(Path(original.__file__)),
                imported_learning_source_sha256=sha(Path(base.__file__)),
                imported_ranker_source_sha256=sha(ROOT/'src/expert_agent/vision/grouping_ranker.py'))


def cases_from_cache():
    frozen = read(SOURCE/'frozen_references.json')
    binding = dict(learning_source_sha256=sha(Path(base.__file__)),
                   geometry_source_sha256=sha(ROOT/'src/expert_agent/vision/group_relation_measurements.py'),
                   measurement_assembly_sha256=hashlib.sha256((inspect.getsource(original.load_context)+inspect.getsource(original.measure)).encode()).hexdigest())
    indexed = {}
    for path in (SOURCE/'feature_cache').glob('*.json'):
        value = read(path)
        if all(value['binding'].get(k) == v for k,v in binding.items()):
            indexed[(value['binding']['observation_sha256'], value['binding']['reference_groups_sha256'])] = (value, path)
    cases = []
    for entry in frozen['records']:
        if sha(ROOT/entry['reference_path']) != entry['reference_sha256']:
            raise ValueError('Reference snapshot drift')
        row = entry['row']; reference = entry['reference']
        h = hashlib.sha256(json.dumps(reference['fragments']['image_groups'], sort_keys=True).encode()).hexdigest()
        observations, path = indexed[row['observation_sha256'], h]
        if observations['binding']['arrays_sha256'] != row['arrays_sha256']:
            raise ValueError('Array cache drift')
        cases.append(dict(case_id=row['case_id'], review_id=row['review_id'], group=row['evaluation_group'],
                          row=row, reference=reference, observations=observations, cache_path=str(path.relative_to(ROOT)),
                          cache_sha256=sha(path)))
    return cases


def relationships(case, models):
    obs = case['observations']; keys = [tuple(p['members']) for p in obs['pairs']]
    values = experiment.predict_relation(models['fragments']['model'], [p['features'] for p in obs['pairs']]) if keys else []
    return {k:float(v) for k,v in zip(keys, values)}


def image_proposals(case, models, width):
    scores = relationships(case, models)
    ids = list(case['observations']['nodes'])
    result = experiment.branch_propose(ids, scores, models['fragments']['cut'], width=width) if width else base.propose(ids, scores, models['fragments']['cut'])
    return result['candidates'], scores


def expected(case):
    groups = {g['id']:tuple(sorted(g['atoms'])) for g in case['reference']['fragments']['image_groups']}
    systems = [tuple(sorted(groups[i] for i in h['images'])) for h in case['reference']['systems']['accepted']]
    # Grade chooses the supervised evaluation population, not features/inference.
    return sorted(groups.values()), systems if case['row']['local_expert_grade'] == 'A' else []


def evaluate(case, pool, image_queue, systems, scores, cut, seconds):
    desired, targets = expected(case)
    pool = set(pool); queue = [tuple(r['atoms']) for r in image_queue]
    system_keys = [tuple(tuple(g) for g in h['images']) for h in systems]
    missing = []
    for group in desired:
        if group not in pool:
            values = [scores[a,b] for a,b in combinations(group,2)]
            reason = 'whole_pair_gate' if values and np.mean(values) < cut else 'growth_route_or_intermediate_gate'
            missing.append(dict(atoms=group, reason=reason, mean_pair_score=float(np.mean(values)) if values else None, cut=cut))
    positions = [queue.index(g)+1 if g in queue else None for g in desired]
    ranks = [system_keys.index(g)+1 if g in system_keys else None for g in targets]
    return dict(case_id=case['case_id'], review_id=case['review_id'], desired_images=desired,
                image_ranks=positions, image_candidates=image_queue, missing_images=missing,
                system_targets=targets, system_ranks=ranks, system_candidates=systems,
                missing_systems_at_image_stage=sum(p is None and not all(g in pool for g in t) for p,t in zip(ranks,targets)),
                missing_systems_at_system_stage=sum(p is None and all(g in pool for g in t) for p,t in zip(ranks,targets)),
                seconds=seconds)


def summarize(rows):
    ir = [p for r in rows for p in r['image_ranks']]
    mr = [p for r in rows for p,g in zip(r['image_ranks'],r['desired_images']) if len(g)>1]
    sr = [p for r in rows for p in r['system_ranks']]
    def coverage(values):
        return dict(total=len(values), in_pool=sum(p is not None for p in values),
                    **{f'top{k}':sum(p is not None and p<=k for p in values) for k in (1,3,5,10,20)})
    def burden(values):
        return dict(total=sum(values), median=float(np.median(values)), p90=float(np.quantile(values,.9)), maximum=max(values))
    return dict(images=coverage(ir), multi_fragment_images=coverage(mr), systems=coverage(sr),
                image_burden=burden([len(r['image_candidates']) for r in rows]),
                system_burden=burden([len(r['system_candidates']) for r in rows]),
                missing_systems_at_image_stage=sum(r['missing_systems_at_image_stage'] for r in rows),
                missing_systems_at_system_stage=sum(r['missing_systems_at_system_stage'] for r in rows),
                inference_seconds=sum(r['seconds'] for r in rows))


def compare_changes(baseline, variant):
    before = {r['case_id']:r for r in baseline}; recovered=[]; lost=[]
    for row in variant:
        old = before[row['case_id']]
        for layer in ('image','system'):
            ids = row['desired_images'] if layer=='image' else row['system_targets']
            for group, b, a in zip(ids, old[f'{layer}_ranks'], row[f'{layer}_ranks']):
                item=dict(case=row['review_id'], layer=layer, members=group)
                if b is None and a is not None:recovered.append(item)
                if b is not None and a is None:lost.append(item)
    return dict(recovered=recovered, lost=lost)


def whole_rows(cases, models):
    rows=[]
    for case in cases:
        obs=case['observations']; context=original.load_context(case['row'])
        pairs={tuple(p['members']):np.array(p['features'],float) for p in obs['pairs']}
        pool, scores=image_proposals(case, models, 4)
        # Reference positives are training supervision only; never injected at evaluation.
        groups,_=expected(case); candidates=set(pool)|set(groups)
        # Explicit near misses teach the whole group about accidental extra members.
        ids=sorted(obs['nodes'])
        for group in groups:
            for a in ids:
                if a not in group:candidates.add(tuple(sorted((*group,a))))
        for group in sorted(candidates):
            if len(group)<2:continue
            target=experiment.whole_group_target(group,case['reference'])
            if target is None:continue
            rows.append(dict(case_id=case['case_id'],group=case['group'],id=list(group),y=target,
                x=experiment.whole_group_features(group,context,obs['nodes'],pairs,scores)))
    return original.clean(rows)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--fold', type=int); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    cases=cases_from_cache(); tasks=read(SOURCE/'task_data.json')['tasks']; folds=read(SOURCE/'folds.json')['groups']
    originals=read(SOURCE/'fold_models.json'); oldcases={r['case_id']:r for r in read(SOURCE/'case_results.json')}
    protocol=dict(conditions=CONDITIONS,source=str(SOURCE.relative_to(ROOT)),source_snapshot_sha256=sha(SOURCE/'frozen_references.json'),
        folds_sha256=sha(SOURCE/'folds.json'),source_models_sha256=sha(SOURCE/'fold_models.json'),
        source_results_sha256=sha(SOURCE/'case_results.json'),task_data_sha256=sha(SOURCE/'task_data.json'),
        driver_sha256=sha(Path(__file__)),experiment_source_sha256=sha(Path(experiment.__file__)),
        imported_runtime_dependencies=runtime_dependency_hashes(),
        cases=[dict(case_id=c['case_id'],cache_path=c['cache_path'],cache_sha256=c['cache_sha256']) for c in cases],
        family='fixed existing measurements; quadratic interactions; no new dependencies',
        timing_scope='Sequential shared union-feature caches; E is extra queue cost only. No speed comparisons.',
        protocol='Same outer object folds, grouped inner tuning. Repeated development comparison, not independent validation. Whole-group tuning conditional on outer-trained upstream.',
        inference_labels_read=False,paid_calls=0,ABC_executed=False,production_changed=False)
    save(OUT/'protocol.json',protocol)
    selected=[args.fold] if args.fold is not None else range(5)
    for fold in selected:
        output=OUT/f'fold{fold}.json'; start=time.perf_counter()
        # Resume only exact same code/input/configuration.
        signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        if output.exists() and read(output).get('signature')==signature:
            print('REUSE FOLD',fold,flush=True);continue
        models=originals[str(fold)]
        heldout={g for g,f in folds.items() if f==fold}
        for name in ('relevance','fragments','system_pairs','system_sets'):
            assert not heldout & set(models[name]['training_groups'])
        nonlinear=copy.deepcopy(models); diagnostics={}
        for task in ('fragments','system_pairs'):
            train=[r for r in tasks[task] if folds[r['group']]!=fold]
            nonlinear[task]=experiment.choose_interaction(train)
            assert not heldout & set(nonlinear[task]['training_groups'])
            test=[r for r in tasks[task] if folds[r['group']]==fold]
            scores=experiment.predict_relation(nonlinear[task]['model'],[r['x'] for r in test])
            diagnostics[task]=dict(metrics=base.metrics([r['y'] for r in test],scores,nonlinear[task]['cut']),
                rows=[dict(id=r['id'],case_id=r['case_id'],y=r['y'],score=float(p)) for r,p in zip(test,scores)])
            print('FIT',fold,task,flush=True)
        train_cases=[c for c in cases if folds[c['group']]!=fold]
        training=whole_rows(train_cases,models)
        whole=original.fit_task(training)
        assert not heldout & set(whole['training_groups'])
        save(OUT/f'whole_training_fold{fold}.json',dict(rows=training,scope='Only outer training objects; candidate proposals plus training references and explicit additions'))
        save(OUT/f'models_fold{fold}.json',dict(nonlinear={k:nonlinear[k] for k in ('fragments','system_pairs')},whole_group=whole,
            upstream_models_sha256=sha(SOURCE/'fold_models.json'),whole_training_sha256=sha(OUT/f'whole_training_fold{fold}.json')))
        results={k:[] for k in CONDITIONS}; replay_checks=[]
        for n,case in enumerate(c for c in cases if folds[c['group']]==fold):
            obs=case['observations'];context=original.load_context(case['row'])
            pairs={tuple(p['members']):np.asarray(p['features'],float) for p in obs['pairs']}
            cache={}; linear=relationships(case,models); quad=relationships(case,nonlinear)
            old=oldcases[case['case_id']]['proposals']; oldpool=[tuple(g) for g in old['image_candidates']]
            plans=[('A',models,0),('B1',models,1),('B4',models,4),('B8',models,8),('C',nonlinear,0),('D',nonlinear,4)]
            b4=None
            for name,m,width in plans:
                tick=time.perf_counter();pool,scores=image_proposals(case,m,width)
                queue=experiment.score_images(pool,scores,old['atom_relevance_scores'])
                systems=experiment.system_candidates(pool,obs['nodes'],pairs,context,m,width=width,image_cache=cache)
                if name=='A':
                    assert pool==oldpool
                    expected_systems=[(s['images'],s['ranking_score']) for s in old['system_candidates']]
                    actual_systems=[(s['images'],s['ranking_score']) for s in systems]
                    assert [s[0] for s in actual_systems]==[s[0] for s in expected_systems],case['review_id']
                    assert np.allclose([s[1] for s in actual_systems],[s[1] for s in expected_systems],atol=1e-12,rtol=1e-12)
                    replay_checks.append(case['review_id'])
                record=evaluate(case,pool,queue,systems,scores,m['fragments']['cut'],time.perf_counter()-tick)
                results[name].append(record)
                if name=='B4':b4=(pool,scores,systems,record)
            pool,scores,systems,before=b4;tick=time.perf_counter()
            vectors={g:experiment.whole_group_features(g,context,obs['nodes'],pairs,scores) for g in pool}
            queue=experiment.score_images(pool,scores,old['atom_relevance_scores'],whole['model'],vectors)
            # E changes only image queue: the exact B4 pool/system queue is inherited.
            results['E'].append(evaluate(case,pool,queue,systems,scores,models['fragments']['cut'],time.perf_counter()-tick))
            if n%10==0:print('EVALUATE',fold,n,case['review_id'],{k:len(results[k][-1]['system_candidates']) for k in ('A','B4','D')},flush=True)
        save(output,dict(signature=signature,fold=fold,results=results,replay_checks=replay_checks,diagnostics=diagnostics,seconds=time.perf_counter()-start))
        print('COMPLETE FOLD',fold,'seconds',round(time.perf_counter()-start,2),flush=True)
    if all((OUT/f'fold{f}.json').exists() for f in range(5)):
        allfolds=[read(OUT/f'fold{f}.json') for f in range(5)]
        if any(f['signature']!=signature for f in allfolds):
            print('Other folds need rerun for current signature',flush=True);return
        merged={k:[r for f in allfolds for r in f['results'][k]] for k in CONDITIONS}
        summary=dict(conditions={k:dict(title=CONDITIONS[k],**summarize(v)) for k,v in merged.items()},
            changes={k:compare_changes(merged['A'],v) for k,v in merged.items() if k!='A'},
            cases=len(cases),reference_files_modified=False,paid_calls=0,ABC_accuracy=None,
            baseline_exact_replays=sum(len(f['replay_checks']) for f in allfolds),
            source_snapshot_sha256=protocol['source_snapshot_sha256'],
            limitations=[protocol['protocol'],'Image queue A-D uses average pair score; E uses learned group coherence, not complete-partition accuracy.',
                        'Frozen system ranker unchanged; alternative-pool distribution shift may limit front-of-queue scores.',
                        'Full pool coverage is not accuracy or practical investigation coverage; compare top-k and workload.'])
        save(OUT/'summary.json',summary)
        print(json.dumps({k:dict(images=v['multi_fragment_images'],systems=v['systems'],image_burden=v['image_burden'],system_burden=v['system_burden']) for k,v in summary['conditions'].items()},ensure_ascii=False),flush=True)


if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Mean of empty slice')
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        main()
