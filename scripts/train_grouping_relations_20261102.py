"""Frozen references -> measured features -> grouped relation learning -> proposals.

First implementation of P2 learning; no scientific ABC decision or paid calls.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from itertools import combinations
from collections import Counter
from datetime import datetime,timezone
import argparse
import hashlib
import inspect
import html
import json
import sys
import warnings
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.grouping_cohort_20261101 import active_inventory,bound_template,sha,read
from scripts.grouping_annotation_20261101 import ReviewStore
from scripts.view_grouping_annotation_20261101 import load_case
from expert_agent.vision import grouping_learning as engine
from expert_agent.vision.grouping_ranker import choose_rank
from expert_agent.vision.group_relation_measurements import pair_geometry
from expert_agent.vision.foreground_annotation import atomic_json

OUT=ROOT/'outputs/grouping_learning_20261102/run01'


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.integer,)):return int(value)
    return value


def save(path,value):atomic_json(path,clean(value))


def freeze():
    path=OUT/'frozen_references.json'
    if path.exists():
        frozen=read(path)
        for r in frozen['records']:
            if sha(ROOT/r['reference_path'])!=r['reference_sha256']:raise ValueError('Immutable frozen reference changed')
        return frozen
    store=ReviewStore(ROOT/'outputs/grouping_annotation_20261101/reviews');records=[]
    for row in active_inventory()['records']:
        reference,revision,status=store.load(bound_template(row))
        if revision is None:raise ValueError('No actual annotation version for '+row['review_id'])
        p=store.directory(row['case_id'])/'versions'/f'{revision}.json'
        records.append(dict(row=row,reference=reference,revision=revision,original_status=status,
            reference_path=str(p.relative_to(ROOT)),reference_sha256=sha(p)))
    frozen=dict(schema='confirmed_completed_grouping_reference_snapshot_v1',records=records,
        captured_utc=datetime.now(timezone.utc).isoformat(),authority='2026-11-02 user: 都标完了; 未知的结构就是我们不要的无关结构',
        raw_reviews_modified=False,draft_inclusion='User explicit cohort completion confirmation; original status preserved',
        split_exception='Explicit needs_split remains unlabelled; not unrelated supervision')
    save(path,frozen);return frozen


def load_context(row):
    _,data=load_case(row);obs=read(ROOT/row['observation_path']);parts=obs['supplementary_diagnostics']['structure_expression']['parts']
    psfs={p['psf_fwhm_px'] for p in parts}
    if len(psfs)!=1:raise ValueError('PSF context drift')
    with np.load(ROOT/row['arrays_path'],allow_pickle=False) as z:domain=z['structure_pixel_domain'].astype(bool)
    return dict(masks=data['masks'],arrays={k:data[k] for k in ('data','residual','rms')},
        full=data['structure_pixel_mask'].astype(bool),domain=domain,center=np.asarray(data['center']),psf=psfs.pop())


def measure(row,reference,context):
    cache=OUT/'feature_cache';cache.mkdir(exist_ok=True)
    binding=dict(observation_sha256=row['observation_sha256'],arrays_sha256=row['arrays_sha256'],
        measurement_assembly_sha256=hashlib.sha256((inspect.getsource(load_context)+inspect.getsource(measure)).encode()).hexdigest(),
        learning_source_sha256=sha(Path(engine.__file__)),geometry_source_sha256=sha(ROOT/'src/expert_agent/vision/group_relation_measurements.py'),
        reference_groups_sha256=hashlib.sha256(json.dumps(reference['fragments']['image_groups'],sort_keys=True).encode()).hexdigest())
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest();path=cache/(key+'.json')
    if path.exists():
        value=read(path)
        if value['binding']!=binding:raise ValueError('Feature cache source drift')
        return value
    masks=context['masks'];arrays=context['arrays'];center=context['center'];psf=context['psf']
    kwargs=dict(psf_fwhm=psf,center_xy=center,full_support=context['full'],analysis_domain=context['domain'])
    nodes={i:engine.describe_atom(m,arrays,center,psf) for i,m in masks.items()};pairs=[]
    for a,b in combinations(sorted(masks),2):
        geometry=pair_geometry(masks[a],masks[b],**kwargs)
        pairs.append(dict(members=[a,b],features=engine.describe_pair(masks[a],masks[b],nodes[a],nodes[b],center,psf,geometry)))
    image_masks={g['id']:np.logical_or.reduce([masks[a] for a in g['atoms']]) for g in reference['fragments']['image_groups']}
    images={i:engine.describe_atom(m,arrays,center,psf) for i,m in image_masks.items()}
    centroids={i:np.argwhere(m)[:,::-1].mean(axis=0)/psf for i,m in image_masks.items()};image_pairs=[]
    for a,b in combinations(sorted(images),2):
        geometry=pair_geometry(image_masks[a],image_masks[b],**kwargs)
        image_pairs.append(dict(members=[a,b],features=engine.describe_pair(image_masks[a],image_masks[b],images[a],images[b],center,psf,geometry)[:8]))
    result=dict(binding=binding,nodes=nodes,pairs=pairs,images=images,image_centroids_psf=centroids,image_pairs=image_pairs)
    save(path,result);return read(path)


def prepare(frozen):
    cases=[];tasks={k:[] for k in ('relevance','fragments','system_pairs','system_sets')}
    for n,entry in enumerate(frozen['records'],1):
        row=entry['row'];reference=entry['reference'];context=load_context(row);observations=measure(row,reference,context)
        case=dict(case_id=row['case_id'],review_id=row['review_id'],group=row.get('evaluation_group',row['case_id']),
            grade=row['local_expert_grade'],row=row,reference=reference,observations=observations)
        target=engine.reference_targets(reference);case['targets']=target
        common=dict(case_id=case['case_id'],group=case['group'])
        for uid,y in target['relevance'].items():
            if y is not None:tasks['relevance'].append(dict(**common,id=uid,x=observations['nodes'][uid],y=y))
        for p in observations['pairs']:
            y=target['pairs'][tuple(p['members'])]
            if y is not None:tasks['fragments'].append(dict(**common,id=p['members'],x=p['features'],y=y))
        accepted=[h['images'] for h in reference['systems']['accepted']]
        if row['local_expert_grade']=='A' and accepted:
            known=set(observations['images']);used=set().union(*map(set,accepted));excluded=known-used
            for p in observations['image_pairs']:
                a,b=p['members']
                if a in excluded and b in excluded:continue
                y=int(any({a,b}<=set(h) for h in accepted))
                tasks['system_pairs'].append(dict(**common,id=p['members'],x=p['features'],y=y))
            proposed={tuple([i]) for i in known}|set(combinations(sorted(known),2))|{tuple(sorted(known))}|{tuple(sorted(a)) for a in accepted}
            features={k:np.asarray(v,float) for k,v in observations['images'].items()}
            centroids=observations['image_centroids_psf']
            for members in sorted(proposed):
                y=engine.set_target(members,accepted,excluded)
                if y is not None:tasks['system_sets'].append(dict(**common,id=members,x=engine.set_features(members,features,centroids),y=y))
        cases.append(case)
        if n%25==0:print('MEASURED',n,'/',len(frozen['records']),flush=True)
    save(OUT/'task_data.json',dict(tasks=tasks,feature_names=dict(relevance=engine.ATOM_NAMES,fragments=engine.PAIR_NAMES,
        system_pairs=engine.PAIR_NAMES[:8],system_sets='number + mean/max observable image descriptors + radius std + centroid separation'),
        no_grade_or_identity_in_features=True,source_snapshot_sha256=sha(OUT/'frozen_references.json')))
    return cases,read(OUT/'task_data.json')['tasks']


def fit_task(rows):
    if not rows:raise ValueError('No references for requested objective')
    x=np.array([r['x'] for r in rows],float);y=np.array([r['y'] for r in rows]);g=np.array([r['group'] for r in rows])
    choice,selection=engine.select(x,y,g)
    return dict(model=engine.fit(x,y,g,choice['reg']),cut=choice['cut'],selection=selection,
        training_groups=sorted(set(g)),examples=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()))


def evaluate_case(case,models):
    obs=case['observations'];context=load_context(case['row'])
    output=engine.infer(obs['nodes'],{tuple(p['members']):p['features'] for p in obs['pairs']},context,models)
    desired={tuple(sorted(g['atoms'])) for g in case['reference']['fragments']['image_groups']}
    candidates={tuple(g) for g in output['image_candidates']};primary={tuple(sorted(g)) for g in output['recommended_partition']}
    accepted=case['reference']['systems']['accepted'];groups={g['id']:tuple(sorted(g['atoms'])) for g in case['reference']['fragments']['image_groups']}
    targets=[tuple(sorted(groups[i] for i in h['images'])) for h in accepted]
    positions=[]
    for target in targets:
        positions.append(next((i+1 for i,s in enumerate(output['system_candidates']) if tuple(tuple(g) for g in s['images'])==target),None))
    relevance=case['targets']['relevance'];recommended=set(output['recommended_atoms'])
    group_of={a:g['id'] for g in case['reference']['fragments']['image_groups'] for a in g['atoms']}
    primary_of={a:i for i,g in enumerate(output['recommended_partition']) for a in g}
    wrong_pairs=[];missing_pairs=[];contaminated=[]
    for a,b in combinations(sorted(relevance),2):
        if relevance[a] is None or relevance[b] is None:continue
        merged=a in primary_of and b in primary_of and primary_of[a]==primary_of[b]
        if a in group_of and b in group_of and group_of[a]==group_of[b]:
            if not merged:missing_pairs.append([a,b])
        elif merged and (a in group_of or b in group_of):wrong_pairs.append([a,b])
    for group in output['recommended_partition']:
        distinct={group_of[a] for a in group if a in group_of}
        if len(distinct)>1 or distinct and any(relevance[a]==0 for a in group):contaminated.append(group)
    return dict(case_id=case['case_id'],review_id=case['review_id'],grade=case['grade'],
        desired_images=len(desired),images_in_candidate_pool=sum(g in candidates for g in desired),
        images_in_primary=sum(g in primary for g in desired),primary_groups=len(primary),candidate_images=len(candidates),
        wrongly_sidelined=[i for i,y in relevance.items() if y==1 and i not in recommended],
        unrelated_recommended=[i for i,y in relevance.items() if y==0 and i in recommended],
        wrong_primary_merge_pairs=wrong_pairs,missed_primary_merge_pairs=missing_pairs,contaminated_primary_groups=contaminated,
        A_system_truth_evaluated=case['grade']=='A' and bool(accepted),system_reference_count=len(targets) if case['grade']=='A' else None,
        exact_system_rank=positions if case['grade']=='A' else None,system_candidates=len(output['system_candidates']),proposals=output)


def runtime_ranking_rows(cases,models):
    """Train on actual proposed wrong groups as well as reference positives.

    Upstream models use only this outer training set. These are training
    examples; their scores are never reported as automatic check results.
    """
    rows=[];placeholder={**models,'system_sets':dict(model={'constant':.5},cut=.5)}
    for case in cases:
        if case['grade']!='A' or not case['reference']['systems']['accepted']:continue
        obs=case['observations'];context=load_context(case['row'])
        output=engine.infer(obs['nodes'],{tuple(p['members']):p['features'] for p in obs['pairs']},context,placeholder)
        group_atoms={g['id']:g['atoms'] for g in case['reference']['fragments']['image_groups']}
        accepted=[[group_atoms[i] for i in h['images']] for h in case['reference']['systems']['accepted']]
        candidates={tuple(tuple(v) for v in s['images']):s['ranking_features'] for s in output['system_candidates']}
        keys=sorted({tuple(p['members']):p['features'] for p in obs['pairs']})
        pair_vectors={tuple(p['members']):p['features'] for p in obs['pairs']}
        scores=engine.predict(models['fragments']['model'],np.array([pair_vectors[k] for k in keys],float)) if keys else []
        pair_scores={k:float(p) for k,p in zip(keys,scores,strict=True)}
        for images in accepted:
            key=tuple(sorted(tuple(sorted(g)) for g in images))
            if key not in candidates:candidates[key]=engine.system_features_from_members(images,context,output['atom_relevance_scores'],pair_scores)
        for members,vector in candidates.items():
            if set().union(*map(set,members))&set(case['reference'].get('needs_split_atoms',[])):continue
            y=engine.candidate_target(members,accepted)
            # Valid partial explanations are lower-priority supervision, not
            # wrong/non-lens labels. Learn completeness *within this object*.
            rows.append(dict(case_id=case['case_id'],group=case['group'],id=members,x=vector,y=2 if y==1 else 1 if y is None else 0))
    return rows


def train(cases,tasks):
    fmap=engine.fold_map([c['group'] for c in cases],5);save(OUT/'folds.json',dict(groups=fmap,
        protocol='Five development outer folds; three training-only inner folds for regularization and cut. Prior visual development exposure.'))
    records=[];oof={k:[] for k in tasks};fold_models={};distance_oof=[]
    for fold in range(5):
        models={}
        for task,rows in tasks.items():
            trainrows=[r for r in rows if fmap[r['group']]!=fold];testrows=[r for r in rows if fmap[r['group']]==fold]
            models[task]=fit_task(trainrows)
            if testrows:
                probabilities=engine.predict(models[task]['model'],np.array([r['x'] for r in testrows],float))
                oof[task].extend(dict(case_id=r['case_id'],group=r['group'],id=r['id'],y=r['y'],score=float(p),
                    predicted=int(p>=models[task]['cut']),fold=fold) for r,p in zip(testrows,probabilities,strict=True))
            print('FIT',fold,task,'examples',len(trainrows),'cut',round(models[task]['cut'],4),flush=True)
        fold_models[str(fold)]=models
        distance_rows=[dict(r,x=[r['x'][0]]) for r in tasks['fragments']]
        distance_model=fit_task([r for r in distance_rows if fmap[r['group']]!=fold])
        distance_test=[r for r in distance_rows if fmap[r['group']]==fold]
        distance_predictions=engine.predict(distance_model['model'],np.array([r['x'] for r in distance_test],float))
        distance_oof.extend(dict(y=r['y'],predicted=int(p>=distance_model['cut'])) for r,p in zip(distance_test,distance_predictions,strict=True))
        ranking_rows=runtime_ranking_rows([c for c in cases if fmap[c['group']]!=fold],models)
        models['reference_system_sets']=models['system_sets']
        models['system_sets']=choose_rank(ranking_rows)
        models['system_sets']['training_example_source']='Automatic proposals on outer training cases plus reference positives; not evaluation results'
        print('RUNTIME RANK FIT',fold,'examples',len(ranking_rows),flush=True)
        for case in cases:
            if fmap[case['group']]==fold:records.append(dict(outer_fold=fold,**evaluate_case(case,models)))
        print('INFERRED OUTER FOLD',fold,flush=True)
    final={task:fit_task(rows) for task,rows in tasks.items()}
    final['reference_system_sets']=final['system_sets']
    runtime_rows=runtime_ranking_rows(cases,final)
    save(OUT/'runtime_rank_training_data.json',dict(rows=runtime_rows,
        feature_order=['image_count']+['mean_'+k for k in engine.ATOM_NAMES]+['max_'+k for k in engine.ATOM_NAMES]+[
            'image_radius_std','max_image_centroid_separation_psf','mean_atom_relevance_score','min_atom_relevance_score','mean_within_image_pair_score','min_within_image_pair_score'],
        target_meaning={'2':'complete reference system','1':'compatible partial explanation; not nonlens','0':'incompatible with observed grouping reference'},
        upstream_fitted_on='all development references for final model; each outer fold uses only its training references',
        source_snapshot_sha256=sha(OUT/'frozen_references.json')))
    final['system_sets']=choose_rank(runtime_rows)
    final['system_sets'].update(training_example_source='Actual training proposals plus reference positives; within-object preferences, not ABC',
        training_data_sha256=sha(OUT/'runtime_rank_training_data.json'))
    save(OUT/'models.json',dict(schema='observable_grouping_proposal_models_v1',models=final,
        learning_source_sha256=sha(Path(engine.__file__)),task_data_sha256=sha(OUT/'task_data.json'),
        training_driver_sha256=sha(Path(__file__)),
        ranking_source_sha256=sha(ROOT/'src/expert_agent/vision/grouping_ranker.py'),
        fitted_on_all_development_references=True,ABC_model=False,default_pipeline_replaced=False))
    save(OUT/'fold_models.json',fold_models);save(OUT/'oof_predictions.json',oof);save(OUT/'case_results.json',records)
    metrics={task:engine.metrics([r['y'] for r in rows],[r['predicted'] for r in rows],.5) for task,rows in oof.items()}
    truth=[r for r in records if r['A_system_truth_evaluated']];ranks=[p for r in truth for p in r['exact_system_rank']]
    summary=dict(cases=len(cases),group_count=len(fmap),supervision={k:dict(examples=len(v),positive=sum(r['y'] for r in v),negative=sum(1-r['y'] for r in v)) for k,v in tasks.items()},
        metric_scope=dict(relevance='Outer held-out observed atoms',fragments='Outer held-out observed atom pairs',
            system_pairs='REFERENCE IMAGE GROUPS supplied: member relation diagnostic, not automatic system accuracy',
            system_sets='REFERENCE IMAGE GROUPS and known accepted sets supplied: oracle diagnostic scorer, not final runtime ranker accuracy'),
        baselines=dict(all_atoms_retained=dict(retained_reference_atoms=sum(r['y'] for r in tasks['relevance']),unrelated_atoms_retained=sum(1-r['y'] for r in tasks['relevance']),wrong_sidelined=0),
            distance_only_fragment_classifier=engine.metrics([r['y'] for r in distance_oof],[r['predicted'] for r in distance_oof],.5)),
        development_grouped_cross_validation=metrics,fragment_reference_groups=sum(r['desired_images'] for r in records),
        fragment_groups_recovered_in_pool=sum(r['images_in_candidate_pool'] for r in records),
        fragment_groups_recovered_primary=sum(r['images_in_primary'] for r in records),
        candidate_image_count=sum(r['candidate_images'] for r in records),
        wrong_sidelined_atoms=sum(len(r['wrongly_sidelined']) for r in records),unrelated_atoms_recommended=sum(len(r['unrelated_recommended']) for r in records),
        wrong_primary_merge_pairs=sum(len(r['wrong_primary_merge_pairs']) for r in records),missed_primary_merge_pairs=sum(len(r['missed_primary_merge_pairs']) for r in records),
        contaminated_primary_groups=sum(len(r['contaminated_primary_groups']) for r in records),
        A_system_evaluation_cases=len(truth),A_reference_systems=len(ranks),
        automatic_exact_system_top1=sum(p==1 for p in ranks),automatic_exact_system_top3=sum(p is not None and p<=3 for p in ranks),
        automatic_A_cases_exact_top1=sum(any(p==1 for p in r['exact_system_rank']) for r in truth),
        automatic_exact_system_in_pool=sum(p is not None for p in ranks),system_candidate_count=sum(r['system_candidates'] for r in records),
        ABC_accuracy=None,paid_calls=0,reference_files_modified=False,
        limitations=['Grouped development CV is not independent visual/sky validation.',
            'Runtime rank inner selection is conditional on upstream models fitted to this outer training set; the outer test remains unseen. This is not a fully nested stacking validation.',
            'No calibrated ABC or new colour/width/path science checks.','False grouping/relevance decisions remain alternatives; full observations are preserved.'])
    save(OUT/'summary.json',summary);return summary


def report(summary):
    rows=read(OUT/'case_results.json');page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>②③首轮关系学习</title><style>body{font:17px/1.8 "Microsoft YaHei",sans-serif;max-width:1250px;margin:auto;padding:25px;background:#f5f7fb;color:#203a4f}table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px;border:1px solid #d5dfeb}details{padding:12px;background:white;margin:12px 0}pre{white-space:pre-wrap}a{color:#315ec4}</style><h1>②③首轮关系学习：实际结果</h1><p><a href="../../backend_architecture_map/index.html">回到完整流程</a></p><p>训练的是无关结构优先级、碎片合并关系和候选系统；没有输出ABC。每个天体的所有碎片/组合保持同一折，外折没有参与本折参数和界限选择。这仍是开发数据交叉检查，先前视觉开发曝光已存在。</p>']
    rows_metrics=[]
    labels=dict(relevance='保留结构与无关结构',fragments='两块是否属于同一观察结构',system_pairs='人工像组输入：系统成员关系诊断',system_sets='人工像组输入：参考组合诊断（非自动链成绩）')
    for task,m in summary['development_grouped_cross_validation'].items():
        rows_metrics.append('<tr><td>'+labels[task]+'</td>'+''.join('<td>'+html.escape(str(m[k]))+'</td>' for k in ('precision','recall','negative_recall','balanced_accuracy'))+'</tr>')
    page+=['<table><tr><th>目标</th><th>报对比例</th><th>找回比例</th><th>负例找对</th><th>两类平均找对</th></tr>'+''.join(rows_metrics)+'</table>',
        '<h2>整条候选链实际找回多少？</h2><pre>'+html.escape(json.dumps({k:v for k,v in summary.items() if k not in ('development_grouped_cross_validation','supervision')},ensure_ascii=False,indent=2))+'</pre>',
        '<p>界面“未知”按用户2026-11-02的明确解释作为无关参照；独立需细分9块保留。原记录没有改写。数据准备时使用的人工组合用于监督，不计为自动推理成绩；下列每例候选只来自外折模型及实际观测。</p><h2>每例结果与实际候选</h2>']
    for r in rows:
        page.append('<details><summary>'+html.escape(r['review_id'])+f"：完整结构入池 {r['images_in_candidate_pool']}/{r['desired_images']}；误搁置 {len(r['wrongly_sidelined'])}块；系统候选 {r['system_candidates']}套</summary><pre>"+html.escape(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details>')
    page.append('<p><a href="summary.json">完整结果</a> · <a href="models.json">可重放模型</a> · <a href="case_results.json">每例候选</a></p></html>')
    (OUT/'index.html').write_text(''.join(page),encoding='utf8')
    for source,name in [(Path(__file__),'training_driver_source.py'),(Path(engine.__file__),'learning_source.py'),(ROOT/'src/expert_agent/vision/grouping_ranker.py','ranking_source.py')]:
        (OUT/name).write_bytes(source.read_bytes())
    save(OUT/'verification.json',dict(files={p.name:sha(p) for p in (OUT/'summary.json',OUT/'models.json',OUT/'folds.json',OUT/'fold_models.json',OUT/'oof_predictions.json',OUT/'case_results.json',OUT/'index.html',OUT/'frozen_references.json',OUT/'task_data.json',OUT/'runtime_rank_training_data.json',OUT/'training_driver_source.py',OUT/'learning_source.py',OUT/'ranking_source.py')},
        model_trained=True,ABC_executed=False,paid_calls=0,original_reviews_unchanged=all(sha(ROOT/r['reference_path'])==r['reference_sha256'] for r in read(OUT/'frozen_references.json')['records'])))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Mean of empty slice');warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        frozen=freeze();cases,tasks=prepare(frozen);summary=train(cases,tasks);report(summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def infer_only(case_name):
    bundle=read(OUT/'models.json')
    if sha(Path(engine.__file__))!=bundle['learning_source_sha256']:raise ValueError('Model/runtime source mismatch')
    row=next((r for r in active_inventory()['records'] if case_name in (r['case_id'],r['review_id'])),None)
    if row is None:raise ValueError('Unknown current observation')
    context=load_context(row);masks=context['masks'];nodes={i:engine.describe_atom(m,context['arrays'],context['center'],context['psf']) for i,m in masks.items()}
    pairs={}
    for a,b in combinations(sorted(masks),2):
        geometry=pair_geometry(masks[a],masks[b],psf_fwhm=context['psf'],center_xy=context['center'],full_support=context['full'],analysis_domain=context['domain'])
        pairs[a,b]=engine.describe_pair(masks[a],masks[b],nodes[a],nodes[b],context['center'],context['psf'],geometry)
    result=engine.infer(nodes,pairs,context,bundle['models'])
    path=OUT/('replay_'+row['case_id']+'.json');save(path,dict(result=result,observation_sha256=row['observation_sha256'],models_sha256=sha(OUT/'models.json'),human_reference_loaded=False,grade_used_in_inference=False))
    print(json.dumps(dict(case=row['review_id'],path=str(path),system_candidates=len(result['system_candidates']),ABC_executed=False),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--action',choices=('train','infer'),default='train');parser.add_argument('--case');args=parser.parse_args()
    if args.action=='infer':infer_only(args.case)
    else:main()
