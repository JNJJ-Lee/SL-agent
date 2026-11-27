"""Read-only protocol replay. Never turns an old rejected answer into a live success."""
from copy import deepcopy
import json
from pathlib import Path
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.runtime import public, sha
from expert_agent.autonomous_visual.evidence_refs import reference_pointer
from expert_agent.autonomous_visual.hypotheses import pointer_value, validate_assessments, project_history
from .catalog import catalog, project, digest


def run(lane):
    lane=Path(lane).resolve()
    source=Path(json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'))['source_root'])
    audit_path=lane/'docs/knowledge_base/M2_0_reference_audit_20261125/逐提交与逐链接核验.json'
    audits=json.loads(audit_path.read_text(encoding='utf8'))
    reports=[]; originals={}
    for audit in audits:
        path=source/audit['source'];originals[str(path)]=sha(path)
        state=json.loads(path.read_text(encoding='utf8'))
        event=next(e for e in state['events'] if e['round']==audit['round'])
        if audit['stage']=='save':
            call=next(t['call'] for t in event['tools'] if t['call']['function']['name']=='save_hypotheses')
            rows=json.loads(call['function']['arguments'])['hypotheses']
        else:
            rows=json.loads(event['decision']['content'])['interpretations']
        earlier=[e for e in state['events'] if e['round']<audit['round']]
        receipts={t['evidence_id']:{**t,'returned_to_model':True} for e in earlier for t in e['tools']}
        initial={x['image_type']:x for x in state['initial_images']}
        history=project_history(earlier)
        def check(value):
            try:
                validate_assessments(value,receipts,initial,history,final=audit['stage']!='save')
                return None
            except (ValueError,TypeError,KeyError) as exc:return str(exc)
        original_error=check(deepcopy(rows))
        new=deepcopy(rows); links=[]; blocked=[]
        for item in audit['links']:
            ri,li=item['hypothesis_index'],item['link_index']
            link=rows[ri]['assessment']['links'][li];eid=link['evidence_id']
            if eid in initial:
                entries=catalog(eid,initial[eid])[:1];paths=['']
            elif eid in receipts:
                result=public(receipts[eid]['result']); entries=catalog(eid,result)
                paths=[]
                try:paths=[reference_pointer(result,link['pointer'])]
                except ValueError:pass
                # Only explicitly audited aliases/relative paths are considered;
                # no prose-based interpretation and no changing receipt ownership.
                options=list(item.get('each_explicit_alias_path_check',[]))
                if item.get('receipt_prefix_matches_evidence_id'):
                    options.append(item.get('explicit_result_relative_path_check',{}))
                for option in options:
                    for key in ('resolved_path','requested_top_level_field_exists','pointer'):
                        if option.get(key):
                            try:paths.append(reference_pointer(result,option[key]))
                            except ValueError:pass
                paths=list(dict.fromkeys(paths))
                if len(paths)>1 and len({digest(pointer_value(result,p)) for p in paths})>1:
                    paths=[]
            else:
                entries=[];paths=[]
            matches=[x for x in entries if x['pointer'] in paths]
            if not matches:
                blocked.append(dict(hypothesis=ri,link=li,evidence_id=eid,pointer=link['pointer']))
                continue
            selected=matches[0]
            new[ri]['assessment']['links'][li]=dict(handle=selected['handle'],role=link['role'],claim=link['claim'])
            links.append(dict(hypothesis=ri,link=li,old_pointer=link['pointer'],program_pointer=selected['pointer']))
        projected_error=None
        if not blocked:
            projected_error=check(project(new,receipts,initial))
        reports.append(dict(case=audit['case'],arm=audit['arm'],repeat=audit['repeat'],stage=audit['stage'],round=audit['round'],
            original_error=original_error,projected_error=projected_error,unresolved_links=blocked,
            mapped_links=links,reference_projection_passed=not blocked and projected_error is None,
            historical_prediction_accepted=False,scientific_correctness_verified=False,
            remaining_original_member_error=audit.get('member_error'),remaining_original_decision_error=audit.get('decision_error'),
            remaining_original_decision_issues=audit.get('decision_issues')))
    unchanged=all(sha(p)==h for p,h in originals.items())
    result=dict(submissions=len(reports),original_reference_rejections=sum(r['original_error'] is not None for r in reports),
        reference_projection_passed=sum(r['reference_projection_passed'] for r in reports),
        mapped_links=sum(len(r['mapped_links']) for r in reports),unresolved_links=sum(len(r['unresolved_links']) for r in reports),
        original_files_unchanged=unchanged,source_hashes=originals,audit_sha256=sha(audit_path),api_calls=0,
        limitation='Protocol-only local replay; original images/claims never sent to a model. Not cold-start success, scientific acceptance or whole terminal validation.',reports=reports)
    atomic_json(lane/'outputs/hybrid_line_b/m2_reference_replay.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('reports','source_hashes')},ensure_ascii=False))


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
