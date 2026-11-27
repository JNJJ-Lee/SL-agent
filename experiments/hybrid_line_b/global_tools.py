"""B-only registration, comparison and honest closeout of whole-system hypotheses."""
from copy import deepcopy
from .global_consensus import discover,assess,compare,stitch_scope
from .pipeline.tools import TEXT,IDS
from expert_agent.autonomous_visual.tools import spec,ToolRegistry


def review_closeout(candidates,selected,reviews,system_members):
    ids={r['system_id'] for r in candidates}
    checked={};invalid=[]
    for row in reviews:
        h=row.get('system_id')
        if (h not in ids or h in checked or row.get('disposition') not in ('retained','rejected','deferred')
                or row.get('basis') not in ('observation_conflict','foreground_alternative','other_configuration','uncertain_only')
                or not str(row.get('reason','')).strip()):
            invalid.append(row);continue
        if (row['disposition']=='retained')!=(h in selected):
            invalid.append(row);continue
        checked[h]=row
    missing=sorted(ids-set(checked))
    weak=[h for h,r in checked.items() if r['disposition']=='rejected' and (r['basis']=='uncertain_only' or not r.get('evidence'))]
    return dict(status='comparison_pending' if missing or invalid else ('uncertainty_used_as_rejection' if weak else 'explicitly_compared'),
        selected_ids=list(selected),reviews=list(checked.values()),missing=missing,invalid=invalid,weak_rejections=weak,
        selection_preserved=True,physical_verification=False,
        omitted_members={h:{k:sorted(set(next(c['members'] for c in candidates if c['system_id']==h))-
            set(system_members.get(k,[]))) for k in selected} for h in ids})


def brief(row):
    return {k:row[k] for k in ('system_id','family','members','outside_members','angular_coverage_deg','max_angular_gap_deg','origin') if k in row}


class GlobalTools:
    """Mixin: use current version only; old sealed runs are never updated."""
    def global_candidates(self):
        if getattr(self,'global_version',None)!=self.s.version:
            discovery=discover({k:self.s.masks[k] for k in self.s.active},self.s.center,self._psf())
            rows=[self._register_global(row,'program_global_geometry') for row in discovery['candidates']]
            self.global_rows=rows;self.global_discovery=discovery;self.global_comparisons={}
            self.global_evidence=self.s.evidence('global_candidates',dict(candidates=[brief(r) for r in self.global_rows],
                meaning='Program geometry proposals, not probabilities; no masks excluded or merged.'))
            self.global_version=self.s.version
        return self.global_rows

    def _register_global(self,row,origin):
        e=self.ensure_engine();iids=[e._register_image([s],'global_default_singleton')['image_id'] for s in row['members']]
        result=e.systems(iids,generate=False,width=1);self._register_relations()
        row={**row,'system_id':result['requested_candidate']['system_id'],'origin':origin,'version':self.s.version}
        # Different morphology families can refer to exactly the same H.
        return row

    def definitions(self,node):
        ds=super().definitions(node)
        if node in ('system','review'):
            ds.extend([spec('propose_global_system','LLM指定全部S成员提出整体H，各S先分别成像，不自动拼接；程序用同样的整体测量检验。',
                {'structures':IDS,'family':{'type':'string','enum':['arc_band','distributed_quad','other_configuration']},'reason':TEXT}),
                spec('compare_systems','比较2至4个H的整体构型和增减成员；比较结果需下一次packet消费后才可引用。',
                {'systems':{'type':'array','items':TEXT,'minItems':2,'maxItems':4,'uniqueItems':True},'reason':TEXT})])
        if node=='system':
            for d in ds:
                if d['function']['name']!='end_node':continue
                p=d['function']['parameters'];p['properties']['hypothesis_reviews']={'type':'array','maxItems':12,'items':{
                    'type':'object','additionalProperties':False,'properties':{
                        'system_id':TEXT,'disposition':{'type':'string','enum':['retained','rejected','deferred']},
                        'basis':{'type':'string','enum':['observation_conflict','foreground_alternative','other_configuration','uncertain_only']},
                        'reason':TEXT,'evidence':{'type':'array','items':TEXT,'maxItems':6}},
                    'required':['system_id','disposition','basis','reason','evidence']}}
                p['required']=list(dict.fromkeys(p['required']+['hypothesis_reviews']))
        return ds

    def prompt(self,node):
        return super().prompt(node)+'''\n整体构型：global_system_candidates是程序主动提出的竞争H，不是正确答案或概率。先比较整体，再判断成员；off-band仅不属于这条形态带，不证明污染。几何带不是临界曲线。不得把圆周两侧的结构仅因围绕前景就拼成同一I；可保持单像并纳入同一个H。紧致反像无需呈长弧，弱信号意味着测量不确定，不等于观测冲突。
可用propose_global_system自主补提缺失成员方案，用compare_systems比较完整H和删减H。系统end_node用hypothesis_reviews逐个处置程序整体H：retained/rejected/deferred及理由和已消费E。拒绝需要具体冲突或更有支持的竞争解释；uncertain_only适合暂缓，不能冒充排除证据。允许不选唯一答案，不为凑成员强行保留。程序保留合法选择，同时单列未完成的整体比较。'''

    def packet(self,node):
        if node in ('system','review') and getattr(self,'bundle',None) is not None:self.global_candidates()
        p=super().packet(node)
        rows=getattr(self,'global_rows',[]) if getattr(self,'global_version',None)==self.s.version else []
        if rows:
            summaries=[brief(r) for r in rows]
            p['text']['global_system_candidates']=summaries
            ids={r['system_id'] for r in rows}
            p['text']['systems']=[dict(id=h,images=self.s.relations['systems'][h],
                origins=sorted({r['origin'] for r in rows if r['system_id']==h})) for h in sorted(ids)]+[r for r in p['text'].get('systems',[]) if r['id'] not in ids]
            p['text']['global_comparison_requirements']='Compare each unique global H once; family overlap is not independent evidence. Geometry thresholds are uncalibrated. Reject/defer explicitly without discarding other valid selections.'
            eid=self.global_evidence
            p['evidence_ids']=list(dict.fromkeys(p['evidence_ids']+[eid]));self.offered_evidence=p['evidence_ids']
            p['text']['available_evidence_now']=p['evidence_ids'];p['text']['global_candidates_evidence']=eid
        return p

    def execute(self,node,name,args):
        if name in ('propose_global_system','compare_systems'):
            definition=next((d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name),None)
            if definition is None:raise ValueError('Global tool unavailable at this node')
            ToolRegistry._validate(args,definition)
        if name=='propose_global_system':
            self.global_candidates()
            row=assess({k:self.s.masks[k] for k in self.s.active},self.s.center,self._psf(),args['structures'],args['family'])
            if len({r['system_id'] for r in self.global_rows})>=12:raise ValueError('Global comparison budget12 systems reached; compare existing hypotheses')
            row=self._register_global(row,'llm_global_membership')
            if not any(r['system_id']==row['system_id'] and r['family']==row['family'] and r['origin']==row['origin'] for r in self.global_rows):self.global_rows.append(row)
            result=self.return_evidence('global_membership',row)
            result['result']={**brief(row),'details':'read_evidence('+result['evidence']+', memberships)'}
            return result
        if name=='compare_systems':
            self.global_candidates();ids=args['systems']
            if not 2<=len(ids)<=4 or len(set(ids))!=len(ids):raise ValueError('Need2..4 distinct systems')
            details=[]
            for h in ids:
                if h not in self.s.relations['systems']:raise ValueError('Unknown current system')
                members=sorted({s for i in self.s.relations['systems'][h] for s in self.s.relations['images'][i]})
                base=next((r for r in self.global_rows if r['system_id']==h),None)
                details.append(dict(system_id=h,**assess({k:self.s.masks[k] for k in self.s.active},self.s.center,self._psf(),members,base['family'] if base else 'arc_band')))
            result=self.return_evidence('global_comparison',dict(comparisons=[compare(details[0],r) for r in details[1:]],image_partition={h:self.s.relations['systems'][h] for h in ids}))
            self.global_comparisons[result['evidence']]={frozenset((ids[0],h)) for h in ids[1:]};return result
        if node=='system' and name=='end_node':
            submitted=deepcopy(args);canonical=deepcopy(args);reviews=canonical.setdefault('hypothesis_reviews',[])
            rows=getattr(self,'global_rows',[]) if getattr(self,'global_version',None)==self.s.version else []
            unique={r['system_id']:r for r in rows}
            # References must have been consumed by THIS role at THIS mask version.
            valid=[];unseen=[];malformed=[]
            schema=next(d['function']['parameters']['properties']['hypothesis_reviews']['items'] for d in self.definitions(node) if d['function']['name']=='end_node')
            if not isinstance(reviews,list):malformed.append(reviews);reviews=[]
            if len(reviews)>12:malformed.extend(reviews[12:]);reviews=reviews[:12]
            for row in reviews:
                try:ToolRegistry._validate(row,schema)
                except ValueError:malformed.append(row);continue
                if all(e in self.s.receipts and self.s.receipts[e]['version']==self.s.version and node in self.s.receipts[e].get('consumed_by',[]) for e in row.get('evidence',[])):
                    valid.append(row)
                else:unseen.append(row)
            canonical['hypothesis_reviews']=valid
            members={h:[s for i in ii for s in self.s.relations['images'][i]] for h,ii in self.s.relations['systems'].items()}
            audit=review_closeout(list(unique.values()),args.get('ids',[]),valid,members)
            selected=set(args.get('ids',[]));paired=set()
            for row in valid:
                h=row.get('system_id')
                if h in selected:continue
                for eid in row.get('evidence',[]):
                    compared=getattr(self,'global_comparisons',{}).get(eid,set())
                    if any(h in pair and (not selected or (pair-{h})&selected) for pair in compared):paired.add(h)
            audit['missing_pairwise_comparison']=sorted(set(unique)-selected-paired)
            if audit['missing_pairwise_comparison']:audit['status']='comparison_pending'
            audit['unseen_evidence_reviews']=unseen
            audit['malformed_reviews']=malformed
            if unseen or malformed:audit['status']='comparison_pending'
            result=super().execute(node,name,canonical)
            d=self.s.nodes[node]['decision'];d['global_comparison']=audit;d['global_submitted_arguments']=submitted
            self.closed[node]=deepcopy(d);self.s.save();return {**result,'decision':d}
        result=super().execute(node,name,args)
        if node=='stitch' and name=='stitch' and result.get('status')=='returned':
            diagnostic=stitch_scope({k:self.s.masks[k] for k in self.s.active},self.s.center,self._psf(),args['structures'])
            self.s.receipts[result['evidence']]['value']['same_image_scope']=diagnostic
            result['result']['same_image_scope']=diagnostic;self.s.save()
        return result
