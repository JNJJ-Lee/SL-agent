"""Bounded read-only scientific probes on the authoritative atom context.

No grades, human examples or hidden reference labels are loaded. The adapters
reuse existing operators; their output remains descriptive, never lens identity.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from ..vision.numeric_scene_measurements import aperture_probe
from ..vision.grouping_learning import describe_atom
from ..vision.relative_structure_boundaries import relative_boundaries
from .foreground_dependence import measure_foreground_dependence


SCIENTIFIC_CONTRACT = Path('docs/20261122_scientific_iteration/scientific_contract_v1.json')
RULE_FIELDS = ('id', 'title', 'node_ids', 'trigger', 'observables', 'tools', 'support',
               'tension', 'unknown', 'guardrail', 'numeric_boundary', 'availability')


def _load_context(bundle):
    from .evidence import load_context
    return load_context(bundle)


def _clean(value):
    if isinstance(value,dict):return {str(k):_clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_clean(v) for v in value]
    if isinstance(value,np.ndarray):return _clean(value.tolist())
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.bool_,)):return bool(value)
    if isinstance(value,(float,np.floating)):return float(value) if math.isfinite(value) else None
    return value


def definitions():
    specs=[
        ('path_sample','Sample an explicit native-pixel polyline with existing PSF aperture contrasts; not a detected arc.',
         {'points_xy':{'type':'array','minItems':2,'maxItems':16,'items':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'number'}}}}),
        ('geometry_coverage','Measure exact union geometry/coverage of declared Atom IDs without editing masks.',
         {'atom_ids':{'type':'array','minItems':1,'maxItems':64,'items':{'type':'string'}}}),
        ('robustness','Compare retained pixels under existing relative-boundary operators; no refit, no source truth.',
         {'atom_ids':{'type':'array','minItems':1,'maxItems':64,'items':{'type':'string'}}}),
        ('foreground_dependence','Compare raw, fitted foreground and residual contrasts on exactly the same atom supports and valid local control pixels, per member and union.',
         {'atom_ids':{'type':'array','minItems':1,'maxItems':64,'items':{'type':'string'}}}),
        ('knowledge_search','Retrieve source-bound scientific cards and general V2 guidance; not labelled case answers.',
         {'query':{'type':'string','minLength':1,'maxLength':400}}),
        ('scientific_node','Inspect current science capability, trigger, stop condition, real tools, gaps and associated decision rules. Use node_id=list to discover; no fixed pipeline.',
         {'node_id':{'type':'string','minLength':1,'maxLength':100}}),
    ]
    return [dict(type='function',function=dict(name=n,description=d,parameters=dict(type='object',properties={**p,'purpose':{'type':'string','minLength':1,'maxLength':1000}},required=[*p,'purpose'],additionalProperties=False))) for n,d,p in specs]


FEATURE_NAMES=('log1p_area_psf2','centroid_radius_psf','median_pixel_radius_psf','radial_p90_p10_width_psf','angular_span_deg','minor_major_axis_ratio','tangential_alignment_absolute','major_axis_extent_psf','nominal_residual_snr','mean_residual_over_rms','median_residual_over_rms','negative_residual_fraction','mean_raw_over_rms','residual_over_absolute_raw_flux','area_over_covariance_ellipse','connected_components')


class ScienceTools:
    def __init__(self,root,bundle,out,*,knowledge_config=None):
        from .knowledge import KnowledgeStore
        self.root=Path(root);self.bundle=bundle;self.out=Path(out)
        self.knowledge_store=KnowledgeStore(root,knowledge_config)

    def knowledge_binding(self):
        return dict(self.knowledge_store.binding(),adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    trace_source_sha256=hashlib.sha256(Path(__file__).with_name('knowledge_trace.py').read_bytes()).hexdigest())

    def execute(self,name,args):
        spec=next((d['function']['parameters'] for d in definitions() if d['function']['name']==name),None)
        if spec is None or not isinstance(args,dict) or set(args)!=set(spec['required']):raise ValueError('Closed known scientific tool arguments required')
        if not isinstance(args['purpose'],str) or not args['purpose'].strip() or len(args['purpose'])>1000:raise ValueError('Explicit bounded purpose required')
        if name=='knowledge_search':
            result=self._knowledge(args['query'])
        elif name=='scientific_node':
            result=self._scientific_node(args['node_id'])
        else:
            context=_load_context(self.bundle)
            if name=='path_sample':result=self._path(context,args['points_xy'])
            else:
                ids=args['atom_ids'];masks=context['masks']
                if not isinstance(ids,list) or not 1<=len(ids)<=64 or any(not isinstance(i,str) or i not in masks for i in ids) or len(set(ids))!=len(ids):raise ValueError('Distinct known Atom IDs required')
                union=np.logical_or.reduce([masks[i] for i in ids])
                if not union.any():raise ValueError('Nonempty atom support required')
                if name == 'geometry_coverage':
                    result = self._geometry(context, union)
                elif name == 'robustness':
                    result = self._robustness(context, union)
                else:
                    result = measure_foreground_dependence(context, ids, union)
                result['atom_ids']=ids
                result['union_content_sha256']=hashlib.sha256(np.ascontiguousarray(union,dtype=np.uint8).tobytes()).hexdigest()
            result.update(not_independent_evidence=True,same_source='unresolved',physical_lens_confirmed=False,mask_changed=False)
        result.update(tool=name,sample_id=self.bundle['sample_id'],parameters=args,adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),execution_status='completed')
        if name in ('path_sample','geometry_coverage','robustness','foreground_dependence'):
            result['measurement_status']=result['status']
        return self.knowledge_store.finalize(_clean(result)) if name=='knowledge_search' else _clean(result)

    @staticmethod
    def _path(context,vertices):
        try:points=np.asarray(vertices,float)
        except (ValueError,TypeError):raise ValueError('Finite native XY vertices required') from None
        a=context['arrays'];height,width=a['data'].shape;psf=float(context['psf'])
        if points.ndim!=2 or points.shape[1]!=2 or not 2<=len(points)<=16 or not np.isfinite(points).all():raise ValueError('2..16 finite XY vertices required')
        if (points[:,0]<0).any() or (points[:,0]>=width).any() or (points[:,1]<0).any() or (points[:,1]>=height).any():raise ValueError('Native path outside observation')
        if not math.isfinite(psf) or psf<=0:raise ValueError('Positive measured PSF required')
        samples=[points[0]]
        for start,end in zip(points[:-1],points[1:]):
            count=max(1,int(np.ceil(np.linalg.norm(end-start)/max(.5,.5*psf))))
            if len(samples)+count>128:raise ValueError('Path exceeds 128 actual aperture samples')
            samples.extend(start+(end-start)*i/count for i in range(1,count+1))
        rows=[]
        for xy in samples:
            x,y=np.rint(xy).astype(int)
            if not context['domain'][min(y,height-1),min(x,width-1)]:
                measurement=dict(status='unavailable',reason='outside_declared_domain',not_negative_evidence=True)
            else:
                measurement=aperture_probe(a['data'],a['rms'],a['model'],a['residual'],xy,psf,exclude_mask=context['full'])
            rows.append(dict(xy=xy.tolist(),**measurement))
        count=sum(r['status']=='measured' for r in rows)
        return dict(status='measured' if count==len(rows) else 'partial' if count else 'unavailable',samples=rows,measured_samples=count,total_samples=len(rows),
                    method='numeric_scene_measurements.aperture_probe',sampling_step_max_px=max(.5,.5*psf),psf_fwhm_px=psf,
                    units={'coordinates':'native full-image pixel centers XY; lower-left','contrasts':'input calibrated array units, absolute physical unit not newly certified','nominal_diagonal_noise':'same units as contrast'},
                    path_definition='requested piecewise-linear path, sample separation <= max(0.5 px, 0.5 PSF); shared aperture/annular-control pixels',path_is_detected_curve=False,aggregate_snr=None,
                    limitations=['Positive local contrasts do not establish a continuous arc or common source.','Noise excludes pixel covariance and foreground systematics.','Controls exclude all retained original support.'])

    @staticmethod
    def _geometry(context,union):
        yy,xx=np.nonzero(union)
        values=describe_atom(union,context['arrays'],np.asarray(context['center']),context['psf'])
        full=np.asarray(context['full'],bool);domain=np.asarray(context['domain'],bool)
        return dict(status='measured',method='grouping_learning.describe_atom plus exact support intersection',union_pixels=int(union.sum()),
                    centroid_xy=[float(xx.mean()),float(yy.mean())],bbox_xyxy=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                    covered_by_full_pixels=int((union&full).sum()),within_domain_pixels=int((union&domain).sum()),full_support_pixels=int(full.sum()),
                    descriptors=dict(zip(FEATURE_NAMES,values)),center_xy=list(context['center']),psf_fwhm_px=context['psf'],
                    units={'bbox_centroid':'native full-image pixels XY','features':'PSF-normalized where suffix psf; deg for angles; other values named explicitly'},
                    limitations=['Geometry describes a processing support, not a source boundary or number of physical images.'])

    @staticmethod
    def _robustness(context,union):
        a=context['arrays'];fractions=(.1,.2,.35)
        result=relative_boundaries(a['residual'],a['rms'],union,context['psf'],fractions)
        rows=[]
        for fraction in fractions:
            level=result['levels'][str(fraction)]
            global_body=np.asarray(level['global_body'],bool);local_body=np.asarray(level['local_body'],bool)
            rows.append(dict(relative_fraction=fraction,global_retained_pixels=int((global_body&union).sum()),local_retained_pixels=int((local_body&union).sum()),global_local_overlap_pixels=int((global_body&local_body&union).sum()),global_body_sha256=hashlib.sha256(np.ascontiguousarray(global_body,dtype=np.uint8).tobytes()).hexdigest(),local_body_sha256=hashlib.sha256(np.ascontiguousarray(local_body,dtype=np.uint8).tobytes()).hexdigest()))
        return dict(status='measured',method='relative_structure_boundaries.relative_boundaries',comparisons=rows,source_truth_established=False,
                    alternative_foreground_status='unavailable_not_attached_by_this_tool',psf_fwhm_px=context['psf'],
                    units={'relative_fraction':'dimensionless','retained_pixels':'pixels'},limitations=['Existing relative-boundary settings are processing sensitivity checks, not scientific cutoffs.','No mask editing or foreground refitting performed.','This does not run the PSF-forward predictive model-comparison node.'])

    def _knowledge(self,query):
        # Retain existing D/V2 guidance, but the selected corpus owns SCI retrieval.
        if self.knowledge_store.error:
            return self.knowledge_store.search(query,{})
        try:
            inherited=self._legacy_knowledge(query)
        except (OSError,ValueError,KeyError,TypeError,IndexError):
            result=self.knowledge_store.search(query,{})
            result.update(status='unavailable',reason='legacy_guidance_unavailable',
                          cards=[],sections=[],sources=[])
            return result
        return self.knowledge_store.search(query,inherited)

    def _legacy_knowledge(self,query):
        if not isinstance(query,str) or not query.strip() or len(query)>400:raise ValueError('Bounded nonempty knowledge query required')
        source=self.root/'src/expert_agent/models/scientific_foundation_v1.json'
        if not source.is_file():return dict(status='unavailable',reason='scientific_card_source_missing',custom_questions_allowed=True,not_negative_evidence=True)
        foundation=json.loads(source.read_text(encoding='utf8'))
        terms=[t.lower() for t in re.findall(r'[A-Za-z][A-Za-z0-9_-]*|[\u4e00-\u9fff]{1,6}',query)]
        scored=[]
        for key,card in foundation['rules'].items():
            text=json.dumps(card,ensure_ascii=False).lower()
            score=sum((12 if term==key.lower() else 1)*text.count(term) for term in terms)
            if score:scored.append((score,key,card))
        selected=sorted(scored,key=lambda r:(-r[0],r[1]))[:5]
        cards=[dict(knowledge_id=key,title=c['title'],statement=c['statement'],applicability=c['applicability'],forbidden_inferences=c['forbidden_inferences'],unknown_policy=c['unknown_policy'],source_ids=c['source_ids'],numeric_policy=c['numeric_policy']) for _,key,c in selected]
        # General guidance only: never retrieve sample-labelled human outcomes into analysis.
        library=self.root/'docs/20261122_v2_assets/LensAgent V2 科学知识与问题库 V1_CN.md'
        sections=[]
        if library.is_file():
            text=library.read_text(encoding='utf8')
            for heading in ('### F2.','## G.'):
                match=re.search(re.escape(heading)+r'.*?(?=\n#{1,3} |\Z)',text,re.S)
                if match:
                    safe=re.sub(r'C\d{3}|F\d{2}', '[case omitted]',match.group(0))[:2200]
                    sections.append(dict(section=heading,text=safe))
        entries=self._library_entries(library,terms,query)
        contract, contract_hash = self._contract()
        rule_ids = set(re.findall(r'\bD(?:0[1-9]|1[0-5])\b', query.upper()))
        decision_rules = [{key: card[key] for key in RULE_FIELDS}
                          for card in contract.get('rules', []) if card['id'] in rule_ids][:5]
        grade_scope = {key: contract['grading'][key] for key in ('official_visual_semantics', 'technical_unresolved')} if contract and 'D15' in rule_ids else None
        return dict(status='retrieved',cards=cards,entries=entries,general_guidance=sections,custom_questions_allowed=True,
                    decision_rules=decision_rules,decision_contract_version=contract.get('version'),decision_contract_sha256=contract_hash,
                    public_grading_semantics=grade_scope,
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(library.read_bytes()).hexdigest() if library.is_file() else None,
                    source_status='Existing project semantic cards, not a calibrated classifier; source labels do not mean each paper was re-read.',
                    capability_scope='V2 knowledge/question text is historical design guidance. Runtime tool schemas are authoritative; unavailable historical capabilities are not silently executable.',
                    execution_policy='Old SCI-QUERY mask/refit prohibitions are historical branch limits, not scientific laws. This experimental toolset remains read-only; unsupported geometry requests must be recorded, never fabricated.')

    @staticmethod
    def _library_entries(path,terms,query):
        if not path.is_file():return []
        text=path.read_text(encoding='utf8');scored=[]
        # Only general scientific/observational cards in B and question rows in E.
        # D/H and labelled walkthroughs are deliberately outside the retrieval corpus.
        part=text.split('## B.',1)[1].split('## C.',1)[0]
        for match in re.finditer(r'(?m)^### ([SO]\d{2}) ([^\n]+)\n(.*?)(?=^### |\Z)',part,re.S|re.M):
            ident='knowledge:'+match[1]
            lines=[line for line in match[3].splitlines() if not line.startswith('- 来源/案例/状态')]
            body=match[2]+'\n'+'\n'.join(lines)
            body=re.sub(r'C\d{3}|F\d{2}','[case omitted]',body)
            score=1000 if ident.lower() in query.lower() else sum(body.lower().count(term) for term in terms)
            links=re.findall(r'\[[^\]]+\]\((https?://[^)]+)\)',match[3])
            if score:scored.append((score,ident,dict(entry_id=ident,text=body[:1500],source_section='B',source_links=links,source_status='V2 design entry; project examples removed; paper sources not newly revalidated by retrieval')))
        part=text.split('## E.',1)[1].split('## F.',1)[0]
        rows={}
        for line in part.splitlines():
            m=re.match(r'\|(question:[A-Z]\d{2})(?:\s[^|]*)?\|',line)
            if m:rows.setdefault(m[1],[]).append(line)
        for ident,lines in rows.items():
            body='\n'.join(lines)
            body=re.sub(r'C\d{3}|F\d{2}','[case omitted]',body)
            score=1000 if ident.lower() in query.lower() else sum(body.lower().count(term) for term in terms)
            if score:scored.append((score,ident,dict(entry_id=ident,text=body[:1500],source_section='E')))
        return [entry for _,_,entry in sorted(scored,key=lambda row:(-row[0],row[1]))[:3]]

    def _contract(self):
        if not self.knowledge_store.is_current():
            return {},None
        path = self.root / SCIENTIFIC_CONTRACT
        if not path.is_file():
            return {}, None
        content = path.read_bytes()
        return json.loads(content), hashlib.sha256(content).hexdigest()

    def _scientific_node(self,node_id):
        if not isinstance(node_id,str) or not node_id.strip() or len(node_id)>100:raise ValueError('Bounded node identifier required')
        if not self.knowledge_store.is_current():
            return dict(status='unavailable',reason='knowledge_context_unavailable_or_changed',not_negative_evidence=True)
        contract, contract_hash = self._contract()
        if not contract:
            return dict(status='unavailable', reason='scientific_contract_missing', not_negative_evidence=True)
        nodes = [dict(node_id=row['id'], name=row['title'], trigger_and_question=row['trigger'],
                      program_design=row['outputs'], llm_role_and_updates=row['acceptance'],
                      available_tools=row['tools'], missing_capabilities=[row['missing']],
                      rule_ids=row['rule_ids']) for row in contract['nodes']]
        chosen=nodes if node_id=='list' else [node for node in nodes if node_id in (node['node_id'],node['name'])]
        if not chosen:raise ValueError('Unknown scientific node ID or exact name')
        return dict(status='retrieved', nodes=chosen, must_run_all=False, contract_version=contract['version'],
                    source_section='nodes', source_sha256=contract_hash,
                    limitations=['Select the tool that addresses the current question. Retrieving a capability does not execute any measurement.'])

