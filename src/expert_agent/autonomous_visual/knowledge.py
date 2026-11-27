"""Version-bound, whole-chapter retrieval. Scores route text; they never grade lenses."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from ..core.scientific_foundation import validate_foundation

BASE = 'src/expert_agent/models/scientific_foundation_v1.json'
REVIEWED = 'docs/knowledge_base/M1_3/scientific_foundation_v1.1.0-rc.1.json'
MANIFEST = 'docs/knowledge_base/M1_3/资产清单与校验_v1.1.0-rc.1.json'
COMMON = ('docs/20261122_v2_assets/LensAgent V2 科学知识与问题库 V1_CN.md',
          'docs/20261122_scientific_iteration/scientific_contract_v1.json',
          'docs/knowledge_base/M1_3/科学知识关联与检索主题_v1.1.0-rc.1.json')
CARD_FIELDS = ('title', 'statement', 'applicability', 'forbidden_inferences',
               'unknown_policy', 'source_ids', 'numeric_policy')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode('utf8')).hexdigest()


@dataclass(frozen=True)
class KnowledgeConfig:
    profile: str = 'legacy'
    max_response_chars: int = 32000
    max_sections: int = 2

    def __post_init__(self):
        if self.profile not in ('legacy', 'reviewed'):
            raise ValueError('Unknown knowledge profile')
        if type(self.max_response_chars) is not int or not 4000 <= self.max_response_chars <= 64000:
            raise ValueError('Invalid knowledge response budget')
        if type(self.max_sections) is not int or not 1 <= self.max_sections <= 2:
            raise ValueError('Invalid whole-section count')


def terms(query):
    query = unicodedata.normalize('NFKC', query).lower()
    result = set(re.findall(r'[a-z][a-z0-9_-]*', query))
    for run in re.findall(r'[\u4e00-\u9fff]+', query):
        result.update(run[i:i+2] for i in range(len(run)-1))
        if len(run) == 1:
            result.add(run)
    return result


def rank(query, title, statement, body):
    # Query coverage, not repeated boilerplate counts; no astronomical cutoff.
    tokens = terms(query)
    texts = [str(v).lower() for v in (title, statement, body)]
    return sum(sum(weight for weight, text in zip((3, 2, 1), texts) if token in text)
               for token in tokens)


class KnowledgeStore:
    def __init__(self, root, config=None):
        self.root = Path(root)
        self.config = config or KnowledgeConfig()
        self.relative = BASE if self.config.profile == 'legacy' else REVIEWED
        paths = list(dict.fromkeys((BASE, self.relative, *COMMON,
                     *((MANIFEST,) if self.config.profile == 'reviewed' else ()))))
        self._dependencies = {p: self._sha(p) for p in paths}
        self.error = None
        try:
            data = json.loads((self.root/self.relative).read_text(encoding='utf8'))
            validate_foundation(data)
            common_text=(self.root/COMMON[0]).read_text(encoding='utf8')
            if not all(marker in common_text for marker in ('## B.','## C.','## E.','## F.')):
                raise ValueError('Malformed V2 common guidance')
            contract=json.loads((self.root/COMMON[1]).read_text(encoding='utf8'))
            navigation=json.loads((self.root/COMMON[2]).read_text(encoding='utf8'))
            if (navigation.get('asset_version')!='1.1.0-rc.1' or not isinstance(navigation.get('topics'),list)
                    or len(navigation['topics'])!=8
                    or not all(isinstance(t,dict) and all(k in t for k in ('topic_id','title','section_ids','expected_any_sci_ids')) for t in navigation['topics'])):
                raise ValueError('Unsupported knowledge navigation index')
            self.topics=navigation['topics']
            if not (isinstance(contract,dict) and isinstance(contract.get('version'),str)
                    and isinstance(contract.get('nodes'),list) and isinstance(contract.get('rules'),list)
                    and isinstance(contract.get('grading'),dict)):
                raise ValueError('Malformed common scientific contract')
            node_fields={'id','title','trigger','tools','outputs','missing','acceptance','rule_ids'}
            rule_fields={'id','title','node_ids','trigger','observables','tools','support',
                         'tension','unknown','guardrail','numeric_boundary','availability'}
            if (contract['version']!='lensagent_v2_scientific_contract_20261122_v1'
                    or len(contract['nodes'])!=8 or len(contract['rules'])!=15
                    or not all(isinstance(n,dict) and node_fields<=set(n) for n in contract['nodes'])
                    or not all(isinstance(r,dict) and rule_fields<=set(r) for r in contract['rules'])
                    or {n['id'] for n in contract['nodes']}!={f'N{i:02}' for i in range(1,9)}
                    or {r['id'] for r in contract['rules']}!={f'D{i:02}' for i in range(1,16)}
                    or not {'official_visual_semantics','technical_unresolved'}<=set(contract['grading'])):
                raise ValueError('Unsupported or incomplete common scientific contract')
            if self.config.profile == 'reviewed':
                if data['release_metadata']['asset_version'] != '1.1.0-rc.1':
                    raise ValueError('Unsupported reviewed asset version')
                manifest = json.loads((self.root/MANIFEST).read_text(encoding='utf8'))
                if manifest['files'][Path(REVIEWED).name] != self._dependencies[self.relative]:
                    raise ValueError('Reviewed asset does not match release manifest')
                if data['release_metadata']['base_sha256'] != self._dependencies[BASE]:
                    raise ValueError('Reviewed base and current foundation differ')
            self.data = data
            self.sections = [s for c in data['rules'].values() for s in c.get('reviewed_sections', [])]
            self.sources = {s['source_id']: s for s in data.get('reviewed_source_catalog', [])}
            for s in self.sections:
                if not set(s['content']['source_ids']) <= set(self.sources):
                    raise ValueError('Section source unresolved')
            self.version = data.get('release_metadata', {}).get('asset_version', data['version'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.error = type(exc).__name__ + ': ' + str(exc)[:200]
            self.data, self.sections, self.sources, self.version = {}, [], {}, None
            self.topics=[]

    def _sha(self, relative):
        p = self.root/relative
        try:
            return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        except OSError:
            return None

    def is_current(self):
        return self.error is None and all(self._sha(p)==h for p,h in self._dependencies.items())

    def binding(self):
        return dict(config=asdict(self.config), asset_version=self.version,
                    asset_sha256=self._dependencies[self.relative], dependencies=self._dependencies,
                    retriever_version='whole_chapters_topic_navigation_v2', available=self.error is None,
                    retriever_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def search(self, query, inherited):
        if not isinstance(query, str) or not query.strip() or len(query) > 400:
            raise ValueError('Bounded nonempty knowledge query required')
        result = deepcopy(inherited)
        result.update(cards=[], sections=[], sources=[], knowledge_asset=dict(
            profile=self.config.profile, **self.binding()), not_negative_evidence=True,
            knowledge_is_observation=False,
            parameter_execution_policy=dict(active_empirical_values={},
                paper_algorithm_values='historical_algorithm_only_not_project_cuts'),
            authority_policy=dict(official_grading='Existing D15/Q1 contract; unchanged',
                reviewed_sections='Reviewed supplements to their owner SCI, within stated conditions',
                V2='Historical general guidance; not a current tool permission or physical truth',
                conflicts='Retain source/version/scope; never average correlated evidence',
                case_answers='Excluded from knowledge retrieval'))
        result['source_sha256'] = self._dependencies[self.relative]
        deferred = []
        result['budget'] = dict(limit_chars=self.config.max_response_chars,
            max_sections=self.config.max_sections, deferred_section_ids=deferred,
            omitted_components=[], content_truncated=False, returned_chars=0, returned_utf8_bytes=0)
        if not self.is_current():
            for key in ('general_guidance','entries','decision_rules'):
                result[key]=[]
            result['public_grading_semantics']=None
            result.update(status='unavailable', reason='knowledge_asset_unavailable_or_changed')
            return self._finish(result)
        explicit = re.findall(r'SCI-[A-Z]+(?:-[A-Z]+)*(?:#[a-z0-9-]+)?', query, re.I)
        anchors = {x.lower() for x in explicit if '#' in x}
        owners = {x.upper() for x in explicit if '#' not in x}
        by_anchor = {s['section_id'].lower(): s for s in self.sections}
        if anchors and not anchors <= set(by_anchor):
            result.update(status='not_found', reason='section_not_in_selected_corpus')
            return self._finish(result)
        # Curated topic titles route both profiles identically. They are neither
        # observations nor new scientific rules, and never expose case answers.
        routed=[]
        for topic in self.topics:
            title_terms=terms(topic['title']);matched=terms(query)&title_terms
            if len(matched)>=2:routed.append((len(matched)/len(title_terms),topic['topic_id'],topic,matched))
        chosen=max(routed,key=lambda t:(t[0],t[1])) if routed and not explicit else None
        topic=chosen[2] if chosen else {}
        result['navigation']=dict(topic_id=topic.get('topic_id'),matched_title_terms=sorted(chosen[3]) if chosen else [],
            source_sha256=self._dependencies[COMMON[2]],meaning='routing_only_not_scientific_evidence')
        cards = []
        for key, c in self.data['rules'].items():
            score = 10000 if key in owners else rank(query, c['title'], c['statement'], encoded(c))
            if key in topic.get('expected_any_sci_ids',[]):score+=1000
            if score > 0:
                cards.append((score, key, dict(knowledge_id=key, **{k: c[k] for k in CARD_FIELDS})))
        if not anchors:
            result['cards'] = [c for _, _, c in sorted(cards, key=lambda r: (-r[0], r[1]))[:5]]
        ranked = []
        for s in self.sections:
            c = s['content']
            score = (10000 if s['section_id'].lower() in anchors or s['owner_sci_id'] in owners
                     else rank(query, c['title']+' '+c['english_name'], c['statement'],
                               encoded(c['detailed_scientific_principle'])))
            if s['section_id'] in topic.get('section_ids',[]):score+=1000
            if score > 0 and (not anchors or s['section_id'].lower() in anchors):
                ranked.append((score, s['section_id'], s))
        # Fit whole legacy components first. They are never cut in the middle.
        self._fit_common(result)
        for _, ident, section in sorted(ranked, key=lambda x: (-x[0], x[1])):
            proposed = deepcopy(result)
            proposed['sections'].append(section)
            ids = {sid for row in proposed['sections'] for sid in row['content']['source_ids']}
            proposed['sources'] = [self.sources[sid] for sid in sorted(ids)]
            if len(proposed['sections']) <= self.config.max_sections and len(encoded(proposed)) < self.config.max_response_chars-800:
                result['sections'], result['sources'] = proposed['sections'], proposed['sources']
            else:
                deferred.append(ident)
        result['status'] = ('retrieved' if result['sections'] or result['cards'] or result.get('entries') or result.get('decision_rules') else 'not_found')
        if deferred:
            result['status'] = 'partial' if result['sections'] else 'budget_limited'
        if result['status'] == 'not_found':
            result['reason'] = 'no_lexical_or_identifier_match'
        return self._finish(result)

    def _fit_common(self, result, margin=800):
        for field in ('general_guidance', 'entries', 'cards', 'decision_rules'):
            while len(encoded(result)) > self.config.max_response_chars-margin and result.get(field):
                result[field].pop()
                result['budget']['omitted_components'].append(field)

    def finalize(self, result):
        """Enforce the budget again after the actual tool adapter added its envelope."""
        self._fit_common(result, margin=100)
        if len(encoded(result)) > self.config.max_response_chars-100 and result.get('public_grading_semantics'):
            result['public_grading_semantics']=None
            result['budget']['omitted_components'].append('public_grading_semantics')
        while len(encoded(result)) > self.config.max_response_chars-100 and result['sections']:
            section=result['sections'].pop()
            result['budget']['deferred_section_ids'].append(section['section_id'])
            ids={sid for s in result['sections'] for sid in s['content']['source_ids']}
            result['sources']=[self.sources[sid] for sid in sorted(ids)]
        for field in ('navigation','authority_policy','source_status','capability_scope','execution_policy'):
            if len(encoded(result)) > self.config.max_response_chars-100 and field in result:
                result.pop(field)
                result['budget']['omitted_components'].append(field)
        if result['budget']['deferred_section_ids'] and result['status'] not in ('unavailable','not_found'):
            result['status']='partial' if result['sections'] else 'budget_limited'
        return self._finish(result)

    def _finish(self, result):
        for _ in range(5):
            text = encoded(result)
            result['budget'].update(returned_chars=len(text), returned_utf8_bytes=len(text.encode('utf8')))
        if len(encoded(result)) > self.config.max_response_chars:
            raise ValueError('Knowledge metadata exceeds declared response budget')
        return result
