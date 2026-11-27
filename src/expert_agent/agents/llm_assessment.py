"""Skill-guided numeric interpretation with one finite, read-only supplement round."""
import json
from pathlib import Path
from pydantic import ValidationError

from ..core.base_agent import BaseAgent
from ..core.llm_client import DeepSeekClient, LLMServiceError
from ..core.llm_evidence import anonymous, digest, prepare_llm_evidence
from ..schemas.llm_reasoning import DialogueAnswer, HypothesisDossier, LLMVote, output_schema
from ..tools.evidence_verification import available_references, verify_evidence
from ..tools.llm_measurement_tools import MeasurementTools, load_bound_arrays

POLICY_IDS = {"P-DATA", "P-CONFIG", "P-AB", "P-ALT", "P-COLOUR", "P-SCOPE", "P-LIMIT"}
KNOWLEDGE = ("lens_geometry", "arc_morphology", "color_multiband", "intrinsic_galaxy_morphology", "artifacts_subtraction", "merger_interaction")


class NumericReview:
    def __init__(self, source, config, *, client=None, arrays=None):
        self.source, self.config = source, config
        self.document, self.evidence = prepare_llm_evidence(source)
        self.input_hash = digest(self.evidence)
        self.client = client or DeepSeekClient(config)
        self.tools = MeasurementTools(self.document, self.evidence, arrays)
        root = Path(__file__).resolve().parents[1]
        self.skills = {name: (root / "skills" / f"lens_numeric_{name}.md").read_text(encoding="utf-8") for name in ("hypotheses", "adjudication", "dialogue")}
        self.knowledge = {name: (root / "knowledge" / f"{name}.md").read_text(encoding="utf-8") for name in KNOWLEDGE}
        self.stages = []
        self.repaired = False

    def _call(self, skill, kind, extra, validator):
        payload = {"observation": self.evidence, "domain_knowledge": self.knowledge,
                   "tool_access": {"enabled": self.config.allow_supplement, "maximum_rounds": 1},
                   "configuration_member_contract": {cid: candidate["member_structure_ids"]
                                                     for cid, candidate in self.evidence["configuration_candidates"].items()},
                   "output_schema": output_schema(kind, available_references(self.evidence)), **extra}
        for attempt in range(2):
            try:
                raw, metadata = self.client.complete(self.skills[skill], payload)
            except LLMServiceError as exc:
                if exc.metadata:
                    self.stages.append({"stage": skill + ("_repair" if attempt else ""),
                                        "request_payload_sha256": digest(payload), **exc.metadata,
                                        "verification": {"passed": False, "error": str(exc), "physical_confirmation": False}})
                raise
            stage = {"stage": skill + ("_repair" if attempt else ""), "request_payload_sha256": digest(payload), **metadata}
            self.stages.append(stage)
            try:
                parsed = kind.model_validate_json(raw)
                validator(parsed)
                stage["output"] = parsed.model_dump(mode="json")
                stage["verification"] = {"passed": True, "physical_confirmation": False}
                return parsed
            except (ValidationError, ValueError, KeyError, IndexError, TypeError) as exc:
                if isinstance(exc, ValidationError):
                    issues = [{"location": list(e["loc"]), "type": e["type"]}
                              for e in exc.errors(include_input=False, include_url=False)[:12]]
                else:
                    # Validation messages are our fixed codes or data keys,
                    # never provider bodies, keys or catalogue target labels.
                    issues = [{"type": type(exc).__name__, "code": anonymous(str(exc)[:240], (self.source.object_id, self.source.input_path))}]
                stage["verification"] = {"passed": False, "error": "invalid_evidence_or_schema", "issues": issues}
                try:
                    stage["rejected_output_not_valid_evidence"] = json.loads(raw)
                except (ValueError, TypeError):
                    pass
                if self.repaired or attempt:
                    raise LLMServiceError("verification_failed") from None
                self.repaired = True
                payload = {**payload, "validation_issues": issues,
                           "repair_instruction": "修复所列格式/引用问题，按原始测量完整重做；不要改测量或猜等级。引用用observation内部JSON Pointer，不加/observation前缀，不输出observed_value。保持简洁。"}

    def _verify_dossier(self, dossier):
        actual = set(self.evidence["structures"])
        reviewed = [s.structure_id for s in dossier.structure_reviews]
        if len(reviewed) != len(set(reviewed)) or set(reviewed) != actual:
            raise ValueError("incomplete_structure_review")
        for review in dossier.structure_reviews:
            verify_evidence(review.evidence, self.evidence)
            prefix = "/structures/" + review.structure_id.replace("~", "~0").replace("/", "~1") + "/"
            if not any(c.observation_ref.startswith(prefix) for e in review.evidence for c in e.measurements):
                raise ValueError("missing_own_structure_reference")
        candidates = self.evidence["configuration_candidates"]
        for hypothesis in dossier.hypotheses:
            members = hypothesis.member_structure_ids
            if len(members) != len(set(members)) or not set(members).issubset(actual):
                raise ValueError("invented_structure")
            if not set(hypothesis.source_configuration_ids).issubset(candidates):
                raise ValueError("invented_configuration")
            for identity in hypothesis.source_configuration_ids:
                if set(candidates[identity]["member_structure_ids"]) != set(members):
                    raise ValueError("configuration_member_mismatch:" + hypothesis.id + ":" + identity)
            verify_evidence(hypothesis.supporting_evidence + hypothesis.counter_evidence, self.evidence)

    def _supplement(self, requests):
        if not self.config.allow_supplement:
            return []
        results = []
        for index, request in enumerate(requests):
            result = self.tools.execute(request)
            identity = "check_" + str(len(self.evidence["supplemental_measurements"]) + 1)
            self.evidence["supplemental_measurements"][identity] = result
            results.append({"id": identity, "request": request.model_dump(mode="json"), **result})
        if results:
            self.stages.append({"stage": "program_measurement_tools", "results": results, "api_call": False})
        return results

    def _verify_vote(self, vote, dossier):
        verify_evidence(vote.supporting_evidence, self.evidence)
        if not set(vote.policy_rule_ids).issubset(POLICY_IDS):
            raise ValueError("unknown_policy")
        hypotheses = {h.id: h for h in dossier.hypotheses}
        if not set(vote.preferred_hypothesis_ids).issubset(hypotheses):
            raise ValueError("unknown_hypothesis")
        if not self.evidence["data_quality"]["usable"] and vote.vote_category != "insufficient_data":
            raise ValueError("unusable_data")
        if vote.vote_category != "insufficient_data":
            wanted = "non_lens" if vote.vote_category == "X" else "lens"
            selected = [hypotheses[i] for i in vote.preferred_hypothesis_ids if hypotheses[i].family == wanted]
            if not selected:
                raise ValueError("hypothesis_family_conflict")
            if not any(h.supporting_evidence for h in selected):
                raise ValueError("preferred_hypothesis_has_no_support")
            if vote.vote_category == "A":
                # A new unmeasured combination cannot acquire A just by being named.
                admissible = []
                for h in selected:
                    for cid in h.source_configuration_ids:
                        candidate = self.evidence["configuration_candidates"][cid]
                        member_prefixes = ["/structures/" + sid.replace("~", "~0").replace("/", "~1") + "/" for sid in candidate["member_structure_ids"]]
                        configuration_prefix = "/configuration_candidates/" + cid.replace("~", "~0").replace("/", "~1") + "/"
                        has_local_citation = any(c.observation_ref.startswith(tuple(member_prefixes + [configuration_prefix]))
                                                 for e in vote.supporting_evidence for c in e.measurements)
                        admissible.append(has_local_citation and not any(c.get("reason") in {"reliable_same_source_colour_conflict", "signed_foreground_model_conflict"} for c in candidate["contradictions"]))
                if not admissible or not any(admissible):
                    raise ValueError("A_requires_program_configuration_without_hard_conflict")

    def review(self):
        metadata = {"input_sha256": self.input_hash, "skill_sha256": digest(self.skills), "knowledge_sha256": digest(self.knowledge),
                    "requested_model": self.config.model, "temperature": 0, "max_output_tokens": self.config.max_output_tokens,
                    "allow_supplement": self.config.allow_supplement,
                    "policy_version": "numeric_experimental_v1", "input_profile": "numeric_only_no_images_no_labels_no_rule_vote",
                    "same_model_roles_not_independent_experts": True, "stages": self.stages,
                    "official_score": None, "replaces_rule_grade": False}
        if not self.evidence["data_quality"]["usable"]:
            return {**metadata, "status": "failed", "error": "unusable_data_no_model_call", "assessment": None,
                    "api_calls": 0, "origin": "program_data_gate_not_model_vote"}
        try:
            dossier = self._call("hypotheses", HypothesisDossier, {}, self._verify_dossier)
            self._supplement(dossier.requested_checks)
            vote = self._call("adjudication", LLMVote, {"hypotheses": dossier.model_dump(mode="json")}, lambda v: self._verify_vote(v, dossier))
            return {**metadata, "status": "completed", "hypotheses": dossier.model_dump(mode="json"), "assessment": vote.model_dump(mode="json")}
        except LLMServiceError as exc:
            return {**metadata, "status": "failed", "error": str(exc), "assessment": None}

    def dialogue(self, question, history=()):
        def verify(answer):
            verify_evidence(answer.evidence, self.evidence)
            if not set(answer.highlight_structure_ids).issubset(self.evidence["structures"]):
                raise ValueError("unknown_highlight_structure")
        sanitized = anonymous(question[:3000], (self.source.object_id, self.source.input_path))
        previous = anonymous(list(history)[-8:], (self.source.object_id, self.source.input_path))
        answer = self._call("dialogue", DialogueAnswer, {"question": sanitized, "dialogue_history": previous}, verify)
        checks = self._supplement(answer.requested_checks)
        if checks:
            answer = self._call("dialogue", DialogueAnswer, {"question": sanitized, "completed_checks": checks,
                                "instruction": "补查已执行，请回答；本轮不能继续请求工具。", "dialogue_history": previous}, verify)
            if answer.requested_checks:
                raise LLMServiceError("verification_failed")
        return {"status": "completed", "input_sha256": self.input_hash, "answer": answer.model_dump(mode="json"), "stages": self.stages,
                "skill_sha256": digest(self.skills), "replaces_rule_grade": False}


class DeepSeekAssessmentAgent(BaseAgent):
    def __init__(self, config, *, client=None):
        super().__init__("DeepSeekAssessmentAgent")
        self.config, self.client = config, client

    def run(self, state):
        source = state.source_observation_document or state.require_observation()
        try:
            try:
                arrays = load_bound_arrays(source) if self.config.allow_supplement else None
            except (ValueError, OSError, KeyError):
                arrays = None
            review = NumericReview(source, self.config, client=self.client, arrays=arrays)
            state.llm_input = json.loads(json.dumps(review.evidence))
            state.llm_assessment = review.review()
        except (ValueError, OSError, KeyError, TypeError):
            state.llm_assessment = {"status": "failed", "error": "evidence_preparation_failed", "assessment": None, "replaces_rule_grade": False}
        self.record_reasoning(state, "numeric_llm_experimental", state.llm_assessment)
        return state
