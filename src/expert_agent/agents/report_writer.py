from __future__ import annotations

from ..core.base_agent import BaseAgent
from ..core.state import ExpertState


class ReportWriter(BaseAgent):
    """Render the already-audited assessment without adding scientific claims."""

    def __init__(self):
        super().__init__("ReportWriter")

    def run(self, state: ExpertState) -> ExpertState:
        self.log("将已审查的专家判断写成可追溯报告")
        dossier = state.evidence_dossier
        assessment = state.expert_assessment
        audit = state.decision_audit
        if dossier is None or assessment is None or audit is None:
            raise ValueError("ReportWriter requires assessment and decision audit")
        publishable = audit.audit_passed and assessment.vote_category in {"A", "B", "C"}
        published_grade = assessment.vote_category if publishable else "unknown"
        publication_reason = (
            "provisional_q1_style_category_not_catalog_calibrated" if publishable
            else "audit_failed" if not audit.audit_passed
            else "non_lens_vote_X" if assessment.vote_category == "X"
            else "insufficient_evidence_or_unresolved_processing"
        )

        def fact_lines(items):
            return [
                f"- `{item.id}`: {item.statement} (Observation refs: {', '.join(item.observation_refs)})"
                for item in items
            ] or ["- None recorded."]

        missing_lines = [
            f"- {item.topic}: **{item.status}** - {item.reason}"
            for item in dossier.missing_information
        ] or ["- None recorded."]
        alternative_lines = [
            f"- `{item.id}`: **{item.status}** - {item.rationale}"
            for item in dossier.competing_explanations
        ]
        configuration_lines = [
            f"- `{item.id}`: **{item.status}** - {item.rationale}"
            for item in dossier.configuration_hypotheses
        ] or ["- None evaluated."]
        markdown = "\n".join(
            [
                f"# Strong-lens expert assessment: {state.object_id}",
                "",
                f"- Published grade: **{published_grade}** ({publication_reason})",
                "- 算法测量 + 固定规则；无多模态模型，无生成式补弧；尚未完成 Q1 目录校准。",
                "- 唯一正式评级来自一次证据裁决；核查用重放不是第二次投票。",
                "- Grading policy: legacy_rule_baseline（数值阈值冻结）；V2局部证据独立保存，未用max-over-K选级。",
                "",
                "## Evidence dossier",
                "",
                f"- Signal reality: **{dossier.signal_reality.status}** - {dossier.signal_reality.rationale}",
                f"- Lens specificity: **{dossier.lens_specificity.status}** - {dossier.lens_specificity.rationale}",
                "",
                "### Observed facts used",
                "",
                *fact_lines(dossier.observed_facts),
                "",
                "### Competing explanations",
                "",
                *alternative_lines,
                "",
                "### Lens-configuration hypotheses",
                "",
                *configuration_lines,
                "",
                "### Missing information",
                "",
                *missing_lines,
                "",
                "### Processing cautions / 处理风险",
                "",
                *[f"- {item.id}: {item.description}" for item in dossier.processing_cautions],
                "",
                "## Provisional expert assessment",
                "",
                f"- Vote category: **{assessment.vote_category}**",
                f"- Score status: **{assessment.score_status}**",
                "- Scientific target: Zenodo catalogue **A/B/C grade**; expert_score is auxiliary analysis only.",
                f"- Rationale: {assessment.assessment_rationale}",
                "",
                "## Independent decision audit",
                "",
                f"- Passed: **{audit.audit_passed}**",
                f"- Abstention recommended: **{audit.abstention_recommended}**",
                f"- Required corrections: {audit.required_corrections or 'none'}",
                "",
                "## Grading contract",
                "",
                "The current output is one categorical single-agent vote. The formal target is "
                "the current Zenodo catalogue A/B/C grade. Continuous expert_score prediction is "
                "not a formal objective. Any legacy score fields are compatibility diagnostics. "
                "C and insufficient-for-grading UNKNOWN remain distinct; labelled X is unavailable.",
                "",
                "Foreground selection uses the target position rather than the brightest neighbour. "
                "Curved structures have pixel-derived local morphology; comparison threshold occupancy "
                "is not a retained-flux fraction. Signed same-aperture flux checks model sensitivity, "
                "not independent observations. Missing measurements are unknown.",
            ]
        )
        candidate_evidence = state.candidate_evidence
        if candidate_evidence is not None:
            qualified = [item for item in candidate_evidence.grading_items if item.role != "excluded"]
            markdown = "\n".join([
                f"# Strong-lens expert assessment: {state.object_id}", "",
                "## 候选证据纳入情况", "",
                f"- 纳入评级的候选：{', '.join(item.candidate_id for item in qualified) or '无'}",
                f"- 构型关系：{len(candidate_evidence.configurations)} 组",
                f"- 竞争性非透镜指标：{'有' if candidate_evidence.competitive_non_lens_explanation else '无'}",
                "- model-chain 候选已经直接进入上方唯一的正式评级，不再另列基线与修订评级。", "",
                *markdown.splitlines()[2:],
            ])
        if state.require_observation().candidate_handoff_review is not None:
            from .candidate_review import render_candidate_review_cn

            markdown += "\n" + "\n".join(render_candidate_review_cn(state.require_observation()))
            markdown += "\n\n### 候选路线分组（搜索来源，不等同于评级构型）\n\n"
            markdown += "\n".join(
                f"- {item.id}: {', '.join(item.candidate_ids)}；路线只记来源，不作为独立票。"
                for item in dossier.candidate_configuration_review
            ) or "未形成可复核分组。"
        if candidate_evidence is not None:
            markdown += "\n\n### 正式评级采用的候选空间构型\n\n"
            markdown += "\n".join(
                f"- {item.id}: clear arc {item.primary_candidate_id} + companion {item.companion_candidate_id}; 方位分离 {item.azimuth_separation_deg:.1f}°，半径比 {item.radius_ratio:.2f}。"
                for item in candidate_evidence.configurations
            ) or "- 没有达到当前策略要求的 clear-arc + companion 构型。"
        if state.evidence_preparation:
            markdown += "\n\n## 确定性证据合并记录\n\n"
            markdown += "同一套最小像素/名义信号条件筛查所有来源；纳入表示可测量，不表示真实透镜。详细数值、掩膜指纹及规则参数见 summary.json 的 evidence_preparation。\n\n"
            markdown += "| 候选 | 进入本次判断 | 结构引用 | 原因 |\n|---|---|---|---|\n"
            for item in state.evidence_preparation.get("items", []):
                identifier = item["candidate_id"] if "candidate_id" in item else item["id"]
                reasons = item.get("reasons", ["按当前边界测量"])
                markdown += f"| {identifier} | {'是' if item['included'] else '否'} | {item['structure_id'] or '—'} | {'; '.join(reasons)} |\n"
            paired = [item for item in state.evidence_preparation.get("items", [])
                      if "foreground_sensitivity" in item]
            if paired:
                markdown += "\n### 同一结构在两种扣光下的净亮度\n\n"
                markdown += "| 结构 | 自动选中扣法 | 原扣法 |\n|---|---:|---:|\n"
                for item in paired:
                    value = item["foreground_sensitivity"]
                    prior = value["comparison_flux"]
                    original = f"{prior:.4g}" if prior is not None else "缺测"
                    markdown += f"| {item['structure_id']} | {value['primary_flux']:.4g} | {original} |\n"
            conditions = next((t["content"] for t in state.reasoning_trace if t["action"] == "decision_conditions"), {})
            markdown += "\n### 本次命中的裁决条件\n\n"
            markdown += "\n".join(f"- {key}: `{value}`" for key, value in conditions.items())
        if state.llm_assessment is not None:
            review = state.llm_assessment
            markdown += "\n\n## DeepSeek数值评审（实验，不替换规则等级）\n\n"
            markdown += "未发送图片、对象身份、目录答案或原规则等级；引用核查不等于物理确认。\n\n"
            if review["status"] == "completed":
                vote = review["assessment"]
                markdown += f"模型实验票：**{vote['vote_category']}**\n\n{vote['rationale']}\n\n"
                markdown += "\n".join(f"- 限制：{item}" for item in vote["limitations"])
            else:
                from ..core.llm_client import ERROR_CN
                markdown += "未完成：" + ERROR_CN.get(review.get("error"), "调用或核查失败")
        state.final_report_markdown = markdown
        state.final_decision = state.to_dict()
        state.final_decision["published_grade"] = published_grade
        state.final_decision["grading_policy"] = "legacy_rule_baseline"
        state.final_decision["official_target"] = "catalogue_grade"
        state.final_decision["expert_score_role"] = "auxiliary_analysis_only_no_formal_prediction"
        state.final_decision["legacy_rule_baseline"] = {"published_grade":published_grade,
            "audit_passed":audit.audit_passed,"expert_score":None,"role":"historical_comparison"}
        state.final_decision["publication_reason"] = publication_reason
        if state.llm_assessment is not None:
            review = state.llm_assessment
            state.final_decision["llm_grade"] = review["assessment"]["vote_category"] if review["status"] == "completed" else None
            state.final_decision["judgment_mode"] = "rules_with_numeric_experimental_review"
        state.final_decision["report_markdown"] = markdown
        self.record_reasoning(
            state,
            "report_generation",
            {"scientific_reasoning_added": False, "audit_passed": audit.audit_passed},
        )
        state.final_decision["reasoning_trace"] = state.reasoning_trace
        return state
