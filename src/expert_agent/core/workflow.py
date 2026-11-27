from __future__ import annotations

from ..agents.decision_audit import DecisionAudit
from ..agents.expert_assessment_agent import ExpertAssessmentAgent
from ..agents.report_writer import ReportWriter
from .config import ReasoningConfig
from .state import ExpertState


class ExpertWorkflow:
    def __init__(self, config: ReasoningConfig | None = None, *, llm_config=None, llm_client=None):
        reasoning_config = config or ReasoningConfig()
        self.expert_assessment_agent = ExpertAssessmentAgent(reasoning_config)
        self.decision_audit = DecisionAudit(reasoning_config)
        self.agents = [
            self.expert_assessment_agent,
            self.decision_audit,
        ]
        if llm_config is not None:
            from ..agents.llm_assessment import DeepSeekAssessmentAgent
            self.agents.append(DeepSeekAssessmentAgent(llm_config, client=llm_client))
        self.agents.append(ReportWriter())

    def run(self, state: ExpertState) -> ExpertState:
        state.require_observation()
        # Construct V2 directly from source measurements, before and without
        # reading the legacy assessment, vote, trace or final decision.
        from .v2_evidence import build_v2_evidence_path
        state.v2_configuration_local_path = build_v2_evidence_path(state.require_observation(), self.expert_assessment_agent.config)
        for agent in self.agents:
            state = agent.run(state)
            if agent is self.expert_assessment_agent:
                from ..agents.configuration_local import build_configuration_local_evidence
                state.configuration_local_evidence = build_configuration_local_evidence(
                    state.require_observation(), self.expert_assessment_agent.config
                )
        return state
