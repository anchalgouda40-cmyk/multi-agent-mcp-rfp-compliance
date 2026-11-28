from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, TypedDict

from src.rfp_compliance.compliance_system import (
    ClauseExtractionAgent,
    ComplianceClause,
    ComplianceEvaluationAgent,
    ComplianceResult,
    DocumentChunk,
    DocumentRetrievalAgent,
    EvidenceVerificationAgent,
)


class ComplianceGraphState(TypedDict, total=False):
    rfp_text: str
    clauses: List[ComplianceClause]
    results: List[ComplianceResult]
    needs_retry: bool
    retry_count: int
    trace_spans: List[Dict[str, Any]]


@dataclass
class TraceSpan:
    node: str
    duration_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class StatefulComplianceGraph:
    """Stateful multi-agent compliance graph compatible with LangGraph StateGraph semantics.

    Uses `langgraph.graph.StateGraph` when installed (with LangSmith tracing when
    `LANGCHAIN_TRACING_V2=true`), and falls back to an identical deterministic state machine
    for zero-dependency local execution and unit testing.
    """

    def __init__(self, submittals: List[DocumentChunk], max_retries: int = 1) -> None:
        self.extractor = ClauseExtractionAgent()
        self.retriever = DocumentRetrievalAgent(corpus=submittals)
        self.evaluator = ComplianceEvaluationAgent()
        self.verifier = EvidenceVerificationAgent()
        self.max_retries = max_retries
        self.langsmith_enabled = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"

    def _node_extract(self, state: ComplianceGraphState) -> ComplianceGraphState:
        t0 = time.perf_counter()
        clauses = self.extractor.extract_clauses(state["rfp_text"])
        spans = list(state.get("trace_spans") or [])
        spans.append({"node": "extract_clauses", "duration_ms": round((time.perf_counter() - t0) * 1000, 2), "clauses": len(clauses)})
        return {**state, "clauses": clauses, "trace_spans": spans}

    def _node_evaluate(self, state: ComplianceGraphState) -> ComplianceGraphState:
        t0 = time.perf_counter()
        retry = int(state.get("retry_count", 0))
        min_overlap = 2 if retry == 0 else 1
        results: List[ComplianceResult] = []
        for clause in state.get("clauses", []):
            evidence = self.retriever.retrieve(clause.requirement_text, top_k=3, min_overlap=min_overlap)
            results.append(self.evaluator.evaluate(clause, evidence))
        spans = list(state.get("trace_spans") or [])
        spans.append({"node": "retrieve_and_evaluate", "duration_ms": round((time.perf_counter() - t0) * 1000, 2), "attempt": retry + 1})
        return {**state, "results": results, "trace_spans": spans}

    def _node_verify(self, state: ComplianceGraphState) -> ComplianceGraphState:
        t0 = time.perf_counter()
        verified = [self.verifier.verify(r) for r in state.get("results", [])]
        retry_count = int(state.get("retry_count", 0))
        has_review = any(r.status == "NEEDS_REVIEW" for r in verified)
        needs_retry = has_review and retry_count < self.max_retries
        spans = list(state.get("trace_spans") or [])
        spans.append({"node": "adversarial_verify", "duration_ms": round((time.perf_counter() - t0) * 1000, 2), "needs_retry": needs_retry})
        return {
            **state,
            "results": verified,
            "needs_retry": needs_retry,
            "retry_count": retry_count + (1 if needs_retry else 0),
            "trace_spans": spans,
        }

    def run(self, rfp_text: str) -> ComplianceGraphState:
        initial: ComplianceGraphState = {
            "rfp_text": rfp_text,
            "clauses": [],
            "results": [],
            "needs_retry": False,
            "retry_count": 0,
            "trace_spans": [],
        }

        try:
            from langgraph.graph import END, StateGraph

            builder = StateGraph(ComplianceGraphState)
            builder.add_node("extract", self._node_extract)
            builder.add_node("evaluate", self._node_evaluate)
            builder.add_node("verify", self._node_verify)
            builder.set_entry_point("extract")
            builder.add_edge("extract", "evaluate")
            builder.add_edge("evaluate", "verify")
            builder.add_conditional_edges(
                "verify",
                lambda s: "evaluate" if s.get("needs_retry") else END,
            )
            compiled = builder.compile()
            return compiled.invoke(initial)
        except ImportError:
            state = self._node_extract(initial)
            while True:
                state = self._node_evaluate(state)
                state = self._node_verify(state)
                if not state.get("needs_retry"):
                    break
            return state
