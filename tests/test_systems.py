from __future__ import annotations

import asyncio

from src.mcp_claims.claims_system import ClaimRequest, build_default_orchestrator
from src.rfp_compliance.compliance_system import (
    ComplianceResult,
    DocumentChunk,
    EvidenceVerificationAgent,
    run_demo,
)
from src.rfp_compliance.graph_workflow import StatefulComplianceGraph


def test_mcp_a2a_claims_adjudication() -> None:
    orchestrator = build_default_orchestrator()

    # Valid claim approved with deductible applied
    valid = asyncio.run(
        orchestrator.process_claim(ClaimRequest("CLM-1", "POL-99201", "DOC-CLM-883", 15000.0))
    )
    assert valid["status"] == "APPROVED"
    assert valid["approved_payout"] == "$13,200.00"
    assert "claim_adjudication_CLM-1" in valid["generated_report"]

    # Expired policy rejected
    expired = asyncio.run(
        orchestrator.process_claim(ClaimRequest("CLM-2", "POL-11045", "DOC-CLM-883", 5000.0))
    )
    assert expired["status"] == "REJECTED"
    assert "EXPIRED" in expired["reason"]

    # High fraud score rejected
    fraud = asyncio.run(
        orchestrator.process_claim(ClaimRequest("CLM-3", "POL-99201", "DOC-CLM-999", 10000.0))
    )
    assert fraud["status"] == "REJECTED"
    assert "Fraud risk score" in fraud["reason"]


def test_agentic_rag_rfp_compliance_audit() -> None:
    results = run_demo()
    assert len(results) == 4
    by_id = {r.clause_id: r for r in results}
    assert by_id["RFP-REQ-001"].status == "COMPLIANT"
    assert by_id["RFP-REQ-002"].status == "COMPLIANT"
    assert by_id["RFP-REQ-003"].status == "COMPLIANT"
    assert by_id["RFP-REQ-004"].status == "NON_COMPLIANT"

    # Adversarial verifier flags unsupported COMPLIANT claims
    verifier = EvidenceVerificationAgent()
    hallucinated = ComplianceResult(
        clause_id="RFP-REQ-999",
        requirement="Zone 4 seismic bracing",
        status="COMPLIANT",
        confidence_score=0.90,
        evidence_text="",
        source_reference="N/A",
        reasoning="Claimed compliant without citation.",
    )
    checked = verifier.verify(hallucinated)
    assert checked.status == "NEEDS_REVIEW"


def test_stateful_langgraph_style_compliance_workflow() -> None:
    submittals = [
        DocumentChunk(
            chunk_id="SUB-1",
            source_file="PowerSpec.pdf",
            section="UPS Power",
            content="Galaxy VX UPS provides 99.1% efficiency and N+1 redundancy.",
            page_number=4,
        )
    ]
    graph = StatefulComplianceGraph(submittals)
    out = graph.run("Power: UPS efficiency >98.5% with N+1 redundancy.")
    assert len(out["results"]) == 1
    assert out["results"][0].status == "COMPLIANT"
    assert [s["node"] for s in out["trace_spans"]] == [
        "extract_clauses",
        "retrieve_and_evaluate",
        "adversarial_verify",
    ]
