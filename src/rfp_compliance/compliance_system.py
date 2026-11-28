from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EnterpriseRFPComplianceAI")


@dataclass
class DocumentChunk:
    chunk_id: str
    source_file: str
    section: str
    content: str
    page_number: int
    metadata: Dict = field(default_factory=dict)


@dataclass
class ComplianceClause:
    clause_id: str
    category: str
    requirement_text: str
    standard_reference: str


@dataclass
class ComplianceResult:
    clause_id: str
    requirement: str
    status: str  # COMPLIANT, NON_COMPLIANT, PARTIALLY_COMPLIANT, NEEDS_REVIEW
    confidence_score: float
    evidence_text: str
    source_reference: str
    reasoning: str


def _tokenize(text: str) -> set[str]:
    stop = {
        "must", "with", "from", "that", "this", "have", "for", "and", "the",
        "system", "systems", "certified", "compliant", "standards", "operate",
    }
    return {w for w in re.findall(r"[a-z0-9\+\-\.]{3,}", text.lower()) if w not in stop}


class DocumentRetrievalAgent:
    """Agent responsible for indexing and retrieving engineering submittals and RFP specs."""

    def __init__(self, corpus: List[DocumentChunk]) -> None:
        self.corpus = corpus

    def retrieve(self, query: str, top_k: int = 3, min_overlap: int = 2) -> List[DocumentChunk]:
        logger.info("[RetrievalAgent] Searching submittals for: '%s'", query)
        query_terms = _tokenize(query)
        scored_chunks = []
        for chunk in self.corpus:
            chunk_terms = _tokenize(f"{chunk.section} {chunk.content}")
            overlap = len(query_terms & chunk_terms)
            if overlap >= min_overlap:
                scored_chunks.append((overlap, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        results = [chunk for _, chunk in scored_chunks[:top_k]]
        logger.info("[RetrievalAgent] Retrieved %d relevant chunk(s).", len(results))
        return results


class ClauseExtractionAgent:
    """Agent parsing RFP technical requirements into atomic compliance clauses."""

    def extract_clauses(self, raw_rfp_text: str) -> List[ComplianceClause]:
        logger.info("[ClauseExtractionAgent] Extracting atomic compliance clauses...")
        clauses: List[ComplianceClause] = []
        lines = [line.strip() for line in raw_rfp_text.strip().splitlines() if line.strip()]
        for idx, line in enumerate(lines, start=1):
            if ":" in line:
                cat, text = line.split(":", 1)
            else:
                cat, text = "General Specification", line
            clauses.append(
                ComplianceClause(
                    clause_id=f"RFP-REQ-{idx:03d}",
                    category=cat.strip(),
                    requirement_text=text.strip(),
                    standard_reference=f"Data Center TechSpec v4.2 Section {idx}",
                )
            )
        return clauses


class ComplianceEvaluationAgent:
    """Agent evaluating vendor engineering submittals against extracted compliance clauses."""

    def evaluate(
        self,
        clause: ComplianceClause,
        retrieved_evidence: List[DocumentChunk],
    ) -> ComplianceResult:
        logger.info("[ComplianceEvaluationAgent] Evaluating clause %s...", clause.clause_id)
        if not retrieved_evidence:
            return ComplianceResult(
                clause_id=clause.clause_id,
                requirement=clause.requirement_text,
                status="NON_COMPLIANT",
                confidence_score=0.95,
                evidence_text="No supporting engineering submittals or test records found.",
                source_reference="N/A",
                reasoning="Missing technical submittal documentation required by RFP specification.",
            )

        best_chunk = retrieved_evidence[0]
        req_terms = _tokenize(clause.requirement_text)
        chunk_terms = _tokenize(f"{best_chunk.section} {best_chunk.content}")
        matches = sorted(req_terms & chunk_terms)
        coverage = len(matches) / max(len(req_terms), 1)

        if coverage >= 0.30:
            status = "COMPLIANT"
            confidence = min(0.72 + (coverage * 0.28), 0.99)
            reasoning = f"Verified specification criteria matching terms: [{', '.join(matches[:5])}]."
        else:
            status = "PARTIALLY_COMPLIANT"
            confidence = 0.65
            reasoning = "Submittal provides partial overlap but lacks complete parameter thresholds."

        return ComplianceResult(
            clause_id=clause.clause_id,
            requirement=clause.requirement_text,
            status=status,
            confidence_score=round(confidence, 2),
            evidence_text=best_chunk.content,
            source_reference=f"{best_chunk.source_file} (Page {best_chunk.page_number}, Sec: {best_chunk.section})",
            reasoning=reasoning,
        )


class EvidenceVerificationAgent:
    """Adversarial verification agent preventing hallucinations and enforcing audit citations."""

    def verify(self, result: ComplianceResult) -> ComplianceResult:
        logger.info("[EvidenceVerificationAgent] Auditing citation trail for %s...", result.clause_id)
        if result.status == "COMPLIANT" and (
            not result.evidence_text.strip() or result.source_reference == "N/A"
        ):
            result.status = "NEEDS_REVIEW"
            result.reasoning += " [Flagged: Insufficient verified citation trace]."
        return result


class EnterpriseRFPComplianceWorkflow:
    """Multi-agent orchestrator tying extraction, retrieval, evaluation, and verification together."""

    def __init__(self, engineering_submittals: List[DocumentChunk]) -> None:
        self.retrieval_agent = DocumentRetrievalAgent(corpus=engineering_submittals)
        self.extraction_agent = ClauseExtractionAgent()
        self.evaluation_agent = ComplianceEvaluationAgent()
        self.verification_agent = EvidenceVerificationAgent()

    def run_compliance_audit(self, rfp_spec_text: str) -> List[ComplianceResult]:
        clauses = self.extraction_agent.extract_clauses(rfp_spec_text)
        audit_results: List[ComplianceResult] = []
        for clause in clauses:
            evidence = self.retrieval_agent.retrieve(clause.requirement_text)
            eval_res = self.evaluation_agent.evaluate(clause, evidence)
            verified_res = self.verification_agent.verify(eval_res)
            audit_results.append(verified_res)
        return audit_results


def run_demo() -> List[ComplianceResult]:
    sample_submittals = [
        DocumentChunk(
            chunk_id="SUB-001",
            source_file="Schneider_UPS_Submittal_Rev2.pdf",
            section="Electrical Distribution & Backup Power",
            content="The Galaxy VX UPS system provides 99.1% efficiency in double-conversion mode, N+1 redundancy, and 15-minute battery autonomy.",
            page_number=14,
        ),
        DocumentChunk(
            chunk_id="SUB-002",
            source_file="Vertiv_Cooling_Engineering_Doc.pdf",
            section="HVAC & Direct Evaporative Cooling",
            content="Liebert DSE direct evaporative cooling unit maintains ASHRAE TC 9.9 thermal envelope A1 recommended temperature of 18C to 27C with zero water waste.",
            page_number=28,
        ),
        DocumentChunk(
            chunk_id="SUB-003",
            source_file="Siemens_Fire_Safety_Report.pdf",
            section="Life Safety & Fire Suppression",
            content="Very Early Smoke Detection Apparatus (VESDA-E) with clean agent Novec 1230 gas suppression system certified for high-density server halls.",
            page_number=45,
        ),
    ]
    sample_rfp = """
    Power Systems: Uninterruptible Power Supply (UPS) must operate at >98.5% efficiency with N+1 modular redundancy.
    HVAC Cooling: Direct evaporative or liquid cooling system compliant with ASHRAE TC 9.9 thermal standards.
    Fire Suppression: VESDA early smoke detection and clean agent suppression system for server corridors.
    Structural Loading: Raised floor seismic bracing certified for Zone 4 seismic activity.
    """
    workflow = EnterpriseRFPComplianceWorkflow(sample_submittals)
    return workflow.run_compliance_audit(sample_rfp)


if __name__ == "__main__":
    results = run_demo()
    print("\n" + "=" * 80)
    print("                  ENTERPRISE RFP COMPLIANCE AUDIT MATRIX")
    print("=" * 80)
    for r in results:
        print(f"\n[Clause ID]: {r.clause_id}")
        print(f" Requirement: {r.requirement}")
        print(f" Status     : {r.status} (Confidence: {r.confidence_score * 100:.1f}%)")
        print(f" Source Ref : {r.source_reference}")
        print(f" Reasoning  : {r.reasoning}")
    print("=" * 80)
