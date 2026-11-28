# Multi-Agent Insurance Claims & Enterprise RFP Compliance Systems (MCP, A2A & Agentic RAG)

Two production-structured multi-agent AI systems built with Python, **Model Context Protocol (MCP)**, **Agent-to-Agent (A2A)** orchestration, and **Agentic RAG** with adversarial evidence verification.

```mermaid
flowchart LR
    subgraph Claims["1. Claims Adjudication (MCP + A2A)"]
        ORCH[ClaimsOrchestratorAgent] --> POL[PolicyValidationAgent]
        ORCH --> FRD[FraudAndAssessmentAgent]
        POL --> MCP[(MCP Tool Server)]
        FRD --> MCP
        ORCH --> MCP
        MCP --> DB[Policy Lookup]
        MCP --> S3[Evidence Store]
        MCP --> PDF[Audit Report Generator]
    end

    subgraph RFP["2. Enterprise RFP Compliance (Agentic RAG)"]
        EXT[ClauseExtractionAgent] --> RET[DocumentRetrievalAgent]
        RET --> EVAL[ComplianceEvaluationAgent]
        EVAL --> VER[EvidenceVerificationAgent]
    end
```

## Systems Included

### 1. Asynchronous Insurance Claims Adjudication (`src/mcp_claims/claims_system.py`)
- **Model Context Protocol (MCP) Tool Server**: Isolates tool execution (`postgres_policy_lookup`, `s3_fetch_document`, `generate_pdf_report`) behind a standardized async JSON-RPC-style tool registry.
- **PolicyValidationAgent**: Validates active policy status, covered perils, and maximum coverage thresholds.
- **FraudAndAssessmentAgent**: Fetches evidence reports via MCP, enforces fraud risk thresholds, checks peril coverage, and computes deductible-adjusted payouts.
- **ClaimsOrchestratorAgent**: Coordinates A2A handoffs and triggers audit report generation upon approval.

### 2. Enterprise RFP Compliance Verifier (`src/rfp_compliance/compliance_system.py`)
- **ClauseExtractionAgent**: Parses unstructured RFP specifications into atomic, auditable compliance requirements.
- **DocumentRetrievalAgent**: Performs ranked retrieval over indexed technical engineering submittals.
- **ComplianceEvaluationAgent**: Computes compliance status (`COMPLIANT`, `PARTIALLY_COMPLIANT`, `NON_COMPLIANT`) and confidence scores with source citations.
- **EvidenceVerificationAgent**: Adversarial verification pass that flags unsupported claims (`NEEDS_REVIEW`) to prevent LLM hallucinations and enforce audit trails.

## Live Execution Screenshots

### 1. MCP + A2A Asynchronous Insurance Claims Adjudication
![MCP + A2A Claims Live Run](screenshots/mcp_claims_live.png)

### 2. Enterprise RFP Compliance AI (Agentic RAG + LangGraph) & Pytest Suite
![RFP Compliance Audit & Tests](screenshots/rfp_compliance_live.png)

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run MCP + A2A Insurance Claims demo
python3 -m src.mcp_claims.claims_system

# Run Agentic RAG RFP Compliance audit demo
python3 -m src.rfp_compliance.compliance_system

# Run unit tests
pytest -v
```

## Project Structure

```text
multi-agent-mcp-rfp-compliance/
├── src/
│   ├── mcp_claims/
│   │   ├── __init__.py
│   │   └── claims_system.py
│   └── rfp_compliance/
│       ├── __init__.py
│       └── compliance_system.py
├── tests/
│   └── test_systems.py
├── Dockerfile
├── requirements.txt
└── README.md
```
