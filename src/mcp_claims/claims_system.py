from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("InsuranceClaimsA2A")


class MCPServer:
    """Async Model Context Protocol (MCP) tool server exposing isolated tools via JSON-RPC style execution."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.tools: Dict[str, Callable[..., Any]] = {}

    def register_tool(self, name: str, func: Callable[..., Any]) -> None:
        self.tools[name] = func
        logger.info("[%s] Registered MCP Tool: '%s'", self.name, name)

    def list_tools(self) -> list[str]:
        return sorted(self.tools.keys())

    async def execute_tool(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        if tool_name not in self.tools:
            return {"status": "error", "error": f"Tool '{tool_name}' not found on {self.name}"}
        try:
            logger.info("[%s] Executing MCP Tool '%s' with args %s", self.name, tool_name, kwargs)
            res = await self.tools[tool_name](**kwargs)
            return {"status": "success", "data": res}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}


POLICY_DB: Dict[str, Dict[str, Any]] = {
    "POL-99201": {
        "holder": "Acme Logistics Inc.",
        "type": "Commercial Fleet & Cargo",
        "max_coverage": 50000.0,
        "deductible": 1000.0,
        "status": "ACTIVE",
        "covered_perils": ["collision", "theft", "weather_damage"],
    },
    "POL-11045": {
        "holder": "Apex Retail",
        "type": "Property & Casualty",
        "max_coverage": 25000.0,
        "deductible": 500.0,
        "status": "EXPIRED",
        "covered_perils": ["fire", "water"],
    },
}

S3_DOCS: Dict[str, Dict[str, Any]] = {
    "DOC-CLM-883": {
        "doc_type": "Police & Damage Assessment Report",
        "incident_cause": "collision",
        "repair_estimate": 14200.0,
        "parties_involved": 2,
        "fraud_risk_score": 0.08,
    },
    "DOC-CLM-999": {
        "doc_type": "Suspect Damage Claim",
        "incident_cause": "collision",
        "repair_estimate": 22000.0,
        "parties_involved": 1,
        "fraud_risk_score": 0.78,
    },
}


async def mcp_s3_fetch_document(doc_id: str) -> Dict[str, Any]:
    await asyncio.sleep(0.01)
    doc = S3_DOCS.get(doc_id)
    if not doc:
        raise ValueError(f"Document {doc_id} not found in S3 bucket.")
    return {"doc_id": doc_id, **doc}


async def mcp_postgres_policy_lookup(policy_number: str) -> Dict[str, Any]:
    await asyncio.sleep(0.01)
    policy = POLICY_DB.get(policy_number)
    if not policy:
        raise ValueError(f"Policy {policy_number} not found in Policy Database.")
    return {"policy_number": policy_number, **policy}


async def mcp_generate_pdf_report(
    claim_id: str,
    summary: Dict[str, Any],
    output_dir: Optional[str] = None,
) -> str:
    await asyncio.sleep(0.01)
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report_file = out / f"claim_adjudication_{claim_id}.json"
        report_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return str(report_file)
    report_path = f"/reports/claim_adjudication_{claim_id}.pdf"
    logger.info("[MCP PDF Generator] Compiled audit report to %s", report_path)
    return report_path


@dataclass
class ClaimRequest:
    claim_id: str
    policy_number: str
    document_id: str
    amount_claimed: float


class PolicyValidationAgent:
    """A2A Subagent: Validates policy coverage and eligibility using the Postgres MCP tool."""

    def __init__(self, mcp_server: MCPServer) -> None:
        self.mcp = mcp_server

    async def validate_policy(self, policy_number: str, amount_claimed: float) -> Dict[str, Any]:
        logger.info("[PolicyValidationAgent] Querying policy DB via MCP for %s", policy_number)
        res = await self.mcp.execute_tool("postgres_policy_lookup", policy_number=policy_number)
        if res["status"] != "success":
            return {"valid": False, "reason": res["error"]}

        policy = res["data"]
        if policy["status"] != "ACTIVE":
            return {"valid": False, "reason": f"Policy {policy_number} is {policy['status']}."}

        if amount_claimed > policy["max_coverage"]:
            return {
                "valid": False,
                "reason": f"Claimed amount ${amount_claimed} exceeds coverage limit ${policy['max_coverage']}.",
            }

        return {"valid": True, "policy": policy}


class FraudAndAssessmentAgent:
    """A2A Subagent: Retrieves claim evidence via MCP and evaluates peril coverage & fraud risk."""

    def __init__(self, mcp_server: MCPServer, fraud_threshold: float = 0.40) -> None:
        self.mcp = mcp_server
        self.fraud_threshold = fraud_threshold

    async def assess_claim(
        self,
        doc_id: str,
        policy: Dict[str, Any],
        amount_claimed: float,
    ) -> Dict[str, Any]:
        logger.info("[FraudAndAssessmentAgent] Fetching claim evidence via MCP for %s", doc_id)
        doc_res = await self.mcp.execute_tool("s3_fetch_document", doc_id=doc_id)
        if doc_res["status"] != "success":
            return {"approved": False, "reason": doc_res["error"]}

        doc = doc_res["data"]
        if doc["incident_cause"] not in policy["covered_perils"]:
            return {
                "approved": False,
                "reason": f"Cause '{doc['incident_cause']}' not covered under policy.",
            }

        if doc["fraud_risk_score"] > self.fraud_threshold:
            return {
                "approved": False,
                "reason": f"Fraud risk score {doc['fraud_risk_score']} exceeded threshold {self.fraud_threshold:.2f}.",
            }

        approved_amount = max(0.0, min(amount_claimed, doc["repair_estimate"]) - policy["deductible"])
        return {
            "approved": True,
            "approved_amount": approved_amount,
            "fraud_risk_score": doc["fraud_risk_score"],
            "assessment_details": doc,
        }


class ClaimsOrchestratorAgent:
    """Lead A2A Orchestrator coordinating specialized subagents and MCP tool invocations."""

    def __init__(
        self,
        policy_agent: PolicyValidationAgent,
        assessment_agent: FraudAndAssessmentAgent,
        mcp_server: MCPServer,
    ) -> None:
        self.policy_agent = policy_agent
        self.assessment_agent = assessment_agent
        self.mcp = mcp_server

    async def process_claim(self, claim: ClaimRequest) -> Dict[str, Any]:
        logger.info(">>> [ClaimsOrchestrator] Adjudicating Claim: %s <<<", claim.claim_id)

        val_result = await self.policy_agent.validate_policy(claim.policy_number, claim.amount_claimed)
        if not val_result["valid"]:
            return {
                "claim_id": claim.claim_id,
                "status": "REJECTED",
                "reason": val_result["reason"],
            }

        assessment = await self.assessment_agent.assess_claim(
            claim.document_id,
            val_result["policy"],
            claim.amount_claimed,
        )
        if not assessment["approved"]:
            return {
                "claim_id": claim.claim_id,
                "status": "REJECTED",
                "reason": assessment["reason"],
            }

        summary = {
            "claim_id": claim.claim_id,
            "policy_holder": val_result["policy"]["holder"],
            "approved_amount": assessment["approved_amount"],
            "fraud_risk": assessment["fraud_risk_score"],
        }
        report_res = await self.mcp.execute_tool(
            "generate_pdf_report", claim_id=claim.claim_id, summary=summary
        )

        return {
            "claim_id": claim.claim_id,
            "status": "APPROVED",
            "holder": val_result["policy"]["holder"],
            "approved_payout": f"${assessment['approved_amount']:,.2f}",
            "deductible_applied": f"${val_result['policy']['deductible']:,.2f}",
            "generated_report": report_res.get("data"),
        }


def build_default_orchestrator() -> ClaimsOrchestratorAgent:
    mcp = MCPServer(name="EnterpriseToolServer")
    mcp.register_tool("postgres_policy_lookup", mcp_postgres_policy_lookup)
    mcp.register_tool("s3_fetch_document", mcp_s3_fetch_document)
    mcp.register_tool("generate_pdf_report", mcp_generate_pdf_report)
    return ClaimsOrchestratorAgent(
        policy_agent=PolicyValidationAgent(mcp),
        assessment_agent=FraudAndAssessmentAgent(mcp),
        mcp_server=mcp,
    )


async def main() -> None:
    orchestrator = build_default_orchestrator()
    claims = [
        ClaimRequest("CLM-2026-001", "POL-99201", "DOC-CLM-883", 15000.0),
        ClaimRequest("CLM-2026-002", "POL-11045", "DOC-CLM-883", 5000.0),
        ClaimRequest("CLM-2026-003", "POL-99201", "DOC-CLM-999", 10000.0),
    ]
    for claim in claims:
        result = await orchestrator.process_claim(claim)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
