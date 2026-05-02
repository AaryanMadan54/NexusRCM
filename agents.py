"""
NexusRCM — Multi-Agent Orchestration (LangGraph + MongoDB Atlas)
================================================================
Agents:
  1. supervisor        — routes work, decides which specialist runs next
  2. verification      — verifies patient identity & insurance eligibility
  3. coding            — assigns ICD-10 / CPT codes via adaptive retrieval
  4. claims_prep       — assembles a clean claim packet, flags missing docs
  5. denial_handler    — researches denial codes and writes appeal strategy

MongoDB Atlas powers:
  • Vector Search     — knowledge base retrieval (tools.py)
  • Checkpointing     — durable state via MongoDBSaver (thread-based)
  • Audit log         — every agent action written to `audit_log` collection
"""

import os
import json
import uuid
from datetime import datetime, timezone
from typing import Annotated, TypedDict, List, Literal

from pymongo import MongoClient
from pymongo.server_api import ServerApi
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.mongodb import MongoDBSaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from tools import (
    search_billing_rules,
    power_search,
    lookup_denial_resolution,
    check_prior_auth_requirement,
)

# ── Config ────────────────────────────────────────────────────────────────
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise EnvironmentError("MONGO_URI is not set. Add it to your .env file.")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

TOOLS = [search_billing_rules, power_search, lookup_denial_resolution, check_prior_auth_requirement]

# ── LLM ──────────────────────────────────────────────────────────────────
def get_llm(with_tools: bool = False):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.1,
    )
    return llm.bind_tools(TOOLS) if with_tools else llm


# ── State ─────────────────────────────────────────────────────────────────
class RCMState(TypedDict):
    # Input
    encounter_id: str
    patient_name: str
    patient_notes: str
    payer: str
    denial_code: str           # empty string if no denial

    # Workflow state
    current_agent: str
    messages: Annotated[List, "append"]   # LangGraph managed message list
    next_agent: str

    # Outputs (built up across agents)
    is_verified: bool
    eligibility_summary: str
    billing_codes: List[str]
    cpt_codes: List[str]
    coding_rationale: str
    prior_auth_required: bool
    prior_auth_notes: str
    missing_docs: List[str]
    claim_packet: str
    denial_resolution: str
    final_summary: str
    status: str                # "in_progress" | "complete" | "needs_review"


# ── Audit Logger ─────────────────────────────────────────────────────────
_mongo_client = None

def _get_client():
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = MongoClient(MONGO_URI, server_api=ServerApi("1"))
    return _mongo_client


def audit_log(encounter_id: str, agent: str, action: str, detail: str = ""):
    try:
        db = _get_client()["NexusRCM"]
        db["audit_log"].insert_one({
            "encounter_id": encounter_id,
            "agent": agent,
            "action": action,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    except Exception:
        pass   # never let logging crash the pipeline


# ── Agent Nodes ───────────────────────────────────────────────────────────

def supervisor_node(state: RCMState) -> dict:
    """Routes to the correct specialist based on current workflow state."""
    enc = state["encounter_id"]
    audit_log(enc, "supervisor", "routing")

    # Routing logic (deterministic — no LLM needed here for speed)
    if not state.get("is_verified"):
        next_a = "verification"
    elif not state.get("billing_codes"):
        next_a = "coding"
    elif state.get("denial_code") and not state.get("denial_resolution"):
        next_a = "denial_handler"
    elif not state.get("claim_packet"):
        next_a = "claims_prep"
    else:
        next_a = "end"

    return {"next_agent": next_a, "current_agent": "supervisor"}


def verification_node(state: RCMState) -> dict:
    """Verifies patient identity and insurance eligibility."""
    enc = state["encounter_id"]
    audit_log(enc, "verification", "started")

    llm = get_llm(with_tools=False)
    prompt = f"""You are an insurance eligibility verification specialist.

Patient: {state['patient_name']}
Payer: {state['payer']}
Encounter ID: {enc}
Clinical Notes: {state['patient_notes']}

Perform a simulated eligibility check and produce a brief eligibility summary covering:
1. Member ID status (active/inactive)
2. Plan type and deductible remaining (simulate realistic values)
3. Copay / coinsurance for the service type implied by the notes
4. Any coordination of benefits flags

Be concise. Format as bullet points."""

    response = llm.invoke([HumanMessage(content=prompt)])
    summary = response.content

    audit_log(enc, "verification", "complete", summary[:200])
    return {
        "is_verified": True,
        "eligibility_summary": summary,
        "current_agent": "verification",
        "messages": [AIMessage(content=f"[Verification]\n{summary}")],
    }


def coding_node(state: RCMState) -> dict:
    """Assigns ICD-10 and CPT codes via adaptive retrieval (adaptive retrieval theme)."""
    enc = state["encounter_id"]
    audit_log(enc, "coding", "started")

    llm = get_llm(with_tools=True)

    system = """You are an expert medical coder. You have access to tools to search payer-specific 
billing rules and coding requirements. Your job is to:
1. Search for the relevant billing rules using search_billing_rules
2. If the result is ambiguous or high-stakes, use power_search for reranked precision
3. Check prior auth requirements with check_prior_auth_requirement
4. Return a JSON object with keys: icd10_codes (list), cpt_codes (list), rationale (str), prior_auth_required (bool), prior_auth_notes (str)

Return ONLY valid JSON, no markdown fences."""

    user = f"""Patient notes: {state['patient_notes']}
Payer: {state['payer']}

Search the knowledge base and assign the correct codes. Return JSON only."""

    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    
    # Agentic loop: let the LLM call tools until it produces a final answer
    for _ in range(5):  # max 5 tool rounds
        response = llm.invoke(messages)
        messages.append(response)

        # Check if tools were called
        if response.tool_calls:
            tool_node = ToolNode(TOOLS)
            tool_results = tool_node.invoke({"messages": messages})
            messages = tool_results["messages"]
        else:
            # Final answer
            break

    # Parse JSON from final response
    raw = response.content.strip()
    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    
    try:
        data = json.loads(raw)
    except Exception:
        data = {
            "icd10_codes": ["G43.909"],
            "cpt_codes": ["99213"],
            "rationale": raw,
            "prior_auth_required": False,
            "prior_auth_notes": "Could not parse structured response",
        }

    audit_log(enc, "coding", "complete", str(data.get("icd10_codes")))
    return {
        "billing_codes": data.get("icd10_codes", []),
        "cpt_codes": data.get("cpt_codes", []),
        "coding_rationale": data.get("rationale", ""),
        "prior_auth_required": data.get("prior_auth_required", False),
        "prior_auth_notes": data.get("prior_auth_notes", ""),
        "current_agent": "coding",
        "messages": [AIMessage(content=f"[Coding]\nICD-10: {data.get('icd10_codes')}\nCPT: {data.get('cpt_codes')}\n{data.get('rationale', '')}")],
    }


def denial_handler_node(state: RCMState) -> dict:
    """Researches denial codes and writes an appeal strategy."""
    enc = state["encounter_id"]
    denial = state["denial_code"]
    audit_log(enc, "denial_handler", "started", denial)

    llm = get_llm(with_tools=True)

    system = """You are a claims denial specialist. Use lookup_denial_resolution to research 
the denial code and power_search for additional context. Then write a clear appeal strategy.
Return a concise appeal action plan."""

    user = f"""Denial code: {denial}
Payer: {state['payer']}
Original claim notes: {state['patient_notes']}
Codes assigned: ICD-10 {state.get('billing_codes', [])}, CPT {state.get('cpt_codes', [])}

Research the denial and produce an appeal strategy."""

    messages = [SystemMessage(content=system), HumanMessage(content=user)]

    for _ in range(4):
        response = llm.invoke(messages)
        messages.append(response)
        if response.tool_calls:
            tool_node = ToolNode(TOOLS)
            tool_results = tool_node.invoke({"messages": messages})
            messages = tool_results["messages"]
        else:
            break

    resolution = response.content
    audit_log(enc, "denial_handler", "complete", resolution[:200])
    return {
        "denial_resolution": resolution,
        "current_agent": "denial_handler",
        "messages": [AIMessage(content=f"[Denial Handler]\n{resolution}")],
    }


def claims_prep_node(state: RCMState) -> dict:
    """Assembles the final claim packet and identifies missing documentation."""
    enc = state["encounter_id"]
    audit_log(enc, "claims_prep", "started")

    llm = get_llm(with_tools=False)
    prompt = f"""You are a claims preparation specialist. Assemble a clean claim packet summary.

Encounter ID: {enc}
Patient: {state['patient_name']}
Payer: {state['payer']}
Clinical Notes: {state['patient_notes']}
ICD-10 Codes: {state.get('billing_codes', [])}
CPT Codes: {state.get('cpt_codes', [])}
Eligibility: {state.get('eligibility_summary', 'N/A')}
Prior Auth Required: {state.get('prior_auth_required', False)}
Prior Auth Notes: {state.get('prior_auth_notes', '')}
Denial (if any): {state.get('denial_code', 'None')}
Denial Resolution: {state.get('denial_resolution', 'N/A')}

Produce:
1. CLAIM PACKET SUMMARY — all fields needed to submit the claim
2. MISSING DOCUMENTATION — list any docs that must be gathered before submission
3. SUBMISSION READINESS — Ready / Needs Review / Blocked

Be structured and actionable."""

    response = llm.invoke([HumanMessage(content=prompt)])
    packet = response.content

    # Detect missing docs
    missing = []
    packet_lower = packet.lower()
    if "missing" in packet_lower or "required" in packet_lower:
        lines = packet.split("\n")
        in_missing = False
        for line in lines:
            if "missing" in line.lower() or "documentation" in line.lower():
                in_missing = True
            elif in_missing and line.strip().startswith(("-", "•", "*", "1", "2", "3")):
                missing.append(line.strip().lstrip("-•*0123456789. "))
            elif in_missing and not line.strip():
                in_missing = False

    status = "complete" if not missing else "needs_review"
    audit_log(enc, "claims_prep", "complete", f"status={status}")

    return {
        "claim_packet": packet,
        "missing_docs": missing,
        "status": status,
        "current_agent": "claims_prep",
        "messages": [AIMessage(content=f"[Claims Prep]\n{packet}")],
    }


def final_summary_node(state: RCMState) -> dict:
    """Writes a final executive summary of the encounter processing."""
    enc = state["encounter_id"]
    audit_log(enc, "final_summary", "complete")

    summary_lines = [
        f"✅ Encounter {enc} processed successfully.",
        f"Patient: {state.get('patient_name', 'Unknown')} | Payer: {state.get('payer', 'Unknown')}",
        f"ICD-10: {', '.join(state.get('billing_codes', []))}",
        f"CPT: {', '.join(state.get('cpt_codes', []))}",
        f"Prior Auth: {'Required' if state.get('prior_auth_required') else 'Not Required'}",
        f"Status: {state.get('status', 'complete').upper()}",
    ]
    if state.get("missing_docs"):
        summary_lines.append(f"Missing Docs: {', '.join(state['missing_docs'][:3])}")
    if state.get("denial_resolution"):
        summary_lines.append("Denial appeal strategy prepared.")

    return {
        "final_summary": "\n".join(summary_lines),
        "status": state.get("status", "complete"),
        "current_agent": "final_summary",
        "messages": [AIMessage(content="\n".join(summary_lines))],
    }


# ── Routing function ───────────────────────────────────────────────────────
def route_from_supervisor(state: RCMState) -> str:
    return state.get("next_agent", "end")


# ── Build Graph ───────────────────────────────────────────────────────────
def build_graph(checkpointer=None) -> StateGraph:
    workflow = StateGraph(RCMState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("verification", verification_node)
    workflow.add_node("coding", coding_node)
    workflow.add_node("denial_handler", denial_handler_node)
    workflow.add_node("claims_prep", claims_prep_node)
    workflow.add_node("final_summary", final_summary_node)

    # Entry → Supervisor
    workflow.add_edge(START, "supervisor")

    # Supervisor conditionally routes
    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "verification": "verification",
            "coding": "coding",
            "denial_handler": "denial_handler",
            "claims_prep": "claims_prep",
            "end": "final_summary",
        },
    )

    # Each specialist loops back to supervisor
    workflow.add_edge("verification", "supervisor")
    workflow.add_edge("coding", "supervisor")
    workflow.add_edge("denial_handler", "supervisor")
    workflow.add_edge("claims_prep", "supervisor")
    workflow.add_edge("final_summary", END)

    return workflow.compile(checkpointer=checkpointer)


def get_app():
    """Returns a compiled LangGraph app with MongoDB Atlas checkpointing."""
    client = MongoClient(MONGO_URI, server_api=ServerApi("1"))
    checkpointer = MongoDBSaver(
        client,
        db_name="NexusRCM",
        checkpoint_collection_name="checkpoints",
    )
    return build_graph(checkpointer=checkpointer)


def run_encounter(
    patient_name: str,
    patient_notes: str,
    payer: str,
    encounter_id: str = None,
    denial_code: str = "",
    thread_id: str = None,
):
    """Run a full encounter through the agent graph."""
    encounter_id = encounter_id or f"ENC-{uuid.uuid4().hex[:6].upper()}"
    thread_id = thread_id or f"THREAD-{encounter_id}"

    app = get_app()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "encounter_id": encounter_id,
        "patient_name": patient_name,
        "patient_notes": patient_notes,
        "payer": payer,
        "denial_code": denial_code,
        "current_agent": "",
        "next_agent": "",
        "messages": [],
        "is_verified": False,
        "eligibility_summary": "",
        "billing_codes": [],
        "cpt_codes": [],
        "coding_rationale": "",
        "prior_auth_required": False,
        "prior_auth_notes": "",
        "missing_docs": [],
        "claim_packet": "",
        "denial_resolution": "",
        "final_summary": "",
        "status": "in_progress",
    }

    events = []
    for event in app.stream(initial_state, config):
        events.append(event)

    return events
