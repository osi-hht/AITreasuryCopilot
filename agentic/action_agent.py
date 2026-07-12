# agentic/action_agent.py
from agents import Agent, function_tool
from uuid import uuid4
from typing import Optional, List
from pydantic import BaseModel
from services import audit as audit_service
from openai import OpenAI

# ====== Strict Schemas ======


class Action(BaseModel):
    id: str
    type: str
    amount: Optional[float] = None
    currency: Optional[str] = None


class Transfer(BaseModel):
    from_account: str
    to_account: str
    amount: float
    currency: str


class Hedge(BaseModel):
    instrument: str
    notional: float
    currency: str


class Plan(BaseModel):
    transfers: List[Transfer] = []
    hedges: List[Hedge] = []


# ====== Core Business Logic ======

def approve_action(action: dict, user: str) -> dict:
    token = uuid4().hex
    payload = {"action": action, "approval_token": token}
    entry = audit_service.append_audit("approve_action", user, payload)
    return {"status": "approved", "approval_token": token, "audit": entry}


def reject_action(action: dict, user: str, reason: Optional[str] = None) -> dict:
    payload = {"action": action, "reason": reason}
    entry = audit_service.append_audit("reject_action", user, payload)
    return {"status": "rejected", "audit": entry}


def initiate_transfer(transfer: dict, approval_token: Optional[str], user: str) -> dict:
    if not transfer:
        return {"error": "Empty transfer ignored"}
    result = {"status": "stubbed", "transfer": transfer}
    payload = {"transfer": transfer, "result": result,
               "approval_token": approval_token}
    entry = audit_service.append_audit("initiate_transfer", user, payload)
    return {"result": result, "audit": entry}


def book_forward(hedge: dict, approval_token: Optional[str], user: str) -> dict:
    if not hedge:
        return {"error": "Empty hedge ignored"}
    result = {"status": "stubbed", "hedge": hedge}
    payload = {"hedge": hedge, "result": result,
               "approval_token": approval_token}
    entry = audit_service.append_audit("book_forward", user, payload)
    return {"result": result, "audit": entry}


def execute_plan(plan: dict, user: str, approval_token: Optional[str]) -> list[dict]:
    if not plan or not isinstance(plan, dict):
        return [{"error": "Invalid or empty plan"}]

    outcomes = []
    for tr in plan.get("transfers", []):
        outcomes.append(initiate_transfer(
            tr, approval_token=approval_token, user=user))
    for h in plan.get("hedges", []):
        outcomes.append(book_forward(
            h, approval_token=approval_token, user=user))

    summary_payload = {
        "plan_summary": {
            "n_transfers": len(plan.get("transfers", [])),
            "n_hedges": len(plan.get("hedges", [])),
        },
        "approval_token": approval_token,
    }
    audit_service.append_audit("execute_plan_summary", user, summary_payload)
    return outcomes


# ====== Tools (strict schemas) ======

@function_tool
def approve_action_tool(action: Action, user: str) -> dict:
    """Approve a financial action."""
    return approve_action(action.dict(), user)


@function_tool
def reject_action_tool(action: Action, user: str, reason: Optional[str] = None) -> dict:
    """Reject a financial action with optional reason."""
    return reject_action(action.dict(), user, reason)


@function_tool
def initiate_transfer_tool(transfer: Transfer, user: str = "system", approval_token: Optional[str] = None) -> dict:
    """Initiate a transfer (stubbed, audit-only)."""
    return initiate_transfer(transfer.dict(), approval_token, user)


@function_tool
def book_forward_tool(hedge: Hedge, user: str = "system", approval_token: Optional[str] = None) -> dict:
    """Book a forward hedge (stubbed, audit-only)."""
    return book_forward(hedge.dict(), approval_token, user)


@function_tool
def execute_plan_tool(plan: Plan, user: str, approval_token: Optional[str] = None) -> list[dict]:
    """Execute an entire plan of transfers and hedges."""
    return execute_plan(plan.dict(), user, approval_token)


# ====== Ollama Client Config ======
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",  # Ollama server
    api_key="not-needed"                   # Dummy key
)

# ====== Agent Factory ======


def create_action_agent():
    return Agent(
        name="ActionAgent",
        instructions="You are responsible for approving, rejecting, and executing treasury actions. Use the registered tools.",
        model="deepseek-r1:7b",
        tools=[
            approve_action_tool,
            reject_action_tool,
            initiate_transfer_tool,
            book_forward_tool,
            execute_plan_tool,
        ],
    )
