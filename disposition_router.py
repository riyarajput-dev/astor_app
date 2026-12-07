"""
disposition_router.py — Minimal 2-Endpoint Placeholder for Disposition APIs
===========================================================================
Provides exactly two endpoints:
  1. POST /disposition/analyse         — Returns static standard post-call disposition metrics
  2. POST /disposition/dynamic/analyse — Returns static dynamic variable-based disposition metrics

Both endpoints take `agent_id` (and optional `session_id`) and return static disposition values.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Body, Query
from pydantic import BaseModel, Field

disposition_router = APIRouter(tags=["14. Disposition (Post-Call Metrics)"])


# ── Request Model ─────────────────────────────────────────────────────────────

class DispositionInput(BaseModel):
    agent_id: str = Field(..., description="Target Agent ID", example="AG12345678")
    session_id: Optional[str] = Field(default="sess_default_001", description="Optional Session ID", example="sess_89f41b2c")

    class Config:
        extra = "allow"


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Endpoint 1: Static Standard Disposition ───────────────────────────────────

@disposition_router.post(
    "/disposition/analyse",
    summary="Static Standard Disposition Analysis",
    description="Takes agent_id (and optional session_id) and returns static post-call disposition metrics."
)
def analyse_static_disposition(
    payload: Optional[DispositionInput] = Body(default=None),
    agent_id: Optional[str] = Query(None, description="Agent ID (if sent via query param)"),
    session_id: Optional[str] = Query(None, description="Session ID (if sent via query param)"),
) -> Dict[str, Any]:
    aid = agent_id or (payload.agent_id if payload else None) or "unknown"
    sid = session_id or (payload.session_id if payload else None) or "sess_default_001"

    return {
        "call_outcome": "interested",
        "summary": "Customer enquired about personal loan options, met the income criteria, and agreed to receive details on eligible terms.",
        "customer_intent": "personal_loan_enquiry",
        "sentiment": "positive",
        "sentiment_reason": "Customer was receptive, cooperative, and engaged positively throughout the call.",
        "language_detected": "Hindi",
        "key_entities": {
            "customer_name": "Rahul Sharma",
            "product_mentioned": "Personal Loan",
            "amount_mentioned": "10,00,000",
            "location": "Mumbai"
        },
        "action_items": [
            "Follow up with loan agreement documentation",
            "Verify customer KYC and address proof"
        ],
        "escalation_required": False,
        "escalation_reason": None,
        "agent_id": aid,
        "session_id": sid,
        "total_turns": 6,
        "metrics": {
            "customer_questions_count": 2,
            "agent_responses_count": 4,
            "unresolved_queries": []
        },
        "analysed_at": _now_utc(),
        "error": None,
        "execution_time_sec": 0.035
    }


# ── Endpoint 2: Static Dynamic Variable-Based Disposition ─────────────────────

@disposition_router.post(
    "/disposition/dynamic/analyse",
    summary="Static Dynamic Disposition Analysis",
    description="Takes agent_id (and optional session_id) and returns static dynamic variable-based disposition metrics."
)
def analyse_dynamic_disposition(
    payload: Optional[DispositionInput] = Body(default=None),
    agent_id: Optional[str] = Query(None, description="Agent ID (if sent via query param)"),
    session_id: Optional[str] = Query(None, description="Session ID (if sent via query param)"),
) -> Dict[str, Any]:
    aid = agent_id or (payload.agent_id if payload else None) or "unknown"
    sid = session_id or (payload.session_id if payload else None) or "sess_default_001"

    return {
        "conversation_summary": "Customer called regarding loan product details, confirmed monthly income, and agreed to receive documentation.",
        "disposition_variables": {
            "customer_interest_level": "High - Ready to buy",
            "callback_requested": True,
            "payment_commitment": True,
            "payment_amount": 50000,
            "objections_raised": []
        },
        "meta": {
            "agent_id": aid,
            "session_id": sid,
            "template_id": "tpl_sales_default",
            "total_variables": 5,
            "analysed_at": _now_utc()
        },
        "execution_time_sec": 0.045
    }
