"""
conversation_analytics_router.py — Conversation History & Analytics APIs
============================================================================
Provides full conversation data, transcripts, latency metrics, and aggregated
analytics to power:
  - Application Intelligence & Analytics screens (GET /api/analytics)
  - Conversations list & filters (GET /api/sessions, GET /api/conversations)
  - Detailed conversation drawer/page (GET /api/sessions/{id}, GET /api/conversation/{id})
  - Smallest AI compatible analytics (GET /atoms/v1/analytics/conversation-details/{id})

Zero-LLM overhead: all metrics, latencies, and outcome summaries are computed
deterministically from PostgreSQL (sessions, messages, call_logs, agents).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query

from ttt_engine.database import execute_query, execute_one

analytics_router = APIRouter(tags=["13. Conversation History & Analytics"])


def _parse_ts(val: Any) -> Optional[datetime]:
    if not val:
        return None
    if isinstance(val, datetime):
        return val
    try:
        return datetime.fromisoformat(str(val))
    except Exception:
        return None


def _format_iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() + "Z" if dt else None


def _clean(val: Any) -> Any:
    if hasattr(val, "default"):
        return val.default
    return val


def _extract_disposition(vars_dict: Dict[str, Any], status: str) -> Dict[str, Any]:
    """Deterministically extracts disposition without calling an LLM."""
    disp = "resolved"
    ptp_amount = vars_dict.get("PTPAmount") or vars_dict.get("ptp_amount")
    ptp_date = vars_dict.get("PTPDate") or vars_dict.get("ptp_date")

    if vars_dict.get("PTPDate") or vars_dict.get("PTPStatus") or vars_dict.get("ptp_created"):
        disp = "ptp"
    elif vars_dict.get("CallbackDate") or vars_dict.get("callback_requested"):
        disp = "callback"
    elif vars_dict.get("PaidClaim") or vars_dict.get("already_paid"):
        disp = "paid_claim"
    elif vars_dict.get("Handoff") or vars_dict.get("transfer_to_agent"):
        disp = "handoff"
    elif status == "active":
        disp = "in_progress"
    elif status == "failed":
        disp = "failed"

    return {
        "disposition": disp,
        "outcome_fields": {
            "ptp_status": bool(disp == "ptp"),
            "ptp_date": ptp_date,
            "ptp_amount": float(ptp_amount) if ptp_amount else None,
            "callback_date": vars_dict.get("CallbackDate"),
        }
    }


# ── 1. GET /api/sessions (List Sessions with Filters & Pagination) ─────────────

@analytics_router.get("/api/sessions", summary="List sessions with filters for agent, date range, status, channel")
@analytics_router.get("/api/conversations", include_in_schema=False)
@analytics_router.get("/conversations", include_in_schema=False)
def list_sessions(
    agent_id: Optional[str] = Query(None, description="Filter by Agent ID"),
    status: Optional[str] = Query(None, description="Filter by status (completed, active, failed)"),
    start_date: Optional[str] = Query(None, description="Filter started_at >= start_date (YYYY-MM-DD or ISO)"),
    end_date: Optional[str] = Query(None, description="Filter started_at <= end_date (YYYY-MM-DD or ISO)"),
    channel: Optional[str] = Query(None, description="Filter by channel: voice, chat"),
    search: Optional[str] = Query(None, description="Search by phone number or customer name"),
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
) -> Dict[str, Any]:
    """
    List conversation sessions with filters for agent, date range, channel, and status.
    Returns session_id, agent_id, channel, status, started_at, ended_at, duration, and customer/caller ID.
    """
    agent_id = _clean(agent_id)
    status = _clean(status)
    start_date = _clean(start_date)
    end_date = _clean(end_date)
    channel = _clean(channel)
    search = _clean(search)
    limit = _clean(limit) or 50
    offset = _clean(offset) or 0

    conditions = ["1=1"]
    params: List[Any] = []

    if agent_id:
        conditions.append("s.agent_id = %s")
        params.append(agent_id)
    if status:
        conditions.append("s.status = %s")
        params.append(status)
    if start_date:
        conditions.append("s.started_at >= %s")
        params.append(start_date)
    if end_date:
        conditions.append("s.started_at <= %s")
        params.append(end_date)
    if channel:
        conditions.append("(a.agent_type = %s OR (s.variables->>'channel') = %s)")
        params.extend([channel, channel])
    if search:
        conditions.append("(s.customer_number ILIKE %s OR s.variables::text ILIKE %s)")
        params.extend([f"%{search}%", f"%{search}%"])

    where_clause = " AND ".join(conditions)

    count_res = execute_one(f"SELECT COUNT(*) as total FROM sessions s LEFT JOIN agents a ON s.agent_id = a.agent_id WHERE {where_clause}", tuple(params))
    total_count = count_res["total"] if count_res else 0

    query_sql = f"""
        SELECT 
            s.session_id, s.agent_id, s.status, s.started_at, s.ended_at,
            s.customer_number, s.variables, s.created_at,
            a.name AS agent_name, a.mode AS agent_mode, a.agent_type,
            (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) as message_count,
            (SELECT MIN(created_at) FROM messages m WHERE m.session_id = s.session_id) as first_msg_at,
            (SELECT MAX(created_at) FROM messages m WHERE m.session_id = s.session_id) as last_msg_at
        FROM sessions s
        LEFT JOIN agents a ON s.agent_id = a.agent_id
        WHERE {where_clause}
        ORDER BY s.started_at DESC NULLS LAST, s.created_at DESC
        LIMIT %s OFFSET %s
    """
    rows = execute_query(query_sql, tuple(params + [limit, offset]))

    sessions_data = []
    for r in rows:
        vars_dict = r["variables"] if isinstance(r["variables"], dict) else {}
        start_dt = _parse_ts(r["started_at"]) or _parse_ts(r["first_msg_at"]) or _parse_ts(r["created_at"])
        end_dt = _parse_ts(r["ended_at"]) or _parse_ts(r["last_msg_at"])

        duration_sec = 0.0
        if start_dt and end_dt:
            duration_sec = max(0.0, round((end_dt - start_dt).total_seconds(), 1))

        disp_info = _extract_disposition(vars_dict, r["status"] or "completed")

        caller_id = (
            r["customer_number"]
            or vars_dict.get("mobile_number")
            or vars_dict.get("MobileNumber")
            or vars_dict.get("phone")
            or "Unknown"
        )
        customer_id = vars_dict.get("CustomerId") or vars_dict.get("customer_id") or caller_id
        customer_name = vars_dict.get("CustomerName") or vars_dict.get("customer_name") or "Customer"
        channel_name = vars_dict.get("channel") or r["agent_type"] or "voice"

        sessions_data.append({
            "session_id": r["session_id"],
            "callId": r["session_id"],  # Alias for Smallest AI / QA Dashboard
            "agent_id": r["agent_id"],
            "agent_name": r["agent_name"] or r["agent_id"],
            "channel": channel_name,
            "type": channel_name,
            "status": r["status"] or "completed",
            "started_at": _format_iso(start_dt),
            "createdAt": _format_iso(start_dt),
            "ended_at": _format_iso(end_dt),
            "duration": duration_sec,
            "duration_seconds": duration_sec,
            "caller_id": caller_id,
            "customer_id": customer_id,
            "customer_name": customer_name,
            "from": caller_id,
            "to": "Astor Voice Assistant",
            "total_messages": r["message_count"],
            "total_turns": max(1, r["message_count"] // 2),
            "disposition": disp_info["disposition"],
            "variables": vars_dict,
        })

    return {
        "status": "success",
        "total": total_count,
        "limit": limit,
        "offset": offset,
        "sessions": sessions_data,
        "data": sessions_data,  # Alias for Dashboard compatibility
    }


# ── 2. GET /api/sessions/{session_id} (Full Transcript & Details) ─────────────

@analytics_router.get("/api/sessions/{session_id}", summary="Get session transcript, nodes visited, tool calls, and results")
@analytics_router.get("/api/conversation/{session_id}", include_in_schema=False)
@analytics_router.get("/conversation/{session_id}", include_in_schema=False)
@analytics_router.get("/atoms/v1/analytics/conversation-details/{session_id}", include_in_schema=False)
def get_session_detail(session_id: str) -> Dict[str, Any]:
    """
    Returns full conversation details for a session:
      - Full transcript (role, text, timestamp per turn)
      - Nodes visited in chronological order
      - Tool calls with results
      - Final variables
      - End reason & Recording URL
      - Post-session results (summary and disposition outcomes)
    """
    sess = execute_one(
        """SELECT s.*, a.name AS agent_name, a.mode AS agent_mode, a.agent_type, a.agent_config_json
           FROM sessions s
           LEFT JOIN agents a ON s.agent_id = a.agent_id
           WHERE s.session_id = %s""",
        (session_id,),
    )
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session / Call '{session_id}' not found.")

    vars_dict = sess["variables"] if isinstance(sess["variables"], dict) else {}
    agent_cfg = sess.get("agent_config_json") if isinstance(sess.get("agent_config_json"), dict) else {}
    pipeline = agent_cfg.get("pipeline_config") or {}
    model_name = pipeline.get("llm_model", "Qwen2.5-14B")

    # Fetch messages ordered
    messages = execute_query(
        """SELECT message_id, role, content, created_at, node 
           FROM messages 
           WHERE session_id = %s 
           ORDER BY created_at ASC, message_id ASC""",
        (session_id,),
    )

    transcript = []
    events = []
    turn_latencies = []
    nodes_visited_ordered: List[str] = []
    seen_nodes = set()

    start_dt = _parse_ts(sess["started_at"]) or _parse_ts(sess["created_at"])
    if not start_dt and messages:
        start_dt = _parse_ts(messages[0]["created_at"])

    # Milestone 1: Call Started
    if start_dt:
        events.append({
            "eventType": "call_started",
            "eventTime": _format_iso(start_dt),
            "timestamp": _format_iso(start_dt),
            "source": "telephony",
        })

    last_user_dt: Optional[datetime] = None
    turn_counter = 1

    for m in messages:
        role = "agent" if m["role"] == "assistant" else m["role"]
        m_dt = _parse_ts(m["created_at"])
        ts_str = _format_iso(m_dt)
        node_name = m.get("node")

        if node_name and node_name not in seen_nodes:
            seen_nodes.add(node_name)
            nodes_visited_ordered.append(node_name)

        item = {
            "turn": turn_counter,
            "role": role,
            "content": m["content"] or "",
            "text": m["content"] or "",
            "timestamp": ts_str,
            "node": node_name,
        }

        if role == "user":
            last_user_dt = m_dt
            events.append({
                "eventType": "user_speech_received",
                "eventTime": ts_str,
                "timestamp": ts_str,
                "source": "user",
                "details": {"turn": turn_counter, "length": len(m["content"] or "")}
            })
        elif role == "agent":
            latency_ms = None
            if last_user_dt and m_dt:
                latency_ms = round(max(0.0, (m_dt - last_user_dt).total_seconds() * 1000.0), 1)
                item["latency_ms"] = latency_ms
                turn_latencies.append({
                    "turn": turn_counter,
                    "user_timestamp": _format_iso(last_user_dt),
                    "agent_timestamp": ts_str,
                    "latency_ms": latency_ms,
                    "node": node_name,
                })
                turn_counter += 1
                last_user_dt = None

            events.append({
                "eventType": "agent_response_completed",
                "eventTime": ts_str,
                "timestamp": ts_str,
                "source": "llm",
                "details": {"latency_ms": latency_ms, "node": node_name},
            })

        transcript.append(item)

    end_dt = _parse_ts(sess["ended_at"])
    if not end_dt and messages:
        end_dt = _parse_ts(messages[-1]["created_at"])

    duration_sec = 0.0
    if start_dt and end_dt:
        duration_sec = max(0.0, round((end_dt - start_dt).total_seconds(), 1))

    if end_dt:
        events.append({
            "eventType": "call_ended",
            "eventTime": _format_iso(end_dt),
            "timestamp": _format_iso(end_dt),
            "source": "system",
        })

    # End reason logic
    end_reason = "normal_completion"
    if sess.get("current_node") in ("__END__", "closing_01", "end"):
        end_reason = "flow_completed"
    elif sess["status"] == "active":
        end_reason = "active"
    elif sess["status"] == "failed":
        end_reason = "error"

    # Recording URL: check call_logs if exists
    call_log = execute_one("SELECT recording_url FROM call_logs WHERE session_id = %s", (session_id,))
    recording_url = call_log.get("recording_url") if call_log else vars_dict.get("recording_url")

    # Tool calls executed during session
    tool_calls: List[Dict[str, Any]] = []
    if vars_dict.get("executed_tools"):
        executed = vars_dict.get("executed_tools")
        if isinstance(executed, list):
            tool_calls = executed
    elif vars_dict.get("cbs_result"):
        tool_calls.append({"tool": "cbs_lookup", "result": vars_dict.get("cbs_result")})

    # Post session results & disposition
    disp_info = _extract_disposition(vars_dict, sess["status"] or "completed")
    summary_text = (
        f"Conversation with {len(transcript)} messages across {len(turn_latencies)} turns. "
        f"Outcome: {disp_info['disposition']}."
    )

    caller_id = (
        sess["customer_number"]
        or vars_dict.get("mobile_number")
        or vars_dict.get("MobileNumber")
        or vars_dict.get("phone")
        or "Unknown"
    )
    customer_id = vars_dict.get("CustomerId") or vars_dict.get("customer_id") or caller_id
    customer_name = vars_dict.get("CustomerName") or vars_dict.get("customer_name") or "Customer"
    channel_name = vars_dict.get("channel") or sess["agent_type"] or "voice"
    avg_latency = round(sum(t["latency_ms"] for t in turn_latencies) / len(turn_latencies), 1) if turn_latencies else 0.0

    response_payload = {
        "session_id": session_id,
        "callId": session_id,
        "agent_id": sess["agent_id"],
        "agent_name": sess["agent_name"] or sess["agent_id"],
        "channel": channel_name,
        "type": channel_name,
        "status": sess["status"] or "completed",
        "started_at": _format_iso(start_dt),
        "createdAt": _format_iso(start_dt),
        "ended_at": _format_iso(end_dt),
        "duration": duration_sec,
        "duration_seconds": duration_sec,
        "callDurationMs": round(duration_sec * 1000.0, 1),
        "caller_id": caller_id,
        "customer_id": customer_id,
        "customer_name": customer_name,
        "from": caller_id,
        "fromNumber": caller_id,
        "to": "Astor Voice Assistant",
        "toNumber": "Astor Voice Assistant",
        "agent": {
            "_id": sess["agent_id"],
            "name": sess["agent_name"] or sess["agent_id"],
            "slmModel": model_name,
        },
        "transcript": transcript,
        "nodes_visited": nodes_visited_ordered,
        "tool_calls": tool_calls,
        "final_variables": vars_dict,
        "variables": vars_dict,
        "end_reason": end_reason,
        "disconnectionReason": end_reason,
        "recording_url": recording_url,
        "events": events,
        "metrics": {
            "total_turns": len(turn_latencies),
            "total_messages": len(messages),
            "avg_turn_latency_ms": avg_latency,
            "turn_latencies": turn_latencies,
        },
        "post_session_results": {
            "summary": summary_text,
            "disposition": disp_info["disposition"],
            "outcome_fields": disp_info["outcome_fields"],
        },
        "postCallAnalytics": {
            "summary": summary_text,
            "dispositionMetrics": [
                {"identifier": "disposition", "value": disp_info["disposition"], "confidence": 1.0},
                *([{"identifier": "promised_amount", "value": str(disp_info["outcome_fields"]["ptp_amount"]), "confidence": 1.0}] if disp_info["outcome_fields"]["ptp_amount"] else [])
            ]
        }
    }

    return {
        "status": True,
        "data": response_payload,
        **response_payload,
    }


# ── 3. GET /api/analytics (Aggregated Metrics over Date Range) ──────────────────

@analytics_router.get("/api/analytics", summary="Aggregated counts and averages per agent over date range")
def get_analytics(
    agent_id: Optional[str] = Query(None, description="Filter by Agent ID"),
    start_date: Optional[str] = Query(None, description="Filter started_at >= start_date (YYYY-MM-DD or ISO)"),
    end_date: Optional[str] = Query(None, description="Filter started_at <= end_date (YYYY-MM-DD or ISO)"),
    channel: Optional[str] = Query(None, description="Filter by channel: voice, chat"),
) -> Dict[str, Any]:
    """
    Returns aggregated metrics, completion rates, average durations, and disposition outcomes
    across all sessions or grouped per agent.
    """
    agent_id = _clean(agent_id)
    start_date = _clean(start_date)
    end_date = _clean(end_date)
    channel = _clean(channel)

    conditions = ["1=1"]
    params: List[Any] = []

    if agent_id:
        conditions.append("s.agent_id = %s")
        params.append(agent_id)
    if start_date:
        conditions.append("s.started_at >= %s")
        params.append(start_date)
    if end_date:
        conditions.append("s.started_at <= %s")
        params.append(end_date)
    if channel:
        conditions.append("(a.agent_type = %s OR (s.variables->>'channel') = %s)")
        params.extend([channel, channel])

    where_clause = " AND ".join(conditions)

    # 1. Overall stats
    overall_sql = f"""
        SELECT 
            COUNT(*) as total_sessions,
            COUNT(CASE WHEN s.status = 'completed' THEN 1 END) as completed_sessions,
            COUNT(CASE WHEN s.status = 'active' THEN 1 END) as active_sessions,
            COUNT(CASE WHEN s.status = 'failed' THEN 1 END) as failed_sessions
        FROM sessions s
        LEFT JOIN agents a ON s.agent_id = a.agent_id
        WHERE {where_clause}
    """
    overview_row = execute_one(overall_sql, tuple(params)) or {
        "total_sessions": 0, "completed_sessions": 0, "active_sessions": 0, "failed_sessions": 0
    }

    total_sessions = overview_row["total_sessions"]
    completed_sessions = overview_row["completed_sessions"]
    completion_rate = round((completed_sessions / total_sessions * 100.0), 1) if total_sessions > 0 else 0.0

    # 2. Detailed sessions for duration and disposition calculation
    detail_sql = f"""
        SELECT 
            s.session_id, s.agent_id, s.status, s.started_at, s.ended_at, s.variables,
            a.name AS agent_name,
            (SELECT MIN(created_at) FROM messages m WHERE m.session_id = s.session_id) as first_msg_at,
            (SELECT MAX(created_at) FROM messages m WHERE m.session_id = s.session_id) as last_msg_at
        FROM sessions s
        LEFT JOIN agents a ON s.agent_id = a.agent_id
        WHERE {where_clause}
    """
    all_sess = execute_query(detail_sql, tuple(params))

    total_duration = 0.0
    durations: List[float] = []
    outcomes_count: Dict[str, int] = {}
    agent_buckets: Dict[str, Dict[str, Any]] = {}

    for s in all_sess:
        aid = s["agent_id"]
        aname = s["agent_name"] or aid
        if aid not in agent_buckets:
            agent_buckets[aid] = {
                "agent_id": aid,
                "agent_name": aname,
                "total_sessions": 0,
                "completed_sessions": 0,
                "durations": [],
                "outcomes": {},
            }

        ab = agent_buckets[aid]
        ab["total_sessions"] += 1
        if s["status"] == "completed":
            ab["completed_sessions"] += 1

        start_dt = _parse_ts(s["started_at"]) or _parse_ts(s["first_msg_at"])
        end_dt = _parse_ts(s["ended_at"]) or _parse_ts(s["last_msg_at"])

        if start_dt and end_dt:
            dur = max(0.0, (end_dt - start_dt).total_seconds())
            durations.append(dur)
            total_duration += dur
            ab["durations"].append(dur)

        vars_dict = s["variables"] if isinstance(s["variables"], dict) else {}
        disp = _extract_disposition(vars_dict, s["status"] or "completed")["disposition"]
        outcomes_count[disp] = outcomes_count.get(disp, 0) + 1
        ab["outcomes"][disp] = ab["outcomes"].get(disp, 0) + 1

    avg_duration = round(total_duration / len(durations), 1) if durations else 0.0

    agent_breakdown = []
    for aid, ab in agent_buckets.items():
        ag_total = ab["total_sessions"]
        ag_comp = ab["completed_sessions"]
        ag_durations = ab["durations"]
        agent_breakdown.append({
            "agent_id": aid,
            "agent_name": ab["agent_name"],
            "total_sessions": ag_total,
            "completed_sessions": ag_comp,
            "completion_rate_percent": round(ag_comp / ag_total * 100.0, 1) if ag_total > 0 else 0.0,
            "avg_duration_seconds": round(sum(ag_durations) / len(ag_durations), 1) if ag_durations else 0.0,
            "total_duration_seconds": round(sum(ag_durations), 1),
            "outcomes": ab["outcomes"],
        })

    return {
        "status": "success",
        "time_range": {
            "start_date": start_date,
            "end_date": end_date,
        },
        "overview": {
            "total_sessions": total_sessions,
            "completed_sessions": completed_sessions,
            "active_sessions": overview_row["active_sessions"],
            "failed_sessions": overview_row["failed_sessions"],
            "completion_rate_percent": completion_rate,
            "avg_duration_seconds": avg_duration,
            "total_duration_seconds": round(total_duration, 1),
            "outcomes": outcomes_count,
        },
        "agent_breakdown": agent_breakdown,
    }
