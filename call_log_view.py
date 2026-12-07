"""Call logs for the UI, in the shape of a hosted voice-agent "conversations" API.

Source of truth is the Voice Orchestration gateway:
  GET /v1/call-logs              session summaries (latency, providers, tools)
  GET /v1/call-logs/{id}         transcript + per-turn latency
  GET /v1/sessions/{id}          raw event timeline

This module only reshapes, filters, sorts and pages that data. Nothing is
estimated or adjusted: every number is what the gateway measured.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

# gateway status / end_reason -> UI values
STATUS = {"active": "in_progress", "ended": "completed", "abandoned": "abandoned"}
FAILED_END_REASONS = {"error", "start_failed"}
DISCONNECT_REASON = {
    "user_ended": "user_hangup",
    "client_disconnected": "connection_closed",
    "max_session_length": "timeout",
    "error": "system_error",
    "start_failed": "system_error",
    "gateway_stopped": "system_error",
}
CALL_TYPES = {"voice": "webcall_voice", "chat": "webcall_chat"}
DURATION_BUCKETS = {"0-30": (0, 30), "30-60": (30, 60), "1-5": (60, 300), "5+": (300, None)}
SORT_KEYS = ("createdAt", "duration", "avgLatency", "turns")
_STAGE_NAMES = {"stt_ms": "stt", "translation_ms": "translation", "llm_first_token_ms": "llmFirstToken",
                "llm_total_ms": "llmTotal", "tts_first_audio_ms": "ttsFirstAudio"}


def csv(value: Optional[str]) -> List[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def _epoch(iso_text: Optional[str]) -> Optional[float]:
    if not iso_text:
        return None
    try:
        return datetime.fromisoformat(str(iso_text).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _iso(ts: Any) -> Optional[str]:
    try:
        value = float(ts)
    except (TypeError, ValueError):
        return None
    if value > 1e11:
        value /= 1000.0
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def call_status(item: Dict[str, Any]) -> str:
    if item.get("end_reason") in FAILED_END_REASONS:
        return "failed"
    return STATUS.get(str(item.get("status") or ""), str(item.get("status") or "unknown"))


def latency_metrics(latency: Dict[str, Any]) -> Dict[str, Any]:
    latency = latency or {}
    return {
        "avgLatency": latency.get("avg_ms"),
        "medianLatency": latency.get("p50_ms"),
        "p95Latency": latency.get("p95_ms"),
        "minLatency": latency.get("min_ms"),
        "maxLatency": latency.get("max_ms"),
        "turns": latency.get("turns_measured", 0),
        "slowTurns": latency.get("slow_turns", 0),
        "slowThresholdMs": latency.get("slow_threshold_ms"),
        # where the time went, so a slow call points at STT, LLM or TTS
        "stageAvgMs": {name: (latency.get("stage_avg_ms") or {}).get(key) for key, name in _STAGE_NAMES.items()},
    }


def _tools(tools: Dict[str, Any]) -> Dict[str, Any]:
    tools = tools or {}
    return {
        "calls": tools.get("calls", 0),
        "succeeded": tools.get("succeeded", 0),
        "failed": tools.get("failed", 0),
        "byTool": [{"toolId": t.get("tool_id"), "toolName": t.get("tool_name"), "calls": t.get("calls", 0),
                    "succeeded": t.get("succeeded", 0), "failed": t.get("failed", 0),
                    "errors": t.get("errors") or []} for t in tools.get("by_tool") or []],
    }


def _providers(providers: Dict[str, Any]) -> Dict[str, Any]:
    providers = providers or {}
    return {
        "stt": providers.get("stt") or [],
        "tts": providers.get("tts") or [],
        "translation": providers.get("translation") or [],
        "llmFallbackHosts": providers.get("llm_fallback_hosts") or [],
    }


def log_row(item: Dict[str, Any]) -> Dict[str, Any]:
    """One gateway call-log summary -> one row of the conversations list."""
    agent = item.get("agent") or {}
    mode = item.get("mode") or "unknown"
    end_reason = item.get("end_reason")
    status = call_status(item)
    return {
        "callId": item.get("session_id"),
        "sessionId": item.get("session_id"),
        "gatewayCallId": item.get("call_id"),
        "type": CALL_TYPES.get(mode, "webcall"),
        "mode": mode,
        "status": status,
        "agentId": agent.get("id"),
        "agentName": agent.get("name"),
        "userId": item.get("user_id"),
        "metadata": item.get("metadata") or {},
        "language": item.get("language"),
        "createdAt": item.get("started_at"),
        "endedAt": item.get("ended_at"),
        "duration": item.get("duration_seconds"),
        "turnCount": item.get("turn_count") or 0,
        "disconnectionReason": DISCONNECT_REASON.get(end_reason, end_reason),
        "endReason": end_reason,
        "callFailureReason": end_reason if status == "failed" else None,
        "providers": _providers(item.get("providers")),
        "tools": _tools(item.get("tools")),
        "turnLatencyMetrics": latency_metrics(item.get("latency")),
    }


def _matches(row: Dict[str, Any], *, agent_ids: List[str], call_types: List[str], statuses: List[str],
             reasons: List[str], durations: List[str], search: str) -> bool:
    if agent_ids and row["agentId"] not in agent_ids:
        return False
    if call_types and row["type"] not in call_types and row["mode"] not in call_types:
        return False
    if statuses and row["status"] not in statuses:
        return False
    if reasons and row["disconnectionReason"] not in reasons and row["endReason"] not in reasons:
        return False
    if durations:
        seconds = row["duration"] or 0
        if not any(lo <= seconds and (hi is None or seconds < hi)
                   for lo, hi in (DURATION_BUCKETS[d] for d in durations if d in DURATION_BUCKETS)):
            return False
    if search:
        needle = search.lower()
        haystack = [row["callId"], row["gatewayCallId"], row["userId"], row["agentName"],
                    *map(str, row["metadata"].values())]
        if not any(needle in str(value).lower() for value in haystack if value):
            return False
    return True


def _sort_value(row: Dict[str, Any], key: str) -> Any:
    if key == "duration":
        return row["duration"]
    if key == "avgLatency":
        return row["turnLatencyMetrics"]["avgLatency"]
    if key == "turns":
        return row["turnCount"]
    return _epoch(row["createdAt"])


def list_view(items: Iterable[Dict[str, Any]], *, page: int, limit: int, agent_ids: List[str] = (),
              call_types: List[str] = (), statuses: List[str] = (), reasons: List[str] = (),
              durations: List[str] = (), search: str = "", sort_by: str = "createdAt",
              sort_order: str = "desc", scanned_all: bool = True) -> Dict[str, Any]:
    rows = [row for row in map(log_row, items)
            if _matches(row, agent_ids=list(agent_ids), call_types=list(call_types), statuses=list(statuses),
                        reasons=list(reasons), durations=list(durations), search=search)]
    # Missing values (e.g. no measured latency) always sort last.
    present = [r for r in rows if _sort_value(r, sort_by) is not None]
    missing = [r for r in rows if _sort_value(r, sort_by) is None]
    present.sort(key=lambda r: _sort_value(r, sort_by), reverse=sort_order == "desc")
    rows = present + missing

    total = len(rows)
    start = (page - 1) * limit
    return {
        "status": True,
        "data": {
            "logs": rows[start:start + limit],
            "pagination": {"total": total, "page": page, "limit": limit,
                           "hasMore": start + limit < total,
                           "totalPages": (total + limit - 1) // limit if total else 0,
                           # false: more sessions exist than one request scans; narrow by date or user
                           "complete": scanned_all},
            "summary": summary(rows),
        },
    }


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Totals across every filtered row (not just this page)."""
    measured = [(r["turnLatencyMetrics"]["avgLatency"], r["turnLatencyMetrics"]["turns"]) for r in rows
                if r["turnLatencyMetrics"]["avgLatency"] is not None and r["turnLatencyMetrics"]["turns"]]
    turns = sum(n for _, n in measured)
    durations = [r["duration"] for r in rows if r["duration"] is not None]
    by_status: Dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    return {
        "totalCalls": len(rows),
        "voiceCalls": sum(1 for r in rows if r["mode"] == "voice"),
        "chats": sum(1 for r in rows if r["mode"] == "chat"),
        "byStatus": by_status,
        "totalTurns": sum(r["turnCount"] for r in rows),
        "avgDuration": round(sum(durations) / len(durations), 1) if durations else None,
        # turn-weighted: a 20-turn call counts 20 times, a 1-turn call once
        "avgLatency": round(sum(avg * n for avg, n in measured) / turns, 1) if turns else None,
        "slowTurns": sum(r["turnLatencyMetrics"]["slowTurns"] or 0 for r in rows),
        "toolCalls": sum(r["tools"]["calls"] for r in rows),
        "toolFailures": sum(r["tools"]["failed"] for r in rows),
    }


def _turn(turn: Dict[str, Any]) -> Dict[str, Any]:
    latency = turn.get("latency") or {}
    return {
        "turnNumber": turn.get("turn_number"),
        "userText": turn.get("user_text"),
        "userTextEnglish": turn.get("user_text_english") or None,
        "agentText": turn.get("agent_text"),
        "spokenText": turn.get("spoken_text"),
        "language": turn.get("language"),
        "interrupted": bool(turn.get("interrupted")),
        "latency": {"responseMs": latency.get("response_ms"),
                    **{name: latency.get(key) for key, name in _STAGE_NAMES.items()}},
        "providers": turn.get("providers") or {},
        "llmFallbackHost": turn.get("llm_fallback_host"),
        "tools": [{"toolId": t.get("tool_id"), "toolName": t.get("tool_name"), "status": t.get("status"),
                   "durationMs": t.get("duration_ms"), "error": t.get("error")} for t in turn.get("tools") or []],
    }


def _event(event: Dict[str, Any], started: Optional[float]) -> Dict[str, Any]:
    out = {k: v for k, v in event.items() if k != "ts"}
    ts = event.get("ts")
    out["at"] = _iso(ts)
    if started is not None and isinstance(ts, (int, float)):
        out["offsetMs"] = round((ts - started) * 1000)
    return out


def detail_view(call_log: Dict[str, Any], session: Optional[Dict[str, Any]] = None,
                event_types: List[str] = ()) -> Dict[str, Any]:
    """One call or chat: the list row plus transcript, turns and the event timeline."""
    row = log_row(call_log)
    turns = [_turn(t) for t in call_log.get("turns") or []]
    started = _epoch(row["createdAt"])
    transitions = []
    for t in call_log.get("turns") or []:
        lat = (t.get("latency") or {}).get("response_ms")
        transitions.append({"turn": t.get("turn_number"), "latencyMs": lat})
    for item, transcript in zip(transitions, [e for e in call_log.get("transcript") or [] if e.get("role") == "user"]):
        item["userAt"] = transcript.get("at")
    row["turnLatencyMetrics"]["latencies"] = [t["latency"]["responseMs"] for t in turns]
    row["turnLatencyMetrics"]["transitions"] = transitions
    row["transcript"] = [{"turn": e.get("turn"), "role": e.get("role"), "text": e.get("text"),
                          "language": e.get("language"), "at": e.get("at"), "source": e.get("source")}
                         for e in call_log.get("transcript") or []]
    row["turns"] = turns
    if session is not None:
        events = session.get("events") or []
        if event_types:
            events = [e for e in events if e.get("type") in event_types]
        row["events"] = [_event(e, started) for e in events]
        row["eventsDropped"] = session.get("events_dropped") or 0
    return {"status": True, "data": row}
