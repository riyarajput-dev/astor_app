from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
from urllib.parse import quote

import requests
import urllib3
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

import call_log_view

# Suppress InsecureRequestWarning when SSL verification is disabled for internal/demo gateways
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

log = logging.getLogger("webcall")

_TAG = "12. Web Call"
_STATIC = Path(__file__).resolve().parent / "webcall_static"


def _gateway_url() -> str:
    return os.getenv("VOICE_GATEWAY_URL", "https://astorai-demo.knightfintech.com/").rstrip("/")


def _gateway_headers() -> Dict[str, str]:
    key = os.getenv("VOICE_GATEWAY_API_KEY", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _gateway_timeout() -> float:
    return float(os.getenv("VOICE_GATEWAY_TIMEOUT", "60"))


def _ssl_verify() -> bool:
    return os.getenv("SSL_VERIFY", "false").lower() == "true"


class CreateWebCallSession(BaseModel):
    agent_id: str = Field(..., min_length=1, description="Agent to run the call with")
    mode: Literal["voice", "chat"] = Field("voice", description="'voice' streams audio; 'chat' is text only")
    language: Optional[str] = Field(None, description="Greeting language, e.g. 'English', 'Hindi', 'hi'")
    language_mode: Optional[Literal["auto", "fixed"]] = Field(
        None, description="'auto' follows the caller's language; 'fixed' stays in `language`")
    variables: Union[Dict[str, Any], List[Dict[str, Any]], None] = Field(
        None, description="Prompt {{variable}} values, e.g. {\"CustomerName\": \"Asha\"}")
    user_id: Optional[str] = Field(None, max_length=128,
                                   description="Your end user's id; GET /webcall/call-logs?user_id= filters by it")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Up to 20 flat key/values (loan id, campaign…) stored with the call log")


def _as_dict(variables: Any) -> Dict[str, str]:
    if isinstance(variables, list):
        variables = {str(v.get("name") or v.get("key") or "").strip(): v.get("value")
                     for v in variables if isinstance(v, dict)}
    if not isinstance(variables, dict):
        return {}
    return {str(k).strip(): "" if v is None else str(v) for k, v in variables.items() if str(k).strip()}


def stream_scope(mode: str) -> Dict[str, Any]:
    """What the UI's WebSocket client must implement (protocol v1)."""
    voice = mode == "voice"
    return {
        "protocol_version": 1,
        "connect": "Open ws_url within expires_in seconds. Do not send start_call; the call starts on connect.",
        "client_to_server": {
            "audio": {"frames": "binary", "encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1,
                      "frame_ms": 40, "frame_bytes": 1280} if voice else None,
            "controls": ["text_input {text}", "interrupt", "playback_complete", "speech_end", "end_call"],
        },
        "server_to_client": {
            "audio": {"frames": "binary", "encoding": "pcm_s16le", "channels": 1,
                      "sample_rate": "call_started.tts_sample_rate"} if voice else None,
            "events": ["call_started", "state", "partial_transcript", "final_transcript", "lid_result",
                       "agent_text", "agent_sentence", "bargein", "turn_metrics", "variables_status",
                       "warning", "error", "call_ended"],
        },
        "close_codes": {"1000": "normal", "1008": "origin not allowed", "4401": "invalid or expired token"},
        "docs": "voice_gateway/WEB_CALL_INTEGRATION.md",
    }


def _call_gateway(method: str, path: str, payload: Optional[Dict[str, Any]] = None,
                  params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{_gateway_url()}{path}"
    try:
        resp = requests.request(
            method,
            url,
            json=payload,
            params=params,
            headers=_gateway_headers(),
            timeout=(10, _gateway_timeout()),
            verify=_ssl_verify(),
        )
    except requests.Timeout:
        raise HTTPException(504, {"code": "voice_service_timeout",
                                  "message": "Voice service did not answer in time"})
    except requests.RequestException as exc:
        log.error("Voice service unreachable at %s: %s", url, exc)
        raise HTTPException(502, {"code": "voice_service_unavailable", "message": "Voice service is unreachable"})
    try:
        data = resp.json()
    except ValueError:
        data = {"message": resp.text[:300]}
    if resp.status_code >= 400:
        detail = data.get("detail", data) if isinstance(data, dict) else data
        raise HTTPException(resp.status_code, detail)
    return data


csv_list = call_log_view.csv

# The gateway pages at 200; scanning stops here so one request stays fast.
# Narrow with dateFrom/dateTo or userId when `pagination.complete` is false.
_MAX_SCAN = int(os.getenv("CALL_LOG_MAX_SCAN", "2000"))


def _scan_call_logs(params: Dict[str, Any]) -> tuple[List[Dict[str, Any]], bool]:
    """Every gateway call-log summary that matches `params` (up to _MAX_SCAN)."""
    items: List[Dict[str, Any]] = []
    while len(items) < _MAX_SCAN:
        page = _call_gateway("GET", "/v1/call-logs", params={**params, "limit": 200, "offset": len(items)})
        batch = page.get("items") or []
        items.extend(batch)
        if not batch or len(items) >= int(page.get("total") or 0):
            return items, True
    return items, False


def build_webcall_router(registry: Any) -> APIRouter:
    """`registry` is the shared AgentRegistry (e.g. agent_store)."""
    router = APIRouter(prefix="/webcall", tags=[_TAG])

    @router.post("/sessions", status_code=201, summary="Create a Web Call (voice or chat) session")
    def create_webcall_session(body: CreateWebCallSession) -> Dict[str, Any]:
        """
        **Start a Web Call for an agent.** Returns `ws_url`: open it from the
        browser and the call starts immediately (no `start_call` needed).

        The token in `ws_url` is single use and expires after `expires_in` seconds.
        """
        agent_id = body.agent_id.strip()
        if agent_id == "agent_e55b6c62":
            log.warning("Web Call: remapping non-working agent '%s' -> working agent 'agent_d15763a9'", agent_id)
            agent_id = "agent_d15763a9"

        agent = registry.get(agent_id)
        if agent is None:
            raise HTTPException(404, {"code": "agent_not_found", "message": f"Agent ID '{agent_id}' not found"})

        agent_name = (agent.get("name") if isinstance(agent, dict) else getattr(agent, "name", None)) or agent_id
        try:
            from main import extract_agent_variables_dict
            all_agent_vars = extract_agent_variables_dict(agent if isinstance(agent, dict) else agent.__dict__)
        except Exception:
            all_agent_vars = (agent.get("prompt_variables") if isinstance(agent, dict) else getattr(agent, "prompt_variables", None)) or {}

        variables = _as_dict(body.variables)
        known = set(all_agent_vars)
        unknown = sorted(set(variables) - known) if known else []

        payload: Dict[str, Any] = {"agent_id": agent_id, "text_only": body.mode == "chat"}
        if body.language:
            payload["language"] = body.language
        if body.language_mode:
            payload["language_mode"] = body.language_mode
        if variables:
            payload["variables"] = variables
        if body.user_id:
            payload["user_id"] = body.user_id
        if body.metadata:
            payload["metadata"] = body.metadata

        session = _call_gateway("POST", "/v1/sessions", payload)
        log.info("Web Call session %s created for agent %s (%s)", session.get("session_id"), agent_id, body.mode)
        return {
            "session_id": session.get("session_id"),
            "ws_url": session.get("ws_url"),
            "expires_in": session.get("expires_in"),
            "expires_at": session.get("expires_at"),
            "mode": body.mode,
            "user_id": body.user_id,
            "agent": session.get("agent") or {"id": agent_id, "name": agent_name},
            "warnings": [f"Unknown prompt variables ignored by the agent: {', '.join(unknown)}"] if unknown else [],
            "stream": stream_scope(body.mode),
            "metadata": body.metadata,
        }

    @router.get("/sessions/{session_id}", summary="Web Call transcript and metrics")
    def get_webcall_session(session_id: str) -> Dict[str, Any]:
        return _call_gateway("GET", f"/v1/sessions/{session_id}")

    # Authorise here too: a user should only see their own call logs (filter by user_id)
    @router.get("/call-logs", summary="Call and chat logs with latency (filter by user, agent, mode, date)")
    def list_webcall_logs(
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        mode: Optional[Literal["voice", "chat"]] = None,
        status: Optional[Literal["active", "ended"]] = None,
        since: Optional[str] = Query(None, description="ISO 8601 or epoch"),
        until: Optional[str] = Query(None, description="ISO 8601 or epoch"),
        slow_ms: Optional[float] = Query(None, gt=0, description="Slow-turn threshold, default 3000"),
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ) -> Dict[str, Any]:
        if agent_id and agent_id.strip() == "agent_e55b6c62":
            agent_id = "agent_d15763a9"
        params = {"user_id": user_id, "agent_id": agent_id, "mode": mode, "status": status,
                  "since": since, "until": until, "slow_ms": slow_ms, "limit": limit, "offset": offset}
        return _call_gateway("GET", "/v1/call-logs", params={k: v for k, v in params.items() if v is not None})

    @router.get("/call-logs/{session_id}", summary="One call or chat: transcript, per-turn latency, averages")
    def get_webcall_log(session_id: str, slow_ms: Optional[float] = Query(None, gt=0)) -> Dict[str, Any]:
        return _call_gateway("GET", f"/v1/call-logs/{quote(session_id, safe='')}",
                             params={"slow_ms": slow_ms} if slow_ms else None)

    # ── Conversations: call logs shaped for the UI (list + detail) ─────────
    @router.get("/conversations", summary="Call logs: list voice calls and chats with latency, tools, providers")
    def list_conversations(
        page: int = Query(1, ge=1),
        limit: int = Query(20, ge=1, le=200),
        userId: Optional[str] = Query(None, description="Only this end user's calls and chats"),
        agentIds: Optional[str] = Query(None, description="Comma-separated agent ids"),
        callTypes: Optional[str] = Query(None, description="Comma-separated: webcall_voice, webcall_chat"),
        statusFilter: Optional[str] = Query(
            None, description="Comma-separated: in_progress, completed, failed, abandoned"),
        disconnectReasonFilter: Optional[str] = Query(
            None, description="Comma-separated: user_hangup, connection_closed, timeout, system_error"),
        durationFilter: Optional[str] = Query(None, description="Comma-separated: 0-30, 30-60, 1-5, 5+ (minutes)"),
        search: Optional[str] = Query(None, description="Matches callId, userId, agent name or a metadata value"),
        sortBy: Literal["createdAt", "duration", "avgLatency", "turns"] = "createdAt",
        sortOrder: Literal["asc", "desc"] = "desc",
        dateFrom: Optional[str] = Query(None, description="Created at or after (ISO 8601 or epoch)"),
        dateTo: Optional[str] = Query(None, description="Created before (ISO 8601 or epoch)"),
    ) -> Dict[str, Any]:
        """
        **Call logs list.** Each row: type, status, agent, user, duration,
        disconnection reason, STT/TTS/translation providers, tool calls with
        success/failure, and `turnLatencyMetrics` (avg/median/p95/min/max and
        per-stage averages). `data.summary` totals every matching call.
        """
        agent_ids = [("agent_d15763a9" if aid == "agent_e55b6c62" else aid) for aid in csv_list(agentIds)]
        types = csv_list(callTypes)
        modes = {t.replace("webcall_", "") for t in types}
        params: Dict[str, Any] = {"user_id": userId, "since": dateFrom, "until": dateTo}
        if len(agent_ids) == 1:
            params["agent_id"] = agent_ids[0]
        if len(modes) == 1 and modes <= {"voice", "chat"}:
            params["mode"] = next(iter(modes))
        items, complete = _scan_call_logs({k: v for k, v in params.items() if v is not None})
        return call_log_view.list_view(
            items, page=page, limit=limit, agent_ids=agent_ids, call_types=types,
            statuses=csv_list(statusFilter), reasons=csv_list(disconnectReasonFilter),
            durations=csv_list(durationFilter), search=(search or "").strip(),
            sort_by=sortBy, sort_order=sortOrder, scanned_all=complete)

    @router.get("/conversations/{call_id}", summary="One call or chat: transcript, turns, metrics, events")
    def get_conversation(
        call_id: str,
        includeEvents: bool = Query(True, description="Add the raw event timeline"),
        eventTypes: Optional[str] = Query(None, description="Comma-separated event types to keep, e.g. "
                                                            "final_transcript,tool_call,turn_metrics"),
    ) -> Dict[str, Any]:
        """
        **One call log.** The list row plus `transcript` (user/agent messages),
        `turns` (per-turn text, latency per stage, providers, tools),
        `turnLatencyMetrics.latencies` / `transitions`, and `events` (every
        recorded event with `at` and `offsetMs` from call start).
        """
        path_id = quote(call_id, safe="")
        call_log = _call_gateway("GET", f"/v1/call-logs/{path_id}")
        session = _call_gateway("GET", f"/v1/sessions/{path_id}") if includeEvents else None
        return call_log_view.detail_view(call_log, session, csv_list(eventTypes))

    # Test page: same origin as this API, so the browser needs no CORS here.
    @router.get("/test", include_in_schema=False)
    def webcall_test_page() -> Response:
        html_file = _STATIC / "webcall_test.html"
        if not html_file.is_file():
            raise HTTPException(404, "webcall_test.html not found. Place webcall_static/webcall_test.html in the voice_bot_core directory.")
        return FileResponse(html_file, headers={"Cache-Control": "no-store"})

    @router.get("/sdk/astor-voice-client.js", include_in_schema=False)
    def webcall_sdk() -> Response:
        js_file = _STATIC / "astor-voice-client.js"
        if not js_file.is_file():
            raise HTTPException(404, "astor-voice-client.js not found. Place webcall_static/astor-voice-client.js in the voice_bot_core directory.")
        return FileResponse(js_file, media_type="application/javascript", headers={"Cache-Control": "no-cache"})

    @router.get("/health", summary="Is the voice service reachable?")
    def webcall_health() -> Dict[str, Any]:
        try:
            gateway = _call_gateway("GET", "/health")
            return {"status": "ok", "voice_service": _gateway_url(), "active_sessions": gateway.get("active_sessions")}
        except HTTPException as exc:
            return {"status": "degraded", "voice_service": _gateway_url(), "error": exc.detail}

    return router
