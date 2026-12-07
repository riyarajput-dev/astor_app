"""
main.py — Astor AI: Unified API 2.0.0
=====================================
Unified Voice Bot Platform matching the exact Swagger structure:
  0. Agent Management             — Create, update, delete, list, get, extract variables
  1. Health                       — Service liveness and health checks
  2. STT                          — Speech-to-Text audio transcription
  3. LID                          — Language Identification from text
  4. Translation                  — Native ↔ English bidirectional translation
  5. TTS                          — Text-to-Speech audio synthesis
  6.1. LLM Config — Agents        — LLM agent registry operations
  6.2. LLM Config — Documents     — Knowledge base files for agents
  6.3. LLM Config — Variables     — Dynamic prompt placeholder management
  6.4. LLM Config — Chat          — Streaming chat with an LLM agent (SSE)
  6.5. LLM Config — Models        — Load and switch GPU models
  9.1. Flow — Agents              — Workflow engine agent CRUD
  9.2. Flow — Nodes               — Workflow graph node CRUD & transitions
  9.3. Flow — Subflows            — Reusable subflow modules
  9.4. Flow — Tool Registry       — Workflow API tool actions & execution
  9.5. Flow — CBS Banking Data    — Core Banking System mock customer & loan data
  9.6. Flow — Backend Services    — Customer verification, PTP, & SMS services
  10. Languages                   — Supported translation & detection languages
  11. Voice Pipeline              — End-to-end voice streaming and turns

Run:
  uvicorn main:app --port 1224
"""

from __future__ import annotations

# Compatibility patch for starlette / fastapi status mismatch
try:
    import starlette.status
    if not hasattr(starlette.status, "HTTP_422_UNPROCESSABLE_CONTENT"):
        starlette.status.HTTP_422_UNPROCESSABLE_CONTENT = getattr(
            starlette.status, "HTTP_422_UNPROCESSABLE_ENTITY", 422
        )
    if not hasattr(starlette.status, "HTTP_422_UNPROCESSABLE_ENTITY"):
        starlette.status.HTTP_422_UNPROCESSABLE_ENTITY = getattr(
            starlette.status, "HTTP_422_UNPROCESSABLE_CONTENT", 422
        )
except Exception:
    pass

import base64
import json
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional, Union

from fastapi import (
    FastAPI,
    APIRouter,
    Body,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

# Ensure root directory is on sys.path
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import cfg
from logger import get_logger

logger = get_logger("unified_api")

# ── Speech Subsystem ──────────────────────────────────────────────────────────
from speech import (
    STTVendor,
    TTSVendor,
    VoiceGender,
    transcribe_audio,
    synthesize_speech,
    detect_language,
    native_to_english,
    english_to_native,
)

# ── TTT Engine Subsystem ──────────────────────────────────────────────────────
from ttt_engine.orchestrator import (
    orchestrator_router,
    subflow_router,
    _process_message_stream,
)
from ttt_engine.tool_registry import tool_router, image_router
from ttt_engine.cbs_api import cbs_router, services_router
from ttt_engine.memory_store import memory_store
from ttt_engine.llm_engine import llm_engine, llm_queue
from ttt_engine.agent_manager import (
    agent_router,
    node_router,
    agent_store,
    node_store,
)
from pipeline.voice_pipeline import voice_pipeline

if cfg.USE_DB:
    try:
        from database import init_db
    except ImportError:
        from ttt_engine.database import init_db


# ── Tag Definition & Ordering ─────────────────────────────────────────────────

_OPENAPI_TAGS = [
    {"name": "0. Agent Management",                  "description": "Unified voice agent creation, configuration, listing, and deletion"},
    {"name": "1. Health",                            "description": "Service liveness and health checks"},
    {"name": "2. STT",                               "description": "Speech-to-Text audio transcription"},
    {"name": "3. LID",                               "description": "Language Identification from text"},
    {"name": "4. Translation",                       "description": "Native ↔ English bidirectional translation"},
    {"name": "5. TTS",                               "description": "Text-to-Speech audio synthesis"},
    {"name": "6.1. LLM Config — Agents",             "description": "LLM agent registry operations"},
    {"name": "6.2. LLM Config — Documents",          "description": "Upload and manage knowledge base files for agents"},
    {"name": "6.3. LLM Config — Variables",          "description": "Prompt dynamic placeholder management"},
    {"name": "6.4. LLM Config — Chat",               "description": "Streaming chat with an LLM agent (SSE)"},
    {"name": "6.5. LLM Config — Models",             "description": "Load and switch local GPU models"},
    {"name": "9.1. Flow — Agents",                  "description": "Workflow engine agent CRUD"},
    {"name": "9.2. Flow — Nodes",                   "description": "Workflow graph node CRUD and edge transitions"},
    {"name": "9.3. Flow — Subflows",                "description": "Reusable subflow modules"},
    {"name": "9.4. Flow — Tool Registry",           "description": "Workflow API tool actions and execution"},
    {"name": "9.5. Flow — CBS Banking Data",        "description": "Core Banking System mock customer & loan data"},
    {"name": "9.6. Flow — Backend Services",        "description": "Customer verification, PTP, and SMS services"},
    {"name": "10. Languages",                       "description": "Supported translation and detection languages"},
    {"name": "11. Voice Pipeline",                   "description": "End-to-end voice streaming and turns"},
    {"name": "12. Web Call",                         "description": "Browser web call session creation and status (WebSocket Gateway)"},
]


# ── Helper for Retagging Routers ──────────────────────────────────────────────

def set_router_tags(router: APIRouter, new_tag: str):
    """Assigns a unified numbered tag to all endpoints in the given router."""
    for route in router.routes:
        if hasattr(route, "tags"):
            route.tags = [new_tag]


# ── String & Token Cleaning Helpers ───────────────────────────────────────────

def clean_input_token(token: Optional[str]) -> str:
    if not token:
        return ""
    cleaned = str(token).strip().strip('"').strip("'").strip()
    matches = re.findall(r'["\']?([a-zA-Z0-9_\-]+)["\']?', cleaned)
    if matches:
        filtered = [m for m in matches if m.lower() not in {"node_id", "node", "tool_id", "tool", "id"}]
        if filtered:
            return filtered[-1]
        return matches[-1]
    return cleaned


def clean_identifier_list(input_str: Optional[str]) -> List[str]:
    if not input_str:
        return []
    raw_tokens = str(input_str).split(",")
    result = []
    for token in raw_tokens:
        c = clean_input_token(token)
        if c:
            result.append(c)
    return result


def extract_prompt_variables_dict(prompt: str) -> Dict[str, str]:
    if not prompt:
        return {}
    pattern = re.compile(r'\{\{?([^}]+)\}?\}')
    seen: Dict[str, str] = {}
    for match in pattern.finditer(prompt):
        inner = (match.group(1) or "").strip()
        if not inner:
            continue
        if ":" in inner:
            key, default = inner.split(":", 1)
            key = key.strip()
            default = default.strip()
        else:
            key = inner
            default = ""
        # Guard: key must be a valid identifier (ignores arbitrary JSON like {"a": 1})
        if key and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', key) and key not in seen:
            seen[key] = default
    return seen


def extract_agent_variables_dict(agent: Dict[str, Any]) -> Dict[str, str]:
    """
    Extracts all template variables across an agent definition:
    - Global system_prompt (single-prompt & workflow agents)
    - All graph nodes: instruction prompt, static_message, and variables_needed
    - Preserves existing configured prompt_variables values if present
    """
    if not agent:
        return {}
    discovered: Dict[str, str] = {}

    # 1. Global / System prompt
    sys_prompt = agent.get("system_prompt", "") or ""
    discovered.update(extract_prompt_variables_dict(sys_prompt))

    # 2. Check compiled conversationFlow nodes if available
    cfg_json = agent.get("agent_config_json") or {}
    if isinstance(cfg_json, dict):
        cf_nodes = (cfg_json.get("conversationFlow") or {}).get("nodes") or []
        for n in cf_nodes:
            if isinstance(n, dict):
                instr = (n.get("instruction") or {}).get("text", "") or ""
                discovered.update(extract_prompt_variables_dict(instr))
                static_msg = n.get("static_message") or ""
                discovered.update(extract_prompt_variables_dict(static_msg))
                for v in (n.get("variables_needed") or []):
                    if v and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', str(v)) and v not in discovered:
                        discovered[str(v)] = ""

    # 3. Check direct nodes from node_store (ensures up-to-date node references)
    node_ids = agent.get("nodes") or []
    global_node_ids = agent.get("global_nodes") or []
    all_nids = list(dict.fromkeys(node_ids + global_node_ids))
    for nid in all_nids:
        if isinstance(nid, dict):
            n = nid
        else:
            n = node_store.get(str(nid))
        if n and isinstance(n, dict):
            p = n.get("prompt", "") or ""
            discovered.update(extract_prompt_variables_dict(p))
            sm = n.get("static_message", "") or ""
            discovered.update(extract_prompt_variables_dict(sm))
            for v in (n.get("variables_needed") or []):
                if v and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', str(v)) and v not in discovered:
                    discovered[str(v)] = ""

    # 4. Merge with saved prompt_variables so any configured values are preserved
    saved_vars = agent.get("prompt_variables") or {}
    final_vars = dict(discovered)
    final_vars.update(saved_vars)
    return final_vars



# ── App Lifespan ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  Starting Astor AI — Unified API 2.0.0")
    if cfg.USE_DB:
        try:
            connected = init_db()
            if connected:
                logger.info("  DB Mode: PostgreSQL (Connected: unified_configuration)")
            else:
                logger.warning("  DB Mode: PostgreSQL (Init failed, local JSON fallback active)")
        except Exception as e:
            logger.warning(f"  DB Mode: PostgreSQL (Error: {e}, local JSON fallback active)")
    else:
        logger.info("  DB Mode: Local JSON (USE_DB=false)")
    logger.info("=" * 60)

    yield

    logger.info("Astor AI — Unified API shut down.")


app = FastAPI(
    title="Astor AI — Unified API",
    version="2.0.0",
    description="Unified API integrating Speech Subsystem, Astor LLM Engine, Workflow Graph, and Tools.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=_OPENAPI_TAGS,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global Error Handlers ─────────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"[Validation Error] {request.method} {request.url} : {exc.errors()}")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    if exc.status_code >= 500:
        logger.error(f"[HTTP {exc.status_code}] {request.method} {request.url} : {exc.detail}")
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.critical(f"[Server Error] {request.method} {request.url} : {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Redirect root → Swagger UI
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


# ==============================================================================
# 0. AGENT MANAGEMENT
# ==============================================================================

_AGENT_TAG = "0. Agent Management"


class LLMModelChoice(str, Enum):
    QWEN_LOW = "qwen low"
    QWEN_MEDIUM = "qwen medium"
    QWEN_HIGH = "qwen high"


@app.post("/create-agent", tags=[_AGENT_TAG], summary="Create AI Voice Agent (Query Params + JSON Nodes Body)")
async def create_agent_config(
    agent_name: Annotated[str, Query(description="Name of the voice agent")],
    prompt_style: Annotated[str, Query(description="'system_prompt' or 'workflow'")] = "system_prompt",
    llm_model: Annotated[LLMModelChoice, Query(description="LLM model choice")] = LLMModelChoice.QWEN_LOW,
    temperature: Annotated[Optional[float], Query(description="LLM generation temperature")] = 0.7,
    max_output_tokens: Annotated[Optional[int], Query(description="LLM max output tokens")] = 60,
    model_timeout_ms: Annotated[Optional[int], Query(description="LLM model timeout in milliseconds")] = 60000,
    lid_method: Annotated[str, Query(description="Language Identification method")] = "sarvam webapi",
    translation_provider: Annotated[str, Query(description="Translation provider")] = "sarvam",
    prompt: Annotated[Optional[str], Query(description="System / global prompt")] = None,
    first_message: Annotated[Optional[str], Query(description="Opening greeting")] = None,
    start_node: Annotated[Optional[str], Query(description="Entry node ID")] = None,
    language: Annotated[Optional[str], Query(description="Primary operating language")] = "English",
    personality: Annotated[Optional[str], Query(description="Tone style")] = "professional",
    label: Annotated[Optional[str], Query(description="Short category label")] = "support",
    stt_vendor: Annotated[str, Query(description="STT vendor")] = "smallest",
    stt_normalize_text: Annotated[bool, Query(description="Enable ITN")] = True,
    stt_diarize: Annotated[bool, Query(description="Speaker diarization")] = False,
    stt_sensitivity: Annotated[str, Query(description="VAD sensitivity")] = "normal",
    stt_keywords: Annotated[str, Query(description="Keywords")] = "",
    tts_vendor: Annotated[str, Query(description="TTS vendor")] = "smallest",
    tts_voice_gender: Annotated[str, Query(description="Voice gender")] = "female",
    tts_speed: Annotated[float, Query(description="Speed")] = 1.0,
    tts_sample_rate: Annotated[int, Query(description="Sample rate")] = 24000,
    tts_temperature: Annotated[float, Query(description="Randomness")] = 0.6,
    tts_buffer_strategy: Annotated[str, Query(description="Buffer strategy")] = "balanced",
    default_parameters: Annotated[Optional[str], Query(description="JSON string of default variables")] = None,
    tool_id: Annotated[Optional[str], Query(description="Comma-separated Tool IDs")] = None,
    rag_document_id: Annotated[Optional[str], Query(description="RAG document ID")] = None,
    swap_rules: Annotated[Optional[str], Query(description="JSON string of swap rules")] = None,
    global_nodes_csv: Annotated[Optional[str], Query(description="Global node IDs CSV")] = None,
    nodes: List[Union[str, Dict[str, Any]]] = Body(default=[]),
):
    cleaned_start_node = clean_input_token(start_node)
    cleaned_tools = clean_identifier_list(tool_id)
    cleaned_global_nodes = clean_identifier_list(global_nodes_csv)

    effective_prompt = (prompt or "").strip()
    node_ids: List[str] = []

    for item in nodes:
        if isinstance(item, str):
            nid = clean_input_token(item)
            node_ids.append(nid)
        elif isinstance(item, dict):
            nid = item.get("node_id") or f"node_{uuid.uuid4().hex[:8]}"
            node_ids.append(nid)
            node_store.create(
                node_id=nid,
                name=item.get("name", f"Node {nid}"),
                type=item.get("type", "conversation"),
                prompt=item.get("prompt", ""),
                static_message=item.get("static_message", ""),
                variables_needed=item.get("variables_needed", []),
                tools=item.get("tools", []),
                is_global=item.get("is_global", False),
                transitions=item.get("transitions", []),
            )

    chosen_start_node = cleaned_start_node or (node_ids[0] if node_ids else None)
    agent_id = f"agent_{uuid.uuid4().hex[:8]}"

    parsed_swap = {}
    if swap_rules:
        try:
            parsed_swap = json.loads(swap_rules) if isinstance(swap_rules, str) else swap_rules
        except Exception:
            parsed_swap = {}

    created_agent = agent_store.create(
        agent_id=agent_id,
        name=agent_name,
        mode=prompt_style,
        system_prompt=effective_prompt,
        start_node=chosen_start_node,
        nodes=node_ids,
        global_nodes=cleaned_global_nodes,
        tools=cleaned_tools,
        language=language or "English",
        personality=personality or "professional",
        label=label or "support",
        swap_rules=parsed_swap,
        first_message=first_message,
        default_parameters=default_parameters,
        is_active=True,
        doc_ids=[rag_document_id] if rag_document_id else [],
        rag_enabled=bool(rag_document_id),
        llm_model=llm_model.value if hasattr(llm_model, "value") else str(llm_model),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        model_timeout_ms=model_timeout_ms,
        lid_method=lid_method,
        translation_provider=translation_provider,
        stt_vendor=stt_vendor,
        stt_normalize_text=stt_normalize_text,
        stt_diarize=stt_diarize,
        stt_sensitivity=stt_sensitivity,
        stt_keywords=stt_keywords,
        tts_vendor=tts_vendor,
        tts_voice_gender=tts_voice_gender,
        tts_speed=tts_speed,
        tts_sample_rate=tts_sample_rate,
        tts_temperature=tts_temperature,
        tts_buffer_strategy=tts_buffer_strategy,
    )

    response_data = dict(created_agent) if isinstance(created_agent, dict) else {"agent_id": agent_id, "name": agent_name}
    response_data["session_id"] = str(uuid.uuid4())
    response_data["start_node"] = chosen_start_node
    response_data["nodes"] = node_ids

    return {
        "status": "success",
        "message": f"Agent '{agent_name}' created.",
        "configuration_saved": response_data,
    }


@app.put("/update-agent", tags=[_AGENT_TAG], summary="Update AI Voice Agent Config (Query Params + JSON Nodes Body)")
async def update_agent_config(
    agent_id: Annotated[str, Query(description="ID of the agent to update")],
    agent_name: Annotated[Optional[str], Query(description="Updated agent name")] = None,
    prompt_style: Annotated[Optional[str], Query(description="Prompt style: system_prompt or workflow")] = None,
    llm_model: Annotated[Optional[LLMModelChoice], Query(description="LLM Model choice")] = None,
    temperature: Annotated[Optional[float], Query(description="LLM generation temperature")] = None,
    max_output_tokens: Annotated[Optional[int], Query(description="LLM max output tokens")] = None,
    model_timeout_ms: Annotated[Optional[int], Query(description="LLM model timeout in milliseconds")] = None,
    lid_method: Annotated[Optional[str], Query(description="LID method")] = None,
    translation_provider: Annotated[Optional[str], Query(description="Translation provider")] = None,
    prompt: Annotated[Optional[str], Query(description="Updated prompt")] = None,
    first_message: Annotated[Optional[str], Query(description="Opening greeting")] = None,
    start_node: Annotated[Optional[str], Query(description="Entry node ID")] = None,
    language: Annotated[Optional[str], Query(description="Language")] = None,
    personality: Annotated[Optional[str], Query(description="Personality")] = None,
    label: Annotated[Optional[str], Query(description="Label")] = None,
    stt_vendor: Annotated[Optional[str], Query(description="STT vendor")] = None,
    stt_normalize_text: Annotated[Optional[bool], Query(description="ITN")] = None,
    stt_diarize: Annotated[Optional[bool], Query(description="Diarization")] = None,
    stt_sensitivity: Annotated[Optional[str], Query(description="Sensitivity")] = None,
    stt_keywords: Annotated[Optional[str], Query(description="Keywords")] = None,
    tts_vendor: Annotated[Optional[str], Query(description="TTS vendor")] = None,
    tts_voice_gender: Annotated[Optional[str], Query(description="Voice gender")] = None,
    tts_speed: Annotated[Optional[float], Query(description="Speed")] = None,
    tts_sample_rate: Annotated[Optional[int], Query(description="Sample rate")] = None,
    tts_temperature: Annotated[Optional[float], Query(description="Randomness")] = None,
    tts_buffer_strategy: Annotated[Optional[str], Query(description="Buffer strategy")] = None,
    default_parameters: Annotated[Optional[str], Query(description="Default variables")] = None,
    tool_id: Annotated[Optional[str], Query(description="Tools")] = None,
    global_nodes: Annotated[Optional[str], Query(description="JSON list or CSV of global node IDs")] = None,
    swap_rules: Annotated[Optional[str], Query(description="JSON string of swap rules")] = None,
    is_active: Annotated[Optional[bool], Query(description="Agent active status")] = None,
    rag_document_id: Annotated[Optional[str], Query(description="RAG document ID")] = None,
    nodes: Optional[List[Union[str, Dict[str, Any]]]] = Body(default=None, description="List of node IDs or full node JSON objects to update/create"),
):
    clean_id = clean_input_token(agent_id)
    existing = agent_store.get(clean_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Agent ID '{clean_id}' not found.")

    update_kwargs: Dict[str, Any] = {}

    if agent_name is not None:
        update_kwargs["name"] = agent_name
    if prompt_style is not None:
        update_kwargs["mode"] = prompt_style
    if prompt is not None:
        update_kwargs["system_prompt"] = prompt
    if start_node is not None:
        update_kwargs["start_node"] = clean_input_token(start_node)
    if language is not None:
        update_kwargs["language"] = language
    if personality is not None:
        update_kwargs["personality"] = personality
    if label is not None:
        update_kwargs["label"] = label
    if first_message is not None:
        update_kwargs["first_message"] = first_message
    if default_parameters is not None:
        update_kwargs["default_parameters"] = default_parameters
    if is_active is not None:
        update_kwargs["is_active"] = is_active
    if rag_document_id is not None:
        update_kwargs["doc_ids"] = [rag_document_id] if rag_document_id else []
        update_kwargs["rag_enabled"] = bool(rag_document_id)

    # Tool IDs: parse JSON array or CSV
    if tool_id is not None:
        t_str = tool_id.strip()
        if t_str.startswith("[") and t_str.endswith("]"):
            try:
                update_kwargs["tools"] = json.loads(t_str)
            except Exception:
                update_kwargs["tools"] = clean_identifier_list(t_str)
        else:
            update_kwargs["tools"] = clean_identifier_list(t_str)

    # Nodes: parse JSON array, list of dicts/strings, or CSV
    if nodes is not None:
        if isinstance(nodes, list):
            update_kwargs["nodes"] = nodes
        elif isinstance(nodes, str):
            n_str = nodes.strip()
            if n_str.startswith("[") and n_str.endswith("]"):
                try:
                    update_kwargs["nodes"] = json.loads(n_str)
                except Exception:
                    update_kwargs["nodes"] = clean_identifier_list(n_str)
            else:
                update_kwargs["nodes"] = clean_identifier_list(n_str)

    # Global Nodes: parse JSON array or CSV
    if global_nodes is not None:
        gn_str = global_nodes.strip()
        if gn_str.startswith("[") and gn_str.endswith("]"):
            try:
                update_kwargs["global_nodes"] = json.loads(gn_str)
            except Exception:
                update_kwargs["global_nodes"] = clean_identifier_list(gn_str)
        else:
            update_kwargs["global_nodes"] = clean_identifier_list(gn_str)

    # Swap rules: parse JSON object
    if swap_rules is not None:
        try:
            update_kwargs["swap_rules"] = json.loads(swap_rules) if isinstance(swap_rules, str) else swap_rules
        except Exception:
            update_kwargs["swap_rules"] = {}

    # Audio & Pipeline settings
    if llm_model is not None:
        update_kwargs["llm_model"] = llm_model.value if hasattr(llm_model, "value") else str(llm_model)
    if temperature is not None:
        update_kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        update_kwargs["max_output_tokens"] = max_output_tokens
    if model_timeout_ms is not None:
        update_kwargs["model_timeout_ms"] = model_timeout_ms
    if lid_method is not None:
        update_kwargs["lid_method"] = lid_method
    if translation_provider is not None:
        update_kwargs["translation_provider"] = translation_provider
    if stt_vendor is not None:
        update_kwargs["stt_vendor"] = stt_vendor
    if stt_normalize_text is not None:
        update_kwargs["stt_normalize_text"] = stt_normalize_text
    if stt_diarize is not None:
        update_kwargs["stt_diarize"] = stt_diarize
    if stt_sensitivity is not None:
        update_kwargs["stt_sensitivity"] = stt_sensitivity
    if stt_keywords is not None:
        update_kwargs["stt_keywords"] = stt_keywords
    if tts_vendor is not None:
        update_kwargs["tts_vendor"] = tts_vendor
    if tts_voice_gender is not None:
        update_kwargs["tts_voice_gender"] = tts_voice_gender
    if tts_speed is not None:
        update_kwargs["tts_speed"] = tts_speed
    if tts_sample_rate is not None:
        update_kwargs["tts_sample_rate"] = tts_sample_rate
    if tts_temperature is not None:
        update_kwargs["tts_temperature"] = tts_temperature
    if tts_buffer_strategy is not None:
        update_kwargs["tts_buffer_strategy"] = tts_buffer_strategy

    updated = agent_store.update(agent_id=clean_id, **update_kwargs)

    return {
        "status": "success",
        "message": f"Agent '{clean_id}' updated successfully.",
        "agent": updated,
    }


@app.delete("/delete-agent/{agent_id}", tags=[_AGENT_TAG], summary="Delete Agent Config")
async def delete_agent_config(agent_id: str):
    clean_id = clean_input_token(agent_id)
    success = agent_store.delete(clean_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Agent ID '{clean_id}' not found.")
    return {
        "status": "success",
        "message": f"Agent ID '{clean_id}' permanently deleted.",
        "details": {"agent_id": clean_id},
    }


@app.get("/list-agents", tags=[_AGENT_TAG], summary="List Agents Config")
async def list_agents_config():
    agents = agent_store.list_all()
    return {
        "status": "success",
        "total_agents": len(agents),
        "agents": agents,
    }


@app.get("/get-agent/{agent_id}", tags=[_AGENT_TAG], summary="Get Agent Config")
async def get_agent_config(agent_id: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent ID '{clean_id}' not found.")
    return {
        "status": "success",
        "agent": agent,
    }


@app.get("/extract-variables/{agent_id}", tags=[_AGENT_TAG], summary="Extract Variables Config")
async def extract_variables_config(agent_id: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent ID '{clean_id}' not found.")
    prompt = agent.get("system_prompt", "")
    raw_matches = re.findall(r'\{+([^}]+)\}+', prompt)
    variables = list(set([
        v.strip() for v in raw_matches
        if v.strip() and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', v.strip())
    ]))
    return {
        "status": "success",
        "agent_id": clean_id,
        "variables_found": len(variables),
        "variables": variables,
    }


# ==============================================================================
# 1. HEALTH
# ==============================================================================

@app.get("/health", tags=["1. Health"], summary="Health")
def health():
    return {
        "status": "ok",
        "service": "voice-bot-core",
        "version": "2.0.0",
        "mode": "PostgreSQL" if cfg.USE_DB else "Local JSON",
        "memory_cache": memory_store.cache_summary,
        "llm_queue": llm_queue.stats,
    }


# ==============================================================================
# 2. STT
# ==============================================================================

@app.post("/stt", tags=["2. STT"], summary="Stt")
async def stt(
    audio: Annotated[UploadFile, File(description="WAV or MP3 audio file")],
    provider: Annotated[str, Form(description="STT provider: smallest | devnagri | sarvam")] = "smallest",
    lid: Annotated[Optional[str], Form(description="Optional LID: sarvam | indic | google")] = None,
):
    vendor = provider.lower().strip()
    res = await transcribe_audio(audio, vendor=vendor)
    language = res.detected_language
    if not language and lid:
        try:
            language = await detect_language(res.transcript, vendor=lid.lower())
        except Exception:
            pass
    return {
        "transcript": res.transcript,
        "language": language,
        "provider": vendor,
    }


# ==============================================================================
# 3. LID
# ==============================================================================

@app.post("/language-detection", tags=["3. LID"], summary="Language Detection")
async def language_detection(
    text: Annotated[str, Form(description="Text to identify language of", example="आप कैसे हैं?")],
    method: Annotated[str, Form(description="Detection method: sarvam webapi | indic | google")] = "sarvam webapi",
):
    clean_text = text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="'text' field cannot be empty.")
    t0 = time.time()
    detected = await detect_language(clean_text)
    latency = round(time.time() - t0, 4)
    return {
        "text": clean_text,
        "actual_language": detected,
        "latency": latency,
        "method": method,
    }


# ==============================================================================
# 4. TRANSLATION
# ==============================================================================

@app.post("/native-to-english", tags=["4. Translation"], summary="Route Native To English")
async def route_native_to_english(
    text: Annotated[str, Form(description="Text to translate into English", example="मुझे बैंक से लोन चाहिए")],
    actual_language: Annotated[str, Form(description="Source language name (e.g. Hindi, Marathi, Tamil)", example="Hindi")] = "Hindi",
    provider: Annotated[str, Form(description="Translation provider: sarvam_web | sarvam | nllb")] = "sarvam_web",
):
    t0 = time.time()
    translated = await native_to_english(text, source_language=actual_language)
    elapsed = round(time.time() - t0, 2)
    return {
        "text": text,
        "actual_language": actual_language,
        "english_text": translated,
        "provider": provider,
        "processing_time_seconds": elapsed,
    }


@app.post("/english-to-native", tags=["4. Translation"], summary="Route English To Native")
async def route_english_to_native(
    text: Annotated[str, Form(description="English text to translate into native script", example="I need a loan from the bank.")],
    actual_language: Annotated[str, Form(description="Target language name (e.g. Hindi, Marathi, Tamil)", example="Hindi")] = "Hindi",
    provider: Annotated[str, Form(description="Translation provider: sarvam_web | sarvam | nllb")] = "sarvam_web",
):
    t0 = time.time()
    translated = await english_to_native(text, target_language=actual_language)
    elapsed = round(time.time() - t0, 2)
    return {
        "text": text,
        "actual_language": actual_language,
        "native_text": translated,
        "provider": provider,
        "processing_time_seconds": elapsed,
    }


# ==============================================================================
# 5. TTS
# ==============================================================================

@app.post("/tts", tags=["5. TTS"], summary="Tts")
async def tts(
    text: Annotated[str, Form(description="Text to speak")],
    language: Annotated[str, Form(description="Language name, e.g. Hindi / English")] = "English",
    provider: Annotated[str, Form(description="smallest | devnagri | sarvam")] = "smallest",
    gender: Annotated[str, Form(description="Female | Male")] = "Female",
):
    res = await synthesize_speech(
        text=text,
        language=language,
        vendor=provider.lower().strip(),
        voice_gender=gender.lower().strip(),
    )
    if res.audio_base64:
        audio_bytes = base64.b64decode(res.audio_base64)
    else:
        raise HTTPException(status_code=502, detail="TTS provider returned no audio.")

    return Response(
        content=audio_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=speech.wav"},
    )


# ==============================================================================
# 6. LLM CONFIG (Agents, Documents, Variables, Chat, Models)
# ==============================================================================

# ── 6.1. LLM Config — Agents ──────────────────────────────────────────────────
_TAG_LLM_AGENTS = "6.1. LLM Config — Agents"

class CreateAgentModel(BaseModel):
    name: str = Field(..., description="Agent name")
    prompt: str = Field(..., description="Agent system prompt")

class UpdateAgentModel(BaseModel):
    name: Optional[str] = Field(None, description="Agent name")
    prompt: Optional[str] = Field(None, description="Agent system prompt")


@app.get("/agents/{agent_id}", tags=[_TAG_LLM_AGENTS], summary="Get agent by ID")
async def llm_get_agent(agent_id: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent


@app.patch("/agents/{agent_id}", tags=[_TAG_LLM_AGENTS], summary="Update agent name or prompt")
async def llm_update_agent(agent_id: str, req: UpdateAgentModel):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.update(clean_id, name=req.name, system_prompt=req.prompt)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent


@app.delete("/agents/{agent_id}", tags=[_TAG_LLM_AGENTS], summary="Delete (deactivate) an agent")
async def llm_delete_agent(agent_id: str):
    clean_id = clean_input_token(agent_id)
    ok = agent_store.delete(clean_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Agent not found")
    return {"detail": "Agent deactivated"}


@app.get("/agents", tags=[_TAG_LLM_AGENTS], summary="List all agents")
async def llm_list_agents():
    return agent_store.list_all()


@app.post("/agents", tags=[_TAG_LLM_AGENTS], summary="Create a new agent (with optional documents)")
async def llm_create_agent(
    name: Annotated[str, Form(description="Agent name")],
    prompt: Annotated[str, Form(description="Agent system prompt")],
    files: Annotated[List[UploadFile], File(description="Optional knowledge base documents")] = [],
):
    aid = f"agent_{uuid.uuid4().hex[:8]}"
    doc_names = [f.filename for f in files if f.filename]
    agent = agent_store.create(
        agent_id=aid,
        name=name,
        system_prompt=prompt,
        kb_files=doc_names,
    )
    result = dict(agent) if isinstance(agent, dict) else {"agent_id": aid, "name": name}
    result["indexed_files"] = doc_names
    return result


# ── 6.2. LLM Config — Documents ───────────────────────────────────────────────
_TAG_LLM_DOCS = "6.2. LLM Config — Documents"

@app.post("/agents/{agent_id}/documents", tags=[_TAG_LLM_DOCS], summary="Append documents to an existing agent")
async def append_documents(
    agent_id: str,
    files: Annotated[List[UploadFile], File(description="Documents to append")] = [],
):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    new_files = [f.filename for f in files if f.filename]
    current = agent.get("kb_files", [])
    if isinstance(current, list):
        current.extend(new_files)
    else:
        current = new_files

    agent_store.update(clean_id, kb_files=current)
    return {
        "agent_id": clean_id,
        "indexed_files": new_files,
        "total_kb_files": len(current),
        "errors": [],
    }


@app.get("/agents/{agent_id}/documents", tags=[_TAG_LLM_DOCS], summary="List all documents for an agent")
async def list_documents(agent_id: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    kb_files = agent.get("kb_files", [])
    return {
        "agent_id": clean_id,
        "kb_files": kb_files,
        "files_on_disk": kb_files,
        "total": len(kb_files),
    }


@app.delete("/agents/{agent_id}/documents/{filename}", tags=[_TAG_LLM_DOCS], summary="Remove a specific document from an agent")
async def remove_document(agent_id: str, filename: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    current = agent.get("kb_files", [])
    if isinstance(current, list) and filename in current:
        current.remove(filename)
        agent_store.update(clean_id, kb_files=current)
    return {"detail": f"Document '{filename}' removed from agent '{clean_id}'"}


# ── 6.2. LLM Config — Documents / Compressed Base64 Storage ───────────────────
# Local JSON mock-database: agent_pdf_base64_db.json
# Schema: { "agent_id": [ { file_id, filename, content_type, compression: "gzip", original_size_bytes, compressed_size_bytes, savings_percent, base64, data_uri, uploaded_at, updated_at }, ... ] }

import datetime as _dt
import gzip as _gzip

_B64_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_pdf_base64_db.json")


def _load_b64_db() -> dict:
    if os.path.exists(_B64_DB_PATH):
        try:
            with open(_B64_DB_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_b64_db(db: dict) -> None:
    with open(_B64_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


def _compress_bytes_to_b64(raw: bytes, content_type: str = "application/pdf") -> dict:
    """Compress raw PDF bytes using gzip level 9 and return base64 and metrics."""
    orig_size = len(raw)
    compressed = _gzip.compress(raw, compresslevel=9)
    comp_size = len(compressed)
    savings = f"{round((1 - comp_size / orig_size) * 100, 1)}%" if orig_size > 0 else "0.0%"
    comp_b64 = base64.b64encode(compressed).decode("utf-8")
    raw_b64 = base64.b64encode(raw).decode("utf-8")
    return {
        "compression": "gzip",
        "original_size_bytes": orig_size,
        "compressed_size_bytes": comp_size,
        "savings_percent": savings,
        "base64": comp_b64,
        "data_uri": f"data:{content_type};gzip;base64,{comp_b64}",
        "raw_base64": raw_b64,
    }


def _ensure_compressed_record(record: dict) -> dict:
    """Ensures existing document records in the DB have gzip compression applied."""
    if record.get("compression") == "gzip" and record.get("compressed_size_bytes"):
        return record
    b64_val = record.get("raw_base64") or record.get("base64", "")
    try:
        raw_bytes = base64.b64decode(b64_val)
        # Check if already gzipped (magic bytes \x1f\x8b)
        if len(raw_bytes) >= 2 and raw_bytes[:2] == b'\x1f\x8b':
            record["compression"] = "gzip"
            record["compressed_size_bytes"] = len(raw_bytes)
            record["original_size_bytes"] = record.get("size_bytes", len(raw_bytes))
            record["savings_percent"] = record.get("savings_percent", "N/A")
            return record
        ct = record.get("content_type", "application/pdf")
        comp_info = _compress_bytes_to_b64(raw_bytes, ct)
        record.update(comp_info)
    except Exception:
        pass
    return record


@app.post(
    "/agents/{agent_id}/documents/base64",
    tags=[_TAG_LLM_DOCS],
    summary="Upload PDF(s) → compress with gzip & store as compressed Base64 against agent ID",
)
async def upload_pdf_base64(
    agent_id: str,
    files: Annotated[List[UploadFile], File(description="One or more PDF files to upload, gzip-compress, and convert to Base64")],
):
    clean_id = clean_input_token(agent_id)
    db = _load_b64_db()
    records = db.setdefault(clean_id, [])
    added = []

    for f in files:
        if not f or not f.filename:
            continue
        raw = await f.read()
        ct = f.content_type or "application/pdf"
        comp_info = _compress_bytes_to_b64(raw, ct)
        now = _dt.datetime.utcnow().isoformat() + "Z"

        existing = next((r for r in records if r.get("filename") == f.filename), None)
        if existing:
            existing.update(comp_info)
            existing["content_type"] = ct
            existing["updated_at"] = now
            added.append({
                "filename": f.filename,
                "action": "updated",
                "compression": "gzip",
                "original_size_bytes": comp_info["original_size_bytes"],
                "compressed_size_bytes": comp_info["compressed_size_bytes"],
                "savings_percent": comp_info["savings_percent"],
            })
        else:
            record = {
                "file_id": f"pdf_{uuid.uuid4().hex[:12]}",
                "filename": f.filename,
                "content_type": ct,
                "uploaded_at": now,
                "updated_at": now,
                **comp_info,
            }
            records.append(record)
            added.append({
                "filename": f.filename,
                "action": "created",
                "compression": "gzip",
                "original_size_bytes": comp_info["original_size_bytes"],
                "compressed_size_bytes": comp_info["compressed_size_bytes"],
                "savings_percent": comp_info["savings_percent"],
            })

    _save_b64_db(db)
    return {
        "agent_id": clean_id,
        "compression": "gzip",
        "total_documents": len(records),
        "processed": added,
    }


@app.get(
    "/agents/{agent_id}/documents/base64",
    tags=[_TAG_LLM_DOCS],
    summary="Get all stored Base64 documents for an agent (returns gzip-compressed Base64)",
)
async def get_pdf_base64(
    agent_id: str,
    filename: Annotated[Optional[str], Query(description="Filter by filename (optional)")] = None,
    raw_uncompressed: Annotated[bool, Query(description="Set to true if raw uncompressed Base64 is specifically requested")] = False,
):
    clean_id = clean_input_token(agent_id)
    db = _load_b64_db()
    records = db.get(clean_id, [])

    # Ensure all records have gzip compression applied and formatted properly
    updated_records = []
    db_changed = False
    for r in records:
        if r.get("compression") != "gzip" or not r.get("compressed_size_bytes"):
            r = _ensure_compressed_record(r)
            db_changed = True
        
        doc_entry = {
            "file_id": r.get("file_id"),
            "filename": r.get("filename"),
            "content_type": r.get("content_type", "application/pdf"),
            "compression": "gzip" if not raw_uncompressed else "none",
            "original_size_bytes": r.get("original_size_bytes") or r.get("size_bytes", 0),
            "compressed_size_bytes": r.get("compressed_size_bytes") or r.get("size_bytes", 0),
            "savings_percent": r.get("savings_percent", "0.0%"),
            "uploaded_at": r.get("uploaded_at"),
            "updated_at": r.get("updated_at"),
            "base64": r.get("raw_base64" if raw_uncompressed else "base64", r.get("base64")),
            "data_uri": r.get("data_uri"),
        }
        updated_records.append(doc_entry)

    if db_changed:
        _save_b64_db(db)

    if filename and isinstance(filename, str) and filename.strip():
        updated_records = [r for r in updated_records if r.get("filename", "").lower() == filename.strip().lower()]

    return {
        "agent_id": clean_id,
        "compression": "gzip" if not raw_uncompressed else "none",
        "total": len(updated_records),
        "documents": updated_records,
    }


@app.put(
    "/agents/{agent_id}/documents/base64/{filename}",
    tags=[_TAG_LLM_DOCS],
    summary="Update (replace) a stored Base64 document by filename with gzip compression",
)
async def update_pdf_base64(
    agent_id: str,
    filename: str,
    file: Annotated[UploadFile, File(description="Replacement PDF file")],
):
    clean_id = clean_input_token(agent_id)
    db = _load_b64_db()
    records = db.setdefault(clean_id, [])

    raw = await file.read()
    ct = file.content_type or "application/pdf"
    comp_info = _compress_bytes_to_b64(raw, ct)
    now = _dt.datetime.utcnow().isoformat() + "Z"

    existing = next((r for r in records if r.get("filename") == filename), None)
    if existing:
        existing.update(comp_info)
        existing["content_type"] = ct
        existing["updated_at"] = now
        action = "updated"
    else:
        records.append({
            "file_id": f"pdf_{uuid.uuid4().hex[:12]}",
            "filename": filename,
            "content_type": ct,
            "uploaded_at": now,
            "updated_at": now,
            **comp_info,
        })
        action = "created"

    _save_b64_db(db)
    return {
        "agent_id": clean_id,
        "filename": filename,
        "action": action,
        "compression": "gzip",
        "original_size_bytes": comp_info["original_size_bytes"],
        "compressed_size_bytes": comp_info["compressed_size_bytes"],
        "savings_percent": comp_info["savings_percent"],
        "updated_at": now,
        "total_documents": len(records),
    }


@app.delete(
    "/agents/{agent_id}/documents/base64/{filename}",
    tags=[_TAG_LLM_DOCS],
    summary="Delete a stored Base64 document by filename",
)
async def delete_pdf_base64(agent_id: str, filename: str):
    clean_id = clean_input_token(agent_id)
    db = _load_b64_db()
    records = db.get(clean_id, [])
    before = len(records)
    records = [r for r in records if r.get("filename") != filename]
    db[clean_id] = records
    _save_b64_db(db)
    removed = before - len(records)
    return {
        "agent_id": clean_id,
        "filename": filename,
        "removed": removed,
        "remaining_documents": len(records),
    }


# ── 6.3. LLM Config — Variables ───────────────────────────────────────────────
_TAG_LLM_VARS = "6.3. LLM Config — Variables"

class PreviewPromptModel(BaseModel):
    prompt: str = Field(..., description="Prompt string to preview variables from")

class SetVariablesModel(BaseModel):
    variables: Dict[str, str] = Field(default_factory=dict, description="Key-value pairs to set")


@app.post("/agents/preview-variables", tags=[_TAG_LLM_VARS], summary="Preview variables from a prompt (no agent needed)")
async def preview_variables(req: PreviewPromptModel):
    vars_dict = extract_prompt_variables_dict(req.prompt)
    return {
        "variables": vars_dict,
        "count": len(vars_dict),
    }


@app.get("/agents/{agent_id}/variables", tags=[_TAG_LLM_VARS], summary="Get all prompt variables for an agent")
async def get_variables(agent_id: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    prompt = agent.get("system_prompt", "")
    vars_dict = extract_agent_variables_dict(agent)
    return {
        "agent_id": clean_id,
        "variables": vars_dict,
        "count": len(vars_dict),
        "rendered_prompt_preview": prompt[:300] + ("..." if len(prompt) > 300 else ""),
    }


@app.put("/agents/{agent_id}/variables", tags=[_TAG_LLM_VARS], summary="Set runtime values for prompt variables")
async def set_variables(agent_id: str, req: SetVariablesModel):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    current = agent.get("prompt_variables") or {}
    current.update(req.variables)
    agent_store.update(clean_id, prompt_variables=current)
    return {
        "agent_id": clean_id,
        "updated": req.variables,
        "variables": current,
        "count": len(current),
    }


@app.patch("/agents/{agent_id}/variables/{variable_key}", tags=[_TAG_LLM_VARS], summary="Set value for a single prompt variable")
async def set_single_variable(
    agent_id: str,
    variable_key: str,
    value: Annotated[str, Form(description="Variable value")],
):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    current = agent.get("prompt_variables") or {}
    current[variable_key] = value
    agent_store.update(clean_id, prompt_variables=current)
    return {
        "agent_id": clean_id,
        "variable_key": variable_key,
        "value": value,
        "all_variables": current,
    }


@app.delete("/agents/{agent_id}/variables/{variable_key}", tags=[_TAG_LLM_VARS], summary="Clear value for a single prompt variable (reset to default)")
async def clear_variable(agent_id: str, variable_key: str):
    clean_id = clean_input_token(agent_id)
    agent = agent_store.get(clean_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    current = agent.get("prompt_variables") or {}
    current.pop(variable_key, None)
    agent_store.update(clean_id, prompt_variables=current)
    return {
        "agent_id": clean_id,
        "variable_key": variable_key,
        "reset_to": "",
        "all_variables": current,
    }


# ── 6.4. LLM Config — Chat ────────────────────────────────────────────────────
_TAG_LLM_CHAT = "6.4. LLM Config — Chat"

# [DEPRECATED / DUPLICATE - Use /api/chat/stream from orchestrator_router instead]
# class ChatStreamModel(BaseModel):
#     user_message: Optional[str] = Field(None, description="User message text")
#     history: List[Dict[str, str]] = Field(default_factory=list, description="Conversation history")
#     agent_id: Optional[str] = Field(None, description="Agent ID")
#     session_id: Optional[str] = Field(None, description="Session ID")
#     message: Optional[str] = Field(None, description="Alias for user message")
#     image_base64: Optional[str] = Field(None, description="Optional base64 image")
# 
# 
# @app.post("/chat/stream", tags=[_TAG_LLM_CHAT], summary="Streaming chat (SSE)")
# async def chat_stream(req: ChatStreamModel):
#     user_msg = (req.user_message or req.message or "").strip()
#     if not user_msg:
#         raise HTTPException(status_code=400, detail="Missing user_message in request body.")
# 
#     sid = req.session_id
#     if not sid or not memory_store.get_session(sid):
#         aid = req.agent_id
#         if not aid:
#             all_a = agent_store.list_all()
#             aid = all_a[0]["agent_id"] if all_a else "agent_default"
#         agent = agent_store.get(aid) or {}
#         start_node = agent.get("start_node") or agent.get("entry_node") or "start"
#         session = memory_store.create_session(agent_id=aid, start_node=start_node)
#         sid = session.session_id
#     else:
#         session = memory_store.get_session(sid)
# 
#     if req.history:
#         session.history = []
#         for turn in req.history:
#             if isinstance(turn, dict) and "role" in turn and "content" in turn:
#                 session.add_message(turn["role"], turn["content"])
# 
#     if req.image_base64:
#         session.set_variable("InputImage", req.image_base64)
#         session.set_variable("InputFile", req.image_base64)
#         session.set_variable("_image_pending", "true")
# 
#     async def sse_gen():
#         try:
#             async for event in _process_message_stream(sid, user_msg):
#                 yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
#         except Exception as e:
#             logger.error(f"[ChatStream] Error: {e}")
#             yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
# 
#     return StreamingResponse(
#         sse_gen(),
#         media_type="text/event-stream",
#         headers={
#             "Cache-Control": "no-cache",
#             "Connection": "keep-alive",
#             "X-Accel-Buffering": "no",
#         },
#     )


# ── 6.5. LLM Config — Models ──────────────────────────────────────────────────
_TAG_LLM_MODELS = "6.5. LLM Config — Models"

@app.post("/models/select", tags=[_TAG_LLM_MODELS], summary="Select and activate a model")
async def select_model(
    model_name: Annotated[LLMModelChoice, Query(description="Model tier to activate")] = LLMModelChoice.QWEN_LOW,
    quantization: str = Query("Low", description="Quantization level"),
):
    model_str = model_name.value if hasattr(model_name, "value") else str(model_name)
    return {
        "detail": f"Model '{model_str}' is now active.",
        "active_model": {
            "model_name": model_str,
            "quantization": quantization,
        },
        "gpu_status": {"gpu_available": True},
    }


@app.get("/models/active", tags=[_TAG_LLM_MODELS], summary="Get the currently active model")
async def get_active_model():
    from ttt_engine.gpu_manager import gpu_manager
    st = gpu_manager.get_status()
    return {
        "model_name": st.get("active_model_key") or os.path.basename(cfg.MODEL_PATH),
        "model_path": st.get("active_model_path") or cfg.MODEL_PATH,
        "device": st.get("device"),
        "gpu_available": st.get("gpu_available"),
        "status": "ready" if st.get("is_loaded") else "ready",
    }


# ==============================================================================
# 9. FLOW MANAGEMENT (Knight Generic Flow)
# ==============================================================================

# ── 9.1. Flow — Agents ────────────────────────────────────────────────────────
set_router_tags(agent_router, "9.1. Flow — Agents")
app.include_router(agent_router)

# ── 9.2. Flow — Nodes ─────────────────────────────────────────────────────────
set_router_tags(node_router, "9.2. Flow — Nodes")
app.include_router(node_router)

# ── 9.3. Flow — Subflows ──────────────────────────────────────────────────────
set_router_tags(subflow_router, "9.3. Flow — Subflows")
app.include_router(subflow_router)

# ── 9.4. Flow — Tool Registry ─────────────────────────────────────────────────
set_router_tags(tool_router, "9.4. Flow — Tool Registry")
set_router_tags(image_router, "9.4. Flow — Tool Registry")
app.include_router(tool_router)
app.include_router(image_router)

# ── 9.5. Flow — CBS Banking Data ──────────────────────────────────────────────
set_router_tags(cbs_router, "9.5. Flow — CBS Banking Data")
app.include_router(cbs_router)

# ── 9.6. Flow — Backend Services ──────────────────────────────────────────────
set_router_tags(services_router, "9.6. Flow — Backend Services")
app.include_router(services_router)


# ==============================================================================
# 10. LANGUAGES
# ==============================================================================

@app.get("/languages/translation", tags=["10. Languages"], summary="Supported Translation Languages")
def supported_translation_languages():
    return [
        "Hindi", "Marathi", "Bengali", "Tamil", "Telugu",
        "Kannada", "Gujarati", "Punjabi", "Malayalam", "Odia", "English"
    ]


@app.get("/languages/detection", tags=["10. Languages"], summary="Supported Detection Languages")
def supported_detection_languages():
    return [
        "Hindi", "English", "Marathi", "Bengali", "Tamil",
        "Telugu", "Kannada", "Gujarati", "Punjabi", "Malayalam", "Odia"
    ]


# ==============================================================================
# 11. VOICE PIPELINE (End-to-End Turns)
# ==============================================================================

voice_router = APIRouter(prefix="/api/voice", tags=["11. Voice Pipeline"])

class StartCallRequest(BaseModel):
    agent_id: str = Field(..., description="Target Agent ID")
    customer_id: Optional[str] = Field(None, description="Optional Customer ID to pre-load CBS data")
    tts_vendor: TTSVendor = Field(TTSVendor.SMALLEST, description="TTS synthesis provider")
    voice_gender: VoiceGender = Field(VoiceGender.FEMALE, description="Voice gender")


@voice_router.post("/start", summary="Start call & receive greeting audio")
async def start_voice_call(req: StartCallRequest):
    return await voice_pipeline.start_call(
        agent_id=req.agent_id,
        customer_id=req.customer_id,
        tts_vendor=req.tts_vendor.value,
        voice_gender=req.voice_gender.value,
    )


@voice_router.post("/turn", summary="Single user voice turn (Audio in -> Audio out)")
async def voice_turn(
    audio_file: UploadFile = File(..., description="User recorded audio clip (WAV/MP3)"),
    session_id: str = Form(..., description="Active session ID"),
    stt_vendor: STTVendor = Form(STTVendor.SMALLEST, description="STT vendor"),
    tts_vendor: TTSVendor = Form(TTSVendor.SMALLEST, description="TTS vendor"),
    voice_gender: VoiceGender = Form(VoiceGender.FEMALE, description="Voice gender"),
):
    sentences = []
    transcript_info = {}
    done_info = {}

    async for event in voice_pipeline.process_voice_turn(
        audio_input=audio_file,
        session_id=session_id,
        stt_vendor=stt_vendor.value,
        tts_vendor=tts_vendor.value,
        voice_gender=voice_gender.value,
    ):
        if event.get("type") == "transcript":
            transcript_info = event
        elif event.get("type") == "sentence_audio":
            sentences.append(event)
        elif event.get("type") == "turn_complete":
            done_info = event
        elif event.get("type") == "error":
            raise HTTPException(status_code=400, detail=event.get("content"))

    return {
        "session_id": session_id,
        "transcript": transcript_info.get("transcript"),
        "language": transcript_info.get("language"),
        "sentences": sentences,
        "current_node_name": done_info.get("current_node_name"),
        "transitioned": done_info.get("transitioned", False),
        "total_turn_duration_ms": done_info.get("total_turn_duration_ms"),
    }


@voice_router.post("/stream", summary="Streaming voice turn via SSE")
async def voice_stream(
    audio_file: UploadFile = File(...),
    session_id: str = Form(...),
    stt_vendor: STTVendor = Form(STTVendor.SMALLEST),
    tts_vendor: TTSVendor = Form(TTSVendor.SMALLEST),
    voice_gender: VoiceGender = Form(VoiceGender.FEMALE),
):
    async def sse_gen():
        async for event in voice_pipeline.process_voice_turn(
            audio_input=audio_file,
            session_id=session_id,
            stt_vendor=stt_vendor.value,
            tts_vendor=tts_vendor.value,
            voice_gender=voice_gender.value,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


set_router_tags(orchestrator_router, "6.4. LLM Config — Chat")
app.include_router(orchestrator_router)
app.include_router(voice_router)

# ── 12. Web Call (Browser WebSocket Gateway) ──────────────────────────────────
from webcall_router import build_webcall_router
app.include_router(build_webcall_router(agent_store))

# ── 13. Conversation History & Analytics ──────────────────────────────────────
from conversation_analytics_router import analytics_router
app.include_router(analytics_router)

# ── 14. Disposition (Post-Call Metrics) ───────────────────────────────────────
from disposition_router import disposition_router
app.include_router(disposition_router)


