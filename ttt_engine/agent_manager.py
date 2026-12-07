"""
agent_manager.py — Dynamic Agent Configuration API (PostgreSQL)
========================================================
Agents stored in PostgreSQL `agents` table. Node workflow management lives
here too — nodes are configured inline as part of building an agent's flow,
so this module owns both the agent endpoints and the node endpoints.

Endpoints:
  POST   /api/agents         — Create an agent
  GET    /api/agents         — List all agents
  GET    /api/agents/{id}    — Get agent by ID
  PUT    /api/agents/{id}    — Update agent
  DELETE /api/agents/{id}    — Delete agent

  POST   /api/nodes          — Create a node (attach to an agent's workflow)
  GET    /api/nodes          — List all nodes
  GET    /api/nodes/{id}     — Get node by ID
  PUT    /api/nodes/{id}     — Update node
  DELETE /api/nodes/{id}     — Delete node
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import cfg
from local_agent_loader import local_agent_store
from database import execute_query, execute_one, execute_write
from node_manager import node_store
from logger import get_logger

logger = get_logger(__name__)


# ── Consolidated JSON Builder ────────────────────────────────────────────────

def build_consolidated_json(
    agent_id: str,
    agent: Dict,
    pipeline_config: Optional[Dict] = None,
    model_config: Optional[Dict] = None,
) -> Dict:
    """
    Build a single consolidated agent config JSON in Retell-style format,
    extended with internal fields (tools, variables_needed, keywords, etc.)
    not present in standard Retell schema.

    This is stored in `agents.agent_config_json` and consumed by the
    orchestrator at session-start — eliminating per-turn DB node lookups.
    """
    from tool_registry import tool_store as _tool_store

    # ── Collect all node IDs (regular + global) ──────────────────────────────
    all_node_ids: List[str] = list(agent.get("nodes") or [])
    global_node_ids: List[str] = list(agent.get("global_nodes") or [])
    combined_ids = list(dict.fromkeys(all_node_ids + global_node_ids))  # preserve order, dedup

    # ── Build node list in Retell-style ─────────────────────────────────────
    nodes_out = []
    for nid in combined_ids:
        node = node_store.get(nid)
        if not node:
            logger.warning(f"[build_consolidated_json] Node not found: {nid}")
            continue

        # Convert internal `transitions` → Retell-style `edges`
        edges = []
        for i, t in enumerate(node.get("transitions") or []):
            edge_id = f"edge-{nid}-{i}"
            edges.append({
                "id": edge_id,
                "condition": t.get("condition", ""),
                "transition_condition": {
                    "type": "prompt",
                    "prompt": t.get("condition", ""),
                },
                "keywords": t.get("keywords", []),          # extended (not in Retell)
                "destination_node_id": t.get("to_node"),
                "on_transition_tool": t.get("on_transition_tool"),  # extended
            })

        nodes_out.append({
            "id": node["node_id"],
            "name": node["name"],
            "type": node.get("type", "conversation"),
            "start_speaker": "agent",
            "instruction": {
                "type": "prompt",
                "text": node.get("prompt", ""),
            },
            "static_message": node.get("static_message"),  # extended
            "variables_needed": node.get("variables_needed", []),  # extended
            "is_global": node.get("is_global", False),          # extended
            "max_turns": node.get("max_turns", 3),             # extended
            "node_tools": node.get("tools", []),               # extended: node-level tool IDs
            "edges": edges,
        })

    # ── Collect tool definitions ─────────────────────────────────────────────
    tool_ids: List[str] = list(agent.get("tools") or [])
    tools_out = []
    for tid in tool_ids:
        tool = _tool_store.get(tid)
        if not tool:
            logger.warning(f"[build_consolidated_json] Tool not found: {tid}")
            continue
        tools_out.append({
            "tool_id": tool["tool_id"],
            "name": tool["name"],
            "description": tool.get("description"),
            "type": tool.get("type", "api_call"),
            "method": tool.get("method", "GET"),
            "endpoint": tool.get("endpoint", ""),
            "request_body": tool.get("request_body", {}),
            "headers": tool.get("headers", {}),
            "response_body": tool.get("response_body", {}),
        })

    # ── Determine start_node_id ──────────────────────────────────────────────
    start_node_id = agent.get("start_node") or (all_node_ids[0] if all_node_ids else None)

    # ── Resolve model_config (response_engine) ──────────────────────────────
    m_cfg: Dict = {}
    if model_config is not None:
        m_cfg.update(model_config)
    elif isinstance(agent.get("agent_config_json"), dict):
        m_cfg.update(agent["agent_config_json"].get("response_engine") or {})

    # ── Resolve pipeline_config ──────────────────────────────────────────────
    p_cfg: Dict = {}
    if pipeline_config is not None:
        p_cfg.update(pipeline_config)
    elif isinstance(agent.get("pipeline_config"), dict):
        p_cfg.update(agent["pipeline_config"])
    elif isinstance(agent.get("agent_config_json"), dict):
        p_cfg.update(agent["agent_config_json"].get("pipeline_config") or {})

    # Extract model attributes
    model_name = (
        m_cfg.get("model_name")
        or m_cfg.get("llm_model")
        or agent.get("llm_model")
        or p_cfg.get("llm_model")
        or "qwen low"
    )
    logger.info("[DEBUG] Model Name: ", model_name)
    temp = m_cfg.get("temperature") if m_cfg.get("temperature") is not None else getattr(cfg, "TEMPERATURE", 0.7)
    max_tokens = m_cfg.get("max_output_tokens") if m_cfg.get("max_output_tokens") is not None else getattr(cfg, "MAX_NEW_TOKENS", 60)
    timeout_ms = m_cfg.get("model_timeout_ms") if m_cfg.get("model_timeout_ms") is not None else getattr(cfg, "LLM_REQUEST_TIMEOUT_SEC", 60) * 1000

    # Ensure pipeline_config doesn't duplicate model keys
    p_cfg.pop("llm_model", None)

    # ── Assemble final JSON ──────────────────────────────────────────────────
    import time as _time
    consolidated = {
        "agent_id": agent_id,
        "agent_name": agent.get("name", ""),
        "language": agent.get("language", "english"),
        "last_modification_timestamp": int(_time.time() * 1000),
        "response_engine": {
            "type": "conversation-flow",
            "version": 0,
            "llm_model": model_name,
            "model_name": model_name,
            "temperature": float(temp),
            "max_output_tokens": int(max_tokens),
            "model_timeout_ms": int(timeout_ms),
        },
        # Extended fields (not in standard Retell)
        "mode": agent.get("mode", "flow"),
        "system_prompt": agent.get("system_prompt", ""),
        "personality": agent.get("personality"),
        "fallback_message": agent.get("fallback_message"),
        "label": agent.get("label"),
        "first_message": agent.get("first_message"),
        "default_parameters": agent.get("default_parameters"),
        "swap_rules": agent.get("swap_rules", {}),
        "pipeline_config": p_cfg,
        # Retell-style conversation flow
        "conversationFlow": {
            "start_node_id": start_node_id,
            "start_speaker": "agent",
            "global_prompt": agent.get("system_prompt", ""),
            "knowledge_base_ids": [],
            "nodes": nodes_out,
            "global_node_ids": global_node_ids,  # extended: list of global node IDs for fast lookup
        },
        # Extended: full tool definitions
        "tools": tools_out,
        "built_at": datetime.now().isoformat(),
    }

    logger.info(
        f"[build_consolidated_json] Built config for {agent_id}: "
        f"{len(nodes_out)} nodes, {len(tools_out)} tools"
    )
    return consolidated

agent_router = APIRouter(prefix="/api/agents", tags=["Agent Manager"])
node_router = APIRouter(prefix="/api/nodes", tags=["Agent Manager"])


# ── Models ───────────────────────────────────────────────────────────────────

class AgentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    mode: str = Field("flow")
    system_prompt: str = Field(..., min_length=1)
    start_node: Optional[str] = None
    nodes: List[str] = Field(default_factory=list)
    global_nodes: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    language: str = Field("english")
    personality: Optional[str] = None
    swap_rules: Dict[str, Optional[str]] = Field(default_factory=dict)
    llm_model: Optional[str] = "qwen low"
    temperature: Optional[float] = 0.7
    max_output_tokens: Optional[int] = 60
    model_timeout_ms: Optional[int] = 60000
    fallback_message: Optional[str] = None


class AgentUpdate(BaseModel):
    name: Optional[str] = None
    mode: Optional[str] = None
    system_prompt: Optional[str] = None
    start_node: Optional[str] = None
    nodes: Optional[List[Union[str, Dict[str, Any]]]] = None
    global_nodes: Optional[List[Union[str, Dict[str, Any]]]] = None
    tools: Optional[List[str]] = None
    language: Optional[str] = None
    personality: Optional[str] = None
    label: Optional[str] = None
    first_message: Optional[str] = None
    default_parameters: Optional[str] = None
    is_active: Optional[bool] = None
    swap_rules: Optional[Dict[str, Optional[str]]] = None
    fallback_message: Optional[str] = None
    llm_model: Optional[str] = None
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    model_timeout_ms: Optional[int] = None
    lid_method: Optional[str] = None
    translation_provider: Optional[str] = None
    stt_vendor: Optional[str] = None
    stt_normalize_text: Optional[bool] = None
    stt_diarize: Optional[bool] = None
    stt_sensitivity: Optional[str] = None
    stt_keywords: Optional[str] = None
    tts_vendor: Optional[str] = None
    tts_voice_gender: Optional[str] = None
    tts_speed: Optional[float] = None
    tts_sample_rate: Optional[int] = None
    tts_temperature: Optional[float] = None
    tts_buffer_strategy: Optional[str] = None


AgentUpdate.model_rebuild()


class NodeCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    type: str = Field("conversation")
    prompt: str = Field(..., min_length=1)
    static_message: Optional[str] = None
    variables_needed: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    is_global: bool = Field(False)
    max_turns: int = Field(3)
    transitions: List[Dict] = Field(
        default_factory=list,
        description=(
            "[{to_node, condition, on_transition_tool?}] — on_transition_tool is "
            "an optional tool_id that fires automatically the moment this specific "
            "transition is taken (declarative trigger, e.g. send a payment link "
            "when moving from Node 1 to Node 2)."
        ),
    )


class NodeUpdate(BaseModel):
    name: Optional[str] = None
    type: Optional[str] = None
    prompt: Optional[str] = None
    static_message: Optional[str] = None
    variables_needed: Optional[List[str]] = None
    tools: Optional[List[str]] = None
    is_global: Optional[bool] = None
    max_turns: Optional[int] = None
    transitions: Optional[List[Dict]] = None


# ── Agent Store (PostgreSQL) ─────────────────────────────────────────────────

def _sync_agent_voice_configs(agent_id: str, pipeline_cfg: Dict[str, Any]) -> None:
    """Synchronize pipeline/voice settings to the dedicated agent_voice_configs table."""
    if not cfg.USE_DB or not pipeline_cfg:
        return
    try:
        execute_write(
            """INSERT INTO agent_voice_configs (
                agent_id, model_name, stt_vendor, stt_normalize_text,
                stt_diarize, stt_sensitivity, stt_keywords, tts_vendor,
                tts_voice_gender, tts_speed, tts_sample_rate,
                tts_temperature, tts_buffer_strategy, lid_method,
                translation_provider
            ) VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s
            ) ON CONFLICT (agent_id) DO UPDATE SET
                model_name = COALESCE(EXCLUDED.model_name, agent_voice_configs.model_name),
                stt_vendor = COALESCE(EXCLUDED.stt_vendor, agent_voice_configs.stt_vendor),
                stt_normalize_text = COALESCE(EXCLUDED.stt_normalize_text, agent_voice_configs.stt_normalize_text),
                stt_diarize = COALESCE(EXCLUDED.stt_diarize, agent_voice_configs.stt_diarize),
                stt_sensitivity = COALESCE(EXCLUDED.stt_sensitivity, agent_voice_configs.stt_sensitivity),
                stt_keywords = COALESCE(EXCLUDED.stt_keywords, agent_voice_configs.stt_keywords),
                tts_vendor = COALESCE(EXCLUDED.tts_vendor, agent_voice_configs.tts_vendor),
                tts_voice_gender = COALESCE(EXCLUDED.tts_voice_gender, agent_voice_configs.tts_voice_gender),
                tts_speed = COALESCE(EXCLUDED.tts_speed, agent_voice_configs.tts_speed),
                tts_sample_rate = COALESCE(EXCLUDED.tts_sample_rate, agent_voice_configs.tts_sample_rate),
                tts_temperature = COALESCE(EXCLUDED.tts_temperature, agent_voice_configs.tts_temperature),
                tts_buffer_strategy = COALESCE(EXCLUDED.tts_buffer_strategy, agent_voice_configs.tts_buffer_strategy),
                lid_method = COALESCE(EXCLUDED.lid_method, agent_voice_configs.lid_method),
                translation_provider = COALESCE(EXCLUDED.translation_provider, agent_voice_configs.translation_provider)
            """,
            (
                agent_id,
                pipeline_cfg.get("llm_model"),
                pipeline_cfg.get("stt_vendor"),
                pipeline_cfg.get("stt_normalize_text"),
                pipeline_cfg.get("stt_diarize"),
                pipeline_cfg.get("stt_sensitivity"),
                pipeline_cfg.get("stt_keywords"),
                pipeline_cfg.get("tts_vendor"),
                pipeline_cfg.get("tts_voice_gender"),
                pipeline_cfg.get("tts_speed"),
                pipeline_cfg.get("tts_sample_rate"),
                pipeline_cfg.get("tts_temperature"),
                pipeline_cfg.get("tts_buffer_strategy"),
                pipeline_cfg.get("lid_method"),
                pipeline_cfg.get("translation_provider"),
            ),
        )
        logger.info(f"[AgentStore] agent_voice_configs synced for {agent_id}")
    except Exception as exc:
        logger.warning(f"[AgentStore] Failed to sync agent_voice_configs for {agent_id}: {exc}")


class AgentStore:
    """Agent store with direct PostgreSQL as primary and local JSON as fallback."""

    def create(self, **kwargs) -> Dict:
        agent_id = kwargs.get("agent_id") or f"agent_{uuid.uuid4().hex[:8]}"

        if cfg.USE_DB:
            try:
                execute_write(
                    """INSERT INTO agents (
                        agent_id, name, mode, system_prompt, start_node,
                        nodes, global_nodes, tools, language, personality,
                        swap_rules, label, first_message, default_parameters,
                        is_active, agent_type, rag_enabled, doc_ids, kb_files,
                        fallback_message
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s
                    )""",
                    (
                        agent_id,
                        kwargs.get("name", "New Agent"),
                        kwargs.get("mode", "flow"),
                        kwargs.get("system_prompt", ""),
                        kwargs.get("start_node"),
                        json.dumps(kwargs.get("nodes", [])),
                        json.dumps(kwargs.get("global_nodes", [])),
                        json.dumps(kwargs.get("tools", [])),
                        kwargs.get("language", "english"),
                        kwargs.get("personality"),
                        json.dumps(kwargs.get("swap_rules", {})),
                        kwargs.get("label", "support"),
                        kwargs.get("first_message"),
                        kwargs.get("default_parameters"),
                        kwargs.get("is_active", True),
                        kwargs.get("agent_type", "voice"),
                        kwargs.get("rag_enabled", False),
                        json.dumps(kwargs.get("doc_ids", [])),
                        json.dumps(kwargs.get("kb_files", [])),
                        kwargs.get("fallback_message"),
                    ),
                )
                logger.info(f"[AgentStore] Created in PostgreSQL: {agent_id} ({kwargs.get('name')})")

                # Extract pipeline configuration if supplied
                pipeline_keys = (
                    "lid_method", "translation_provider",
                    "stt_vendor", "stt_normalize_text", "stt_diarize", "stt_sensitivity", "stt_keywords",
                    "tts_vendor", "tts_voice_gender", "tts_speed", "tts_sample_rate", "tts_temperature", "tts_buffer_strategy"
                )
                pipeline_cfg = kwargs.get("pipeline_config") or {}
                for pkey in pipeline_keys:
                    if pkey in kwargs and kwargs[pkey] is not None:
                        pipeline_cfg[pkey] = kwargs[pkey]

                # Extract model configuration if supplied
                model_keys = ("llm_model", "temperature", "max_output_tokens", "model_timeout_ms")
                model_cfg = kwargs.get("model_config") or {}
                for mkey in model_keys:
                    if mkey in kwargs and kwargs[mkey] is not None:
                        model_cfg[mkey] = kwargs[mkey]

                # Build and store the consolidated agent config JSON in DB
                agent = self.get(agent_id)
                if agent:
                    config_json = build_consolidated_json(agent_id, agent, pipeline_config=pipeline_cfg, model_config=model_cfg)
                    execute_write(
                        "UPDATE agents SET agent_config_json = %s WHERE agent_id = %s",
                        (json.dumps(config_json), agent_id),
                    )
                    logger.info(f"[AgentStore] Consolidated JSON built and stored for {agent_id}")

                # Sync to agent_voice_configs table (preserving model_name)
                voice_sync_cfg = dict(pipeline_cfg)
                voice_sync_cfg["llm_model"] = model_cfg.get("llm_model") or kwargs.get("llm_model") or "qwen low"
                _sync_agent_voice_configs(agent_id, voice_sync_cfg)

                # Keep local fallback JSON in sync
                try:
                    local_agent_store.create(**kwargs, agent_id=agent_id)
                except Exception:
                    pass

                return self.get(agent_id)
            except Exception as e:
                logger.warning(f"[AgentStore] PostgreSQL create failed, falling back to local JSON: {e}")

        # Local JSON fallback
        return local_agent_store.create(**kwargs, agent_id=agent_id)

    def get(self, agent_id: str) -> Optional[Dict]:
        if cfg.USE_DB:
            try:
                row = execute_one("SELECT * FROM agents WHERE agent_id = %s", (agent_id,))
                if row:
                    return self._format(row)
                return None
            except Exception as e:
                logger.warning(f"[AgentStore] DB error in get(), falling back to local: {e}")

        return local_agent_store.get(agent_id)

    def list_all(self) -> List[Dict]:
        if cfg.USE_DB:
            try:
                rows = execute_query("SELECT * FROM agents ORDER BY created_at")
                if rows:
                    return [self._format(r) for r in rows]
            except Exception as e:
                logger.warning(f"[AgentStore] DB error in list_all(), falling back to local: {e}")

        return local_agent_store.list_all()

    def update(self, agent_id: str, **kwargs) -> Optional[Dict]:
        if cfg.USE_DB:
            try:
                existing = self.get(agent_id)
                if not existing:
                    return None

                updates = []
                values = []

                # Scalar columns in agents table
                scalar_keys = (
                    "name", "mode", "system_prompt", "start_node", "language",
                    "personality", "label", "first_message", "default_parameters",
                    "is_active", "agent_type", "rag_enabled", "fallback_message"
                )
                for key in scalar_keys:
                    if key in kwargs and kwargs.get(key) is not None:
                        updates.append(f"{key} = %s")
                        values.append(kwargs[key])

                # Upsert nodes if provided as full objects or string IDs
                if "nodes" in kwargs and kwargs.get("nodes") is not None:
                    raw_nodes = kwargs["nodes"]
                    if isinstance(raw_nodes, str):
                        n_str = raw_nodes.strip()
                        if n_str.startswith("[") and n_str.endswith("]"):
                            try:
                                raw_nodes = json.loads(n_str)
                            except Exception:
                                raw_nodes = [x.strip() for x in n_str.split(",") if x.strip()]
                        else:
                            raw_nodes = [x.strip() for x in n_str.split(",") if x.strip()]

                    resolved_nodes: List[str] = []
                    for item in raw_nodes:
                        if isinstance(item, str):
                            nid = item.strip().strip("'\"")
                            if nid:
                                resolved_nodes.append(nid)
                        elif isinstance(item, dict):
                            nid = item.get("node_id") or f"node_{uuid.uuid4().hex[:8]}"
                            resolved_nodes.append(nid)
                            existing_node = node_store.get(nid)
                            if existing_node:
                                node_store.update(
                                    node_id=nid,
                                    name=item.get("name") or existing_node.get("name"),
                                    type=item.get("type") or existing_node.get("type", "conversation"),
                                    prompt=item.get("prompt") or existing_node.get("prompt", ""),
                                    static_message=item.get("static_message") if "static_message" in item else existing_node.get("static_message"),
                                    variables_needed=item.get("variables_needed") if "variables_needed" in item else existing_node.get("variables_needed", []),
                                    tools=item.get("tools") if "tools" in item else existing_node.get("tools", []),
                                    is_global=item.get("is_global") if "is_global" in item else existing_node.get("is_global", False),
                                    max_turns=item.get("max_turns") if "max_turns" in item else existing_node.get("max_turns", 3),
                                    transitions=item.get("transitions") if "transitions" in item else existing_node.get("transitions", []),
                                )
                                logger.info(f"[AgentStore.update] Updated existing node '{nid}'")
                            else:
                                node_store.create(
                                    node_id=nid,
                                    name=item.get("name", f"Node {nid}"),
                                    type=item.get("type", "conversation"),
                                    prompt=item.get("prompt", ""),
                                    static_message=item.get("static_message", ""),
                                    variables_needed=item.get("variables_needed", []),
                                    tools=item.get("tools", []),
                                    is_global=item.get("is_global", False),
                                    max_turns=item.get("max_turns", 3),
                                    transitions=item.get("transitions", []),
                                )
                                logger.info(f"[AgentStore.update] Created new node '{nid}'")

                    kwargs["nodes"] = resolved_nodes
                    # If start_node not explicitly provided and agent has no start_node, default to first node
                    if not kwargs.get("start_node") and not existing.get("start_node") and resolved_nodes:
                        kwargs["start_node"] = resolved_nodes[0]
                        updates.append("start_node = %s")
                        values.append(resolved_nodes[0])

                # Upsert global_nodes if provided
                if "global_nodes" in kwargs and kwargs.get("global_nodes") is not None:
                    raw_gn = kwargs["global_nodes"]
                    if isinstance(raw_gn, str):
                        gn_str = raw_gn.strip()
                        if gn_str.startswith("[") and gn_str.endswith("]"):
                            try:
                                raw_gn = json.loads(gn_str)
                            except Exception:
                                raw_gn = [x.strip() for x in gn_str.split(",") if x.strip()]
                        else:
                            raw_gn = [x.strip() for x in gn_str.split(",") if x.strip()]

                    resolved_gn: List[str] = []
                    for g_item in raw_gn:
                        if isinstance(g_item, str):
                            gnid = g_item.strip().strip("'\"")
                            if gnid:
                                resolved_gn.append(gnid)
                        elif isinstance(g_item, dict):
                            gnid = g_item.get("node_id") or f"node_{uuid.uuid4().hex[:8]}"
                            resolved_gn.append(gnid)
                            existing_gn = node_store.get(gnid)
                            if existing_gn:
                                node_store.update(
                                    node_id=gnid,
                                    name=g_item.get("name") or existing_gn.get("name"),
                                    type=g_item.get("type") or existing_gn.get("type", "conversation"),
                                    prompt=g_item.get("prompt") or existing_gn.get("prompt", ""),
                                    static_message=g_item.get("static_message") if "static_message" in g_item else existing_gn.get("static_message"),
                                    variables_needed=g_item.get("variables_needed") if "variables_needed" in g_item else existing_gn.get("variables_needed", []),
                                    tools=g_item.get("tools") if "tools" in g_item else existing_gn.get("tools", []),
                                    is_global=True,
                                    max_turns=g_item.get("max_turns") if "max_turns" in g_item else existing_gn.get("max_turns", 3),
                                    transitions=g_item.get("transitions") if "transitions" in g_item else existing_gn.get("transitions", []),
                                )
                                logger.info(f"[AgentStore.update] Updated existing global node '{gnid}'")
                            else:
                                node_store.create(
                                    node_id=gnid,
                                    name=g_item.get("name", f"Global {gnid}"),
                                    type=g_item.get("type", "conversation"),
                                    prompt=g_item.get("prompt", ""),
                                    static_message=g_item.get("static_message", ""),
                                    variables_needed=g_item.get("variables_needed", []),
                                    tools=g_item.get("tools", []),
                                    is_global=True,
                                    max_turns=g_item.get("max_turns", 3),
                                    transitions=g_item.get("transitions", []),
                                )
                                logger.info(f"[AgentStore.update] Created new global node '{gnid}'")

                    kwargs["global_nodes"] = resolved_gn

                # JSON columns in agents table
                json_keys = (
                    "nodes", "global_nodes", "tools", "swap_rules",
                    "doc_ids", "kb_files", "prompt_variables", "extracted_variables"
                )
                for key in json_keys:
                    if key in kwargs and kwargs.get(key) is not None:
                        val = kwargs[key]
                        if not isinstance(val, str):
                            val = json.dumps(val)
                        updates.append(f"{key} = %s")
                        values.append(val)

                updates.append("updated_at = %s")
                values.append(datetime.now())

                if updates:
                    values.append(agent_id)
                    execute_write(f"UPDATE agents SET {', '.join(updates)} WHERE agent_id = %s", tuple(values))
                    logger.info(f"[AgentStore] Updated in PostgreSQL: {agent_id}")

                # Rebuild consolidated JSON after update, merging pipeline settings
                updated = self.get(agent_id)
                if updated:
                    current_cfg = updated.get("agent_config_json") or {}
                    pipeline_cfg = current_cfg.get("pipeline_config", {}) if isinstance(current_cfg, dict) else {}
                    model_cfg = current_cfg.get("response_engine", {}) if isinstance(current_cfg, dict) else {}

                    pipeline_keys = (
                        "lid_method", "translation_provider",
                        "stt_vendor", "stt_normalize_text", "stt_diarize", "stt_sensitivity", "stt_keywords",
                        "tts_vendor", "tts_voice_gender", "tts_speed", "tts_sample_rate", "tts_temperature", "tts_buffer_strategy"
                    )
                    for pkey in pipeline_keys:
                        if pkey in kwargs and kwargs[pkey] is not None:
                            pipeline_cfg[pkey] = kwargs[pkey]

                    model_keys = ("llm_model", "temperature", "max_output_tokens", "model_timeout_ms")
                    for mkey in model_keys:
                        if mkey in kwargs and kwargs[mkey] is not None:
                            model_cfg[mkey] = kwargs[mkey]

                    config_json = build_consolidated_json(agent_id, updated, pipeline_config=pipeline_cfg, model_config=model_cfg)
                    execute_write(
                        "UPDATE agents SET agent_config_json = %s WHERE agent_id = %s",
                        (json.dumps(config_json), agent_id),
                    )

                    # Sync to agent_voice_configs table (preserving model_name)
                    voice_sync_cfg = dict(pipeline_cfg)
                    voice_sync_cfg["llm_model"] = model_cfg.get("model_name") or model_cfg.get("llm_model") or kwargs.get("llm_model")
                    _sync_agent_voice_configs(agent_id, voice_sync_cfg)

                # Keep local backup in sync
                try:
                    local_agent_store.update(agent_id, **kwargs)
                except Exception:
                    pass

                return self.get(agent_id)
            except Exception as e:
                logger.warning(f"[AgentStore] DB error in update(), falling back to local: {e}")

        return local_agent_store.update(agent_id, **kwargs)

    def delete(self, agent_id: str) -> bool:
        if cfg.USE_DB:
            try:
                existing = self.get(agent_id)
                if not existing:
                    return False
                execute_write("DELETE FROM agents WHERE agent_id = %s", (agent_id,))
                logger.info(f"[AgentStore] Deleted from PostgreSQL: {agent_id}")
                try:
                    local_agent_store.delete(agent_id)
                except Exception:
                    pass
                return True
            except Exception as e:
                logger.warning(f"[AgentStore] DB error in delete(), falling back to local: {e}")

        return local_agent_store.delete(agent_id)

    def _format(self, row: Dict) -> Dict:
        if not row:
            return None

        # agent_config_json is stored as JSONB — psycopg2 returns it as a dict
        # already; guard against string form just in case.
        raw_config = row.get("agent_config_json")
        if isinstance(raw_config, str):
            try:
                raw_config = json.loads(raw_config)
            except Exception:
                raw_config = None

        pipeline_cfg = {}
        response_engine = {}
        if isinstance(raw_config, dict):
            pipeline_cfg = raw_config.get("pipeline_config", {}) or {}
            response_engine = raw_config.get("response_engine", {}) or {}

        if not pipeline_cfg and cfg.USE_DB:
            try:
                vc_row = execute_one("SELECT * FROM agent_voice_configs WHERE agent_id = %s", (row["agent_id"],))
                if vc_row:
                    raw_vc = {
                        "llm_model": vc_row.get("model_name"),
                        "stt_vendor": vc_row.get("stt_vendor"),
                        "stt_normalize_text": vc_row.get("stt_normalize_text"),
                        "stt_diarize": vc_row.get("stt_diarize"),
                        "stt_sensitivity": vc_row.get("stt_sensitivity"),
                        "stt_keywords": vc_row.get("stt_keywords"),
                        "tts_vendor": vc_row.get("tts_vendor"),
                        "tts_voice_gender": vc_row.get("tts_voice_gender"),
                        "tts_speed": vc_row.get("tts_speed"),
                        "tts_sample_rate": vc_row.get("tts_sample_rate"),
                        "tts_temperature": vc_row.get("tts_temperature"),
                        "tts_buffer_strategy": vc_row.get("tts_buffer_strategy"),
                        "lid_method": vc_row.get("lid_method"),
                        "translation_provider": vc_row.get("translation_provider"),
                    }
                    pipeline_cfg = {k: v for k, v in raw_vc.items() if v is not None}
            except Exception:
                pass

        return {
            "agent_id": row["agent_id"],
            "name": row["name"],
            "mode": row.get("mode", "flow"),
            "system_prompt": row.get("system_prompt", ""),
            "start_node": row.get("start_node"),
            "nodes": row.get("nodes", []),
            "global_nodes": row.get("global_nodes", []),
            "tools": row.get("tools", []),
            "language": row.get("language", "english"),
            "personality": row.get("personality"),
            "label": row.get("label"),
            "first_message": row.get("first_message"),
            "default_parameters": row.get("default_parameters"),
            "is_active": row.get("is_active", True),
            "agent_type": row.get("agent_type", "voice"),
            "rag_enabled": row.get("rag_enabled", False),
            "doc_ids": row.get("doc_ids", []),
            "kb_files": row.get("kb_files", []),
            "prompt_variables": row.get("prompt_variables", {}),
            "swap_rules": row.get("swap_rules", {}),
            "fallback_message": row.get("fallback_message"),
            "response_engine": response_engine,
            "pipeline_config": pipeline_cfg,
            "agent_config_json": raw_config,  # consolidated agent config JSON
            "created_at": str(row.get("created_at", "")),
            "updated_at": str(row.get("updated_at", "")),
        }


# Initialize store
agent_store = AgentStore()


# ── Node-change helpers ──────────────────────────────────────────────────────

def _get_agents_referencing_node(node_id: str) -> List[str]:
    """Return agent_ids for all agents whose nodes or global_nodes include node_id."""
    all_agents = agent_store.list_all()
    return [
        a["agent_id"]
        for a in all_agents
        if node_id in (a.get("nodes") or []) or node_id in (a.get("global_nodes") or [])
    ]


def _rebuild_agents_for_node(node_id: str) -> None:
    """Rebuild agent_config_json for every agent that references node_id."""
    for agent_id in _get_agents_referencing_node(node_id):
        agent = agent_store.get(agent_id)
        if agent:
            config_json = build_consolidated_json(agent_id, agent)
            execute_write(
                "UPDATE agents SET agent_config_json = %s WHERE agent_id = %s",
                (json.dumps(config_json), agent_id),
            )
            logger.info(
                f"[_rebuild_agents_for_node] Rebuilt agent_config_json for "
                f"{agent_id} after node {node_id} updated"
            )


# ── API Endpoints ────────────────────────────────────────────────────────────

@agent_router.post("")
def create_agent(req: AgentCreate):
    agent = agent_store.create(
        name=req.name, mode=req.mode, system_prompt=req.system_prompt,
        start_node=req.start_node, nodes=req.nodes, global_nodes=req.global_nodes,
        tools=req.tools, language=req.language, personality=req.personality,
        swap_rules=req.swap_rules, llm_model=req.llm_model,
        fallback_message=req.fallback_message,
    )
    return agent


@agent_router.get("")
def list_agents():
    agents = agent_store.list_all()
    return {"total": len(agents), "agents": agents}


@agent_router.get("/{agent_id}")
def get_agent(agent_id: str):
    agent = agent_store.get(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent not found: {agent_id}")
    return agent


@agent_router.put("/{agent_id}")
def update_agent(agent_id: str, req: AgentUpdate):
    update_data = {k: v for k, v in req.dict().items() if v is not None}
    agent = agent_store.update(agent_id, **update_data)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent not found: {agent_id}")
    return agent


@agent_router.delete("/{agent_id}")
def delete_agent(agent_id: str):
    success = agent_store.delete(agent_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Agent not found: {agent_id}")
    return {"detail": "Agent deleted", "agent_id": agent_id}


# ── Node Endpoints (agent workflow building blocks) ─────────────────────────

@node_router.post("")
def create_node(req: NodeCreate):
    node = node_store.create(
        name=req.name, type=req.type, prompt=req.prompt,
        static_message=req.static_message, variables_needed=req.variables_needed,
        tools=req.tools, is_global=req.is_global, max_turns=req.max_turns,
        transitions=req.transitions,
    )
    return node


@node_router.get("")
def list_nodes():
    nodes = node_store.list_all()
    return {"total": len(nodes), "nodes": nodes}


@node_router.get("/{node_id}")
def get_node(node_id: str):
    node = node_store.get(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")
    return node


@node_router.put("/{node_id}")
def update_node(node_id: str, req: NodeUpdate):
    node = node_store.update(
        node_id, name=req.name, type=req.type, prompt=req.prompt,
        static_message=req.static_message, variables_needed=req.variables_needed,
        tools=req.tools, is_global=req.is_global, max_turns=req.max_turns,
        transitions=req.transitions,
    )
    if not node:
        raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")

    # Rebuild agent_config_json for every agent that references this node
    _rebuild_agents_for_node(node_id)

    return node


@node_router.delete("/{node_id}")
def delete_node(node_id: str):
    # Collect affected agents BEFORE deleting the node so we can rebuild after
    affected = _get_agents_referencing_node(node_id)

    success = node_store.delete(node_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")

    # ── Step 1: Scrub dangling transitions in sibling nodes ──────────────────
    # Other nodes whose transitions point to the deleted node would silently
    # lead nowhere; remove those edges now.
    try:
        all_nodes = node_store.list_all()
        for n in all_nodes:
            original_transitions = n.get("transitions") or []
            clean_transitions = [
                t for t in original_transitions
                if t.get("to_node") != node_id
            ]
            if len(clean_transitions) != len(original_transitions):
                node_store.update(n["node_id"], transitions=clean_transitions)
                logger.info(
                    f"[delete_node] Removed dangling transition(s) pointing to "
                    f"{node_id} in node {n['node_id']}"
                )
    except Exception as exc:
        logger.warning(f"[delete_node] Could not scrub sibling transitions: {exc}")

    # ── Step 2: Remove node_id from agents.nodes / global_nodes arrays ───────
    # and fix start_node if the deleted node was the starting node.
    # This must happen BEFORE rebuilding agent_config_json so the rebuilt JSON
    # reflects the cleaned-up agent row.
    for agent_id in affected:
        agent = agent_store.get(agent_id)
        if not agent:
            continue

        new_nodes = [n for n in (agent.get("nodes") or []) if n != node_id]
        new_global = [n for n in (agent.get("global_nodes") or []) if n != node_id]

        # If the deleted node was the start node, promote the next one (if any)
        new_start = agent.get("start_node")
        if new_start == node_id:
            new_start = new_nodes[0] if new_nodes else None
            logger.info(
                f"[delete_node] start_node was deleted for agent {agent_id}; "
                f"promoting new start_node → {new_start!r}"
            )

        execute_write(
            """UPDATE agents
                  SET nodes        = %s,
                      global_nodes = %s,
                      start_node   = %s,
                      updated_at   = NOW()
                WHERE agent_id = %s""",
            (
                json.dumps(new_nodes),
                json.dumps(new_global),
                new_start,
                agent_id,
            ),
        )
        logger.info(
            f"[delete_node] Removed node {node_id} from agents.nodes/"
            f"global_nodes for agent {agent_id}"
        )

    # ── Step 3: Rebuild agent_config_json from the now-clean agent rows ──────
    for agent_id in affected:
        updated_agent = agent_store.get(agent_id)
        if updated_agent:
            config_json = build_consolidated_json(agent_id, updated_agent)
            execute_write(
                "UPDATE agents SET agent_config_json = %s WHERE agent_id = %s",
                (json.dumps(config_json), agent_id),
            )
            logger.info(
                f"[delete_node] Rebuilt agent_config_json for {agent_id} "
                f"after node {node_id} deleted"
            )

    return {"detail": "Node deleted", "node_id": node_id}
