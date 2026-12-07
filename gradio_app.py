"""
gradio_app.py — Knight Flow Generic UI
========================================
3-tab interface:
  Tab 1: Tool Registry — Register APIs and tools
  Tab 2: Agent Builder — Configure agent + build its node workflow inline
  Tab 3: Chat          — Dynamic conversation with flow-based agents
"""

import json
import httpx
import os

# Compatibility patch for starlette / gradio version mismatch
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

import gradio as gr
from config import cfg
API_BASE = os.getenv("API_BASE", "http://192.168.0.155:1224")

MODEL_CHOICES = [
    "qwen low",
    "qwen medium",
    "qwen high",
]

STT_VENDOR_CHOICES = ["smallest", "devnagri", "sarvam"]
TTS_VENDOR_CHOICES = ["smallest", "devnagri", "sarvam"]
STT_SENSITIVITY_CHOICES = ["low", "normal", "high"]
TTS_BUFFER_STRATEGY_CHOICES = ["balanced", "low_latency", "quality"]
LID_METHOD_CHOICES = ["sarvam webapi", "indic", "google"]
TRANSLATION_PROVIDER_CHOICES = ["sarvam", "nllb"]
LANGUAGE_CHOICES = ["english", "hindi", "hinglish", "marathi", "tamil", "telugu", "kannada", "gujarati", "bengali", "punjabi"]


# ── Helper ────────────────────────────────────────────────────────────────────

def api(method, endpoint, json_data=None):
    try:
        url = f"{API_BASE}{endpoint}"
        timeout = 120 if method == "POST" and "/chat" in endpoint else 5
        if method == "GET":
            r = httpx.get(url, timeout=timeout)
        elif method == "POST":
            r = httpx.post(url, json=json_data, timeout=timeout)
        elif method == "PUT":
            r = httpx.put(url, json=json_data, timeout=timeout)
        elif method == "DELETE":
            r = httpx.delete(url, timeout=timeout)
        else:
            return None, "Bad method"
        if r.status_code == 200:
            return r.json(), None
        return None, f"Error {r.status_code}: {r.text[:200]}"   
    except httpx.ConnectError:
        return None, "Server not running (port 8101)"
    except httpx.TimeoutException:
        return None, "Timeout"
    except Exception as e:
        return None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
# KNOWLEDGE BASE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def upload_kb_files(files):
    """Upload documents to /api/knowledge-base/upload and return a status string."""
    if not files:
        return "⚠️ No files selected."
    import httpx
    url = f"{cfg.RAG_API_URL}/ingest"
    file_tuples = []
    opened = []
    try:
        for f in files:
            fh = open(f, "rb")
            opened.append(fh)
            import os
            fname = os.path.basename(f)
            file_tuples.append(("files", (fname, fh, "application/octet-stream")))
        resp = httpx.post(url, files=file_tuples, timeout=120)
        if resp.status_code == 200:
            data = resp.json()
            lines = [
                f"✅ Ingested **{data['success']}/{data['total']}** file(s) "
                f"(failed: {data['failed']})  ",
                f"RAG endpoint: `{data.get('rag_ingest_url', '')}` ",
                "",
                "| File | Status | Detail |",
                "|------|--------|--------|",
            ]
            for r in data.get("files", []):
                icon = "✅" if r["status"] == "success" else ""
                detail = str(r.get("detail", ""))[:120].replace("|", "/")
                lines.append(f"| `{r['filename']}` | {icon} {r['status']} | {detail} |")
            return "\n".join(lines)
        return f" Error {resp.status_code}: {resp.text[:400]}"
    except httpx.ConnectError:
        return " Cannot connect to Knight backend. Is `main.py` running?"
    except Exception as e:
        return f" {e}"
    finally:
        for fh in opened:
            fh.close()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: TOOL REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

def refresh_tools():
    data, err = api("GET", "/api/tools")
    if err:
        return f"Error: {err}", gr.update(choices=[])
    tools = data.get("tools", [])
    if not tools:
        return "No tools registered.", gr.update(choices=[])
    lines = []
    choices = []
    for t in tools:
        mode_badge = " ⚡ `async`" if t.get("x_execution_mode") == "async" else ""
        type_badge = f" `[{t.get('type', 'api_call')}]`"
        lines.append(f"**{t['name']}** (`{t['tool_id']}`){type_badge} — {t['method']} {t['endpoint']}{mode_badge}")
        if t.get("description"):
            lines.append(f"  _{t['description']}_")
        if t.get("x_execution_mode") == "async":
            lines.append(
                f"  Async: timeout={t.get('x_timeout_ms', 30000)}ms | "
                f"on_complete={t.get('x_on_complete', 'conversation')} | "
                f"meanwhile={t.get('x_meanwhile', 'progress_the_journey')}"
            )
            if t.get("next_tool"):
                lines.append(f"  Next Tool: `{t['next_tool']}`")
        if t.get("response_body"):
            lines.append(f"  Maps: {t['response_body']}")
        lines.append("")
        choices.append((f"{t['name']} ({t['tool_id']})", t["tool_id"]))
    return "\n".join(lines), gr.update(choices=choices)


def delete_tool_api(tool_id):
    if not tool_id:
        return "⚠️ Select a tool to delete.", gr.update()
    _, err = api("DELETE", f"/api/tools/{tool_id}")
    if err:
        return f"❌ Error deleting tool: {err}", gr.update()
    _, dd_update = refresh_tools()
    return f"🗑️ Tool `{tool_id}` deleted successfully.", dd_update


def toggle_async_fields(execution_mode):
    """Show the async-only fields (timeout, on_complete, meanwhile) only when
    Execution Mode is set to async — mirrors toggle_mode_panels() below."""
    return gr.update(visible=(execution_mode == "async"))


def apply_content_type(content_type_choice, current_headers):
    """Auto-inject or replace the Content-Type line in the headers textarea
    when the user picks a quick-select content type.
    """
    if not content_type_choice or content_type_choice == "(none / keep as-is)":
        return current_headers or ""

    ct_value = {
        "application/json": "application/json",
        "multipart/form-data": "multipart/form-data",
        "application/x-www-form-urlencoded": "application/x-www-form-urlencoded",
    }.get(content_type_choice, content_type_choice)

    lines = [l for l in (current_headers or "").strip().splitlines()
             if not l.strip().lower().startswith("content-type")]
    lines.insert(0, f"Content-Type={ct_value}")
    return "\n".join(lines)


def create_tool(
    name, description, tool_type, method, endpoint, request_body, headers, response_body,
    execution_mode, timeout_ms, on_complete, meanwhile, next_tool=None,
):
    if not name or not endpoint:
        return "⚠️ Name and Endpoint are required.", gr.update()

    request_body_dict = {}
    if request_body:
        try:
            request_body_dict = json.loads(request_body)
        except json.JSONDecodeError as e:
            return f"❌ Error: Request Body is not valid JSON. {e}", gr.update()

    headers_dict = {}
    if headers:
        for line in headers.strip().split("\n"):
            line = line.strip()
            if line.startswith("#") or not line:   # skip comment / blank lines
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                headers_dict[k.strip()] = v.strip()

    response_body_dict = {}
    if response_body:
        try:
            response_body_dict = json.loads(response_body)
        except json.JSONDecodeError as e:
            return f"❌ Error: Response Body Template is not valid JSON. {e}", gr.update()

    payload = {
        "name": name.strip(),
        "description": description.strip() if description else None,
        "type": tool_type or "api_call",
        "method": method,
        "endpoint": endpoint.strip(),
        "request_body": request_body_dict,
        "headers": headers_dict,
        "response_body": response_body_dict,
        "x_execution_mode": execution_mode,
        "x_timeout_ms": int(timeout_ms) if timeout_ms else 30000,
        "x_on_complete": on_complete,
        "x_meanwhile": meanwhile,
    }
    if next_tool and next_tool.strip():
        payload["next_tool"] = next_tool.strip()

    data, err = api("POST", "/api/tools", payload)
    if err:
        return f"❌ Error: {err}", gr.update()
    mode_note = " (⚡ async)" if data.get("x_execution_mode") == "async" else ""
    _, dd_update = refresh_tools()
    return f"✅ Created: **{data['name']}** (`{data['tool_id']}`){mode_note}", dd_update


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: AGENT BUILDER — with inline Node Workflow Builder
# ══════════════════════════════════════════════════════════════════════════════

def _parse_transitions(transitions_text):
    """Parse transitions from text: to_node_id | condition | kw1, kw2 | on_transition_tool"""
    transitions = []
    if transitions_text and transitions_text.strip():
        for line in transitions_text.strip().split("\n"):
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|")
            if len(parts) >= 2:
                to_node = parts[0].strip()
                condition = parts[1].strip()
                keywords = [k.strip() for k in parts[2].split(",") if k.strip()] if len(parts) > 2 else []
                on_tool = parts[3].strip() if len(parts) > 3 and parts[3].strip() else None
                entry = {"to_node": to_node, "condition": condition, "keywords": keywords}
                if on_tool:
                    entry["on_transition_tool"] = on_tool
                transitions.append(entry)
    return transitions


def render_draft_nodes(draft_state):
    """Render the draft node list as a markdown summary."""
    if not draft_state:
        return "_(No nodes added yet. Use the form below to add nodes to this agent.)_"
    lines = []
    for i, n in enumerate(draft_state):
        star = " ⭐ **START**" if n.get("_is_start") else ""
        globe = " 🌐 GLOBAL" if n.get("is_global") else ""
        trans_count = len(n.get("transitions", []))
        speaker = n.get("start_speaker", "agent")
        lines.append(
            f"**{i+1}. {n['name']}** (`{n['node_id']}`){star}{globe}"
            f" — {n['type']} | Turns: {n.get('max_turns', 3)} | Transitions: {trans_count} | Speaker: {speaker}"
        )
        prompt_preview = (n.get('prompt') or '')[:70]
        lines.append(f"   _Prompt: {prompt_preview}..._")
        lines.append("")
    return "\n".join(lines)


def get_draft_node_choices(draft_state):
    """Return dropdown choices for start-node selector from draft."""
    if not draft_state:
        return gr.update(choices=[], value=None)
    choices = [(f"{n['name']} ({n['node_id']})", n["node_id"]) for n in draft_state]
    return gr.update(choices=choices)


def add_node_to_draft(n_name, n_type, n_prompt, n_static, n_variables, n_tools,
                      n_global, n_max_turns, n_transitions, n_validation,
                      n_start_speaker, draft_state):
    """Create a node via API and add it to the draft state."""
    if not n_name or not n_prompt:
        return draft_state, "⚠️ Node Name and Prompt are required.", render_draft_nodes(draft_state), get_draft_node_choices(draft_state)

    transitions = _parse_transitions(n_transitions)

    validation_spec = {}
    if n_validation and n_validation.strip():
        try:
            from llm_engine import llm_engine
            validation_spec = llm_engine.compile_validation_rule(n_validation.strip())
        except Exception:
            validation_spec = {"raw_rule": n_validation.strip(), "rule_type": "NONE", "fallback_message": "Invalid input, please try again."}

    payload = {
        "name": n_name.strip(),
        "type": n_type,
        "prompt": n_prompt.strip(),
        "static_message": n_static.strip() if n_static else None,
        "variables_needed": [v.strip() for v in n_variables.split(",") if v.strip()] if n_variables else [],
        "tools": [t.strip() for t in n_tools.split(",") if t.strip()] if n_tools else [],
        "is_global": n_global,
        "max_turns": int(n_max_turns) if n_max_turns else 3,
        "transitions": transitions,
        "start_speaker": n_start_speaker or "agent",
        "validation_spec": validation_spec,
    }

    data, err = api("POST", "/api/nodes", payload)
    if err:
        return draft_state, f" Error creating node: {err}", render_draft_nodes(draft_state), get_draft_node_choices(draft_state)

    # Attach draft metadata
    data["_is_start"] = False
    new_draft = list(draft_state) + [data]

    msg = f"✅ Node **{data['name']}** (`{data['node_id']}`) added."
    return new_draft, msg, render_draft_nodes(new_draft), get_draft_node_choices(new_draft)


def remove_node_from_draft(node_id_to_remove, draft_state):
    """Remove a node from the draft (and delete from backend)."""
    if not node_id_to_remove:
        return draft_state, "⚠️ Select a node to remove.", render_draft_nodes(draft_state), get_draft_node_choices(draft_state)

    new_draft = [n for n in draft_state if n["node_id"] != node_id_to_remove]
    _, err = api("DELETE", f"/api/nodes/{node_id_to_remove}")
    msg = f"🗑️ Removed node `{node_id_to_remove}`." if not err else f"Removed from draft (API error: {err})"
    return new_draft, msg, render_draft_nodes(new_draft), get_draft_node_choices(new_draft)


def delete_node_from_agent(agent_id, node_id_to_del, also_delete_node):
    """
    Detach a node from an existing agent (and optionally permanently delete it).
    1. Removes node_id from agent's nodes + global_nodes lists via PUT /api/agents.
    2. If start_node was this node, reassigns or clears it.
    3. If also_delete_node is True, calls DELETE /api/nodes/{node_id}.
    Returns (status_msg, updated node dropdown, updated summary markdown).
    """
    if not agent_id:
        return "⚠️ Select an agent first.", gr.update(), "_(Select an agent first)_"
    if not node_id_to_del:
        return "⚠️ Select a node to remove.", gr.update(), "_(Select a node)_"

    # Fetch current agent
    current, err = api("GET", f"/api/agents/{agent_id}")
    if err:
        return f"❌ Error fetching agent: {err}", gr.update(), ""

    nodes = [n for n in current.get("nodes", []) if n != node_id_to_del]
    global_nodes = [n for n in current.get("global_nodes", []) if n != node_id_to_del]

    payload = {"nodes": nodes, "global_nodes": global_nodes}
    start_node = current.get("start_node")
    if start_node == node_id_to_del:
        new_start = nodes[0] if nodes else None
        payload["start_node"] = new_start

    _, err = api("PUT", f"/api/agents/{agent_id}", payload)
    if err:
        return f"❌ Error updating agent: {err}", gr.update(), ""

    msg = f"✅ Node `{node_id_to_del}` removed from agent."
    if start_node == node_id_to_del:
        msg += f" (Start node updated to {payload.get('start_node') or 'None'})"

    if also_delete_node:
        _, del_err = api("DELETE", f"/api/nodes/{node_id_to_del}")
        if del_err:
            msg += f"\n⚠️ Note: Could not permanently delete node from backend: {del_err}"
        else:
            msg += " (Node permanently deleted from backend.)"

    # Reload node dropdown and summary
    node_dd_update, summary = load_agent_nodes_for_update(agent_id)
    return msg, node_dd_update, summary


def set_start_node_in_draft(start_node_id, draft_state):
    """Mark the selected node as the start node in draft metadata."""
    if not start_node_id:
        return draft_state, render_draft_nodes(draft_state)
    new_draft = []
    for n in draft_state:
        n = dict(n)
        n["_is_start"] = (n["node_id"] == start_node_id)
        new_draft.append(n)
    return new_draft, render_draft_nodes(new_draft)


def get_kb_docs_choices():
    """Get list of documents from the knowledge base."""
    data, err = api("GET", "/api/knowledge-base/documents")
    choices = []
    if data and "collections" in data:
        for c in data["collections"]:
            for d in c.get("documents", []):
                choices.append((f"{d.get('filename', 'Unknown')} ({d.get('doc_id', 'Unknown')})", d.get("doc_id")))
    return gr.update(choices=choices)


def create_agent_with_nodes(a_name, a_mode, a_system_prompt, a_lang, a_personality,
                             a_tools_str, a_docs, draft_state, start_node_dd,
                             a_model="qwen low",
                             a_first_message="", a_fallback_message="", a_label="",
                             a_temperature=0.7, a_max_output_tokens=60, a_model_timeout_ms=60000,
                             a_stt_vendor="smallest", a_stt_normalize=True, a_stt_diarize=False,
                             a_stt_sensitivity="normal", a_stt_keywords="",
                             a_tts_vendor="smallest", a_tts_gender="female",
                             a_tts_speed=1.0, a_tts_sample_rate=24000, a_tts_temperature=0.6,
                             a_tts_buffer="balanced", a_lid_method="sarvam webapi",
                             a_translation_provider="sarvam", a_is_active=True,
                             a_default_params="", a_swap_rules=""):
    """Create the agent using the draft node list."""
    if not a_name or not a_system_prompt:
        return "⚠️ Agent Name and System Prompt are required.", ""

    parsed_swap = {}
    if a_swap_rules and a_swap_rules.strip():
        try:
            parsed_swap = json.loads(a_swap_rules.strip())
        except Exception as e:
            return f"❌ Language Swap Rules is not valid JSON: {e}", ""

    parsed_default_params = None
    if a_default_params and a_default_params.strip():
        try:
            parsed_default_params = json.loads(a_default_params.strip())
        except Exception:
            parsed_default_params = a_default_params.strip()

    base_payload = {
        "name": a_name.strip(),
        "system_prompt": a_system_prompt.strip(),
        "language": a_lang or "english",
        "personality": a_personality.strip() if a_personality else None,
        "swap_rules": parsed_swap,
        "default_parameters": parsed_default_params,
        "doc_ids": a_docs if a_docs else [],
        "llm_model": a_model or "qwen low",
        "first_message": a_first_message.strip() if a_first_message else None,
        "fallback_message": a_fallback_message.strip() if a_fallback_message else None,
        "label": a_label.strip() if a_label else None,
        "temperature": float(a_temperature) if a_temperature is not None else 0.7,
        "max_output_tokens": int(a_max_output_tokens) if a_max_output_tokens else 60,
        "model_timeout_ms": int(a_model_timeout_ms) if a_model_timeout_ms else 60000,
        "stt_vendor": a_stt_vendor or "smallest",
        "stt_normalize_text": bool(a_stt_normalize),
        "stt_diarize": bool(a_stt_diarize),
        "stt_sensitivity": a_stt_sensitivity or "normal",
        "stt_keywords": a_stt_keywords or "",
        "tts_vendor": a_tts_vendor or "smallest",
        "tts_voice_gender": a_tts_gender or "female",
        "tts_speed": float(a_tts_speed) if a_tts_speed is not None else 1.0,
        "tts_sample_rate": int(a_tts_sample_rate) if a_tts_sample_rate else 24000,
        "tts_temperature": float(a_tts_temperature) if a_tts_temperature is not None else 0.6,
        "tts_buffer_strategy": a_tts_buffer or "balanced",
        "lid_method": a_lid_method or "sarvam webapi",
        "translation_provider": a_translation_provider or "sarvam",
        "is_active": bool(a_is_active),
    }

    if a_mode == "flow":
        if not draft_state:
            return "⚠️ Flow mode requires at least one node. Add nodes below.", ""

        # Determine start node
        start_node = start_node_dd
        if not start_node:
            # Default: first node in draft
            start_node = draft_state[0]["node_id"]

        all_node_ids = [n["node_id"] for n in draft_state]
        global_node_ids = [n["node_id"] for n in draft_state if n.get("is_global")]

        payload = {
            **base_payload,
            "mode": "flow",
            "start_node": start_node,
            "nodes": all_node_ids,
            "global_nodes": global_node_ids,
            "tools": [],
        }
    else:
        # single_prompt mode
        payload = {
            **base_payload,
            "mode": "single_prompt",
            "start_node": None,
            "nodes": [],
            "global_nodes": [],
            "tools": [t.strip() for t in a_tools_str.split(",") if t.strip()] if a_tools_str else [],
        }

    data, err = api("POST", "/api/agents", payload)
    if err:
        return f" Error: {err}", ""

    config_json = data.get("agent_config_json", {})
    import json as _json
    config_str = _json.dumps(config_json, indent=2, ensure_ascii=False) if config_json else "(not available)"

    status_msg = (
        f"✅ Agent **{data['name']}** (`{data['agent_id']}`) created! "
        f"Mode: {data.get('mode', 'flow')} | "
        f"Nodes: {len(data.get('nodes', []))} | "
        f"Start: {data.get('start_node', 'N/A')}"
    )
    return status_msg, config_str


def refresh_agents():
    data, err = api("GET", "/api/agents")
    if err:
        return f"Error: {err}", gr.update(choices=[])
    agents = data.get("agents", [])
    if not agents:
        return "No agents yet.", gr.update(choices=[])
    lines = []
    for a in agents:
        mode = a.get("mode", "flow").upper()
        lines.append(f"**{a['name']}** (`{a['agent_id']}`) — {mode}")
        if mode == "FLOW":
            lines.append(f"  Start: {a.get('start_node', 'N/A')} | Nodes: {len(a.get('nodes', []))} | Global: {len(a.get('global_nodes', []))}")
        else:
            tools = a.get("tools", [])
            lines.append(f"  Tools: {tools if tools else 'None'}")
        lines.append(f"  Lang: {a.get('language', 'en')} | Personality: {a.get('personality', 'N/A')}")
        lines.append("")
    choices = [(f"{a['name']} ({a['agent_id']})", a["agent_id"]) for a in agents]
    return "\n".join(lines), gr.update(choices=choices)


def delete_agent(agent_id):
    if not agent_id:
        return "Select an agent."
    _, err = api("DELETE", f"/api/agents/{agent_id}")
    if err:
        return f"Error: {err}"
    return f"Deleted: {agent_id}"


# ══════════════════════════════════════════════════════════════════════════════
# AGENT UPDATE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_update_agent_choices():
    """Get agent list for the update dropdown."""
    data, err = api("GET", "/api/agents")
    if data:
        choices = [(f"{a['name']} ({a['agent_id']})", a["agent_id"]) for a in data.get("agents", [])]
        return gr.update(choices=choices)
    return gr.update(choices=[])


def load_agent_for_update(agent_id):
    """Load agent data into form fields for editing."""
    if not agent_id:
        return ("", "flow", "", "english", "", "", "", [], "qwen low",
                "", "", "", 0.7, 60, 60000,
                "smallest", True, False, "normal", "",
                "smallest", "female", 1.0, 24000, 0.6, "balanced",
                "sarvam webapi", "sarvam", True, "", "",
                "_(Select an agent to load its details)_")

    data, err = api("GET", f"/api/agents/{agent_id}")
    if err:
        return ("", "flow", "", "english", "", "", "", [], "qwen low",
                "", "", "", 0.7, 60, 60000,
                "smallest", True, False, "normal", "",
                "smallest", "female", 1.0, 24000, 0.6, "balanced",
                "sarvam webapi", "sarvam", True, "", "",
                f"❌ Error loading agent: {err}")

    # Format nodes list for display
    nodes_display = ", ".join(data.get("nodes", []))
    global_nodes_display = ", ".join(data.get("global_nodes", []))
    tools_display = ", ".join(data.get("tools", []))
    raw_model = data.get("llm_model") or (data.get("pipeline_config") or {}).get("llm_model") or "qwen low"
    agent_model = raw_model.lower() if isinstance(raw_model, str) and raw_model.lower() in MODEL_CHOICES else "qwen low"

    # Pipeline config fields
    pc = data.get("pipeline_config") or {}
    stt_vendor = data.get("stt_vendor") or pc.get("stt_vendor") or "smallest"
    tts_vendor = data.get("tts_vendor") or pc.get("tts_vendor") or "smallest"

    def_params = data.get("default_parameters") or ""
    if isinstance(def_params, (dict, list)):
        def_params_str = json.dumps(def_params, indent=2, ensure_ascii=False)
    else:
        def_params_str = str(def_params) if def_params else ""

    swap_rules = data.get("swap_rules") or {}
    if isinstance(swap_rules, (dict, list)):
        swap_rules_str = json.dumps(swap_rules, indent=2, ensure_ascii=False)
    else:
        swap_rules_str = str(swap_rules) if swap_rules else ""

    status = f"✅ Loaded: **{data['name']}** (`{agent_id}`) — ready to edit"

    return (
        data.get("name", ""),
        data.get("mode", "flow"),
        data.get("system_prompt", ""),
        data.get("language", "english"),
        data.get("personality", "") or "",
        tools_display,
        data.get("start_node", "") or "",
        data.get("doc_ids", []),
        agent_model,
        # New fields
        data.get("first_message", "") or "",
        data.get("fallback_message", "") or "",
        data.get("label", "") or "",
        float(data.get("temperature") or pc.get("temperature") or 0.7),
        int(data.get("max_output_tokens") or pc.get("max_output_tokens") or 60),
        int(data.get("model_timeout_ms") or pc.get("model_timeout_ms") or 60000),
        stt_vendor,
        bool(data.get("stt_normalize_text") if data.get("stt_normalize_text") is not None else pc.get("stt_normalize_text", True)),
        bool(data.get("stt_diarize") if data.get("stt_diarize") is not None else pc.get("stt_diarize", False)),
        data.get("stt_sensitivity") or pc.get("stt_sensitivity") or "normal",
        data.get("stt_keywords") or pc.get("stt_keywords") or "",
        tts_vendor,
        data.get("tts_voice_gender") or pc.get("tts_voice_gender") or "female",
        float(data.get("tts_speed") or pc.get("tts_speed") or 1.0),
        int(data.get("tts_sample_rate") or pc.get("tts_sample_rate") or 24000),
        float(data.get("tts_temperature") or pc.get("tts_temperature") or 0.6),
        data.get("tts_buffer_strategy") or pc.get("tts_buffer_strategy") or "balanced",
        data.get("lid_method") or pc.get("lid_method") or "sarvam webapi",
        data.get("translation_provider") or pc.get("translation_provider") or "sarvam",
        bool(data.get("is_active", True)),
        def_params_str,
        swap_rules_str,
        status,
    )


def save_agent_update(agent_id, u_name, u_mode, u_system_prompt, u_lang,
                      u_personality, u_tools_str, u_start_node, u_docs, u_model=None,
                      u_first_message=None, u_fallback_message=None, u_label=None,
                      u_temperature=None, u_max_output_tokens=None, u_model_timeout_ms=None,
                      u_stt_vendor=None, u_stt_normalize=None, u_stt_diarize=None,
                      u_stt_sensitivity=None, u_stt_keywords=None,
                      u_tts_vendor=None, u_tts_gender=None,
                      u_tts_speed=None, u_tts_sample_rate=None, u_tts_temperature=None,
                      u_tts_buffer=None, u_lid_method=None, u_translation_provider=None,
                      u_is_active=None, u_default_params=None, u_swap_rules=None):
    """
    Save partial update — only send fields that the user actually changed.
    Compares current form values with what's stored in the DB and sends only diffs.
    """
    if not agent_id:
        return "⚠️ Select an agent first."

    # Fetch current agent data from DB for comparison
    current, err = api("GET", f"/api/agents/{agent_id}")
    if err:
        return f"❌ Error fetching agent: {err}"

    pc = current.get("pipeline_config") or {}

    # Build payload with ONLY changed fields
    payload = {}

    if u_name and u_name.strip() and u_name.strip() != current.get("name", ""):
        payload["name"] = u_name.strip()

    if u_mode and u_mode != current.get("mode", "flow"):
        payload["mode"] = u_mode

    if u_system_prompt and u_system_prompt.strip() and u_system_prompt.strip() != current.get("system_prompt", ""):
        payload["system_prompt"] = u_system_prompt.strip()

    if u_lang and u_lang != current.get("language", "english"):
        payload["language"] = u_lang

    current_personality = current.get("personality") or ""
    if (u_personality or "").strip() != current_personality:
        payload["personality"] = u_personality.strip() if (u_personality or "").strip() else None

    # Tools comparison
    new_tools = [t.strip() for t in u_tools_str.split(",") if t.strip()] if u_tools_str else []
    current_tools = current.get("tools", [])
    if new_tools != current_tools:
        payload["tools"] = new_tools

    # Start node comparison
    current_start = current.get("start_node") or ""
    if (u_start_node or "").strip() != current_start:
        payload["start_node"] = (u_start_node or "").strip() if (u_start_node or "").strip() else None

    # Docs comparison
    current_docs = current.get("doc_ids", [])
    if (u_docs or []) != current_docs:
        payload["doc_ids"] = u_docs or []

    # Model comparison
    current_model = current.get("llm_model") or pc.get("llm_model") or "qwen low"
    if u_model and u_model != current_model:
        payload["llm_model"] = u_model

    # first_message
    current_fm = current.get("first_message") or ""
    new_fm = (u_first_message or "").strip()
    if new_fm != current_fm:
        payload["first_message"] = new_fm if new_fm else None

    # fallback_message
    current_fb = current.get("fallback_message") or ""
    new_fb = (u_fallback_message or "").strip()
    if new_fb != current_fb:
        payload["fallback_message"] = new_fb if new_fb else None

    # label
    current_label = current.get("label") or ""
    new_label = (u_label or "").strip()
    if new_label != current_label:
        payload["label"] = new_label if new_label else None

    # temperature
    if u_temperature is not None:
        cur_temp = float(current.get("temperature") or pc.get("temperature") or 0.7)
        if abs(float(u_temperature) - cur_temp) > 0.001:
            payload["temperature"] = float(u_temperature)

    # max_output_tokens
    if u_max_output_tokens is not None:
        cur_mox = int(current.get("max_output_tokens") or pc.get("max_output_tokens") or 60)
        if int(u_max_output_tokens) != cur_mox:
            payload["max_output_tokens"] = int(u_max_output_tokens)

    # model_timeout_ms
    if u_model_timeout_ms is not None:
        cur_mto = int(current.get("model_timeout_ms") or pc.get("model_timeout_ms") or 60000)
        if int(u_model_timeout_ms) != cur_mto:
            payload["model_timeout_ms"] = int(u_model_timeout_ms)

    # STT fields
    for field, cur_key, new_val in [
        ("stt_vendor", "stt_vendor", u_stt_vendor),
        ("stt_sensitivity", "stt_sensitivity", u_stt_sensitivity),
        ("stt_keywords", "stt_keywords", u_stt_keywords),
        ("tts_vendor", "tts_vendor", u_tts_vendor),
        ("tts_voice_gender", "tts_voice_gender", u_tts_gender),
        ("tts_buffer_strategy", "tts_buffer_strategy", u_tts_buffer),
        ("lid_method", "lid_method", u_lid_method),
        ("translation_provider", "translation_provider", u_translation_provider),
    ]:
        cur = current.get(cur_key) or pc.get(cur_key) or ""
        if new_val and new_val != cur:
            payload[field] = new_val

    if u_stt_normalize is not None:
        cur_sn = bool(current.get("stt_normalize_text") if current.get("stt_normalize_text") is not None else pc.get("stt_normalize_text", True))
        if bool(u_stt_normalize) != cur_sn:
            payload["stt_normalize_text"] = bool(u_stt_normalize)

    if u_stt_diarize is not None:
        cur_sd = bool(current.get("stt_diarize") if current.get("stt_diarize") is not None else pc.get("stt_diarize", False))
        if bool(u_stt_diarize) != cur_sd:
            payload["stt_diarize"] = bool(u_stt_diarize)

    if u_tts_speed is not None:
        cur_ts = float(current.get("tts_speed") or pc.get("tts_speed") or 1.0)
        if abs(float(u_tts_speed) - cur_ts) > 0.001:
            payload["tts_speed"] = float(u_tts_speed)

    if u_tts_sample_rate is not None:
        cur_tsr = int(current.get("tts_sample_rate") or pc.get("tts_sample_rate") or 24000)
        if int(u_tts_sample_rate) != cur_tsr:
            payload["tts_sample_rate"] = int(u_tts_sample_rate)

    if u_tts_temperature is not None:
        cur_tt = float(current.get("tts_temperature") or pc.get("tts_temperature") or 0.6)
        if abs(float(u_tts_temperature) - cur_tt) > 0.001:
            payload["tts_temperature"] = float(u_tts_temperature)

    if u_is_active is not None:
        if bool(u_is_active) != bool(current.get("is_active", True)):
            payload["is_active"] = bool(u_is_active)

    # default_parameters
    if u_default_params is not None:
        new_dp = u_default_params.strip()
        cur_dp = current.get("default_parameters") or ""
        if isinstance(cur_dp, (dict, list)):
            cur_dp = json.dumps(cur_dp, ensure_ascii=False)
        if new_dp != str(cur_dp).strip():
            try:
                payload["default_parameters"] = json.loads(new_dp) if new_dp else None
            except Exception:
                payload["default_parameters"] = new_dp if new_dp else None

    # swap_rules
    if u_swap_rules is not None:
        try:
            parsed_sr = json.loads(u_swap_rules.strip()) if u_swap_rules.strip() else {}
        except Exception:
            parsed_sr = {}
        if parsed_sr != (current.get("swap_rules") or {}):
            payload["swap_rules"] = parsed_sr

    if not payload:
        return "ℹ️ No changes detected — nothing to update."

    # Send only the changed fields
    data, err = api("PUT", f"/api/agents/{agent_id}", payload)
    if err:
        return f"❌ Error updating: {err}"

    changed_fields = ", ".join(payload.keys())
    return f"✅ Updated **{data['name']}** — changed: {changed_fields}"


def load_agent_nodes_for_update(agent_id):
    """Load the nodes belonging to this agent for individual node editing."""
    if not agent_id:
        return gr.update(choices=[]), "_(Select an agent first)_"

    data, err = api("GET", f"/api/agents/{agent_id}")
    if err:
        return gr.update(choices=[]), f" Error: {err}"

    all_node_ids = list(set(data.get("nodes", []) + data.get("global_nodes", [])))
    if not all_node_ids:
        return gr.update(choices=[]), "_(This agent has no nodes)_"

    choices = []
    lines = []
    for nid in all_node_ids:
        node_data, nerr = api("GET", f"/api/nodes/{nid}")
        if node_data:
            label = f"{node_data['name']} ({nid})"
            choices.append((label, nid))
            globe = " 🌐" if node_data.get("is_global") else ""
            trans_count = len(node_data.get("transitions", []))
            lines.append(
                f"• **{node_data['name']}** (`{nid}`){globe} — "
                f"{node_data['type']} | Turns: {node_data.get('max_turns', 3)} | "
                f"Transitions: {trans_count}"
            )

    summary = "\n".join(lines) if lines else "_(No nodes found)_"
    return gr.update(choices=choices), summary


def load_node_for_update(node_id):
    """Load a single node's data into the node edit form."""
    if not node_id:
        return ("", "conversation", "", "", "", "", False, 3, "", "", "agent", "_(Select a node)_")

    data, err = api("GET", f"/api/nodes/{node_id}")
    if err:
        return ("", "conversation", "", "", "", "", False, 3, "", "", "agent", f"❌ Error: {err}")

    variables_str = ", ".join(data.get("variables_needed", []))
    tools_str = ", ".join(data.get("tools", []))

    # Format transitions back to editable text — now includes on_transition_tool
    trans_lines = []
    for t in data.get("transitions", []):
        kw_str = ", ".join(t.get("keywords", []))
        line = f"{t.get('to_node', '')} | {t.get('condition', '')}"
        if kw_str:
            line += f" | {kw_str}"
        if t.get("on_transition_tool"):
            line += f" | {t['on_transition_tool']}"
        trans_lines.append(line)
    transitions_str = "\n".join(trans_lines)

    status = f"✅ Loaded node: **{data['name']}** (`{node_id}`)"

    v_spec = data.get("validation_spec")
    if isinstance(v_spec, str):
        try:
            v_spec = json.loads(v_spec)
        except Exception:
            v_spec = {}
    elif not isinstance(v_spec, dict):
        v_spec = {}
    raw_val_rule = v_spec.get("raw_rule", "") or ""

    return (
        data.get("name", ""),
        data.get("type", "conversation"),
        data.get("prompt", ""),
        data.get("static_message", "") or "",
        variables_str,
        tools_str,
        data.get("is_global", False),
        data.get("max_turns", 3),
        transitions_str,
        raw_val_rule,
        data.get("start_speaker", "agent"),
        status,
    )


def save_node_update(node_id, un_name, un_type, un_prompt, un_static,
                     un_variables, un_tools, un_global, un_max_turns, un_transitions,
                     un_validation, un_start_speaker=None):
    """Save partial node update — only send fields that changed."""
    if not node_id:
        return "⚠️ Select a node first."

    # Fetch current node from DB
    current, err = api("GET", f"/api/nodes/{node_id}")
    if err:
        return f"❌ Error fetching node: {err}"

    payload = {}

    if un_name and un_name.strip() and un_name.strip() != current.get("name", ""):
        payload["name"] = un_name.strip()

    if un_type and un_type != current.get("type", "conversation"):
        payload["type"] = un_type

    if un_prompt and un_prompt.strip() and un_prompt.strip() != current.get("prompt", ""):
        payload["prompt"] = un_prompt.strip()

    current_static = current.get("static_message") or ""
    if (un_static or "").strip() != current_static:
        payload["static_message"] = (un_static or "").strip() if (un_static or "").strip() else None

    new_vars = [v.strip() for v in un_variables.split(",") if v.strip()] if un_variables else []
    if new_vars != current.get("variables_needed", []):
        payload["variables_needed"] = new_vars

    new_tools = [t.strip() for t in un_tools.split(",") if t.strip()] if un_tools else []
    if new_tools != current.get("tools", []):
        payload["tools"] = new_tools

    if un_global != current.get("is_global", False):
        payload["is_global"] = un_global

    if int(un_max_turns) != current.get("max_turns", 3):
        payload["max_turns"] = int(un_max_turns)

    new_transitions = _parse_transitions(un_transitions)
    if new_transitions != current.get("transitions", []):
        payload["transitions"] = new_transitions

    # start_speaker
    if un_start_speaker and un_start_speaker != current.get("start_speaker", "agent"):
        payload["start_speaker"] = un_start_speaker

    curr_v_spec = current.get("validation_spec")
    if isinstance(curr_v_spec, str):
        try:
            curr_v_spec = json.loads(curr_v_spec)
        except Exception:
            curr_v_spec = {}
    elif not isinstance(curr_v_spec, dict):
        curr_v_spec = {}
    current_val_raw = curr_v_spec.get("raw_rule", "") or ""

    val_text = (un_validation or "").strip()
    if val_text != current_val_raw:
        if val_text:
            try:
                from llm_engine import llm_engine
                payload["validation_spec"] = llm_engine.compile_validation_rule(val_text)
            except Exception:
                payload["validation_spec"] = {"raw_rule": val_text, "rule_type": "NONE", "fallback_message": "Invalid input, please try again."}
        else:
            payload["validation_spec"] = {}

    if not payload:
        return "ℹ️ No changes detected — nothing to update."

    data, err = api("PUT", f"/api/nodes/{node_id}", payload)
    if err:
        return f"❌ Error updating node: {err}"

    changed_fields = ", ".join(payload.keys())
    return f"✅ Updated node **{data['name']}** — changed: {changed_fields}"


# ══════════════════════════════════════════════════════════════════════════════
# ADD NODE TO EXISTING AGENT — two options
# ══════════════════════════════════════════════════════════════════════════════

def _attach_node_to_agent(agent_id, node_id, is_global):
    """
    Internal helper: append node_id to the agent's nodes / global_nodes list
    and PUT the updated lists back to the agent.
    Returns (success_msg, err_msg).
    """
    current, err = api("GET", f"/api/agents/{agent_id}")
    if err:
        return None, f" Error fetching agent: {err}"

    nodes = list(current.get("nodes", []))
    global_nodes = list(current.get("global_nodes", []))

    if is_global:
        if node_id not in global_nodes:
            global_nodes.append(node_id)
        if node_id not in nodes:
            nodes.append(node_id)
    else:
        if node_id not in nodes:
            nodes.append(node_id)

    payload = {"nodes": nodes, "global_nodes": global_nodes}
    data, err = api("PUT", f"/api/agents/{agent_id}", payload)
    if err:
        return None, f" Error updating agent node list: {err}"
    return data, None


def add_new_node_to_agent(
    agent_id,
    an_name, an_type, an_prompt, an_static, an_variables,
    an_tools, an_global, an_max_turns, an_transitions, an_validation,
    an_start_speaker="agent",
):
    """
    Option 1 — Create a brand-new node via POST /api/nodes,
    then attach it to the selected agent.
    """
    if not agent_id:
        return "⚠️ Select an agent first.", gr.update()
    if not an_name or not an_prompt:
        return "⚠️ Node Name and Prompt are required.", gr.update()

    transitions = _parse_transitions(an_transitions)

    validation_spec = {}
    if an_validation and an_validation.strip():
        try:
            from llm_engine import llm_engine
            validation_spec = llm_engine.compile_validation_rule(an_validation.strip())
        except Exception:
            validation_spec = {"raw_rule": an_validation.strip(), "rule_type": "NONE", "fallback_message": "Invalid input, please try again."}

    payload = {
        "name": an_name.strip(),
        "type": an_type,
        "prompt": an_prompt.strip(),
        "static_message": an_static.strip() if an_static else None,
        "variables_needed": [v.strip() for v in an_variables.split(",") if v.strip()] if an_variables else [],
        "tools": [t.strip() for t in an_tools.split(",") if t.strip()] if an_tools else [],
        "is_global": an_global,
        "max_turns": int(an_max_turns) if an_max_turns else 3,
        "transitions": transitions,
        "start_speaker": an_start_speaker or "agent",
        "validation_spec": validation_spec,
    }

    node_data, err = api("POST", "/api/nodes", payload)
    if err:
        return f"❌ Error creating node: {err}", gr.update()

    new_node_id = node_data["node_id"]
    _, attach_err = _attach_node_to_agent(agent_id, new_node_id, an_global)
    if attach_err:
        return attach_err, gr.update()

    # Reload node dropdown for the agent
    node_dd_update, summary = load_agent_nodes_for_update(agent_id)
    return (
        f"✅ Created & attached node **{node_data['name']}** (`{new_node_id}`) to agent.",
        node_dd_update,
    )


def add_existing_node_to_agent(agent_id, existing_node_id, as_global):
    """
    Option 2 — Attach an already-existing node (by node_id) to the selected agent.
    Validates that the node exists before attaching.
    """
    if not agent_id:
        return "⚠️ Select an agent first.", gr.update()
    if not existing_node_id or not existing_node_id.strip():
        return "⚠️ Provide an existing node_id.", gr.update()

    nid = existing_node_id.strip()

    # Validate node exists
    node_data, err = api("GET", f"/api/nodes/{nid}")
    if err:
        return f" Node `{nid}` not found: {err}", gr.update()

    _, attach_err = _attach_node_to_agent(agent_id, nid, as_global)
    if attach_err:
        return attach_err, gr.update()

    # Reload node dropdown for the agent
    node_dd_update, _ = load_agent_nodes_for_update(agent_id)
    return (
        f"✅ Existing node **{node_data['name']}** (`{nid}`) attached to agent.",
        node_dd_update,
    )


def toggle_add_node_option(choice):
    """Show the correct sub-panel based on the user's addition method choice."""
    show_new = (choice == "option1")
    return gr.update(visible=show_new), gr.update(visible=not show_new)


def toggle_mode_panels(mode):
    """Show/hide node workflow panel vs single-prompt tools panel."""
    show_nodes = (mode == "flow")
    return gr.update(visible=show_nodes), gr.update(visible=not show_nodes)


def clear_draft():
    """Reset the draft state for a new agent."""
    return [], "_(No nodes added yet.)_", gr.update(choices=[], value=None), ""


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: CHAT
# ══════════════════════════════════════════════════════════════════════════════

def get_agent_choices():
    data, err = api("GET", "/api/agents")
    if data:
        return [(f"{a['name']} ({a['agent_id']})", a["agent_id"]) for a in data.get("agents", [])]
    return []


def get_customer_choices():
    choices = [("None — no customer record (ask for phone number)", None)]
    data, err = api("GET", "/api/cbs/customers")
    if data:
        choices += [(f"{c['name']} — {c['mobile']}", c["mobile"]) for c in data.get("customers", [])]
    return choices


def refresh_chat_dropdowns():
    agents = get_agent_choices()
    customers = get_customer_choices()
    return gr.update(choices=agents), gr.update(choices=customers, value=None)


def start_chat(agent_id, mobile):
    if not agent_id:
        return [{"role": "assistant", "content": "Select an agent first."}], "", None
    payload = {"agent_id": agent_id}
    if mobile:
        payload["mobile"] = mobile
    data, err = api("POST", "/api/chat/start", payload)
    if err:
        return [{"role": "assistant", "content": f"Error: {err}"}], "", None
    
    session_id = data["session_id"]
    greeting = data["greeting"]
    status = f"Session: {session_id} | Node: {data['current_node_name']}"
    return [{"role": "assistant", "content": greeting}], status, session_id


def send_message(message, history, session_state, agent_id, mobile, image_obj):
    """
    Send message and stream the response token-by-token from /api/chat/stream SSE endpoint.
    Gradio chatbot supports streaming via generator functions that yield partial updates.
    """
    # Determine if we have a message or an image (or both)
    has_text = bool(message and message.strip())
    has_image = bool(image_obj is not None)

    if not has_text and not has_image:
        yield history or [], "", "", gr.update()
        return
    
    if not session_state:
        history = history or []
        user_display = message if has_text else "[Image attached]"
        history.append({"role": "user", "content": user_display})
        history.append({"role": "assistant", "content": "Start a chat first (click Start Call)."})
        yield history, "", "", gr.update(value=None)
        return

    history = history or []

    payload = {
        "session_id": session_state,
        "message": message.strip() if has_text else "Please process the attached document.",
    }

    user_display = payload["message"]

    if has_image:
        try:
            import base64
            import os
            with open(image_obj.name, "rb") as f:
                file_bytes = f.read()
            b64_str = base64.b64encode(file_bytes).decode("utf-8")
            payload["image_base64"] = b64_str
            filename = os.path.basename(image_obj.name)
            user_display += f"\n\n[Attached: {filename}]"
        except Exception as e:
            history.append({"role": "user", "content": user_display})
            history.append({"role": "assistant", "content": f"Failed to read image: {e}"})
            yield history, "", "", gr.update(value=None)
            return

    # Add user message to history
    history.append({"role": "user", "content": user_display})
    # Add empty assistant message (will be filled by streaming)
    history.append({"role": "assistant", "content": ""})

    # Yield immediately to show user message
    yield history, "", "Generating...", gr.update(value=None)

    # Stream from SSE endpoint
    try:
        url = f"{API_BASE}/api/chat/stream"
        with httpx.stream("POST", url, json=payload, timeout=httpx.Timeout(5.0, read=120.0)) as response:
            if response.status_code != 200:
                history[-1]["content"] = f"Error: {response.status_code}"
                yield history, "", "Error", gr.update(value=None)
                return

            accumulated = ""
            status = ""

            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue

                data_str = line[6:]  # strip "data: " prefix
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if event.get("type") == "token":
                    accumulated += event.get("content", "")
                    history[-1]["content"] = accumulated
                    yield history, "", "Streaming...", gr.update(value=None)

                elif event.get("type") == "done":
                    # Final event — update with complete response + metadata
                    accumulated = event.get("response", accumulated)
                    history[-1]["content"] = accumulated
                    trans = "YES" if event.get("transitioned") else "NO"
                    status = f"Node: {event.get('current_node_name', '?')} | Transitioned: {trans} | {event.get('duration_ms', 0):.0f}ms"
                    yield history, "", status, gr.update(value=None)

                elif event.get("type") == "error":
                    history[-1]["content"] = f"Error: {event.get('content', 'Unknown')}"
                    yield history, "", "Error", gr.update(value=None)
                    return

    except httpx.ConnectError:
        history[-1]["content"] = "Error: Server not running"
        yield history, "", "Connection failed", gr.update(value=None)
    except httpx.TimeoutException:
        history[-1]["content"] = "Error: Timeout"
        yield history, "", "Timeout", gr.update(value=None)
    except Exception as e:
        history[-1]["content"] = f"Error: {e}"
        yield history, "", "Error", gr.update(value=None)





# ══════════════════════════════════════════════════════════════════════════════
# BUILD UI
# ══════════════════════════════════════════════════════════════════════════════

with gr.Blocks(title="Knight Flow Generic") as app:

    gr.Markdown("# 🤖 Knight Flow Generic — Dynamic Multi-Agent Platform")
    gr.Markdown("Build conversational agents by configuring node workflows directly inside the **Agent Builder** tab.")

    with gr.Tabs():

        # ── TAB 1: Tool Registry ─────────────────────────────────────────────
        with gr.Tab("🔧 Tool Registry"):
            gr.Markdown("### Register & Manage APIs / Tools")

            # ── Existing Tools & Deletion ─────────────────────────────────────
            with gr.Accordion("📋 Existing Tools (View & Delete)", open=False):
                tool_list = gr.Markdown("Click Refresh...")
                tool_delete_select = gr.Dropdown(label="Select Tool to Delete", choices=[])
                with gr.Row():
                    tool_refresh_btn = gr.Button("🔄 Refresh Tools", variant="secondary")
                    tool_delete_btn = gr.Button("🗑️ Delete Selected Tool", variant="stop")
                tool_delete_status = gr.Textbox(label="Tool Delete Status", interactive=False)

            gr.Markdown("---")
            gr.Markdown("### ✨ Register New Tool")
            with gr.Row():
                with gr.Column():
                    t_name = gr.Textbox(label="Name *", placeholder="CBS Lookup")
                    t_desc = gr.Textbox(label="Description", placeholder="Fetch customer data")
                    t_type = gr.Dropdown(label="Tool Type", choices=["api_call", "webhook", "internal"], value="api_call", info="api_call = HTTP API | webhook = event callback | internal = local function")
                    t_method = gr.Dropdown(label="Method", choices=["GET", "POST", "PUT", "DELETE"], value="GET")
                    t_endpoint = gr.Textbox(label="Endpoint *", placeholder="/api/cbs/summary/{mobile}")
                with gr.Column():
                    t_content_type = gr.Radio(
                        label="Content Type (quick-select)",
                        choices=[
                            "(none / keep as-is)",
                            "application/json",
                            "multipart/form-data",
                            "application/x-www-form-urlencoded",
                        ],
                        value="(none / keep as-is)",
                        info="For file-upload APIs choose multipart/form-data — the engine decodes {InputImage} to bytes automatically.",
                    )
                    t_params = gr.Textbox(
                        label="Request Body (JSON)",
                        lines=4,
                        placeholder=(
                            'JSON body — use {Variable} placeholders.\n'
                            'For multipart file upload:\n'
                            '{"file": "{InputImage}", "doc_type": "aadhaar", "customer_id": "{CustomerId}"}'
                        ),
                    )
                    t_headers = gr.Textbox(
                        label="Headers (key=value per line)",
                        lines=3,
                        placeholder=(
                            "Authorization=Bearer {AuthToken}\n"
                            "Content-Type=application/json\n"
                            "# For file upload: Content-Type=multipart/form-data"
                        ),
                    )
                    t_mapping = gr.Textbox(label="Response Body Template (JSON)", lines=4, placeholder='{"customer": {"name": "{CustomerName}"}, "loans": [{"emi": "{EMIAmount}"}]}')

            gr.Markdown("#### ⚡ Execution & Async Flow")
            with gr.Row():
                t_exec_mode = gr.Dropdown(
                    label="Execution Mode",
                    choices=["sync", "async"],
                    value="sync",
                    info="sync = agent waits for the real result. async = fires in the background; agent keeps talking and gets the result on a later turn."
                )
                with gr.Column(visible=False) as async_fields_panel:
                    t_timeout_ms = gr.Number(label="Timeout (ms)", value=30000, precision=0, minimum=1000)
                    t_on_complete = gr.Dropdown(
                        label="On Complete",
                        choices=["conversation", "next_tool_call"],
                        value="conversation",
                        info="What the agent should do once the real result arrives"
                    )
                    t_next_tool = gr.Textbox(
                        label="Next Tool ID (optional)",
                        placeholder="e.g. send_sms (only used when On Complete is next_tool_call)",
                        info="Chained tool triggered automatically once this async call finishes."
                    )
                    t_meanwhile = gr.Dropdown(
                        label="Meanwhile",
                        choices=["progress_the_journey", "small_talk"],
                        value="progress_the_journey",
                        info="What the agent does while the job runs — prefer progress_the_journey when there's a genuinely useful next step"
                    )

            tool_create_btn = gr.Button("➕ Register Tool", variant="primary", size="lg")
            tool_status = gr.Textbox(label="Creation Status", interactive=False)

        # ── TAB 3: AGENT BUILDER (with inline Node Workflow) ─────────────────
        with gr.Tab("🤖 Agent Builder"):
            gr.Markdown("### Configure Agent + Build Node Workflow")

            # ── Existing Agents ───────────────────────────────────────────────
            with gr.Accordion("📋 Existing Agents", open=False):
                agent_list = gr.Markdown("Click Refresh...")
                agent_select = gr.Dropdown(label="Select Agent (to delete)", choices=[])
                with gr.Row():
                    agent_refresh_btn = gr.Button("🔄 Refresh Agents", variant="secondary")
                    agent_delete_btn = gr.Button("🗑️ Delete Selected", variant="stop")
                agent_delete_status = gr.Textbox(label="Status", interactive=False)

            gr.Markdown("---")
            gr.Markdown("### ✨ Create New Agent")

            # ── Agent Meta Fields ─────────────────────────────────────────────
            with gr.Row():
                with gr.Column(scale=1):
                    a_name = gr.Textbox(label="Agent Name *", placeholder="e.g. Collection Agent")
                    a_mode = gr.Dropdown(
                        label="Mode *",
                        choices=["flow", "single_prompt"],
                        value="single_prompt",
                        info="'flow' = node-based workflow | 'single_prompt' = single LLM call with tools"
                    )
                    a_lang = gr.Dropdown(
                        label="Language",
                        choices=LANGUAGE_CHOICES,
                        value="english"
                    )
                    a_personality = gr.Textbox(label="Personality", placeholder="professional, empathetic")
                    a_label = gr.Textbox(label="Label / Category", placeholder="support, collections, sales")
                    a_model = gr.Dropdown(
                        label="LLM Model",
                        choices=MODEL_CHOICES,
                        value="qwen low",
                        info="Select LLM model for this agent"
                    )
                    a_is_active = gr.Checkbox(label="✅ Agent Active", value=True, info="Inactive agents cannot be called")
                    with gr.Row():
                        a_docs = gr.Dropdown(
                            label="Knowledge Base Documents",
                            multiselect=True,
                            choices=[],
                            info="Select documents to attach to this agent.",
                            scale=4,
                        )
                        a_docs_refresh_btn = gr.Button("🔄 Refresh Docs", variant="secondary", scale=1, size="sm")

                with gr.Column(scale=2):
                    a_prompt = gr.Textbox(
                        label="System Prompt *",
                        lines=5,
                        placeholder="For flow mode: brief base prompt (e.g. 'You are a helpful collection agent...')\nFor single_prompt mode: full agent behavior here."
                    )
                    a_first_message = gr.Textbox(
                        label="Greeting / First Message",
                        lines=2,
                        placeholder="Hello! I'm calling from Knight Fintech regarding your account. Am I speaking with {CustomerName}?",
                        info="Opening message the agent says when the call starts. Leave blank to let the LLM generate it."
                    )
                    a_fallback_message = gr.Textbox(
                        label="Fallback Message",
                        lines=2,
                        placeholder="I'm sorry, I didn't quite understand that. Could you please repeat?",
                        info="Message spoken when the agent cannot understand or process a user response."
                    )

            gr.Markdown("#### ⚙️ LLM Parameters")
            with gr.Row():
                a_temperature = gr.Slider(label="Temperature", minimum=0.0, maximum=2.0, value=0.7, step=0.05, info="Controls response creativity. Lower = more deterministic.")
                a_max_output_tokens = gr.Number(label="Max Output Tokens", value=60, precision=0, info="Maximum tokens per LLM response turn.")
                a_model_timeout_ms = gr.Number(label="Model Timeout (ms)", value=60000, precision=0, info="LLM inference timeout in milliseconds.")

            with gr.Accordion("🎙️ STT / TTS / Pipeline Settings", open=False):
                gr.Markdown("##### 🎤 Speech-to-Text (STT)")
                with gr.Row():
                    a_stt_vendor = gr.Dropdown(label="STT Vendor", choices=STT_VENDOR_CHOICES, value="smallest")
                    a_stt_sensitivity = gr.Dropdown(label="VAD Sensitivity", choices=STT_SENSITIVITY_CHOICES, value="normal", info="Voice Activity Detection sensitivity")
                    a_stt_normalize = gr.Checkbox(label="Normalize Text (ITN)", value=True, info="Convert spoken numbers/dates to written form")
                    a_stt_diarize = gr.Checkbox(label="Speaker Diarization", value=False, info="Separate speakers in audio")
                a_stt_keywords = gr.Textbox(label="STT Keywords (comma-separated)", placeholder="EMI, payment, PTP, loan", info="Boost recognition of these domain-specific words")

                gr.Markdown("##### 🔊 Text-to-Speech (TTS)")
                with gr.Row():
                    a_tts_vendor = gr.Dropdown(label="TTS Vendor", choices=TTS_VENDOR_CHOICES, value="smallest")
                    a_tts_gender = gr.Dropdown(label="Voice Gender", choices=["female", "male"], value="female")
                    a_tts_buffer = gr.Dropdown(label="Buffer Strategy", choices=TTS_BUFFER_STRATEGY_CHOICES, value="balanced", info="balanced = default | low_latency = faster | quality = best audio")
                with gr.Row():
                    a_tts_speed = gr.Slider(label="Speed", minimum=0.5, maximum=2.0, value=1.0, step=0.05)
                    a_tts_sample_rate = gr.Number(label="Sample Rate (Hz)", value=24000, precision=0)
                    a_tts_temperature = gr.Slider(label="TTS Temperature", minimum=0.0, maximum=1.0, value=0.6, step=0.05, info="Randomness of TTS voice")

                gr.Markdown("##### 🌐 Language & Translation")
                with gr.Row():
                    a_lid_method = gr.Dropdown(label="LID Method", choices=LID_METHOD_CHOICES, value="sarvam webapi", info="Language Identification provider")
                    a_translation_provider = gr.Dropdown(label="Translation Provider", choices=TRANSLATION_PROVIDER_CHOICES, value="sarvam")

            with gr.Accordion("🔀 Advanced: Default Parameters & Language Swap Rules", open=False):
                with gr.Row():
                    a_default_params = gr.Textbox(
                        label="Default Parameters (JSON)",
                        lines=3,
                        placeholder='{\n  "CustomerName": "Valued Customer",\n  "DueDate": "2026-12-01"\n}',
                        info="Default template variable values when not available from customer profile"
                    )
                    a_swap_rules = gr.Textbox(
                        label="Language Swap Rules (JSON)",
                        lines=3,
                        placeholder='{\n  "Hindi": "agent_hindi_01",\n  "Marathi": "agent_marathi_01"\n}',
                        info="Map language to target agent_id for dynamic routing"
                    )

            # ── single_prompt tools (only visible in single_prompt mode) ──────
            with gr.Column(visible=False) as single_prompt_panel:
                gr.Markdown("#### 🔧 Agent-Level Tools (single_prompt mode)")
                a_tools_str = gr.Textbox(
                    label="Tool IDs — comma-separated",
                    placeholder="cbs_lookup, create_ptp, send_sms"
                )

            # ── Node Workflow Builder (only visible in flow mode) ─────────────
            with gr.Column(visible=False) as flow_panel:
                gr.Markdown("---")
                gr.Markdown(
                    "### 🔗 Node Workflow Builder\n"
                    "Add nodes one by one to build this agent's conversation flow. "
                    "The first node added becomes the default start node unless you change it."
                )

                # Draft state: list of node dicts
                draft_state = gr.State([])

                # Draft summary display
                draft_display = gr.Markdown("_(No nodes added yet. Use the form below to add nodes to this agent.)_")

                # Start node selector (populated dynamically from draft)
                with gr.Row():
                    start_node_dd = gr.Dropdown(
                        label="⭐ Set Start Node",
                        choices=[],
                        value=None,
                        info="Select which node the conversation begins at"
                    )
                    draft_clear_btn = gr.Button("🗑️ Clear All Draft Nodes", variant="stop", scale=0)

                node_draft_status = gr.Textbox(label="Node Status", interactive=False)

                gr.Markdown("---")

                # ── Inline Node Remove ────────────────────────────────────────
                with gr.Accordion("🗑️ Remove a Node from Draft", open=False):
                    remove_node_dd = gr.Dropdown(
                        label="Select Node to Remove",
                        choices=[],
                        info="This will also delete the node from the backend"
                    )
                    remove_node_btn = gr.Button("Remove Node", variant="stop")

                gr.Markdown("---")

                # ── Inline Node Form ──────────────────────────────────────────
                with gr.Accordion("➕ Add New Node to This Agent", open=True):
                    gr.Markdown("Fill in the details and click **Add Node** to create and attach it to this agent.")
                    with gr.Row():
                        with gr.Column():
                            n_name = gr.Textbox(label="Node Name *", placeholder="e.g. Greeting")
                            n_type = gr.Dropdown(
                                label="Node Type",
                                choices=["conversation", "function", "subagent"],
                                value="conversation"
                            )
                            n_start_speaker = gr.Dropdown(
                                label="Start Speaker",
                                choices=["agent", "user"],
                                value="agent",
                                info="Who speaks first in this node — 'agent' (bot speaks first) or 'user' (waits for user)"
                            )
                            n_global = gr.Checkbox(label="🌐 Global Node (reachable from any point)", value=False)
                            n_max_turns = gr.Number(label="Max Turns", value=3, precision=0)
                            n_variables = gr.Textbox(
                                label="Variables Needed (comma-separated)",
                                placeholder="CustomerName, EMIAmount"
                            )
                            n_tools = gr.Textbox(
                                label="Tool IDs (comma-separated)",
                                placeholder="cbs_lookup, create_ptp"
                            )
                        with gr.Column():
                            n_prompt = gr.Textbox(
                                label="Node Prompt (LLM instruction) *",
                                lines=5,
                                placeholder="What should the agent do in this node?\ne.g. Greet the customer warmly, confirm their name."
                            )
                            n_static = gr.Textbox(
                                label="Static Message (optional — sent verbatim before LLM)",
                                lines=3,
                                placeholder="Hello {CustomerName}, I'm calling about your loan..."
                            )
                            n_validation = gr.Textbox(
                                label="Input Validation Rule (optional - plain English)",
                                lines=2,
                                placeholder="e.g. Must be exactly 10 numeric digits starting with 6-9. If invalid, say: Please provide a valid 10-digit mobile number.",
                                info="Automatically compiled to deterministic validation rules to ensure 100% input accuracy."
                            )
                            n_transitions = gr.Textbox(
                                label="Transitions (one per line: to_node_id | condition | kw1, kw2 | on_transition_tool)",
                                lines=4,
                                placeholder="node_abc123 | Customer confirms identity | yes, speaking, haan\nnode_def456 | Wrong number | wrong number, galat\nnode_xyz | Payment agreed | yes, pay | send_sms",
                                info="Format: to_node | condition | keywords (optional) | on_transition_tool (optional tool_id fired on this transition)"
                            )

                    add_node_btn = gr.Button("➕ Add Node to Agent", variant="primary")

            gr.Markdown("---")
            agent_status = gr.Textbox(label="Agent Creation Status", interactive=False)
            agent_create_btn = gr.Button("🚀 Create Agent", variant="primary", size="lg")

            # Consolidated JSON viewer — shows what was stored in DB after agent creation
            with gr.Accordion("📄 View Consolidated Agent Config JSON (stored in DB)", open=False):
                gr.Markdown(
                    "This is the **consolidated agent config JSON** built and stored in the database "
                    "when the agent was created. It follows Retell-style schema extended with internal fields "
                    "(tools, variables_needed, keywords, etc.). The orchestrator loads this at session-start "
                    "to avoid per-turn DB lookups."
                )
                agent_config_json_display = gr.Code(
                    label="agent_config_json",
                    language="json",
                    interactive=False,
                    lines=30,
                )

            # ── UPDATE EXISTING AGENT ─────────────────────────────────────────
            gr.Markdown("---")
            gr.Markdown("### ✏️ Update Existing Agent")
            gr.Markdown(
                "Select an agent to edit. Only the fields you change will be updated — "
                "everything else stays as-is."
            )

            with gr.Row():
                update_agent_dd = gr.Dropdown(label="Select Agent to Edit", choices=[], scale=3)
                update_agent_refresh_btn = gr.Button("🔄 Refresh", variant="secondary", scale=1)
                update_agent_load_btn = gr.Button("📥 Load Agent", variant="primary", scale=1)

            update_agent_status = gr.Markdown("_(Select an agent and click Load)_")

            with gr.Accordion("📝 Agent Fields", open=True):
                with gr.Row():
                    with gr.Column(scale=1):
                        u_name = gr.Textbox(label="Agent Name", placeholder="Leave blank to keep current")
                        u_mode = gr.Dropdown(
                            label="Mode",
                            choices=["flow", "single_prompt"],
                            value="flow",
                        )
                        u_lang = gr.Dropdown(
                            label="Language",
                            choices=LANGUAGE_CHOICES,
                            value="english",
                        )
                        u_personality = gr.Textbox(label="Personality", placeholder="professional, empathetic")
                        u_label = gr.Textbox(label="Label / Category", placeholder="support, collections")
                        u_model = gr.Dropdown(
                            label="LLM Model",
                            choices=MODEL_CHOICES,
                            value="qwen low",
                            info="Select LLM model"
                        )
                        u_is_active = gr.Checkbox(label="✅ Agent Active", value=True)
                        u_tools_str = gr.Textbox(
                            label="Tool IDs (comma-separated)",
                            placeholder="cbs_lookup, create_ptp"
                        )
                        u_start_node = gr.Textbox(
                            label="Start Node ID",
                            placeholder="node_xxxxx"
                        )
                        with gr.Row():
                            u_docs = gr.Dropdown(
                                label="Knowledge Base Documents",
                                multiselect=True,
                                choices=[],
                                scale=4,
                            )
                            u_docs_refresh_btn = gr.Button("🔄 Refresh Docs", variant="secondary", scale=1, size="sm")
                    with gr.Column(scale=2):
                        u_system_prompt = gr.Textbox(
                            label="System Prompt",
                            lines=5,
                            placeholder="Edit system prompt here..."
                        )
                        u_first_message = gr.Textbox(
                            label="Greeting / First Message",
                            lines=2,
                            placeholder="Hello! I'm calling from Knight Fintech..."
                        )
                        u_fallback_message = gr.Textbox(
                            label="Fallback Message",
                            lines=2,
                            placeholder="I'm sorry, I didn't understand. Could you repeat?"
                        )

                gr.Markdown("#### ⚙️ LLM Parameters")
                with gr.Row():
                    u_temperature = gr.Slider(label="Temperature", minimum=0.0, maximum=2.0, value=0.7, step=0.05)
                    u_max_output_tokens = gr.Number(label="Max Output Tokens", value=60, precision=0)
                    u_model_timeout_ms = gr.Number(label="Model Timeout (ms)", value=60000, precision=0)

                with gr.Accordion("🎙️ STT / TTS / Pipeline Settings", open=False):
                    gr.Markdown("##### 🎤 STT")
                    with gr.Row():
                        u_stt_vendor = gr.Dropdown(label="STT Vendor", choices=STT_VENDOR_CHOICES, value="smallest")
                        u_stt_sensitivity = gr.Dropdown(label="VAD Sensitivity", choices=STT_SENSITIVITY_CHOICES, value="normal")
                        u_stt_normalize = gr.Checkbox(label="Normalize Text (ITN)", value=True)
                        u_stt_diarize = gr.Checkbox(label="Speaker Diarization", value=False)
                    u_stt_keywords = gr.Textbox(label="STT Keywords", placeholder="EMI, payment, loan")
                    gr.Markdown("##### 🔊 TTS")
                    with gr.Row():
                        u_tts_vendor = gr.Dropdown(label="TTS Vendor", choices=TTS_VENDOR_CHOICES, value="smallest")
                        u_tts_gender = gr.Dropdown(label="Voice Gender", choices=["female", "male"], value="female")
                        u_tts_buffer = gr.Dropdown(label="Buffer Strategy", choices=TTS_BUFFER_STRATEGY_CHOICES, value="balanced")
                    with gr.Row():
                        u_tts_speed = gr.Slider(label="Speed", minimum=0.5, maximum=2.0, value=1.0, step=0.05)
                        u_tts_sample_rate = gr.Number(label="Sample Rate (Hz)", value=24000, precision=0)
                        u_tts_temperature = gr.Slider(label="TTS Temperature", minimum=0.0, maximum=1.0, value=0.6, step=0.05)
                    gr.Markdown("##### 🌐 Language & Translation")
                    with gr.Row():
                        u_lid_method = gr.Dropdown(label="LID Method", choices=LID_METHOD_CHOICES, value="sarvam webapi")
                        u_translation_provider = gr.Dropdown(label="Translation Provider", choices=TRANSLATION_PROVIDER_CHOICES, value="sarvam")

                with gr.Accordion("🔀 Advanced: Default Parameters & Language Swap Rules", open=False):
                    with gr.Row():
                        u_default_params = gr.Textbox(
                            label="Default Parameters (JSON)",
                            lines=3,
                            placeholder='{\n  "CustomerName": "Valued Customer"\n}',
                            info="Default template variable values"
                        )
                        u_swap_rules = gr.Textbox(
                            label="Language Swap Rules (JSON)",
                            lines=3,
                            placeholder='{\n  "Hindi": "agent_hindi_01"\n}',
                            info="Language routing rules"
                        )

                update_agent_save_btn = gr.Button("💾 Save Changes (Agent)", variant="primary", size="lg")
                update_agent_save_status = gr.Textbox(label="Update Status", interactive=False)

            # ── ADD NODE TO AGENT ──────────────────────────────────────────────
            with gr.Accordion("➕ Add Node to This Agent", open=False):
                gr.Markdown(
                    "Add a node to the selected agent — either **define a new node** from scratch, "
                    "or **attach an existing node** by its `node_id`."
                )

                add_node_method = gr.Radio(
                    label="How do you want to add the node?",
                    choices=[
                        ("Option 1 — Define a brand-new node", "option1"),
                        ("Option 2 — Attach an existing node by node_id", "option2"),
                    ],
                    value="option1",
                )

                # ── Option 1: Create a new node ───────────────────────────────
                with gr.Column(visible=True) as add_node_new_panel:
                    gr.Markdown("#### ✨ New Node Details")
                    with gr.Row():
                        with gr.Column():
                            an_name = gr.Textbox(label="Node Name *", placeholder="e.g. Verification")
                            an_type = gr.Dropdown(
                                label="Node Type",
                                choices=["conversation", "function", "subagent"],
                                value="conversation"
                            )
                            an_global = gr.Checkbox(label="🌐 Global Node", value=False)
                            an_max_turns = gr.Number(label="Max Turns", value=3)
                            an_variables = gr.Textbox(
                                label="Variables Needed (comma-separated)",
                                placeholder="CustomerName, EMIAmount"
                            )
                            an_tools = gr.Textbox(
                                label="Tool IDs (comma-separated)",
                                placeholder="cbs_lookup, create_ptp"
                            )
                        with gr.Column():
                            an_prompt = gr.Textbox(
                                label="Node Prompt (LLM instruction) *",
                                lines=5,
                                placeholder="What should the agent do in this node?"
                            )
                            an_static = gr.Textbox(
                                label="Static Message (optional)",
                                lines=3,
                                placeholder="Hello {CustomerName}, ..."
                            )
                            an_validation = gr.Textbox(
                                label="Input Validation Rule (optional - plain English)",
                                lines=2,
                                placeholder="e.g. Must be exactly 10 numeric digits starting with 6-9. If invalid, say: Please provide a valid 10-digit mobile number.",
                                info="Automatically compiled to deterministic validation rules to ensure 100% input accuracy."
                            )
                            an_transitions = gr.Textbox(
                                label="Transitions (one per line: to_node_id | condition | kw1, kw2 | on_transition_tool)",
                                lines=4,
                                placeholder="node_abc123 | Customer confirms identity | yes, speaking\nnode_xyz | Payment agreed | | send_sms",
                                info="Format: to_node | condition | keywords (optional) | on_transition_tool (optional)"
                            )
                        an_start_speaker = gr.Dropdown(
                            label="Start Speaker",
                            choices=["agent", "user"],
                            value="agent",
                            info="Who speaks first in this node"
                        )

                    add_new_node_btn = gr.Button("➕ Create & Attach Node", variant="primary")

                # ── Option 2: Attach existing node ────────────────────────────
                with gr.Column(visible=False) as add_node_existing_panel:
                    gr.Markdown("#### 🔗 Attach Existing Node")
                    gr.Markdown(
                        "Enter the `node_id` of a node that already exists in the system. "
                        "It will be added to this agent's node list."
                    )
                    with gr.Row():
                        existing_node_id_input = gr.Textbox(
                            label="Existing Node ID *",
                            placeholder="node_xxxxxxxx",
                            scale=3,
                            info="The node_id of the existing node to attach"
                        )
                        existing_node_as_global = gr.Checkbox(
                            label="🌐 Attach as Global Node",
                            value=False,
                            scale=1
                        )

                    attach_existing_btn = gr.Button("🔗 Attach Existing Node", variant="primary")

                add_node_to_agent_status = gr.Textbox(label="Status", interactive=False)

            # ── UPDATE NODE (within selected agent) ───────────────────────────
            with gr.Accordion("🔗 Update Node (within selected agent)", open=False):
                gr.Markdown(
                    "Edit individual nodes of the selected agent. "
                    "Only changed fields will be updated."
                )
                update_nodes_summary = gr.Markdown("_(Load an agent first)_")

                with gr.Row():
                    update_node_dd = gr.Dropdown(label="Select Node to Edit / Delete", choices=[], scale=3)
                    update_node_load_btn = gr.Button("📥 Load Node", variant="primary", scale=1)

                update_node_status = gr.Markdown("_(Select a node)_")

                with gr.Row():
                    with gr.Column():
                        un_name = gr.Textbox(label="Node Name")
                        un_type = gr.Dropdown(
                            label="Node Type",
                            choices=["conversation", "function", "subagent"],
                            value="conversation"
                        )
                        un_start_speaker = gr.Dropdown(
                            label="Start Speaker",
                            choices=["agent", "user"],
                            value="agent",
                            info="Who speaks first — 'agent' (bot speaks first) or 'user'"
                        )
                        un_global = gr.Checkbox(label="🌐 Global Node", value=False)
                        un_max_turns = gr.Number(label="Max Turns", value=3, precision=0)
                        un_variables = gr.Textbox(
                            label="Variables Needed (comma-separated)",
                            placeholder="CustomerName, EMIAmount"
                        )
                        un_tools = gr.Textbox(
                            label="Tool IDs (comma-separated)",
                            placeholder="cbs_lookup, create_ptp"
                        )
                    with gr.Column():
                        un_prompt = gr.Textbox(
                            label="Node Prompt",
                            lines=5,
                            placeholder="LLM instruction for this node..."
                        )
                        un_static = gr.Textbox(
                            label="Static Message",
                            lines=3,
                            placeholder="Verbatim message before LLM..."
                        )
                        un_validation = gr.Textbox(
                            label="Input Validation Rule (optional - plain English)",
                            lines=2,
                            placeholder="e.g. Must be exactly 10 numeric digits starting with 6-9. If invalid, say: Please provide a valid 10-digit mobile number.",
                            info="Automatically compiled to deterministic validation rules to ensure 100% input accuracy."
                        )
                        un_transitions = gr.Textbox(
                            label="Transitions (one per line: to_node_id | condition | kw1, kw2 | on_transition_tool)",
                            lines=4,
                            placeholder="node_abc123 | Customer confirms | yes, haan\nnode_xyz | Payment agreed | | send_sms",
                            info="Format: to_node | condition | keywords (optional) | on_transition_tool (optional)"
                        )

                update_node_save_btn = gr.Button("💾 Save Changes (Node)", variant="primary")
                update_node_save_status = gr.Textbox(label="Node Update Status", interactive=False)

                gr.Markdown("---")
                gr.Markdown("#### 🗑️ Delete Node from This Agent")
                gr.Markdown("Select a node from the dropdown above, then click delete to detach (and optionally permanently remove) it.")
                with gr.Row():
                    del_node_also_delete = gr.Checkbox(
                        label="Also permanently delete node from backend (not just detach)",
                        value=False
                    )
                    del_node_btn = gr.Button("🗑️ Delete / Detach Selected Node", variant="stop", scale=1)
                del_node_status = gr.Textbox(label="Delete Status", interactive=False)

        # ── TAB 4: Knowledge Base ─────────────────────────────────────────────
        with gr.Tab("📚 Knowledge Base"):
            gr.Markdown("## 📚 Knowledge Base — Document Ingestion")
            gr.Markdown(
                "Upload one or more documents (PDF, DOCX, TXT, CSV, …) to the RAG "
                "knowledge base.  "
                "Files are forwarded to the RAG ingest service configured in `RAG_API_URL`."
            )

            with gr.Row():
                with gr.Column(scale=2):
                    kb_file_upload = gr.File(
                        label="Select Documents",
                        file_count="multiple",
                        file_types=[".pdf", ".docx", ".doc", ".txt", ".csv", ".md", ".json"],
                        height=200,
                    )
                    kb_upload_btn = gr.Button("⬆️ Upload to Knowledge Base", variant="primary", size="lg")

            kb_status = gr.Markdown("_Upload files and click the button above._")

        # ── TAB 5: Chat ───────────────────────────────────────────────────────
        with gr.Tab("💬 Chat"):
            gr.Markdown("### Chat with Dynamic Flow Agent")
            
            # This is the crucial fix: a per-browser-tab state variable
            session_state = gr.State(value=None)

            with gr.Row():
                chat_agent = gr.Dropdown(label="Agent", choices=[], scale=2)
                chat_customer = gr.Dropdown(label="Customer", choices=[], scale=2)
                chat_refresh_btn = gr.Button("🔄 Refresh", variant="secondary", scale=1)

            with gr.Row():
                chat_start_btn = gr.Button("📞 Start Call", variant="primary", scale=2)

            chat_status = gr.Textbox(label="Status", interactive=False)

            chatbot = gr.Chatbot(label="Conversation", height=450)

            with gr.Row():
                image_upload = gr.File(
                    label="Attach Document (Optional)",
                    file_types=[".jpg", ".jpeg", ".png", ".webp", ".pdf"],
                    scale=1,
                )
                chat_input = gr.Textbox(placeholder="Type response... (or leave blank if just uploading)", scale=4, show_label=False)
                chat_send_btn = gr.Button("Send ➤", variant="primary", scale=1)

            chat_clear_btn = gr.Button("🧹 Clear Chat", variant="stop")

    # ══════════════════════════════════════════════════════════════════════════
    # EVENT HANDLERS
    # ══════════════════════════════════════════════════════════════════════════

    # Tab 1 — Tool Registry
    tool_refresh_btn.click(fn=refresh_tools, outputs=[tool_list, tool_delete_select])
    tool_delete_btn.click(fn=delete_tool_api, inputs=[tool_delete_select], outputs=[tool_delete_status, tool_delete_select])
    t_exec_mode.change(fn=toggle_async_fields, inputs=[t_exec_mode], outputs=[async_fields_panel])
    t_content_type.change(
        fn=apply_content_type,
        inputs=[t_content_type, t_headers],
        outputs=[t_headers],
    )
    tool_create_btn.click(
        fn=create_tool,
        inputs=[
            t_name, t_desc, t_type, t_method, t_endpoint, t_params, t_headers, t_mapping,
            t_exec_mode, t_timeout_ms, t_on_complete, t_meanwhile, t_next_tool,
        ],
        outputs=[tool_status, tool_delete_select],
    )

    # Tab 3 — Agent Builder: mode toggle
    a_mode.change(
        fn=toggle_mode_panels,
        inputs=[a_mode],
        outputs=[flow_panel, single_prompt_panel],
    )

    # Tab 3 — Agent Builder: Add node to draft
    add_node_btn.click(
        fn=add_node_to_draft,
        inputs=[
            n_name, n_type, n_prompt, n_static, n_variables, n_tools,
            n_global, n_max_turns, n_transitions, n_validation,
            n_start_speaker, draft_state
        ],
        outputs=[draft_state, node_draft_status, draft_display, start_node_dd],
    ).then(
        # Also update the remove-node dropdown
        fn=get_draft_node_choices,
        inputs=[draft_state],
        outputs=[remove_node_dd],
    )

    # Tab 3 — Agent Builder: Remove node from draft
    remove_node_btn.click(
        fn=remove_node_from_draft,
        inputs=[remove_node_dd, draft_state],
        outputs=[draft_state, node_draft_status, draft_display, start_node_dd],
    ).then(
        fn=get_draft_node_choices,
        inputs=[draft_state],
        outputs=[remove_node_dd],
    )

    # Tab 3 — Agent Builder: Set start node (update display only)
    start_node_dd.change(
        fn=set_start_node_in_draft,
        inputs=[start_node_dd, draft_state],
        outputs=[draft_state, draft_display],
    )

    # Tab 3 — Agent Builder: Clear draft
    draft_clear_btn.click(
        fn=clear_draft,
        outputs=[draft_state, draft_display, start_node_dd, node_draft_status],
    ).then(
        fn=lambda: gr.update(choices=[]),
        outputs=[remove_node_dd],
    )

    # Tab 3 — Agent Builder: Create agent
    agent_refresh_btn.click(fn=refresh_agents, outputs=[agent_list, agent_select])
    agent_delete_btn.click(fn=delete_agent, inputs=[agent_select], outputs=[agent_delete_status])
    # Tab 3 — Agent Builder: Refresh docs dropdown
    a_docs_refresh_btn.click(fn=get_kb_docs_choices, outputs=[a_docs])

    agent_create_btn.click(
        fn=create_agent_with_nodes,
        inputs=[a_name, a_mode, a_prompt, a_lang, a_personality, a_tools_str, a_docs, draft_state, start_node_dd, a_model,
                a_first_message, a_fallback_message, a_label,
                a_temperature, a_max_output_tokens, a_model_timeout_ms,
                a_stt_vendor, a_stt_normalize, a_stt_diarize, a_stt_sensitivity, a_stt_keywords,
                a_tts_vendor, a_tts_gender, a_tts_speed, a_tts_sample_rate, a_tts_temperature,
                a_tts_buffer, a_lid_method, a_translation_provider, a_is_active,
                a_default_params, a_swap_rules],
        outputs=[agent_status, agent_config_json_display],
    )

    # Tab 3 — Agent Update: Refresh dropdown
    update_agent_refresh_btn.click(
        fn=get_update_agent_choices,
        outputs=[update_agent_dd],
    )

    # Tab 3 — Agent Update: Refresh docs dropdown
    u_docs_refresh_btn.click(fn=get_kb_docs_choices, outputs=[u_docs])

    # Tab 3 — Agent Update: Load agent into form
    update_agent_load_btn.click(
        fn=get_kb_docs_choices,
        outputs=[u_docs],
    ).then(
        fn=load_agent_for_update,
        inputs=[update_agent_dd],
        outputs=[u_name, u_mode, u_system_prompt, u_lang, u_personality, u_tools_str, u_start_node, u_docs, u_model,
                 u_first_message, u_fallback_message, u_label,
                 u_temperature, u_max_output_tokens, u_model_timeout_ms,
                 u_stt_vendor, u_stt_normalize, u_stt_diarize, u_stt_sensitivity, u_stt_keywords,
                 u_tts_vendor, u_tts_gender, u_tts_speed, u_tts_sample_rate, u_tts_temperature,
                 u_tts_buffer, u_lid_method, u_translation_provider, u_is_active,
                 u_default_params, u_swap_rules,
                 update_agent_status],
    ).then(
        fn=load_agent_nodes_for_update,
        inputs=[update_agent_dd],
        outputs=[update_node_dd, update_nodes_summary],
    )

    # Tab 3 — Agent Update: Save agent changes
    update_agent_save_btn.click(
        fn=save_agent_update,
        inputs=[update_agent_dd, u_name, u_mode, u_system_prompt, u_lang, u_personality, u_tools_str, u_start_node, u_docs, u_model,
                u_first_message, u_fallback_message, u_label,
                u_temperature, u_max_output_tokens, u_model_timeout_ms,
                u_stt_vendor, u_stt_normalize, u_stt_diarize, u_stt_sensitivity, u_stt_keywords,
                u_tts_vendor, u_tts_gender, u_tts_speed, u_tts_sample_rate, u_tts_temperature,
                u_tts_buffer, u_lid_method, u_translation_provider, u_is_active,
                u_default_params, u_swap_rules],
        outputs=[update_agent_save_status],
    )

    # Tab 3 — Add Node to Agent: toggle method panel
    add_node_method.change(
        fn=toggle_add_node_option,
        inputs=[add_node_method],
        outputs=[add_node_new_panel, add_node_existing_panel],
    )

    # Tab 3 — Add Node to Agent: Option 1 — create & attach new node
    add_new_node_btn.click(
        fn=add_new_node_to_agent,
        inputs=[
            update_agent_dd,
            an_name, an_type, an_prompt, an_static, an_variables,
            an_tools, an_global, an_max_turns, an_transitions, an_validation,
            an_start_speaker,
        ],
        outputs=[add_node_to_agent_status, update_node_dd],
    )

    # Tab 3 — Add Node to Agent: Option 2 — attach existing node
    attach_existing_btn.click(
        fn=add_existing_node_to_agent,
        inputs=[update_agent_dd, existing_node_id_input, existing_node_as_global],
        outputs=[add_node_to_agent_status, update_node_dd],
    )

    # Tab 3 — Node Update: Load node into form
    update_node_load_btn.click(
        fn=load_node_for_update,
        inputs=[update_node_dd],
        outputs=[un_name, un_type, un_prompt, un_static, un_variables, un_tools, un_global, un_max_turns, un_transitions, un_validation, un_start_speaker, update_node_status],
    )

    # Tab 3 — Node Update: Save node changes
    update_node_save_btn.click(
        fn=save_node_update,
        inputs=[update_node_dd, un_name, un_type, un_prompt, un_static, un_variables, un_tools, un_global, un_max_turns, un_transitions, un_validation, un_start_speaker],
        outputs=[update_node_save_status],
    )

    # Tab 3 — Delete node from agent
    del_node_btn.click(
        fn=delete_node_from_agent,
        inputs=[update_agent_dd, update_node_dd, del_node_also_delete],
        outputs=[del_node_status, update_node_dd, update_nodes_summary],
    )

    # Tab 4 — Knowledge Base
    kb_upload_btn.click(
        fn=upload_kb_files,
        inputs=[kb_file_upload],
        outputs=[kb_status],
    )

    # Tab 5 — Chat
    chat_refresh_btn.click(fn=refresh_chat_dropdowns, outputs=[chat_agent, chat_customer])
    
    # start_chat returns: chatbot, chat_status, session_state
    chat_start_btn.click(
        fn=start_chat, 
        inputs=[chat_agent, chat_customer], 
        outputs=[chatbot, chat_status, session_state]
    )
    
    # send_message takes session_state, returns: chatbot, chat_input, chat_status, image_upload
    chat_send_btn.click(
        fn=send_message,
        inputs=[chat_input, chatbot, session_state, chat_agent, chat_customer, image_upload],
        outputs=[chatbot, chat_input, chat_status, image_upload]
    )
    chat_input.submit(
        fn=send_message,
        inputs=[chat_input, chatbot, session_state, chat_agent, chat_customer, image_upload],
        outputs=[chatbot, chat_input, chat_status, image_upload]
    )
    # Clear chat also clears the session state
    chat_clear_btn.click(
        fn=lambda: ([], "", "", None, None), 
        outputs=[chatbot, chat_input, chat_status, image_upload, session_state]
    )


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Knight Flow Generic — Dynamic Multi-Agent Platform")
    print("  Backend:  python main.py  (port 8101)")
    print("  Frontend: python gradio_app.py")
    print("=" * 55 + "\n")
    app.launch(server_port= 1333, share=True)
