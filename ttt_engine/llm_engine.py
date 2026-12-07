"""
llm_engine.py — LLM Interface for Generation + Transition Evaluation
======================================================================
Core functions:
  1. generate_response() — Generate agent response for current node
  2. evaluate_transition() — Check if a transition condition is met
  3. flex_mode_evaluate() — Flex Mode: LLM picks best node when no edge matches
  4. detect_tool_intent() — Subagent: LLM decides which tool to call

Uses the local model selected by MODEL_PATH via transformers.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
import threading
import time as _time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
    TextIteratorStreamer,
)


from config import cfg
from error_logger import log_error
from logger import get_logger

logger = get_logger(__name__)


# ── TTFT Timer ───────────────────────────────────────────────────────────────

class _TTFTTimer(LogitsProcessor):
    """
    Hooks into model.generate() as a LogitsProcessor to record wall-clock
    time-to-first-token (TTFT) without requiring a separate forward pass.
    The __call__ fires once per generated token; we capture only the first.
    """
    def __init__(self):
        self._t0 = _time.perf_counter()
        self.ttft_ms: Optional[float] = None

    def __call__(self, input_ids, scores):
        if self.ttft_ms is None:
            self.ttft_ms = (_time.perf_counter() - self._t0) * 1000
        return scores


# ── System Prompt KV Cache ────────────────────────────────────────────────────

class SystemPromptCache:
    """
    Bounded LRU cache that stores prefill-phase KV states for static system
    prompts. Keyed by a 16-char SHA-256 hex digest of the prompt text.

    Why this helps:
      Every call to model.generate() must process all input tokens through
      every transformer layer (prefill). When the system prompt is the same
      across turns (same agent, same node type), we pay the prefill cost for
      those tokens over and over. By caching the resulting past_key_values
      tensor tuple after a single forward() pass, subsequent generate() calls
      start with the KV state already populated and only process the shorter
      user+history suffix — cutting prefill time proportionally.

    Thread safety:
      Protected by a dedicated Lock; GPU tensors are kept on-device and NOT
      copied (avoid memory doubling). Callers must NOT mutate the returned
      past_key_values in place — generate() consumes but does not modify them.
    """

    def __init__(self, max_entries: int = 4):
        self.max_entries = max_entries
        self._cache: OrderedDict[str, Tuple] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _hash(text: str) -> str:
        """16-char hex digest of the system prompt string."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def get(self, prompt_text: str) -> Optional[Tuple]:
        """Return cached past_key_values or None on miss. Bumps LRU order on hit."""
        key = self._hash(prompt_text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)  # mark as recently used
                self._hits += 1
                return self._cache[key]
            self._misses += 1
            return None

    def put(self, prompt_text: str, past_key_values: Tuple) -> None:
        """Store past_key_values; evicts LRU entry when at capacity."""
        key = self._hash(prompt_text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.max_entries:
                    evicted_key, _ = self._cache.popitem(last=False)  # pop LRU
                    logger.info(f"[KVCache] Evicted LRU entry key={evicted_key}")
            self._cache[key] = past_key_values

    def invalidate(self, prompt_text: str) -> None:
        """Remove a specific entry (e.g. after agent config update)."""
        key = self._hash(prompt_text)
        with self._lock:
            self._cache.pop(key, None)

    def clear(self) -> None:
        """Flush the entire cache and free GPU memory."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._cache),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 3) if total else 0.0,
            }


# ── Local LLM ────────────────────────────────────────────────────────────────

class LLMEngine:
    """Loads the configured model for response generation and transition evaluation."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._loaded = False
        self._lock = threading.Lock()
        # Serializes actual model.generate()/model() calls. generate_response()
        # and friends are dispatched onto worker threads via asyncio.to_thread so
        # the event loop stays free for concurrent async tool I/O; this lock keeps
        # those worker threads from calling into the same GPU model at once.
        self._generate_lock = threading.Lock()
        # Prefill-phase KV cache — only materialised on CUDA
        self._kv_cache: Optional[SystemPromptCache] = None

    def load(self):
        """Load model and tokenizer."""
        if self._loaded:
            return

        with self._lock:
            if self._loaded:
                return

            logger.info(f"[LLM] Loading from: {cfg.MODEL_PATH}")
            logger.info(f"[LLM] Device: {self.device}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                cfg.MODEL_PATH, trust_remote_code=True
            )

            if self.device == "cuda":
                model_config = AutoConfig.from_pretrained(
                    cfg.MODEL_PATH, trust_remote_code=True
                )
                model_kwargs = {
                    "config": model_config,
                    "device_map": "auto",
                    "trust_remote_code": True,
                }
                if getattr(model_config, "quantization_config", None):
                    logger.info("[LLM] Using the model's native quantization config")
                    self.model = AutoModelForCausalLM.from_pretrained(
                        cfg.MODEL_PATH, **model_kwargs
                    )
                else:
                    try:
                        model_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_use_double_quant=True,
                        )
                        self.model = AutoModelForCausalLM.from_pretrained(
                            cfg.MODEL_PATH, **model_kwargs
                        )
                        logger.info("[LLM] Model loaded with 4-bit quantization (GPU)")
                    except Exception as quant_err:
                        logger.warning(
                            f"[LLM] 4-bit quantization unavailable ({quant_err}), loading in float16 on GPU"
                        )
                        self.model = AutoModelForCausalLM.from_pretrained(
                            cfg.MODEL_PATH,
                            torch_dtype=torch.float16,
                            device_map="auto",
                            trust_remote_code=True,
                        )
                        logger.info("[LLM] Model loaded in float16 directly on GPU")
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    cfg.MODEL_PATH,
                    torch_dtype=torch.float32,
                    trust_remote_code=True
                )
                self.model.to(self.device)

            self.model.eval()
            self._loaded = True

            # Initialise the system-prompt KV cache (CUDA only, if enabled)
            if self.device == "cuda" and cfg.KV_CACHE_ENABLED:
                self._kv_cache = SystemPromptCache(
                    max_entries=cfg.KV_CACHE_MAX_ENTRIES
                )
                logger.info(
                    f"[KVCache] System-prompt KV cache enabled | "
                    f"max_entries={cfg.KV_CACHE_MAX_ENTRIES}"
                )
            else:
                reason = "CPU device" if self.device != "cuda" else "disabled via config"
                logger.info(f"[KVCache] System-prompt KV cache NOT active ({reason})")

            logger.info("[LLM] Model ready")

    def unload(self):
        """Unload model and tokenizer, clear KV cache, and free GPU/CPU memory."""
        with self._lock, self._generate_lock:
            if self._kv_cache is not None:
                try:
                    self._kv_cache.clear()
                except Exception as e:
                    logger.warning(f"[LLM] Error clearing KV cache: {e}")
                self._kv_cache = None

            if self.model is not None:
                try:
                    del self.model
                except Exception as e:
                    logger.warning(f"[LLM] Error deleting model: {e}")
                self.model = None

            if self.tokenizer is not None:
                try:
                    del self.tokenizer
                except Exception as e:
                    logger.warning(f"[LLM] Error deleting tokenizer: {e}")
                self.tokenizer = None

            self._loaded = False

            import gc
            gc.collect()

            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

            logger.info("[LLM] Model unloaded and memory cleared.")

    def load_model(self, model_path: str):
        """Load a specific model by path, unloading any previously loaded model first."""
        cfg.MODEL_PATH = model_path
        if self._loaded:
            self.unload()
        self.load()

    def _generate(self, messages: List[Dict[str, str]], max_tokens: int = None, greedy: bool = False, temperature: float = None) -> str:
        """Core generation from messages (used by all utility methods).

        greedy=True → deterministic decoding (no sampling). Used for routing /
        tool-selection / extraction decisions where the same input must always
        produce the same output. Response generation for the customer keeps
        greedy=False so replies stay natural and varied.
        """
        if not self._loaded:
            self.load()

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=10000,
        ).to(self.device)

        eff_temp = temperature if temperature is not None else cfg.TEMPERATURE

        ttft_timer = _TTFTTimer()
        with self._generate_lock, torch.no_grad():
            if greedy:
                # Deterministic decoding — identical input always routes the same way.
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens or cfg.MAX_NEW_TOKENS,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.1,
                    use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    logits_processor=LogitsProcessorList([ttft_timer]),
                )
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens or cfg.MAX_NEW_TOKENS,
                    temperature=eff_temp,
                    top_p=cfg.TOP_P,
                    top_k=cfg.TOP_K,
                    do_sample=True,
                    repetition_penalty=1.1,
                    use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    logits_processor=LogitsProcessorList([ttft_timer]),
                )
        if ttft_timer.ttft_ms is not None:
            logger.info(f"[LLM] TTFT={ttft_timer.ttft_ms:.0f}ms (no-cache path)")

        input_length = inputs["input_ids"].shape[-1]
        generated_ids = outputs[0][input_length:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response.strip()
    
    def _generate_stream(self, messages: List[Dict[str, str]], max_tokens: int = None, temperature: float = None):
        """
        Streaming version of _generate(). Yields decoded text chunks token by
        token as the model produces them.

        Uses TextIteratorStreamer so model.generate() runs in a background
        thread while the main thread iterates the streamer for tokens.
        """
        if not self._loaded:
            self.load()

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=10000,
        ).to(self.device)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        eff_temp = temperature if temperature is not None else cfg.TEMPERATURE

        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_tokens or cfg.MAX_NEW_TOKENS,
            temperature=eff_temp,
            top_p=cfg.TOP_P,
            top_k=cfg.TOP_K,
            do_sample=True,
            repetition_penalty=1.1,
            use_cache=True,
            cache_implementation='offloaded',
            pad_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )

        # model.generate() blocks until done — run it in a thread so we can
        # iterate the streamer concurrently on the calling thread. Acquire
        # _generate_lock inside the thread target so this call is serialized
        # against every other model.generate()/model() call, same as the
        # non-streaming paths — without it, a concurrent locked call (e.g.
        # evaluate_transition/detect_tool_intent from another session) can
        # touch the same GPU/quantized model state at once and corrupt output.
        def _run_generate():
            with self._generate_lock, torch.no_grad():
                self.model.generate(**gen_kwargs)

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        for token_text in streamer:
            yield token_text

        thread.join()

    # ── Prefill-phase KV cache helpers ────────────────────────────────────────

    def _get_or_create_system_kv_cache(
        self, system_prompt_text: str
    ) -> Optional[Tuple]:
        """
        Return cached past_key_values for `system_prompt_text`, computing and
        storing them on a cache miss.

        Strategy
        --------
        On a MISS we:
          1. Tokenize a messages list that contains ONLY the system message,
             rendered through apply_chat_template (without the generation prompt)
             so the token sequence exactly matches what would precede the first
             user turn in a real call.
          2. Run a single model.forward() in no-grad mode to obtain
             past_key_values.  No tokens are generated — this is a pure prefill.
          3. Store the KV states in the LRU cache.

        On a HIT a deep copy of the stored tensors is returned (still on GPU).
        A copy is mandatory: model.generate() extends past_key_values in place
        (it's a mutable Cache object), so handing out the stored reference
        would let generation silently bake each turn's tokens into the cached
        "system-prompt-only" entry. Left unfixed, every later turn (and every
        other session sharing the same resolved system prompt) reuses that
        corrupted, ever-growing cache and produces garbled output.

        Returns None if the KV cache is not active (CPU, disabled, or error).
        """
        if self._kv_cache is None:
            return None

        # ── Cache hit ────────────────────────────────────────────────────────
        cached = self._kv_cache.get(system_prompt_text)
        if cached is not None:
            stats = self._kv_cache.stats
            logger.info(
                f"[KVCache] HIT | size={stats['size']} "
                f"hit_rate={stats['hit_rate']:.1%}"
            )
            return copy.deepcopy(cached)

        # ── Cache miss — run prefill forward pass ────────────────────────────
        logger.info("[KVCache] MISS — running prefill forward pass for system prompt")
        try:
            # Build the system-only message list and render to text.
            # We do NOT add the generation prompt here; the system prompt sits
            # at position 0 and we want its KV states exactly as they would
            # appear at the beginning of any real conversation.
            sys_messages = [{"role": "system", "content": system_prompt_text}]
            sys_text = self.tokenizer.apply_chat_template(
                sys_messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )

            sys_inputs = self.tokenizer(
                sys_text,
                return_tensors="pt",
                truncation=True,
                max_length=8192,
            ).to(self.device)

            with self._generate_lock, torch.no_grad():
                fwd_out = self.model(
                    **sys_inputs,
                    use_cache=True,
                    return_dict=True,
                )

            past_kv = fwd_out.past_key_values
            self._kv_cache.put(system_prompt_text, past_kv)

            stats = self._kv_cache.stats
            sys_token_len = sys_inputs["input_ids"].shape[-1]
            logger.info(
                f"[KVCache] Stored new entry | "
                f"sys_tokens={sys_token_len} "
                f"cache_size={stats['size']}/{stats['max_entries']} "
                f"hit_rate={stats['hit_rate']:.1%}"
            )
            # Return a deep copy — the stored entry must stay pristine (see the
            # HIT branch above); the copy is what the caller's generate() mutates.
            return copy.deepcopy(past_kv)

        except Exception as exc:
            # Cache failure must never break generation — fall back gracefully.
            logger.warning(f"[KVCache] Prefill forward pass failed, skipping cache: {exc}")
            return None

    def _generate_with_kv_cache(
        self,
        system_prompt_text: str,
        remaining_messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = None,
    ) -> str:
        """
        Generate a response using cached system-prompt KV states.

        1. Retrieve (or create) past_key_values for `system_prompt_text`.
        2. Tokenize `remaining_messages` (history + user turn, NO system prompt).
        3. Call model.generate() with past_key_values= pre-filled from step 1
           and attention_mask covering the full sequence (prefix + new tokens).
        4. Decode and return only the newly generated tokens.

        Falls back to `_generate()` on any failure so the call always succeeds.

        NOTE: past_key_values (DynamicCache) must NOT be passed to two separate
        generate() calls — it is mutable and gets extended in-place. TTFT is
        measured via a LogitsProcessor hook on the single real generate() call.
        """
        eff_temp = temperature if temperature is not None else cfg.TEMPERATURE
        past_kv = self._get_or_create_system_kv_cache(system_prompt_text)
        if past_kv is None:
            # Cache not available — fall back to standard generation
            full_messages = [
                {"role": "system", "content": system_prompt_text}
            ] + remaining_messages
            return self._generate(full_messages, max_tokens, temperature=eff_temp)

        try:
            # Render only the non-system portion: history + current user turn.
            # We include the generation prompt here so the model knows to start
            # producing an assistant reply.
            suffix_text = self.tokenizer.apply_chat_template(
                remaining_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            suffix_inputs = self.tokenizer(
                suffix_text,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
            ).to(self.device)

            # The model needs an attention_mask that covers the cached prefix
            # tokens too, otherwise it will ignore them during generation.
            if hasattr(past_kv, "get_seq_length"):
                prefix_len = past_kv.get_seq_length()  # transformers Cache API
            else:
                prefix_len = past_kv[0][0].shape[-2]  # legacy tuple format
            suffix_len = suffix_inputs["input_ids"].shape[-1]
            full_attention_mask = torch.ones(
                1, prefix_len + suffix_len,
                dtype=torch.long,
                device=self.device,
            )

            ttft_timer = _TTFTTimer()
            with self._generate_lock, torch.no_grad():
                outputs = self.model.generate(
                    input_ids=suffix_inputs["input_ids"],
                    attention_mask=full_attention_mask,
                    past_key_values=past_kv,
                    max_new_tokens=max_tokens,
                    temperature=eff_temp,
                    top_p=cfg.TOP_P,
                    top_k=cfg.TOP_K,
                    do_sample=True,
                    repetition_penalty=1.1,
                    use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    logits_processor=LogitsProcessorList([ttft_timer]),
                )
            if ttft_timer.ttft_ms is not None:
                logger.info(f"[LLM] TTFT={ttft_timer.ttft_ms:.0f}ms (kv-cache path)")

            # outputs contains [suffix_input_ids | generated_ids]; strip prefix
            generated_ids = outputs[0][suffix_len:]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            return response.strip()

        except Exception as exc:
            logger.warning(
                f"[KVCache] KV-cache-assisted generation failed ({exc}), "
                "retrying without cache"
            )
            # Invalidate potentially corrupt cache entry and retry
            if self._kv_cache:
                self._kv_cache.invalidate(system_prompt_text)
            full_messages = [
                {"role": "system", "content": system_prompt_text}
            ] + remaining_messages
            return self._generate(full_messages, max_tokens, temperature=eff_temp)
        
    def _generate_with_kv_cache_stream(
        self,
        system_prompt_text: str,
        remaining_messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = None,
    ):
        """
        Streaming counterpart of _generate_with_kv_cache().
        Yields decoded text chunks token by token.
        Falls back to _generate_stream() if the KV cache is unavailable.
        """
        eff_temp = temperature if temperature is not None else cfg.TEMPERATURE
        past_kv = self._get_or_create_system_kv_cache(system_prompt_text)
        if past_kv is None:
            full_messages = [
                {"role": "system", "content": system_prompt_text}
            ] + remaining_messages
            yield from self._generate_stream(full_messages, max_tokens, temperature=eff_temp)
            return

        try:
            suffix_text = self.tokenizer.apply_chat_template(
                remaining_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            suffix_inputs = self.tokenizer(
                suffix_text,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
            ).to(self.device)

            if hasattr(past_kv, "get_seq_length"):
                prefix_len = past_kv.get_seq_length()
            else:
                prefix_len = past_kv[0][0].shape[-2]
            suffix_len = suffix_inputs["input_ids"].shape[-1]
            full_attention_mask = torch.ones(
                1, prefix_len + suffix_len,
                dtype=torch.long,
                device=self.device,
            )


            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )

            gen_kwargs = dict(
                input_ids=suffix_inputs["input_ids"],
                attention_mask=full_attention_mask,
                past_key_values=past_kv,
                max_new_tokens=max_tokens,
                temperature=eff_temp,
                top_p=cfg.TOP_P,
                top_k=cfg.TOP_K,
                do_sample=True,
                repetition_penalty=1.1,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                streamer=streamer,
            )

            # See _generate_stream() for why _generate_lock is acquired here:
            # this call must be serialized against every other
            # model.generate()/model() call across threads/sessions.
            def _run_generate():
                with self._generate_lock, torch.no_grad():
                    self.model.generate(**gen_kwargs)

            thread = threading.Thread(target=_run_generate, daemon=True)
            thread.start()

            for token_text in streamer:
                yield token_text

            thread.join()

        except Exception as exc:
            logger.warning(
                f"[KVCache] KV-cache stream failed ({exc}), falling back to plain stream"
            )
            if self._kv_cache:
                self._kv_cache.invalidate(system_prompt_text)
            full_messages = [
                {"role": "system", "content": system_prompt_text}
            ] + remaining_messages
            yield from self._generate_stream(full_messages, max_tokens, temperature=eff_temp)

    def generate_response(
        self,
        system_prompt: str,
        history: List[Dict[str, str]],
        user_message: str,
        dynamic_context: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Generate agent response.

        Args:
            system_prompt: Full STATIC system prompt (agent + node context).
                           Must NOT contain per-turn data (session variables,
                           tool results, etc.) — the KV cache is keyed on this
                           string's hash, so any mutation causes a cache miss.
            history: Previous messages [{role, content}]
            user_message: Current user input
            dynamic_context: Per-turn data block (session variables + tool result).
                             Built by build_session_context() in orchestrator.
                             Injected as a context message BEFORE the user turn
                             so the system prompt stays stable across turns.
            max_tokens: Maximum new tokens to generate (defaults to cfg.MAX_NEW_TOKENS).
            temperature: Sampling temperature (defaults to cfg.TEMPERATURE).

        When the system-prompt KV cache is active (CUDA + KV_CACHE_ENABLED),
        the system prompt tokens are processed only once and their key/value
        states are reused on every subsequent turn, reducing prefill latency.
        """
        if not self._loaded:
            self.load()

        effective_max_tokens = max_tokens or cfg.MAX_NEW_TOKENS
        effective_temp = temperature if temperature is not None else cfg.TEMPERATURE

        try:
            if self._kv_cache is not None:
                remaining_messages = list(history)
                if dynamic_context:
                    remaining_messages.append({
                        "role": "user",
                        "content": f"[Context]\n{dynamic_context}",
                    })
                    remaining_messages.append({
                        "role": "assistant",
                        "content": "Understood, I have the context.",
                    })
                remaining_messages.append({"role": "user", "content": user_message})

                response = self._generate_with_kv_cache(
                    system_prompt_text=system_prompt,
                    remaining_messages=remaining_messages,
                    max_tokens=effective_max_tokens,
                    temperature=effective_temp,
                )
            else:
                messages = [{"role": "system", "content": system_prompt}]
                messages.extend(history)
                if dynamic_context:
                    messages.append({
                        "role": "user",
                        "content": f"[Context]\n{dynamic_context}",
                    })
                    messages.append({
                        "role": "assistant",
                        "content": "Understood, I have the context.",
                    })
                messages.append({"role": "user", "content": user_message})
                response = self._generate(messages, max_tokens=effective_max_tokens, temperature=effective_temp)

            logger.info(f"[LLM] Generated response: {len(response)} chars")
            return response

        except Exception as exc:
            log_error(
                "llm_generation_error",
                f"LLM generate_response failed: {exc}",
                severity="CRITICAL",
                error_detail={"exception": str(exc), "user_message_len": len(user_message)},
                source_module="llm_engine",
                source_function="generate_response",
            )
            raise

    
    def _sentence_stream(self, raw_token_gen):
        """
        Pass-through generator that wraps a raw token generator.

        Behaviour
        ---------
        * Yields every token chunk unchanged to the caller — no buffering delay.
        * Simultaneously accumulates chunks into a local buffer.
        * Flushes (logs) the buffer as a completed sentence when:
            - A sentence-ending punctuation is encountered: . ! ?
            - A comma/semicolon is encountered AND the buffer already holds
              >= 6 words (avoids logging every short clause separately).
        * Any leftover text at generator exhaustion is flushed as a final sentence.

        This lets you confirm in the log that streaming is working and see the
        output in natural sentence chunks rather than raw token noise.
        """
        SENTENCE_END = frozenset(".!?")
        CLAUSE_BREAK = frozenset(",;")
        MIN_WORDS_FOR_CLAUSE_FLUSH = 6

        buffer: List[str] = []
        sentence_idx = 0

        for chunk in raw_token_gen:
            yield chunk  # pass token to caller immediately

            buffer.append(chunk)
            joined = "".join(buffer)

            # Determine whether to flush
            stripped = joined.rstrip()
            should_flush = False
            flush_reason = ""

            if stripped and stripped[-1] in SENTENCE_END:
                should_flush = True
                flush_reason = f"punct='{stripped[-1]}'"
            elif stripped and stripped[-1] in CLAUSE_BREAK:
                word_count = len(joined.split())
                if word_count >= MIN_WORDS_FOR_CLAUSE_FLUSH:
                    should_flush = True
                    flush_reason = f"clause-break='{stripped[-1]}' words={word_count}"

            if should_flush:
                sentence_idx += 1
                logger.info(
                    f"[Stream][sentence {sentence_idx}] ({flush_reason}) "
                    f"{joined.strip()!r}"
                )
                buffer.clear()

        # Flush any remaining text
        if buffer:
            sentence_idx += 1
            tail = "".join(buffer).strip()
            if tail:
                logger.info(
                    f"[Stream][sentence {sentence_idx}] (tail) {tail!r}"
                )

        logger.info(
            f"[Stream] Completed — {sentence_idx} sentence segment(s) logged."
        )

    # ─────────────────────────────────────────────────────────────────────────

    def generate_response_stream(
        self,
        system_prompt: str,
        history: List[Dict[str, str]],
        user_message: str,
        dynamic_context: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        """
        Streaming version of generate_response().
        Yields decoded text chunks (str) token by token as the model produces
        them. Callers can concatenate the chunks to reconstruct the full reply.

        Sentence-level log lines (DEBUG) are emitted via _sentence_stream()
        so you can confirm streaming is active without any buffering cost.

        Args: identical to generate_response().
        """
        if not self._loaded:
            self.load()

        effective_max_tokens = max_tokens or cfg.MAX_NEW_TOKENS
        effective_temp = temperature if temperature is not None else cfg.TEMPERATURE
        logger.info("[DEBUG] Temperature: ", effective_temp)
        logger.info("[DEBUG] Max tokens: ", effective_max_tokens)

        if self._kv_cache is not None:
            remaining_messages = list(history)
            if dynamic_context:
                remaining_messages.append({
                    "role": "user",
                    "content": f"[Context]\n{dynamic_context}",
                })
                remaining_messages.append({
                    "role": "assistant",
                    "content": "Understood, I have the context.",
                })
            remaining_messages.append({"role": "user", "content": user_message})

            raw = self._generate_with_kv_cache_stream(
                system_prompt_text=system_prompt,
                remaining_messages=remaining_messages,
                max_tokens=effective_max_tokens,
                temperature=effective_temp,
            )
        else:
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(history)
            if dynamic_context:
                messages.append({
                    "role": "user",
                    "content": f"[Context]\n{dynamic_context}",
                })
                messages.append({
                    "role": "assistant",
                    "content": "Understood, I have the context.",
                })
            messages.append({"role": "user", "content": user_message})

            raw = self._generate_stream(messages, max_tokens=effective_max_tokens, temperature=effective_temp)

        logger.info("[Stream] generate_response_stream() started — yielding tokens")
        yield from self._sentence_stream(raw)

    async def agenerate_response_stream(
        self,
        system_prompt: str,
        history: List[Dict[str, str]],
        user_message: str,
        dynamic_context: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        """
        Async-generator bridge for generate_response_stream().

        generate_response_stream() is a plain sync generator whose first
        next() call runs tokenization and, on a KV-cache MISS, a full prefill
        forward pass — a heavy call with no internal await point. Iterating
        it directly on the event loop thread (`for token in ...`) blocks the
        entire loop for that call's duration, starving every other coroutine,
        including async-dispatched background tool jobs (asyncio.Task), until
        it happens to return. Iterating it via asyncio.to_thread doesn't work
        either since to_thread expects a single blocking call, not a
        generator to be pulled from repeatedly.

        Instead, the whole sync generator is driven on a background thread;
        each item is handed back across a plain queue.Queue, and the only
        thing the calling coroutine ever awaits is pulling the next queue
        item via run_in_executor — a genuine suspension point on every
        iteration, so the loop stays free for the tool call's real duration,
        not just the brief gaps between already-started tokens.
        """
        import queue as _queue

        q: "_queue.Queue" = _queue.Queue()
        _SENTINEL = object()

        def _worker():
            try:
                for chunk in self.generate_response_stream(
                    system_prompt, history, user_message, dynamic_context,
                    max_tokens=max_tokens, temperature=temperature,
                ):
                    q.put(chunk)
            except Exception as exc:  # noqa: BLE001 — relayed to the caller below
                q.put(exc)
            finally:
                q.put(_SENTINEL)

        threading.Thread(target=_worker, daemon=True).start()

        loop = asyncio.get_running_loop()
        while True:
            item = await loop.run_in_executor(None, q.get)
            if item is _SENTINEL:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    @property
    def cache_stats(self) -> Optional[Dict[str, Any]]:
        """Return KV cache hit/miss statistics, or None if cache is inactive."""
        return self._kv_cache.stats if self._kv_cache else None

    def evaluate_transition(
        self,
        user_message: str,
        condition: str,
        conversation_context: str = "",
        session_variables: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Evaluate if a transition condition is met based on user's message AND current session state.
        Returns True if condition matches, False otherwise.
        """
        system_prompt = (
            "You are a transition evaluator for an AI conversational agent. "
            "Your job is to determine if a transition condition is satisfied based on "
            "BOTH the customer's message AND the current system/session variables "
            "(such as tool execution results, error flags, or verification status).\n\n"
            "Evaluation Rules:\n"
            "- If the condition references system variables (e.g. error flags, tool status, KYC status), "
            "verify whether the current system variables satisfy it.\n"
            "- If the condition references user intent or customer speech, verify it against what the customer said.\n"
            "- Do NOT assume a step succeeded if system variables indicate an error or missing requirement.\n"
            "- Respond with ONLY 'YES' or 'NO'. Nothing else. No explanation."
        )

        vars_section = ""
        if session_variables:
            clean_vars = {k: v for k, v in session_variables.items() if not str(k).startswith("_")}
            if clean_vars:
                vars_section = f"Current System Variables / Tool State:\n{json.dumps(clean_vars, indent=2)}\n\n"

        user_prompt = (
            f"{vars_section}"
            f"Condition: \"{condition}\"\n"
            f"Customer said: \"{user_message}\"\n"
        )
        if conversation_context:
            user_prompt += f"Conversation context: {conversation_context}\n"

        user_prompt += "\nDoes the current state and customer message satisfy the condition? Answer YES or NO only."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=5, greedy=True)
        result = response.strip().upper()

        is_match = "YES" in result
        logger.info(f"[LLM] Transition eval: condition='{condition[:50]}' | msg='{user_message[:30]}' | result={is_match}")
        return is_match

    def evaluate_all_transitions(
        self,
        user_message: str,
        transitions: List[Dict[str, str]],
        current_node_name: str,
        conversation_context: str = "",
        session_variables: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Pure LLM transition evaluation — single call, multi-choice.
        Evaluates ALL transitions at once and picks the best match based on
        customer message AND current session variables/tool state.
        
        Returns to_node if a transition matches, None if should stay in current node.
        
        transitions: List of {"to_node": "...", "condition": "..."}
        """
        if not transitions:
            return None

        system_prompt = (
            "You are a conversation flow router for an AI phone agent. You decide which transition to take based on "
            "BOTH what the customer said AND the current system/session variables (such as tool execution results, error status, or verification flags).\n\n"
            "Rules:\n"
            "- Check System State & Variables: If a transition condition depends on a tool result or variable (e.g. isError, Status, IsVerified), "
            "check the Current System Variables carefully. Do NOT pick a transition whose variable requirements are violated or where an error occurred.\n"
            "- Check Customer Intent: If a transition condition depends on customer input or agreement, check what the customer said.\n"
            "- Pick the transition that BEST matches BOTH the customer's message and the current system state.\n"
            "- If NO transition clearly matches, respond with 0 (stay in current node).\n"
            "- Be STRICT — only transition when the condition is genuinely satisfied.\n"
            "- Respond with ONLY a single number. No explanation. No text."
        )

        # Build numbered options
        options = []
        for i, t in enumerate(transitions, 1):
            options.append(f"{i}. → {t.get('to_node', '?')}: {t['condition']}")

        options.append(f"0. Stay in current node ({current_node_name}) — none of the above clearly match")

        vars_section = ""
        if session_variables:
            clean_vars = {k: v for k, v in session_variables.items() if not str(k).startswith("_")}
            if clean_vars:
                vars_section = f"Current System Variables / Tool State:\n{json.dumps(clean_vars, indent=2)}\n\n"

        user_prompt = (
            f"{vars_section}"
            f"Current node: {current_node_name}\n"
            f"Customer said: \"{user_message}\"\n"
        )
        if conversation_context:
            user_prompt += f"Recent conversation: {conversation_context}\n"

        user_prompt += f"\nTransitions:\n" + "\n".join(options)
        user_prompt += "\n\nWhich number? Reply with ONLY the number:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=5, greedy=True)
        result = response.strip()

        # Extract number from response
        # Try to find first digit
        chosen = None
        for char in result:
            if char.isdigit():
                chosen = int(char)
                break

        if chosen is None or chosen == 0:
            logger.info(f"[LLM] Transition: STAY (response='{result}') | msg='{user_message[:30]}'")
            return None

        if 1 <= chosen <= len(transitions):
            target = transitions[chosen - 1]["to_node"]
            logger.info(f"[LLM] Transition: #{chosen} → {target} | msg='{user_message[:30]}'")
            return target

        logger.info(f"[LLM] Transition: invalid number={chosen}, STAY | msg='{user_message[:30]}'")
        return None

    def extract_variables(
        self,
        user_message: str,
        variable_names: List[str],
        conversation_context: str = "",
    ) -> Dict[str, str]:
        """
        Extract structured variables from user's free-text message.
        E.g., extract DOB, PTPDate, PTPAmount from "I'll pay 5000 on next Tuesday".
        Returns dict of {variable_name: extracted_value}.
        """
        if not variable_names:
            return {}

        system_prompt = (
            "You are a data extractor. Extract the requested fields from the customer's message. "
            "Respond in EXACTLY this format — one field per line:\n"
            "FIELD_NAME=value\n\n"
            "Rules:\n"
            "- If a field cannot be extracted, write: FIELD_NAME=UNKNOWN\n"
            "- For dates, use format: YYYY-MM-DD or the exact text the customer said\n"
            "- For amounts, use numbers only (no currency symbols)\n"
            "- No explanation. Only FIELD_NAME=value lines."
        )

        user_prompt = (
            f"Customer said: \"{user_message}\"\n"
        )
        if conversation_context:
            user_prompt += f"Context: {conversation_context}\n"

        user_prompt += f"\nExtract these fields:\n"
        for v in variable_names:
            user_prompt += f"- {v}\n"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=50, greedy=True)

        # Parse response
        extracted = {}
        for line in response.strip().split("\n"):
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if key in variable_names and value and value.upper() != "UNKNOWN":
                    extracted[key] = value

        logger.info(f"[LLM] Extracted variables: {extracted} from msg='{user_message[:30]}'")
        return extracted

    def decide_transition_and_tool(
        self,
        user_message: str,
        transitions: List[Dict[str, str]],
        current_node_name: str,
        available_tools: List[Dict[str, str]],
        conversation_context: str = "",
        session_variables: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Optional[str]]:
        """
        Combined single-call decision: which transition (if any) applies AND
        which tool (if any) should be called this turn. Replaces two separate
        LLM calls (evaluate_all_transitions + detect_tool_intent) with one,
        to cut per-turn LLM calls in flow mode when both are needed.

        Returns {"transition": to_node_id_or_None, "tool_id": tool_id_or_None}.
        """
        system_prompt = (
            "You are a conversation flow router for a phone call. In ONE response, decide:\n"
            "1) Which transition (if any) is satisfied based on what the customer said AND current system variables.\n"
            "2) Which tool (if any) should be called right now.\n"
            "Respond in EXACTLY this format, nothing else, no explanation:\n"
            "TRANSITION:<number>|TOOL:<tool_id or NONE>\n\n"
            "Transition rules:\n"
            "- Check System Variables: If a condition checks an error status, tool outcome, or verification flag, "
            "verify it against Current System Variables. Do NOT advance to a success node if an error flag is set.\n"
            "- Pick the transition that genuinely matches the customer's message and system state. If none clearly matches, use 0.\n"
            "- Be STRICT — only pick a transition if you are confident.\n"
            "Tool rules:\n"
            "- Pick a tool ONLY if it's clearly needed right now based on what the customer just said. Otherwise use NONE."
        )

        options = [f"{i}. → {t.get('to_node', '?')}: {t['condition']}" for i, t in enumerate(transitions, 1)]
        options.append(f"0. Stay in current node ({current_node_name}) — none of the above clearly match")

        tools_desc = "\n".join(
            f"- {t['tool_id']}: {t['name']} — {t.get('description', '')}"
            for t in available_tools
        ) or "(no tools available)"

        vars_section = ""
        if session_variables:
            clean_vars = {k: v for k, v in session_variables.items() if not str(k).startswith("_")}
            if clean_vars:
                vars_section = f"Current System Variables / Tool State:\n{json.dumps(clean_vars, indent=2)}\n\n"

        user_prompt = (
            f"{vars_section}"
            f"Current node: {current_node_name}\n"
            f"Customer said: \"{user_message}\"\n"
        )
        if conversation_context:
            user_prompt += f"Recent conversation: {conversation_context}\n"
        user_prompt += "\nTransitions:\n" + "\n".join(options)
        user_prompt += f"\n\nAvailable tools:\n{tools_desc}"
        user_prompt += "\n\nRespond as: TRANSITION:<number>|TOOL:<tool_id or NONE>"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=20, greedy=True)
        result = response.strip()

        transition_target = None
        tool_id = None

        m = re.search(r"TRANSITION:\s*(\d+)", result)
        if m:
            chosen = int(m.group(1))
            if 1 <= chosen <= len(transitions):
                transition_target = transitions[chosen - 1]["to_node"]

        m = re.search(r"TOOL:\s*([\w\-]+)", result)
        if m:
            candidate = m.group(1).strip()
            valid_ids = {t["tool_id"] for t in available_tools}
            if candidate in valid_ids:
                tool_id = candidate

        logger.info(f"[LLM] Combined decision: transition={transition_target} tool={tool_id} | raw='{result}'")
        return {"transition": transition_target, "tool_id": tool_id}

    def flex_mode_evaluate(
        self,
        user_message: str,
        available_nodes: List[Dict[str, str]],
        conversation_context: str = "",
    ) -> Optional[str]:
        """
        Flex Mode: When no edge matches, LLM picks the best node from ALL agent nodes.
        Returns node_id if a strong match is found, None otherwise.

        available_nodes: List of {"node_id": "...", "name": "...", "prompt": "..."}
        """
        if not available_nodes:
            return None

        system_prompt = (
            "You are a conversation router. Given a customer's message and a list of conversation nodes, "
            "determine which node is MOST relevant. If the message clearly fits a specific node, "
            "respond with ONLY the node_id. If no node is clearly relevant, respond with 'NONE'. "
            "No explanation."
        )

        nodes_desc = "\n".join(
            f"- {n['node_id']}: {n['name']} — {n['prompt'][:80]}"
            for n in available_nodes
        )

        user_prompt = (
            f"Customer said: \"{user_message}\"\n\n"
            f"Available nodes:\n{nodes_desc}\n"
        )
        if conversation_context:
            user_prompt += f"\nConversation context: {conversation_context}\n"

        user_prompt += "\nWhich node_id best matches? Respond with node_id or NONE."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=20, greedy=True)
        result = response.strip()

        # Check if response is a valid node_id
        valid_ids = {n["node_id"] for n in available_nodes}
        if result in valid_ids:
            logger.info(f"[LLM] Flex mode: jumped to '{result}' for msg='{user_message[:30]}'")
            return result

        # Try to extract node_id from response
        for nid in valid_ids:
            if nid in result:
                logger.info(f"[LLM] Flex mode: extracted '{nid}' from response")
                return nid

        logger.info(f"[LLM] Flex mode: no match (response='{result[:30]}')")
        return None

    def detect_tool_intent(
        self,
        user_message: str,
        available_tools: List[Dict[str, str]],
        conversation_context: str = "",
    ) -> Optional[str]:
        """
        Subagent Node: LLM decides if/which tool to call based on conversation.
        Returns tool_id if a tool should be called, None otherwise.

        available_tools: List of {"tool_id": "...", "name": "...", "description": "..."}
        """
        if not available_tools:
            return None

        system_prompt = (
            "You are a tool selector. Given a customer's message and available tools, "
            "determine if any tool should be called NOW to help the conversation. "
            "If yes, respond with ONLY the tool_id. If no tool is needed, respond with 'NONE'. "
            "No explanation."
        )

        tools_desc = "\n".join(
            f"- {t['tool_id']}: {t['name']} — {t.get('description', '')}"
            for t in available_tools
        )

        user_prompt = (
            f"Customer said: \"{user_message}\"\n\n"
            f"Available tools:\n{tools_desc}\n"
        )
        if conversation_context:
            user_prompt += f"\nConversation context: {conversation_context}\n"

        user_prompt += "\nShould any tool be called? Respond with tool_id or NONE."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=20, greedy=True)
        result = response.strip()

        valid_ids = {t["tool_id"] for t in available_tools}
        if result in valid_ids:
            logger.info(f"[LLM] Subagent: tool '{result}' selected for msg='{user_message[:30]}'")
            return result

        for tid in valid_ids:
            if tid in result:
                logger.info(f"[LLM] Subagent: extracted tool '{tid}'")
                return tid

        return None

    def select_image_tool(
        self,
        user_message: str,
        available_tools: List[Dict[str, str]],
        conversation_context: str = "",
        node_name: Optional[str] = None,
    ) -> Optional[str]:
        """
        Force LLM to select the most appropriate image processing tool for an uploaded document
        using a robust Chain of Thought approach.
        """
        if not available_tools:
            return None

        system_prompt = (
            "The customer just uploaded a document. You must select the MOST appropriate tool to process it.\n\n"
            "Follow these steps to decide:\n"
            "1. Analyze the 'Recent conversation' to determine what document the agent most recently asked the customer to upload.\n"
            "2. Look at the 'Available tools' to find the tool that processes that specific document type.\n"
            "3. Use the file extension as an additional hint (.pdf = usually bank statements, .jpg/.png = usually ID cards like PAN or Aadhaar).\n\n"
            "You MUST format your response EXACTLY as follows (do not omit the TOOL line):\n"
            "REASONING: <brief 1-sentence explanation of what was asked for and why you chose the tool>\n"
            "TOOL: <tool_id>"
        )

        tools_desc = "\n".join(
            f"- {t['tool_id']}: {t['name']} — {t.get('description', '')}"
            for t in available_tools
        )

        user_prompt = f"Available tools:\n{tools_desc}\n\n"
        
        if node_name and node_name != "__single_prompt__":
            user_prompt += f"Current conversation node: {node_name}\n"
            
        if conversation_context:
            user_prompt += f"Recent conversation: {conversation_context}\n"
            
        user_prompt += f"\nCustomer said: \"{user_message}\"\n"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Use 100 max tokens to allow for reasoning
        response = self._generate(messages, max_tokens=100, greedy=True)
        result = response.strip()
        logger.info(f"[LLM] select_image_tool raw response:\n{result}")

        # Parse the tool_id from the TOOL: line
        import re
        match = re.search(r"TOOL:\s*(.+)", result)
        if match:
            candidate = match.group(1).strip()
            valid_ids = {t["tool_id"] for t in available_tools}
            if candidate in valid_ids:
                logger.info(f"[LLM] Image tool '{candidate}' selected")
                return candidate
            
            # Fallback: check if the name is mentioned in the candidate string or vice-versa
            for t in available_tools:
                tname = t["name"].lower()
                cand = candidate.lower()
                if tname in cand or cand in tname:
                    logger.info(f"[LLM] Image tool matched by name: '{t['tool_id']}'")
                    return t["tool_id"]

        # Fallback if the LLM didn't format correctly
        for t in available_tools:
            if t["tool_id"] in result or t["name"].lower() in result.lower():
                logger.info(f"[LLM] Image tool extracted via fallback: '{t['tool_id']}'")
                return t["tool_id"]

        return None

    def extract_variables(
        self,
        user_message: str,
        variable_names: List[str],
        conversation_context: str = "",
    ) -> Dict[str, str]:
        """
        Extract structured field values (e.g. DOB, PTPDate, PTPAmount) from the
        customer's message. Returns only fields the model is confident about;
        fields not mentioned in the message are omitted (not guessed).
        """
        if not variable_names:
            return {}

        system_prompt = (
            "You extract structured field values from a customer's message on a phone call. "
            "Respond with ONLY a compact JSON object mapping field name to extracted value. "
            "Only include a field if the customer's message clearly provides it. "
            "Omit fields that were not mentioned — do not guess or invent values. "
            "If nothing can be extracted, respond with {}. No explanation, no markdown, JSON only."
        )

        user_prompt = (
            f"Fields to extract: {', '.join(variable_names)}\n"
            f"Customer said: \"{user_message}\"\n"
        )
        if conversation_context:
            user_prompt += f"Conversation context: {conversation_context}\n"
        user_prompt += "\nJSON:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self._generate(messages, max_tokens=80, greedy=True)

        import json as _json
        import re as _re

        match = _re.search(r"\{.*\}", response, _re.DOTALL)
        if not match:
            return {}

        try:
            data = _json.loads(match.group(0))
        except (ValueError, _json.JSONDecodeError):
            return {}

        if not isinstance(data, dict):
            return {}

        result = {
            k: str(v) for k, v in data.items()
            if k in variable_names and v not in (None, "", "null")
        }

        if result:
            logger.info(f"[LLM] Extracted variables: {list(result.keys())}")
        return result

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def compile_validation_rule(self, rule_text: str) -> Dict[str, Any]:
        """
        Design-time validation rule compiler.
        Converts creator's plain English into a deterministic validation_spec.
        """
        if not rule_text or not rule_text.strip():
            return {}

        text = rule_text.strip()
        spec = {"raw_rule": text, "rule_type": "NONE", "fallback_message": None}

        # 1. Extract fallback error message if specified
        fb_match = re.search(
            r"(?:if\s+invalid|otherwise|else)\s*,?\s*(?:say|reply|respond|show)?\s*[:\s]+['\"]?([^'\"\n\r]+)['\"]?",
            text,
            re.IGNORECASE,
        )
        if fb_match:
            spec["fallback_message"] = fb_match.group(1).strip()

        lower = text.lower()

        # Mobile number check
        if any(w in lower for w in ["mobile", "phone", "contact number"]) and any(w in lower for w in ["10", "ten", "digit"]):
            spec["rule_type"] = "REGEX"
            spec["regex_pattern"] = r"(?<!\d)[6-9]\d{9}(?!\d)"
            if not spec["fallback_message"]:
                spec["fallback_message"] = "Please provide a valid 10-digit mobile number."
            return spec

        # PAN card check
        if "pan" in lower and any(w in lower for w in ["format", "card", "number", "5 letter", "letter"]):
            spec["rule_type"] = "REGEX"
            spec["regex_pattern"] = r"[A-Za-z]{5}[0-9]{4}[A-Za-z]{1}"
            if not spec["fallback_message"]:
                spec["fallback_message"] = "Please provide a valid PAN number in the format ABCDE1234F."
            return spec

        # Aadhaar check
        if any(w in lower for w in ["aadhaar", "aadhar"]) or "12 digit" in lower or "12-digit" in lower:
            spec["rule_type"] = "REGEX"
            spec["regex_pattern"] = r"\d{4}\s?\d{4}\s?\d{4}|\d{12}"
            if not spec["fallback_message"]:
                spec["fallback_message"] = "Please provide a valid 12-digit Aadhaar number."
            return spec

        # OTP check
        if "otp" in lower or "pin" in lower:
            digits = 4
            if "6" in lower or "six" in lower:
                digits = 6
            spec["rule_type"] = "REGEX"
            spec["regex_pattern"] = rf"(?<!\d)\d{{{digits}}}(?!\d)"
            if not spec["fallback_message"]:
                spec["fallback_message"] = f"Please provide a valid {digits}-digit OTP."
            return spec

        # Numeric Range (e.g. "between 18 and 65")
        range_match = re.search(r"between\s+(\d+(?:,\d+)*(?:\.\d+)?)\s+and\s+(\d+(?:,\d+)*(?:\.\d+)?)", lower)
        if range_match:
            min_v = float(range_match.group(1).replace(",", ""))
            max_v = float(range_match.group(2).replace(",", ""))
            spec["rule_type"] = "NUMBER_RANGE"
            spec["min"] = min_v
            spec["max"] = max_v
            if not spec["fallback_message"]:
                spec["fallback_message"] = f"Value must be between {min_v:g} and {max_v:g}."
            return spec

        # Minimum number
        min_match = re.search(r"(?:at least|minimum|greater than|>=?)\s+(\d+(?:,\d+)*(?:\.\d+)?)", lower)
        if min_match:
            min_v = float(min_match.group(1).replace(",", ""))
            spec["rule_type"] = "NUMBER_RANGE"
            spec["min"] = min_v
            if not spec["fallback_message"]:
                spec["fallback_message"] = f"Value must be at least {min_v:g}."
            return spec

        # If LLM is loaded, compile more complex/custom rules via model
        if self._loaded:
            try:
                system_prompt = (
                    "You are a validation rule compiler. Convert the user's natural language rule "
                    "into a structured JSON validation specification.\n"
                    "Allowed rule_types: 'REGEX', 'NUMBER_RANGE', 'LENGTH', 'ENUM'.\n"
                    "Return ONLY valid JSON matching this schema:\n"
                    "{\n"
                    '  "rule_type": "REGEX" | "NUMBER_RANGE" | "LENGTH" | "ENUM",\n'
                    '  "regex_pattern": string or null,\n'
                    '  "min": number or null,\n'
                    '  "max": number or null,\n'
                    '  "allowed_values": array of strings or null,\n'
                    '  "fallback_message": string\n'
                    "}"
                )
                user_prompt = f"Validation Rule: \"{text}\""
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                resp = self._generate(messages, max_tokens=150, greedy=True)
                clean_json = resp.strip().replace("```json", "").replace("```", "").strip()
                parsed = json.loads(clean_json)
                parsed["raw_rule"] = text
                if spec.get("fallback_message") and not parsed.get("fallback_message"):
                    parsed["fallback_message"] = spec["fallback_message"]
                return parsed
            except Exception as e:
                logger.error(f"[LLM] Error compiling rule via LLM: {e}")

        if not spec["fallback_message"]:
            spec["fallback_message"] = "Invalid input, please try again."
        return spec


def execute_deterministic_validation(user_message: str, spec: Dict[str, Any]) -> tuple[bool, Optional[str], Optional[str]]:
    """
    Deterministically validate user_message against a compiled validation_spec.
    Returns: (is_valid: bool, extracted_value: Optional[str], error_message: Optional[str])
    """
    if not spec or not isinstance(spec, dict) or spec.get("rule_type") in (None, "", "NONE"):
        return True, None, None

    rule_type = spec.get("rule_type")
    err_msg = spec.get("fallback_message") or "Please provide valid information to proceed."
    raw_text = str(user_message or "").strip()

    if rule_type == "REGEX":
        pattern = spec.get("regex_pattern")
        if not pattern:
            return True, None, None
        try:
            # 1. Exact full match against raw text
            m = re.fullmatch(pattern, raw_text, re.IGNORECASE)
            if m:
                return True, m.group(0).strip(), None

            # 2. Search pattern within user text (e.g. conversational input: "my phone is 9876543210")
            m_search = re.search(pattern, raw_text, re.IGNORECASE)
            if m_search:
                extracted = m_search.group(1) if m_search.lastindex else m_search.group(0)
                return True, extracted.strip(), None

            # 3. Handle inputs with common formatting symbols (spaces, hyphens, periods) without altering digit counts or trimming
            cleaned = re.sub(r"[\s\-_(),.]", "", raw_text)
            if cleaned and cleaned != raw_text:
                m_clean = re.fullmatch(pattern, cleaned, re.IGNORECASE) or re.search(pattern, cleaned, re.IGNORECASE)
                if m_clean:
                    extracted = m_clean.group(1) if m_clean.lastindex else m_clean.group(0)
                    return True, extracted.strip(), None

            return False, None, err_msg
        except Exception as e:
            logger.error(f"[Validation] Regex check error for pattern '{pattern}': {e}")
            return True, None, None

    elif rule_type == "NUMBER_RANGE":
        nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", raw_text.replace(",", ""))
        if not nums:
            return False, None, err_msg
        try:
            val = float(nums[0])
            min_val = spec.get("min")
            max_val = spec.get("max")
            if min_val is not None and val < float(min_val):
                return False, None, err_msg
            if max_val is not None and val > float(max_val):
                return False, None, err_msg
            return True, str(int(val) if val.is_integer() else val), None
        except Exception:
            return False, None, err_msg

    elif rule_type == "LENGTH":
        length = len(raw_text)
        min_len = spec.get("min")
        max_len = spec.get("max")
        if min_len is not None and length < int(min_len):
            return False, None, err_msg
        if max_len is not None and length > int(max_len):
            return False, None, err_msg
        return True, raw_text, None

    elif rule_type == "ENUM":
        allowed = spec.get("allowed_values") or []
        lower_text = raw_text.lower()
        for opt in allowed:
            if opt.lower() in lower_text:
                return True, opt, None
        return False, None, err_msg

    return True, None, None




# ── Singleton ────────────────────────────────────────────────────────────────

llm_engine = LLMEngine()


# ── LLM Request Queue ─────────────────────────────────────────────────────────

class LLMRequestQueue:
    """
    Async queue that serialises concurrent LLM calls across multiple users.

    Why this is needed:
      FastAPI handles many simultaneous HTTP requests (each user's message
      arrives as a separate coroutine). Each call eventually needs to run
      model.generate() which is CPU/GPU-bound and NOT concurrency-safe.
      Without a queue:
        - All N user threads block on _generate_lock simultaneously.
        - Memory spikes (N sleeping threads), no timeout, no clean error.
      With this queue:
        - At most `max_concurrent` calls run on the GPU at once (default=1).
        - Up to `max_queue_size` additional calls wait in line (FIFO).
        - Any call waiting longer than `timeout_sec` receives a 503 error
          immediately rather than blocking the user indefinitely.

    Thread safety:
      asyncio.Semaphore is safe within a single event loop. _generate_lock
      in LLMEngine still guards the actual GPU call — this queue sits in
      front of it as the traffic manager.
    """

    def __init__(self, max_concurrent: int = 1, max_queue_size: int = 50, timeout_sec: int = 60):
        self._max_concurrent = max_concurrent
        self._max_queue_size = max_queue_size
        self._timeout_sec = timeout_sec
        # Semaphore created lazily on first use (must be created inside
        # a running event loop to avoid "no current event loop" errors at
        # import time when running under uvicorn).
        self._semaphore: Optional["asyncio.Semaphore"] = None
        self._queued: int = 0       # requests waiting for semaphore
        self._in_flight: int = 0    # requests currently generating
        self._total_served: int = 0
        self._total_rejected: int = 0
        self._lock = threading.Lock()

    def _get_semaphore(self) -> "asyncio.Semaphore":
        """Lazy-init semaphore inside the running event loop."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    @__import__('contextlib').asynccontextmanager
    async def acquire(self, timeout_sec: Optional[float] = None):
        """
        Context manager for acquiring a queue slot (used by streaming endpoints).
        Yields once the semaphore is acquired, releases it on exit.
        Raises HTTPException(503) if the queue is full or wait times out.
        """
        from fastapi import HTTPException

        effective_timeout = timeout_sec if timeout_sec is not None else self._timeout_sec

        with self._lock:
            if self._queued >= self._max_queue_size:
                self._total_rejected += 1
                logger.warning(f"[LLMQueue] Queue full ({self._queued} waiting) — rejecting request")
                log_error(
                    "llm_queue_full",
                    f"LLM queue full — {self._queued} requests already waiting (max={self._max_queue_size})",
                    severity="WARNING",
                    error_detail={"queued": self._queued, "max_queue_size": self._max_queue_size},
                    source_module="llm_engine",
                    source_function="LLMRequestQueue.acquire",
                )
                raise HTTPException(status_code=503, detail="The LLM is currently at capacity. Please retry in a few seconds.")
            self._queued += 1

        sem = self._get_semaphore()
        try:
            try:
                await asyncio.wait_for(sem.acquire(), timeout=effective_timeout)
            except asyncio.TimeoutError:
                with self._lock:
                    self._queued -= 1
                    self._total_rejected += 1
                logger.warning(f"[LLMQueue] Request timed out after {effective_timeout}s waiting")
                log_error(
                    "llm_request_timeout",
                    f"LLM request waited {effective_timeout}s in queue without being served",
                    severity="WARNING",
                    error_detail={"timeout_sec": effective_timeout, "in_flight": self._in_flight},
                    source_module="llm_engine",
                    source_function="LLMRequestQueue.acquire",
                )
                raise HTTPException(status_code=503, detail=f"LLM did not respond within {effective_timeout}s. Please retry.")

            with self._lock:
                self._queued -= 1
                self._in_flight += 1

            try:
                yield
                with self._lock:
                    self._total_served += 1
            finally:
                with self._lock:
                    self._in_flight -= 1
                sem.release()

        except HTTPException:
            raise

    async def run(self, fn, *args, timeout_sec: Optional[float] = None, **kwargs):
        """
        Enqueue an LLM call and run it on a worker thread with timeout support.
        """
        effective_timeout = timeout_sec if timeout_sec is not None else self._timeout_sec
        async with self.acquire(timeout_sec=effective_timeout):
            return await asyncio.wait_for(
                asyncio.to_thread(fn, *args, **kwargs),
                timeout=effective_timeout,
            )

    @property
    def stats(self) -> Dict[str, Any]:
        """Return current queue metrics (used by /health endpoint)."""
        with self._lock:
            return {
                "max_concurrent": self._max_concurrent,
                "max_queue_size": self._max_queue_size,
                "timeout_sec": self._timeout_sec,
                "queued": self._queued,
                "in_flight": self._in_flight,
                "total_served": self._total_served,
                "total_rejected": self._total_rejected,
            }


# ── LLM Queue Singleton ───────────────────────────────────────────────────────

llm_queue = LLMRequestQueue(
    max_concurrent=cfg.MAX_CONCURRENT_LLM,
    max_queue_size=cfg.LLM_QUEUE_SIZE,
    timeout_sec=cfg.LLM_REQUEST_TIMEOUT_SEC,
)
