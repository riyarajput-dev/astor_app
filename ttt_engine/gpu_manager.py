"""
gpu_manager.py — Dynamic Model Offloader / Onloader for Astor AI
================================================================
Manages runtime switching of LLM models on GPU and CPU.
Whenever an agent is loaded or a chat session starts:
  1. Checks if the agent's configured model differs from the active model.
  2. If different, offloads the existing model from VRAM/RAM.
  3. Onloads the requested model from the model registry.
  4. If onloading fails, cleanly falls back to the previous model and logs an error.
"""

from __future__ import annotations

import asyncio
import gc
import os
import threading
from typing import Any, Dict, Optional

import torch

from config import cfg
from logger import get_logger

logger = get_logger(__name__)

# ── Model Registry (Placeholders) ─────────────────────────────────────────────
# Set filesystem paths for each model tier here or via environment variables:
#   MODEL_PATH_QWEN_LOW, MODEL_PATH_QWEN_MEDIUM, MODEL_PATH_QWEN_HIGH
MODEL_REGISTRY: Dict[str, str] = {
    "qwen low": os.getenv(
        "MODEL_PATH_QWEN_LOW",
        r"E:\DS_Team_Share\hugging-face-model\Qwen2.5-3B-Instruct",
    ),
    "qwen medium": os.getenv(
        "MODEL_PATH_QWEN_MEDIUM",
        r"E:\DS_Team_Share\hugging-face-model\Qwen2.5-7B-Instruct",
    ),
    "qwen high": os.getenv(
        "MODEL_PATH_QWEN_HIGH",
        getattr(cfg, "MODEL_PATH", r"E:\DS_Team_Share\hugging-face-model\Qwen2.5-14B-Instruct"),
    ),
}


class GPUManager:
    """Manages active LLM model lifecycle, memory management, and model switching."""

    def __init__(self):
        self._active_model_key: Optional[str] = None
        self._active_model_path: Optional[str] = None
        self._lock = asyncio.Lock()
        self._thread_lock = threading.Lock()

        # If cfg.MODEL_PATH is already configured, register initial state
        initial_path = getattr(cfg, "MODEL_PATH", "")
        if initial_path:
            self._active_model_path = initial_path
            for k, p in MODEL_REGISTRY.items():
                if p and p.strip().lower() == initial_path.strip().lower():
                    self._active_model_key = k
                    break
            if not self._active_model_key:
                self._active_model_key = "qwen high"

    @property
    def active_model_key(self) -> Optional[str]:
        return self._active_model_key

    @property
    def active_model_path(self) -> Optional[str]:
        return self._active_model_path

    def resolve_model_path(self, model_key: str) -> str:
        """Resolve a model key (e.g. 'qwen low') or direct path to a filesystem path."""
        norm_key = (model_key or "").strip().lower()
        if norm_key in MODEL_REGISTRY and MODEL_REGISTRY[norm_key]:
            return MODEL_REGISTRY[norm_key]
        if os.path.exists(model_key):
            return model_key
        return MODEL_REGISTRY.get("qwen low") or getattr(cfg, "MODEL_PATH", "")

    def offload_current(self) -> None:
        """
        Safely offload the currently loaded model from GPU/CPU memory:
        1. Clears KV cache.
        2. Deletes model and tokenizer tensor references.
        3. Forces Python garbage collection.
        4. Empties CUDA cache on GPU.
        """
        from ttt_engine.llm_engine import llm_engine

        with self._thread_lock:
            logger.info(f"[GPUManager] Offloading active model: {self._active_model_key or 'none'}")

            # 1. Clear KV cache if active
            if hasattr(llm_engine, "_kv_cache") and llm_engine._kv_cache is not None:
                try:
                    llm_engine._kv_cache.clear()
                except Exception as e:
                    logger.warning(f"[GPUManager] Warning while clearing KV cache: {e}")
                llm_engine._kv_cache = None

            # 2. Release model and tokenizer references
            with getattr(llm_engine, "_lock", threading.Lock()), getattr(llm_engine, "_generate_lock", threading.Lock()):
                if getattr(llm_engine, "model", None) is not None:
                    try:
                        del llm_engine.model
                    except Exception as e:
                        logger.warning(f"[GPUManager] Warning while deleting model reference: {e}")
                    llm_engine.model = None

                if getattr(llm_engine, "tokenizer", None) is not None:
                    try:
                        del llm_engine.tokenizer
                    except Exception as e:
                        logger.warning(f"[GPUManager] Warning while deleting tokenizer reference: {e}")
                    llm_engine.tokenizer = None

                llm_engine._loaded = False

            # 3. Python garbage collection
            gc.collect()

            # 4. GPU VRAM release (if CUDA)
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception as e:
                    logger.warning(f"[GPUManager] Warning while clearing CUDA cache: {e}")

            logger.info(f"[GPUManager] Model '{self._active_model_key}' offloaded. Memory freed.")
            self._active_model_key = None
            self._active_model_path = None

    def onload(self, model_key: str, model_path: str) -> None:
        """
        Loads the specified model into llm_engine.
        Works across both GPU and CPU.
        """
        from ttt_engine.llm_engine import llm_engine

        with self._thread_lock:
            logger.info(f"[GPUManager] Onloading model '{model_key}' from: {model_path}")
            cfg.MODEL_PATH = model_path

            if hasattr(llm_engine, "load_model"):
                llm_engine.load_model(model_path)
            else:
                llm_engine._loaded = False
                llm_engine.load()

            self._active_model_key = model_key
            self._active_model_path = model_path
            logger.info(f"[GPUManager] Model '{model_key}' onloaded successfully on device: {llm_engine.device}")

    async def ensure_model(self, model_key: str) -> bool:
        """
        Async entry point called when an agent is loaded or a chat session starts.
        Checks if the requested model matches the currently active model.
        If different: offloads the current model and onloads the new one.
        If onloading fails: falls back to the previous model and logs an error.
        """
        from ttt_engine.llm_engine import llm_engine

        norm_key = (model_key or "").strip().lower()
        if not norm_key:
            norm_key = "qwen low"

        target_path = self.resolve_model_path(norm_key)

        # Fast path: already loaded and matching
        if self._active_model_key == norm_key and getattr(llm_engine, "is_loaded", False):
            return True

        # Async lock to serialize model switching
        async with self._lock:
            # Double-check inside lock
            if self._active_model_key == norm_key and getattr(llm_engine, "is_loaded", False):
                return True

            prev_key = self._active_model_key
            prev_path = self._active_model_path

            logger.info(
                f"[GPUManager] Model switch triggered: Current='{prev_key}' -> Target='{norm_key}'"
            )

            # 1. Offload existing model if loaded
            if getattr(llm_engine, "is_loaded", False) or prev_key is not None:
                try:
                    await asyncio.to_thread(self.offload_current)
                except Exception as offload_err:
                    logger.error(f"[GPUManager] Error during offload: {offload_err}")

            # 2. Onload new model
            try:
                await asyncio.to_thread(self.onload, norm_key, target_path)
                return True
            except Exception as load_err:
                logger.error(
                    f"[GPUManager] ERROR: Failed to onload model '{norm_key}' at path '{target_path}': {load_err}. "
                    f"Falling back to previous model '{prev_key}'."
                )

                # Fallback to previous model if one existed
                if prev_path:
                    try:
                        logger.info(f"[GPUManager] Attempting fallback to previous model '{prev_key}'...")
                        await asyncio.to_thread(self.offload_current)
                        await asyncio.to_thread(self.onload, prev_key, prev_path)
                        logger.info(f"[GPUManager] Fallback successful: Restored previous model '{prev_key}'.")
                    except Exception as fb_err:
                        logger.critical(f"[GPUManager] CRITICAL: Fallback to '{prev_key}' also failed: {fb_err}")
                return False

    def get_status(self) -> Dict[str, Any]:
        """Returns the current GPU/CPU model status."""
        from ttt_engine.llm_engine import llm_engine

        gpu_available = torch.cuda.is_available()
        gpu_info = {}
        if gpu_available:
            try:
                gpu_info = {
                    "device_name": torch.cuda.get_device_name(0),
                    "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
                    "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2),
                }
            except Exception:
                pass

        return {
            "active_model_key": self._active_model_key,
            "active_model_path": self._active_model_path,
            "is_loaded": getattr(llm_engine, "is_loaded", False),
            "device": getattr(llm_engine, "device", "unknown"),
            "gpu_available": gpu_available,
            "gpu_info": gpu_info,
            "available_models": list(MODEL_REGISTRY.keys()),
        }


# Global singleton instance
gpu_manager = GPUManager()
