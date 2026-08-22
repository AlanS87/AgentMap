"""
Registry of named LLM configurations used across the pipeline.

Each entry maps a short `llm_key` (used everywhere in configs/YAML)
to the concrete provider/model/connection settings.

To add a new backbone, add an entry here — nothing else in the
pipeline needs to change, since agents/stage scripts only ever
refer to models by `llm_key`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class LLMConfig:
    model: str
    provider: str = "vllm"  # "vllm" or "openai"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 512
    recommended_workers: int = 8
    model_kwargs: Dict[str, Any] = field(default_factory=dict)


def _vllm_base_url(default: str = "http://localhost:8000/v1") -> str:
    """
    All local vLLM entries resolve their base_url the same way:
    env var override first, otherwise localhost.
    This makes it trivial to point every vLLM-backed model at a
    remote server without editing this file.
    """
    return os.getenv("AGENTMAP_VLLM_BASE_URL", default)


LLM_REGISTRY: Dict[str, LLMConfig] = {
    # ---- Closed-source API models ----
    "openai_gpt41_mini": LLMConfig(
        provider="openai",
        model="gpt-4.1-mini",
        api_key_env="OPENAI_API_KEY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=8,
    ),

    # ---- Open-source models served locally via vLLM ----
    # `local_vllm` is a generic alias: point AGENTMAP_VLLM_BASE_URL / the
    # served model name at whatever you currently have running.
    "local_vllm": LLMConfig(
        provider="vllm",
        model="current_model",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=64,
    ),

    "qwen_1_5b_vllm": LLMConfig(
        provider="vllm",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=128,
    ),

    "qwen_7b_vllm": LLMConfig(
        provider="vllm",
        model="Qwen/Qwen2.5-7B-Instruct",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=96,
    ),

    "qwen_32b_vllm": LLMConfig(
        provider="vllm",
        model="Qwen/Qwen2.5-32B-Instruct",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=64,
    ),

    "qwen_72b_vllm": LLMConfig(
        provider="vllm",
        model="Qwen/Qwen2.5-72B-Instruct",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=32,
    ),

    "llama_8b_vllm": LLMConfig(
        provider="vllm",
        model="meta-llama/Llama-3.1-8B-Instruct",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=64,
        model_kwargs={"stop": ["<|eot_id|>"]},
    ),

    "llama_70b_vllm": LLMConfig(
        provider="vllm",
        model="meta-llama/Llama-3.1-70B-Instruct",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=64,
        model_kwargs={"stop": ["<|eot_id|>"]},
    ),

    "mixtral_8x7b_vllm": LLMConfig(
        provider="vllm",
        model="mistralai/Mixtral-8x7B-Instruct-v0.1",
        base_url=_vllm_base_url(),
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        recommended_workers=64,
        model_kwargs={"stop": ["</s>"]},
    ),
}


def get_llm_config(llm_key: str) -> LLMConfig:
    if llm_key not in LLM_REGISTRY:
        raise ValueError(
            f"Unknown llm_key: '{llm_key}'. "
            f"Available llm_keys: {sorted(LLM_REGISTRY.keys())}"
        )
    return LLM_REGISTRY[llm_key]
