"""
Builds a LangChain `ChatOpenAI` client from an `llm_key` in LLM_REGISTRY.

Both vLLM (OpenAI-compatible server) and the real OpenAI API are
supported through the same `ChatOpenAI` client, since vLLM's
`/v1/chat/completions` endpoint mirrors the OpenAI API.

Clients are cached per `llm_key` so that repeatedly calling an agent
in a hot loop (e.g. one call per test case) does not re-open a new
HTTP client / re-read env vars every time.

IMPORTANT (reproducibility note):
    For any `provider: vllm` entry, a vLLM server must already be
    running and reachable at `base_url` *before* this module is used.
    Start it separately, e.g.:

        vllm serve Qwen/Qwen2.5-32B-Instruct --port 8000

    `AGENTMAP_VLLM_BASE_URL` can be set to point at a non-default host.
    No client in this file is created at import time — creation only
    happens the first time `make_llm(llm_key)` is actually called.
"""

from __future__ import annotations

import os
from typing import Dict

from langchain_openai import ChatOpenAI

from llms.llm_config import LLMConfig, get_llm_config

_CLIENT_CACHE: Dict[str, ChatOpenAI] = {}


def _build_client(cfg: LLMConfig) -> ChatOpenAI:
    if cfg.provider == "openai":
        api_key = cfg.api_key or os.getenv(cfg.api_key_env or "OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key is missing. Please set "
                f"{cfg.api_key_env or 'OPENAI_API_KEY'} or provide api_key in LLMConfig."
            )
        kwargs = dict(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            api_key=api_key,
        )

    elif cfg.provider == "vllm":
        if not cfg.base_url:
            raise ValueError(f"base_url is required for a vLLM model config: {cfg}")
        kwargs = dict(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
        )

    else:
        raise ValueError(
            f"Unsupported provider: {cfg.provider}. Supported providers: openai, vllm"
        )

    if cfg.model_kwargs:
        kwargs["model_kwargs"] = cfg.model_kwargs

    return ChatOpenAI(**kwargs)


def make_llm(llm_key: str, use_cache: bool = True) -> ChatOpenAI:
    if use_cache and llm_key in _CLIENT_CACHE:
        return _CLIENT_CACHE[llm_key]

    cfg = get_llm_config(llm_key)
    client = _build_client(cfg)

    if use_cache:
        _CLIENT_CACHE[llm_key] = client

    return client


def clear_llm_cache() -> None:
    _CLIENT_CACHE.clear()
