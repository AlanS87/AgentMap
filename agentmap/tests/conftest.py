"""
Shared pytest fixtures.

These tests exercise the *logic* of Stage 2 / Stage 3 / evaluation
(candidate selection, subsumption search + fallback, lexical matching,
conflict resolution rules, accuracy computation) without requiring a
running vLLM server or a full `langchain` / `deeponto` / `faiss`
install. Every LLM call is monkeypatched at the call site with a
deterministic fake `Result`.

`langchain_core`, `langchain_openai`, and `tqdm` are stubbed here
*before* any `pipeline.*` / `agents.*` module is imported, since those
modules import them at module load time. If the real packages are
installed (e.g. in a full dev environment), this stubbing is skipped
so the tests exercise the real prompt-templating code path instead.
"""

from __future__ import annotations

import importlib.util
import sys
import types


def _install_stub(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    sys.modules[name] = module
    return module


def _real_package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _stub_langchain_and_tqdm() -> None:
    if not _real_package_available("tqdm"):
        tqdm_mod = _install_stub("tqdm")
        tqdm_mod.tqdm = lambda iterable=None, *a, **k: iterable

    if _real_package_available("langchain_core") and _real_package_available("langchain_openai"):
        return  # real deps installed; nothing to stub

    _install_stub("langchain_core")
    lc_prompts = _install_stub("langchain_core.prompts")
    lc_parsers = _install_stub("langchain_core.output_parsers")
    lc_messages = _install_stub("langchain_core.messages")
    lc_openai = _install_stub("langchain_openai")

    class _FakeRunnableTail:
        """Represents `prompt | llm`; `| StrOutputParser()` on this yields the final chain."""

        def __or__(self, _other):
            return _FakeChain()

    class _FakeChain:
        def invoke(self, _payload):
            raise RuntimeError(
                "This test never actually calls chain.invoke() — "
                "agent functions are monkeypatched directly in each test."
            )

    class FakeChatPromptTemplate:
        @staticmethod
        def from_messages(_messages):
            return FakeChatPromptTemplate()

        def __or__(self, _other):
            return _FakeRunnableTail()

    class FakeStrOutputParser:
        pass

    class FakeChatOpenAI:
        def __init__(self, **_kwargs):
            pass

        def invoke(self, _messages):
            raise RuntimeError(
                "This test never actually calls ChatOpenAI.invoke() — "
                "arbitration is monkeypatched directly in each test."
            )

    class HumanMessage:
        def __init__(self, content):
            self.content = content

    class SystemMessage:
        def __init__(self, content):
            self.content = content

    lc_prompts.ChatPromptTemplate = FakeChatPromptTemplate
    lc_parsers.StrOutputParser = FakeStrOutputParser
    lc_openai.ChatOpenAI = FakeChatOpenAI
    lc_messages.HumanMessage = HumanMessage
    lc_messages.SystemMessage = SystemMessage


_stub_langchain_and_tqdm()
