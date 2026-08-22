"""
These tests replace `BaseSelectorAgent.make_chain()` with a fake chain
whose `invoke()` returns scripted LLM text, so we can test the
Reasoning:/Selected: parser and the retry-on-parse-failure loop without
a real model.
"""

import pytest

from agents.base_agent import Candidate, Source
import agents.agent_es as agent_es
import agents.agent_ev as agent_ev


class _ScriptedChain:
    def __init__(self, outputs):
        self._outputs = iter(outputs)

    def invoke(self, _payload):
        return next(self._outputs)


def _patch_chain(monkeypatch, agent_module, outputs):
    agent_cls = getattr(agent_module, "AgentES", None) or agent_module.AgentEV
    chain = _ScriptedChain(outputs)
    monkeypatch.setattr(agent_cls, "make_chain", staticmethod(lambda llm_key: chain))
    return agent_cls


def test_garbled_output_triggers_repair_then_succeeds(monkeypatch):
    _patch_chain(
        monkeypatch,
        agent_es,
        outputs=[
            "garbled nonsense with no format",
            "Reasoning:\nit matches\n\nSelected:\nc2",
        ],
    )

    result = agent_es.run(
        Source(label="abducens nerve", synonyms=[]),
        [Candidate("c1", "wrong"), Candidate("c2", "abducens nerve structure")],
        llm_key="qwen_32b_vllm",
        max_retries=1,
    )

    assert result.selected == "c2"
    assert result.decision == "EQUIVALENCE_FOUND"
    assert result.parse_status == "repaired"


def test_explicit_none_short_circuits_without_retry(monkeypatch):
    _patch_chain(
        monkeypatch,
        agent_es,
        outputs=["Reasoning:\nno match\n\nSelected:\nNONE"],
    )

    result = agent_es.run(
        Source(label="x"), [Candidate("c1", "y")], llm_key="qwen_32b_vllm",
    )

    assert result.selected == "NONE"
    assert result.decision == "NOT_FOUND"
    assert result.parse_status == "ok"


def test_granularity_agent_rejects_none_and_raises_after_exhausting_retries(monkeypatch):
    # AgentEV never accepts NONE — it must always commit to one of the
    # given candidates. If it keeps saying NONE, that's unparseable, and
    # after exhausting retries we should get a ValueError rather than
    # silently accepting NONE as a valid selection.
    _patch_chain(
        monkeypatch,
        agent_ev,
        outputs=["Selected:\nNONE", "Selected:\nNONE"],
    )

    with pytest.raises(ValueError):
        agent_ev.run(
            Source(label="x"), [Candidate("c1", "y")], llm_key="qwen_32b_vllm", max_retries=1,
        )
