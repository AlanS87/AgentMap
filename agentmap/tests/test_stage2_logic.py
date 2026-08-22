"""
Tests for `pipeline.stage2_agent_reasoning`'s prediction logic. Every
`agents.agent_*` call is monkeypatched with a scripted `Result` so we
can exercise the control flow (equivalence-first, subsumption round
expansion, fallback) deterministically without a real LLM.
"""

import numpy as np

import pipeline.stage2_agent_reasoning as s2


class _FakeResult:
    def __init__(self, decision, selected, thought="t", raw="r", parse_status="ok"):
        self.decision = decision
        self.selected = selected
        self.thought = thought
        self.raw = raw
        self.parse_status = parse_status


TAXONOMY = {
    "TGT:1": {"parents": ["TGT:0"], "children": ["TGT:2"]},
    "TGT:0": {"parents": [], "children": ["TGT:1"]},
    "TGT:2": {"parents": ["TGT:1"], "children": []},
}
SRC_CARDS = {"SRC:1": {"label": "abducens nerve", "synonyms": ["cranial nerve vi"], "definition": ""}}
TGT_CARDS = {
    "TGT:0": {"label": "cranial nerve", "synonyms": [], "definition": ""},
    "TGT:1": {"label": "abducens nerve structure", "synonyms": [], "definition": ""},
    "TGT:2": {"label": "left abducens nerve", "synonyms": [], "definition": ""},
}
SRC_INDEX_MAP = {"SRC:1": 0}
TGT_INDEX_MAP = {"TGT:0": 0, "TGT:1": 1, "TGT:2": 2}
SRC_EMBEDDINGS = np.array([[1.0, 0.0]])
TGT_EMBEDDINGS = np.array([[0.9, 0.1], [1.0, 0.0], [0.0, 1.0]])


def _run_case(monkeypatch, initial_candidate_iris, eq_finder_decision, eq_finder_selected):
    monkeypatch.setattr(s2, "run_agent_es", lambda *a, **k: _FakeResult(eq_finder_decision, eq_finder_selected))
    monkeypatch.setattr(s2, "run_agent_ev", lambda source, candidates, **k: _FakeResult("", candidates[0].candidate_id))
    monkeypatch.setattr(s2, "run_agent_sd", lambda *a, **k: _FakeResult("NOT_FOUND", "NONE"))
    monkeypatch.setattr(s2, "run_agent_sd_fallback", lambda source, candidates, **k: _FakeResult("DIRECT_SUBSUMPTION", candidates[0].candidate_id))

    return s2.predict_one_case(
        src_iri="SRC:1",
        initial_candidate_iris=initial_candidate_iris,
        taxonomy=TAXONOMY,
        src_cards=SRC_CARDS,
        tgt_cards=TGT_CARDS,
        src_embeddings=SRC_EMBEDDINGS,
        src_index_map=SRC_INDEX_MAP,
        tgt_embeddings=TGT_EMBEDDINGS,
        tgt_index_map=TGT_INDEX_MAP,
        sub_max_calls=2,
        text_mode="label_synonyms",
        es_llm_key="x",
        ev_llm_key="x",
        sd_llm_key="x",
        agent_max_retries=1,
    )


def test_equivalence_path_never_calls_subsumption(monkeypatch):
    result = _run_case(monkeypatch, ["TGT:1"], eq_finder_decision="EQUIVALENCE_FOUND", eq_finder_selected="c1")

    assert result["pred_iri"] == "TGT:1"
    assert result["pred_relation"] == "equivalence"
    assert result["eq_granularity_used"] is True
    assert result["sub_stage_found"] is False
    assert result["sub_stop_reason"] == "eq_stage_blocked"


def test_no_equivalence_falls_through_to_subsumption_fallback(monkeypatch):
    result = _run_case(monkeypatch, ["TGT:2"], eq_finder_decision="NOT_FOUND", eq_finder_selected="NONE")

    assert result["eq_stage_found"] is False
    assert result["sub_stage_found"] is True
    assert result["sub_fallback_used"] is True
    assert result["pred_relation"] == "subsumption"
    # every NOT_FOUND round should have expanded to the taxonomy's parents
    assert result["sub_rounds"][0]["candidate_iris"] == ["TGT:2"]


def test_no_predictions_leak_gold_information():
    # Structural guard: predict_one_case's signature must not accept any
    # gold-label parameter, so it is impossible for Stage 2 to peek at
    # the answer while producing a prediction.
    import inspect
    params = set(inspect.signature(s2.predict_one_case).parameters)
    assert "gold_targets" not in params
    assert "gold_relation" not in params


def test_disabled_subsumption_never_calls_agent_sd(monkeypatch):
    # For traditional equivalence-only OM tasks (enable_subsumption=False),
    # an unresolved AgentES/AgentEV case must be recorded as unmatched —
    # AgentSD must never be invoked at all.
    def _fail_if_called(*a, **k):
        raise AssertionError("AgentSD must not be called when enable_subsumption=False")

    monkeypatch.setattr(s2, "run_agent_es", lambda *a, **k: _FakeResult("NOT_FOUND", "NONE"))
    monkeypatch.setattr(s2, "run_agent_ev", lambda *a, **k: _FakeResult("", "c1"))
    monkeypatch.setattr(s2, "run_agent_sd", _fail_if_called)
    monkeypatch.setattr(s2, "run_agent_sd_fallback", _fail_if_called)

    result = s2.predict_one_case(
        src_iri="SRC:1",
        initial_candidate_iris=["TGT:2"],
        taxonomy=TAXONOMY,
        src_cards=SRC_CARDS,
        tgt_cards=TGT_CARDS,
        src_embeddings=SRC_EMBEDDINGS,
        src_index_map=SRC_INDEX_MAP,
        tgt_embeddings=TGT_EMBEDDINGS,
        tgt_index_map=TGT_INDEX_MAP,
        sub_max_calls=2,
        text_mode="label_synonyms",
        es_llm_key="x",
        ev_llm_key="x",
        sd_llm_key="x",
        agent_max_retries=1,
        enable_subsumption=False,
    )

    assert result["eq_stage_found"] is False
    assert result["pred_iri"] is None
    assert result["pred_relation"] is None
    assert result["sub_stage_found"] is False
    assert result["sub_stop_reason"] == "subsumption_disabled"
