"""
Tests for `pipeline.stage3_lexical_conflict`'s exact-match + merge
rules. `arbitrate_with_llm` is monkeypatched so the "two disagreeing
equivalence predictions" branch is deterministic without a real LLM.
"""

import pipeline.stage3_lexical_conflict as s3

SRC_CARDS = {"SRC:1": {"label": "abducens nerve", "synonyms": ["cranial nerve vi"]}}
TGT_CARDS = {
    "TGT:1": {"label": "abducens nerve structure", "synonyms": []},
    "TGT:9": {"label": "cranial nerve vi", "synonyms": []},  # exact match via synonym overlap
}


def test_exact_match_finds_synonym_overlap():
    exact = s3.run_exact_match_for_one_src(
        src_iri="SRC:1",
        candidates=[
            {"iri": "TGT:1", "label": "abducens nerve structure", "synonyms": []},
            {"iri": "TGT:9", "label": "cranial nerve vi", "synonyms": []},
        ],
        src_cards=SRC_CARDS,
    )
    assert exact["exact_matched"] is True
    assert exact["exact_tgt"] == "TGT:9"
    assert exact["exact_rank"] == 2


def test_no_exact_match_keeps_agent_prediction():
    exact = s3.run_exact_match_for_one_src(
        src_iri="SRC:1",
        candidates=[{"iri": "TGT:1", "label": "unrelated concept", "synonyms": []}],
        src_cards=SRC_CARDS,
    )
    merge = s3.merge_one_prediction(
        "SRC:1", "TGT:1", "subsumption", exact, SRC_CARDS, TGT_CARDS, arbitration_llm_key="x",
    )
    assert merge["merge_action"] == "KEEP_AGENT_NO_EXACT"
    assert merge["final_iri"] == "TGT:1"
    assert merge["final_relation"] == "subsumption"


def test_empty_agent_prediction_falls_back_to_exact():
    exact = {"exact_matched": True, "exact_tgt": "TGT:9", "exact_relation": "equivalence"}
    merge = s3.merge_one_prediction("SRC:1", "", "", exact, SRC_CARDS, TGT_CARDS, arbitration_llm_key="x")
    assert merge["merge_action"] == "USE_EXACT_WHEN_AGENT_EMPTY"
    assert merge["final_iri"] == "TGT:9"


def test_subsumption_overridden_by_exact_equivalence():
    exact = {"exact_matched": True, "exact_tgt": "TGT:9", "exact_relation": "equivalence"}
    merge = s3.merge_one_prediction("SRC:1", "TGT:1", "subsumption", exact, SRC_CARDS, TGT_CARDS, arbitration_llm_key="x")
    assert merge["merge_action"] == "OVERRIDE_SUBSUMPTION_WITH_EXACT_EQUIVALENCE"
    assert merge["final_iri"] == "TGT:9"
    assert merge["final_relation"] == "equivalence"


def test_agreeing_equivalence_predictions_are_kept_without_llm_call(monkeypatch):
    def _fail_if_called(*a, **k):
        raise AssertionError("arbitrate_with_llm should not be called when both predictions already agree")

    monkeypatch.setattr(s3, "arbitrate_with_llm", _fail_if_called)

    exact = {"exact_matched": True, "exact_tgt": "TGT:9", "exact_relation": "equivalence"}
    merge = s3.merge_one_prediction("SRC:1", "TGT:9", "equivalence", exact, SRC_CARDS, TGT_CARDS, arbitration_llm_key="x")
    assert merge["merge_action"] == "KEEP_AGREED_EQUIVALENCE"
    assert merge["final_iri"] == "TGT:9"


def test_disagreeing_equivalence_predictions_trigger_llm_arbitration(monkeypatch):
    monkeypatch.setattr(
        s3, "arbitrate_with_llm",
        lambda llm_key, src_card, agent_card, exact_card: {"llm_reason": "B fits better", "llm_choice": "B", "llm_raw_text": "..."},
    )

    exact = {"exact_matched": True, "exact_tgt": "TGT:9", "exact_relation": "equivalence"}
    merge = s3.merge_one_prediction("SRC:1", "TGT:1", "equivalence", exact, SRC_CARDS, TGT_CARDS, arbitration_llm_key="x")
    assert merge["merge_action"] == "LLM_ARBITRATION_EQUIVALENCE_CONFLICT"
    assert merge["final_iri"] == "TGT:9"  # LLM chose option B (the exact match)
    assert merge["llm_choice"] == "B"
