import pandas as pd

from evaluation.evaluate import compute_basic_metrics, compute_agent_diagnostics, compute_equivalence_alignment_metrics


REF_MAP = {
    "SRC:1": {"targets": {"TGT:1"}, "relation": "equivalence"},
    "SRC:2": {"targets": {"TGT:5"}, "relation": "subsumption"},
    "SRC:3": {"targets": {"TGT:7"}, "relation": "equivalence"},
}


def test_basic_metrics_all_correct():
    pred_df = pd.DataFrame([
        {"src_iri": "SRC:1", "pred_iri": "TGT:1", "pred_relation": "equivalence"},
        {"src_iri": "SRC:2", "pred_iri": "TGT:5", "pred_relation": "subsumption"},
    ])
    metrics = compute_basic_metrics(pred_df, REF_MAP, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation")
    assert metrics["total"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["equivalence_accuracy"] == 1.0
    assert metrics["subsumption_accuracy"] == 1.0


def test_basic_metrics_partial_and_eq_precision_recall():
    pred_df = pd.DataFrame([
        {"src_iri": "SRC:1", "pred_iri": "TGT:1", "pred_relation": "equivalence"},   # correct
        {"src_iri": "SRC:2", "pred_iri": "TGT:1", "pred_relation": "equivalence"},   # wrong (false positive eq)
        {"src_iri": "SRC:3", "pred_iri": "WRONG", "pred_relation": "equivalence"},   # wrong (false negative eq)
    ])
    metrics = compute_basic_metrics(pred_df, REF_MAP, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation")
    assert metrics["total"] == 3
    assert metrics["correct"] == 1
    # eq_tp=1 (SRC:1 correct).
    # eq_fp=2: SRC:2 predicted equivalence but gold relation is subsumption;
    #          SRC:3 predicted equivalence but with the wrong target.
    # eq_fn=1: SRC:3's gold relation is equivalence but the prediction was wrong.
    assert (metrics["eq_tp"], metrics["eq_fp"], metrics["eq_fn"]) == (1, 2, 1)
    assert abs(metrics["eq_precision"] - (1 / 3)) < 1e-9
    assert metrics["eq_recall"] == 0.5


def test_unknown_src_iri_is_skipped_not_counted_wrong():
    pred_df = pd.DataFrame([{"src_iri": "NOT_IN_GOLD", "pred_iri": "X", "pred_relation": "equivalence"}])
    metrics = compute_basic_metrics(pred_df, REF_MAP, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation")
    assert metrics["total"] == 0


def test_agent_diagnostics_help_hurt_and_round_counts():
    pred_df = pd.DataFrame([
        {
            "src_iri": "SRC:1", "pred_iri": "TGT:1", "pred_relation": "equivalence",
            "eq_finder_decision": "EQUIVALENCE_FOUND", "eq_finder_selected_iri": "WRONG",
            "eq_stage_found": True, "eq_stage_selected_iri": "TGT:1", "eq_granularity_used": True,
            "sub_found_round": None,
        },  # AgentES alone was wrong, AgentEV fixed it -> "help"
        {
            "src_iri": "SRC:2", "pred_iri": "TGT:5", "pred_relation": "subsumption",
            "eq_finder_decision": "NOT_FOUND", "eq_finder_selected_iri": None,
            "eq_stage_found": False, "eq_stage_selected_iri": None, "eq_granularity_used": False,
            "sub_found_round": 2,
        },
    ])
    diag = compute_agent_diagnostics(pred_df, REF_MAP)
    assert diag["eq_granularity_help_count"] == 1
    assert diag["eq_granularity_hurt_count"] == 0
    assert diag["sub_found_round_counts"] == {"2": 1}


def test_agent_diagnostics_round_key_stable_under_float_coercion():
    # Simulate what happens when a mixed int/None column gets upcast to
    # float64 by pandas (e.g. after a CSV round-trip): round "2" must
    # still be counted as "2", not "2.0".
    pred_df = pd.DataFrame([
        {
            "src_iri": "SRC:2", "pred_iri": "TGT:5", "pred_relation": "subsumption",
            "eq_finder_decision": "NOT_FOUND", "eq_finder_selected_iri": None,
            "eq_stage_found": False, "eq_stage_selected_iri": None, "eq_granularity_used": False,
            "sub_found_round": 2.0,
        },
    ])
    diag = compute_agent_diagnostics(pred_df, REF_MAP)
    assert diag["sub_found_round_counts"] == {"2": 1}


def test_alignment_metrics_counts_out_of_reference_predictions_as_false_positive():
    # This is the behavioral difference from compute_basic_metrics: a
    # prediction for a src concept with NO reference entry at all must
    # still count against precision, not be silently skipped — this is
    # what makes the metric correct for exhaustive_src runs, where the
    # system sees (and may predict on) concepts the reference alignment
    # never mentions.
    pred_df = pd.DataFrame([
        {"src_iri": "SRC:1", "pred_iri": "TGT:1", "pred_relation": "equivalence"},  # correct, in REF_MAP
        {"src_iri": "SRC:99", "pred_iri": "TGT:99", "pred_relation": "equivalence"},  # not in REF_MAP at all
    ])
    metrics = compute_equivalence_alignment_metrics(pred_df, REF_MAP, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation")

    # REF_MAP has two equivalence pairs (SRC:1, SRC:3) and one subsumption
    # pair (SRC:2, ignored here).
    assert metrics["num_reference_pairs"] == 2
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1  # SRC:3's reference pair was never predicted
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5


def test_alignment_metrics_ignores_subsumption_reference_rows():
    pred_df = pd.DataFrame([{"src_iri": "SRC:2", "pred_iri": "TGT:5", "pred_relation": "equivalence"}])
    # SRC:2's gold relation in REF_MAP is "subsumption", not "equivalence" —
    # this predicted equivalence pair should not match it and should not be
    # counted as a reference pair either.
    metrics = compute_equivalence_alignment_metrics(pred_df, REF_MAP, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation")
    assert metrics["num_reference_pairs"] == 2  # SRC:1, SRC:3 only
    assert metrics["tp"] == 0
    assert metrics["fp"] == 1


def test_alignment_metrics_missed_reference_pair_is_false_negative():
    pred_df = pd.DataFrame([])  # system predicted nothing at all
    metrics = compute_equivalence_alignment_metrics(pred_df, REF_MAP, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation")
    assert metrics["fn"] == 2  # both SRC:1 and SRC:3 missed
    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0  # no predictions at all -> precision defined as 0.0
