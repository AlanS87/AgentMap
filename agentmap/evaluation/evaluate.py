"""
Evaluation — scores predictions against gold labels.

This is intentionally the *only* place in the codebase that reads gold
TgtEntity / relation columns and computes accuracy. Stage 2 (agent
reasoning) and Stage 3 (lexical matching + conflict resolution) both
produce pure predictions with no notion of "correct"; this module joins
those predictions back to `project.reference_table_path` by `src_iri`
and computes:

    - overall / equivalence-subset / subsumption-subset accuracy
      (matches the paper's Table 2 "OverallAcc / EqvAcc / SubAcc")
    - equivalence precision / recall / F1
    - (for Stage 2 raw predictions only) per-agent diagnostics:
      Agent-A-alone accuracy, Agent-B help/hurt counts, and which
      subsumption search round each case was resolved in — this is
      what used to be computed inline inside `full_pipeline.py`'s
      `run_evaluation()`.

Usage:
    python -m evaluation.evaluate --config configs/pipeline.example.yaml --which agent
    python -m evaluation.evaluate --config configs/pipeline.example.yaml --which final
    python -m evaluation.evaluate --config configs/pipeline.example.yaml --which both
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

from pipeline.config import PipelineConfig, ProjectConfig, build_pipeline_config, save_json, read_manifest


# =========================
# Parsing / gold table
# =========================

def parse_list_cell(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    text = str(value).strip() if value is not None else ""
    if not text:
        return []
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(text)
        return parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        pass
    return [text]


def build_reference_map(project: ProjectConfig) -> Dict[str, Dict[str, Any]]:
    if not project.reference_table_path:
        raise ValueError(
            "project.reference_table_path is not set — there is nothing to score "
            "against. This is expected for a pure-inference exhaustive_src run with "
            "no reference alignment; skip calling evaluate_stage2/evaluate_stage3 "
            "in that case."
        )
    ref_df = pd.read_csv(project.reference_table_path)
    ref_map: Dict[str, Dict[str, Any]] = {}
    for _, row in ref_df.iterrows():
        src = str(row[project.src_iri_column]).strip()
        targets = {str(t).strip() for t in parse_list_cell(row[project.tgt_iri_column]) if str(t).strip()}
        ref_map[src] = {"targets": targets, "relation": str(row[project.relation_column]).strip()}
    return ref_map


def read_predictions(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")


# =========================
# Basic accuracy (matches original `evaluate_predictions`)
# =========================

def compute_basic_metrics(
    pred_df: pd.DataFrame,
    ref_map: Dict[str, Dict[str, Any]],
    src_col: str,
    tgt_col: str,
    rel_col: str,
) -> Dict[str, Any]:
    total = correct = 0
    eq_total = eq_correct = 0
    sub_total = sub_correct = 0
    eq_tp = eq_fp = eq_fn = 0

    for _, row in pred_df.iterrows():
        src = str(row[src_col]).strip()
        ref = ref_map.get(src)
        if ref is None:
            continue

        pred_tgt = str(row.get(tgt_col, "")).strip()
        pred_rel = str(row.get(rel_col, "")).strip()
        gold_targets, gold_rel = ref["targets"], ref["relation"]

        total += 1
        is_correct = pred_rel == gold_rel and pred_tgt in gold_targets
        correct += int(is_correct)

        if gold_rel == "equivalence":
            eq_total += 1
            eq_correct += int(is_correct)
        elif gold_rel == "subsumption":
            sub_total += 1
            sub_correct += int(is_correct)

        if pred_rel == "equivalence":
            if gold_rel == "equivalence" and pred_tgt in gold_targets:
                eq_tp += 1
            else:
                eq_fp += 1
        if gold_rel == "equivalence" and not (pred_rel == "equivalence" and pred_tgt in gold_targets):
            eq_fn += 1

    eq_precision = eq_tp / (eq_tp + eq_fp) if (eq_tp + eq_fp) else 0.0
    eq_recall = eq_tp / (eq_tp + eq_fn) if (eq_tp + eq_fn) else 0.0
    eq_f1 = 2 * eq_precision * eq_recall / (eq_precision + eq_recall) if (eq_precision + eq_recall) else 0.0

    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "equivalence_total": eq_total,
        "equivalence_correct": eq_correct,
        "equivalence_accuracy": eq_correct / eq_total if eq_total else 0.0,
        "subsumption_total": sub_total,
        "subsumption_correct": sub_correct,
        "subsumption_accuracy": sub_correct / sub_total if sub_total else 0.0,
        "eq_tp": eq_tp,
        "eq_fp": eq_fp,
        "eq_fn": eq_fn,
        "eq_precision": eq_precision,
        "eq_recall": eq_recall,
        "eq_f1": eq_f1,
    }


def compute_equivalence_alignment_metrics(
    pred_df: pd.DataFrame,
    ref_map: Dict[str, Dict[str, Any]],
    src_col: str,
    tgt_col: str,
    rel_col: str,
) -> Dict[str, Any]:
    """
    Traditional OM-style equivalence alignment scoring: every predicted
    `(src, tgt)` equivalence pair is a true or false positive against
    the reference alignment, and every reference pair the system missed
    is a false negative.

    This differs from `compute_basic_metrics` in one important way: a
    source concept absent from `ref_map` is NOT skipped. A prediction
    for it counts as a genuine false positive, since here the reference
    table is treated as the *complete* set of true equivalence pairs
    (the usual OAEI-style equivalence-matching setup), not merely a
    restricted list of concepts to score. Use this for
    `project.exhaustive_src` runs, where predictions can cover source
    concepts beyond — or missing from — the reference table; for the
    benchmark's own restricted test set, `compute_basic_metrics` is the
    right (and cheaper) metric.

    Any `relation="subsumption"` rows in `ref_map` are ignored here, so
    this can also be used to pull out just the equivalence-alignment
    numbers from a hybrid eq+sub benchmark if that's ever useful.
    """
    predicted_pairs = set()
    for _, row in pred_df.iterrows():
        if str(row.get(rel_col, "")).strip() != "equivalence":
            continue
        pred_tgt = str(row.get(tgt_col, "")).strip()
        if not pred_tgt:
            continue
        predicted_pairs.add((str(row[src_col]).strip(), pred_tgt))

    reference_pairs = set()
    for src, ref in ref_map.items():
        if ref["relation"] != "equivalence":
            continue
        for tgt in ref["targets"]:
            reference_pairs.add((src, tgt))

    true_positives = predicted_pairs & reference_pairs
    tp = len(true_positives)
    fp = len(predicted_pairs) - tp
    fn = len(reference_pairs) - tp

    precision = tp / len(predicted_pairs) if predicted_pairs else 0.0
    recall = tp / len(reference_pairs) if reference_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "num_predicted_pairs": len(predicted_pairs),
        "num_reference_pairs": len(reference_pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =========================
# Stage-2-specific diagnostics (AgentES / AgentEV / AgentSD breakdown)
# =========================

def _normalise_round_key(value: Any) -> str:
    """
    `sub_found_round` is either an int round number, the string
    "fallback", or missing. Depending on how predictions were
    serialized/read back (JSONL vs TSV, presence of NaN in the same
    column), pandas can silently upcast an int column to float64
    (2 -> 2.0). Normalise so round "2" is always counted once,
    regardless of which file format produced it.
    """
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def compute_agent_diagnostics(pred_df: pd.DataFrame, ref_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    required_cols = {"eq_finder_decision", "eq_finder_selected_iri", "eq_stage_found", "eq_stage_selected_iri"}
    if not required_cols.issubset(pred_df.columns):
        return {}

    eq_finder_correct = eq_final_correct = gran_help = gran_hurt = 0
    sub_round_counts: Dict[str, int] = {}
    eq_blocked_sub_count = 0

    for _, row in pred_df.iterrows():
        src = str(row["src_iri"]).strip()
        ref = ref_map.get(src)
        if ref is None:
            continue
        gold_targets, gold_rel = ref["targets"], ref["relation"]

        finder_ok = row.get("eq_finder_decision") == "EQUIVALENCE_FOUND" and row.get("eq_finder_selected_iri") in gold_targets
        eq_finder_correct += int(finder_ok)

        final_ok = bool(row.get("eq_stage_found")) and row.get("eq_stage_selected_iri") in gold_targets
        eq_final_correct += int(final_ok)

        if row.get("eq_granularity_used"):
            gran_help += int((not finder_ok) and final_ok)
            gran_hurt += int(finder_ok and (not final_ok))

        pred_tgt = str(row.get("pred_iri", "")).strip()
        pred_rel = str(row.get("pred_relation", "")).strip()
        overall_correct = pred_rel == gold_rel and pred_tgt in gold_targets
        if bool(row.get("eq_stage_found")) and gold_rel == "subsumption" and not overall_correct:
            eq_blocked_sub_count += 1

        found_round = row.get("sub_found_round")
        if found_round is not None and found_round != "" and not (isinstance(found_round, float) and pd.isna(found_round)):
            key = _normalise_round_key(found_round)
            sub_round_counts[key] = sub_round_counts.get(key, 0) + 1

    return {
        "eq_finder_correct_count": eq_finder_correct,
        "eq_final_correct_count_after_granularity": eq_final_correct,
        "eq_granularity_help_count": gran_help,
        "eq_granularity_hurt_count": gran_hurt,
        "eq_net_gain_from_granularity": gran_help - gran_hurt,
        "sub_found_round_counts": sub_round_counts,
        "eq_blocked_sub_count": eq_blocked_sub_count,
    }


# =========================
# Entry point
# =========================

def evaluate_stage2(config: PipelineConfig) -> Dict[str, Any]:
    project = config.project
    manifest = read_manifest(project.output_root)
    if "stage2" not in manifest:
        raise RuntimeError("Stage 2 has not been run yet.")

    ref_map = build_reference_map(project)
    pred_df = read_predictions(manifest["stage2"]["predictions_jsonl"])

    result = {
        "stage": "stage2_agent_reasoning",
        "basic_metrics": compute_basic_metrics(pred_df, ref_map, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation"),
        "equivalence_alignment_metrics": compute_equivalence_alignment_metrics(
            pred_df, ref_map, src_col="src_iri", tgt_col="pred_iri", rel_col="pred_relation"
        ),
        "agent_diagnostics": compute_agent_diagnostics(pred_df, ref_map),
    }
    out_path = Path(project.output_root) / "agent_reasoning" / "evaluation_summary.json"
    save_json(result, str(out_path))
    print(f"[evaluate] Stage 2 summary written to {out_path}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_stage3(config: PipelineConfig) -> Dict[str, Any]:
    project = config.project
    manifest = read_manifest(project.output_root)
    if "stage3" not in manifest:
        raise RuntimeError("Stage 3 has not been run yet.")

    ref_map = build_reference_map(project)
    pred_df = read_predictions(manifest["stage3"]["final_predictions_tsv"])

    result = {
        "stage": "stage3_lexical_conflict",
        "basic_metrics": compute_basic_metrics(pred_df, ref_map, src_col="src_iri", tgt_col="final_iri", rel_col="final_relation"),
        "equivalence_alignment_metrics": compute_equivalence_alignment_metrics(
            pred_df, ref_map, src_col="src_iri", tgt_col="final_iri", rel_col="final_relation"
        ),
    }

    # Also report the pre-safeguard (agent-only) numbers on the exact same
    # rows, so the effect of Stage 3 can be read off directly.
    if "agent_pred_iri" in pred_df.columns and "agent_pred_relation" in pred_df.columns:
        result["basic_metrics_before_lexical_safeguard"] = compute_basic_metrics(
            pred_df, ref_map, src_col="src_iri", tgt_col="agent_pred_iri", rel_col="agent_pred_relation"
        )

    out_path = Path(project.output_root) / "lexical_conflict" / "evaluation_summary.json"
    save_json(result, str(out_path))
    print(f"[evaluate] Stage 3 (final) summary written to {out_path}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score predictions against gold labels.")
    parser.add_argument("--config", type=str, required=True, help="Path to unified pipeline YAML.")
    parser.add_argument(
        "--which", type=str, default="both", choices=["agent", "final", "both"],
        help="'agent' scores Stage 2's raw predictions, 'final' scores Stage 3's post-safeguard predictions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_pipeline_config(args.config)

    if args.which in ("agent", "both"):
        evaluate_stage2(config)
    if args.which in ("final", "both"):
        evaluate_stage3(config)


if __name__ == "__main__":
    main()
