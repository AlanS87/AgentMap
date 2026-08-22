"""
Stage 3 — Lexical Matching and Conflict Resolution.

Reads Stage 2's raw agent predictions + Stage 1's candidate pool, runs
exact lexical matching over a larger top-k_exact slice of the same
candidate pool, and reconciles the two predictions using the rule table
described in the paper ("Lexical Matching and Conflict Resolution").

This stage does not read gold labels and does not compute any accuracy
metric — see `evaluation/evaluate.py` for that (previously this file's
`evaluate_predictions()` was called inline; that has been split out).

Also fixed here vs. the original script:
    - No module-level `llm = make_llm(...)` side effect on import.
      The LLM client used for A/B arbitration is only created the
      first time `run_stage3()` actually needs it.
    - No hardcoded absolute paths / task table — everything comes from
      the unified YAML config + Stage 1/2 manifest.

Usage:
    python -m pipeline.stage3_lexical_conflict --config configs/pipeline.example.yaml
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from tqdm import tqdm
from langchain_core.messages import HumanMessage, SystemMessage

from llms.llm_config import get_llm_config
from llms.llm_factory import make_llm
from pipeline.config import PipelineConfig, build_pipeline_config, load_json, save_json, read_manifest, update_manifest


# =========================
# IO / parsing
# =========================

def read_table(path: str) -> pd.DataFrame:
    sep = "\t" if Path(path).suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep, dtype=str).fillna("")


def write_table(df: pd.DataFrame, path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sep = "\t" if output_path.suffix.lower() == ".tsv" else ","
    df.to_csv(output_path, sep=sep, index=False)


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


def parse_candidates(cell: Any) -> List[Dict[str, Any]]:
    return [x for x in parse_list_cell(cell) if isinstance(x, dict)]


def build_candidates_by_src(candidates_df: pd.DataFrame, top_k: int) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for _, row in candidates_df.iterrows():
        src = str(row["src"]).strip()
        out[src] = parse_candidates(row["candidates"])[:top_k]
    return out


def build_card_map(cards: Any) -> Dict[str, Dict[str, Any]]:
    if isinstance(cards, dict):
        return {str(iri): {**card, "iri": card.get("iri", iri)} for iri, card in cards.items() if isinstance(card, dict)}
    raise ValueError("Unsupported card JSON structure (expected a dict keyed by IRI).")


# =========================
# Card helpers
# =========================

def get_card_label(card: Optional[Dict[str, Any]]) -> str:
    if not card:
        return ""
    for key in ["label", "name", "prefLabel", "rdfs:label"]:
        value = card.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    labels = card.get("labels")
    if isinstance(labels, list):
        for value in labels:
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def compact_str_list(values: Any, max_items: int = 10) -> List[str]:
    if not isinstance(values, list):
        return []
    return [str(v).strip() for v in values if isinstance(v, str) and v.strip()][:max_items]


def normalize_term(text: Any) -> str:
    return str(text).strip().lower()


def get_terms(card: Optional[Dict[str, Any]]) -> Set[str]:
    if not card:
        return set()
    terms: Set[str] = set()
    label = get_card_label(card)
    if label:
        terms.add(normalize_term(label))
    for synonym in card.get("synonyms", []) or []:
        if isinstance(synonym, str) and synonym.strip():
            terms.add(normalize_term(synonym))
    return terms


def get_card_terms_text(card: Optional[Dict[str, Any]]) -> str:
    if not card:
        return ""
    label = get_card_label(card)
    synonyms = compact_str_list(card.get("synonyms", []), max_items=10)
    parts = []
    if label:
        parts.append(f"Label: {label}")
    if synonyms:
        parts.append("Synonyms: " + " | ".join(synonyms))
    return " ; ".join(parts)


def card_to_llm_text(card: Optional[Dict[str, Any]]) -> str:
    return json.dumps(
        {"label": get_card_label(card), "synonyms": compact_str_list(card.get("synonyms", []) if card else [])},
        ensure_ascii=False, indent=2,
    )


# =========================
# Exact (lexical) safeguard
# =========================

def run_exact_match_for_one_src(
    src_iri: str, candidates: List[Dict[str, Any]], src_cards: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    src_terms = get_terms(src_cards.get(src_iri))
    if not src_terms:
        return {"exact_matched": False, "exact_rank": "", "exact_tgt": "", "exact_label": "",
                "exact_relation": "", "exact_matched_terms": "", "exact_note": "source card not found or has no lexical terms"}

    for rank, cand in enumerate(candidates, start=1):
        overlap = sorted(src_terms & get_terms(cand))
        if overlap:
            return {"exact_matched": True, "exact_rank": rank, "exact_tgt": str(cand.get("iri", "")).strip(),
                     "exact_label": str(cand.get("label", "")).strip(), "exact_relation": "equivalence",
                     "exact_matched_terms": " | ".join(overlap), "exact_note": "exact lexical overlap"}

    return {"exact_matched": False, "exact_rank": "", "exact_tgt": "", "exact_label": "",
            "exact_relation": "", "exact_matched_terms": "", "exact_note": "no exact match"}


# =========================
# LLM arbitration (only reached on real A-vs-B conflicts)
# =========================

ARBITRATION_SYSTEM_PROMPT = """
You are an ontology alignment arbitration agent.

Your task is to choose which target concept is more appropriate as the equivalence match for the source concept.

Choose exactly one option:
A or B.

Definitions:
- Equivalence means that the source concept and target concept refer to the same or nearly identical concept at the same conceptual granularity.

Rules:
- Use only labels and synonyms.
- Do not use or infer from IRIs.
- Do not introduce a new target concept.
- Do not output subsumption.
- Briefly explain the conflict.
- Then output the final choice.

Output format:
Reason: <brief reason>
Choice: A or B
""".strip()


def build_arbitration_payload(
    src_card: Optional[Dict[str, Any]], agent_tgt_card: Optional[Dict[str, Any]], exact_tgt_card: Optional[Dict[str, Any]],
) -> str:
    return (
        f"Source concept:\n{card_to_llm_text(src_card)}\n\n"
        f"Option A: AgentMap target concept:\n{card_to_llm_text(agent_tgt_card)}\n\n"
        f"Option B: Exact-match safeguard target concept:\n{card_to_llm_text(exact_tgt_card)}"
    )


def parse_arbitration_output(text: str) -> Dict[str, str]:
    reason_match = re.search(r"Reason\s*:\s*(.*?)(?:\n\s*Choice\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    choice_match = re.search(r"Choice\s*:\s*([AB])", text, flags=re.IGNORECASE)
    return {
        "llm_reason": reason_match.group(1).strip() if reason_match else "",
        "llm_choice": choice_match.group(1).upper().strip() if choice_match else "A",
        "llm_raw_text": text,
    }


def arbitrate_with_llm(
    llm_key: str,
    src_card: Optional[Dict[str, Any]], agent_tgt_card: Optional[Dict[str, Any]], exact_tgt_card: Optional[Dict[str, Any]],
) -> Dict[str, str]:
    llm = make_llm(llm_key)  # lazily created + cached; no import-time side effect
    payload = build_arbitration_payload(src_card, agent_tgt_card, exact_tgt_card)
    response = llm.invoke([SystemMessage(content=ARBITRATION_SYSTEM_PROMPT), HumanMessage(content=payload)])
    text = response.content if isinstance(response.content, str) else str(response.content)
    return parse_arbitration_output(text)


# =========================
# Merge / conflict resolution
# =========================

def is_empty_prediction(value: Any) -> bool:
    return str(value).strip().lower() in {"", "none", "nan", "null"}


def merge_one_prediction(
    src_iri: str, agent_tgt: str, agent_rel: str, exact_result: Dict[str, Any],
    src_cards: Dict[str, Dict[str, Any]], tgt_cards: Dict[str, Dict[str, Any]],
    arbitration_llm_key: str,
) -> Dict[str, Any]:
    exact_matched = bool(exact_result["exact_matched"])
    exact_tgt = str(exact_result["exact_tgt"]).strip()
    exact_rel = str(exact_result["exact_relation"]).strip()

    final_tgt, final_rel = agent_tgt, agent_rel
    merge_action = "KEEP_AGENT_NO_EXACT"
    llm_reason = llm_choice = llm_raw_text = ""

    if not exact_matched:
        merge_action = "KEEP_AGENT_NO_EXACT"

    elif is_empty_prediction(agent_tgt) or is_empty_prediction(agent_rel):
        final_tgt, final_rel = exact_tgt, "equivalence"
        merge_action = "USE_EXACT_WHEN_AGENT_EMPTY"

    elif agent_rel == "subsumption" and exact_rel == "equivalence":
        final_tgt, final_rel = exact_tgt, "equivalence"
        merge_action = "OVERRIDE_SUBSUMPTION_WITH_EXACT_EQUIVALENCE"

    elif agent_rel == "equivalence" and exact_rel == "equivalence" and agent_tgt == exact_tgt:
        final_tgt, final_rel = agent_tgt, "equivalence"
        merge_action = "KEEP_AGREED_EQUIVALENCE"

    elif agent_rel == "equivalence" and exact_rel == "equivalence" and agent_tgt != exact_tgt:
        arb = arbitrate_with_llm(
            arbitration_llm_key,
            src_cards.get(src_iri), tgt_cards.get(agent_tgt), tgt_cards.get(exact_tgt),
        )
        llm_reason, llm_choice, llm_raw_text = arb["llm_reason"], arb["llm_choice"], arb["llm_raw_text"]
        final_tgt = exact_tgt if llm_choice == "B" else agent_tgt
        final_rel = "equivalence"
        merge_action = "LLM_ARBITRATION_EQUIVALENCE_CONFLICT"

    else:
        merge_action = "KEEP_AGENT_OTHER_CASE"

    return {
        "final_iri": final_tgt, "final_relation": final_rel, "merge_action": merge_action,
        "llm_reason": llm_reason, "llm_choice": llm_choice, "llm_raw_text": llm_raw_text,
    }


# =========================
# Stage entry point
# =========================

def run_stage3(config: PipelineConfig) -> Dict[str, Any]:
    project, cfg = config.project, config.stage3
    manifest = read_manifest(project.output_root)
    s1, s2 = manifest["stage1"], manifest.get("stage2")

    if s2 is None:
        raise RuntimeError("Stage 2 has not been run yet (manifest has no 'stage2' entry).")

    output_dir = Path(project.output_root) / "lexical_conflict"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage3] arbitration model: {cfg.arbitration_llm_key} ({get_llm_config(cfg.arbitration_llm_key).model})")

    predictions_df = read_table(s2["predictions_tsv"])
    candidates_df = read_table(s1["candidates_table"])
    src_cards = build_card_map(load_json(s1["src_cards_file"]))
    tgt_cards = build_card_map(load_json(s1["tgt_cards_file"]))
    candidates_by_src = build_candidates_by_src(candidates_df, top_k=cfg.top_k_exact)

    merged_rows, conflict_rows = [], []

    for _, row in tqdm(predictions_df.iterrows(), total=len(predictions_df), desc="Stage 3 (lexical + conflict resolution)"):
        src_iri = str(row["src_iri"]).strip()
        agent_tgt = str(row.get("pred_iri", "")).strip()
        agent_rel = str(row.get("pred_relation", "")).strip()

        exact_result = run_exact_match_for_one_src(
            src_iri=src_iri, candidates=candidates_by_src.get(src_iri, []), src_cards=src_cards,
        )
        merge_result = merge_one_prediction(
            src_iri=src_iri, agent_tgt=agent_tgt, agent_rel=agent_rel, exact_result=exact_result,
            src_cards=src_cards, tgt_cards=tgt_cards, arbitration_llm_key=cfg.arbitration_llm_key,
        )

        merged = row.to_dict()
        merged.update({
            "agent_pred_iri": agent_tgt, "agent_pred_relation": agent_rel,
            "source_label": get_card_label(src_cards.get(src_iri)),
            "agent_label": get_card_label(tgt_cards.get(agent_tgt)),
            "exact_label": exact_result["exact_label"],
            **exact_result, **merge_result,
        })
        merged_rows.append(merged)

        if merge_result["merge_action"] == "LLM_ARBITRATION_EQUIVALENCE_CONFLICT":
            conflict_rows.append({
                "src_iri": src_iri,
                "source_terms": get_card_terms_text(src_cards.get(src_iri)),
                "agent_tgt": agent_tgt, "agent_terms": get_card_terms_text(tgt_cards.get(agent_tgt)),
                "exact_tgt": exact_result["exact_tgt"], "exact_terms": get_card_terms_text(tgt_cards.get(exact_result["exact_tgt"])),
                "llm_reason": merge_result["llm_reason"], "llm_choice": merge_result["llm_choice"],
                "llm_raw_text": merge_result["llm_raw_text"],
            })

    merged_df = pd.DataFrame(merged_rows)
    conflict_df = pd.DataFrame(conflict_rows)

    final_predictions_path = output_dir / "final_predictions.tsv"
    conflict_cases_path = output_dir / "llm_arbitration_cases.tsv"
    action_counts_path = output_dir / "merge_action_counts.tsv"

    write_table(merged_df, str(final_predictions_path))
    write_table(conflict_df, str(conflict_cases_path))

    action_counts_df = merged_df["merge_action"].value_counts().rename_axis("merge_action").reset_index(name="count")
    write_table(action_counts_df, str(action_counts_path))

    print(action_counts_df.to_string(index=False))
    print(f"[stage3] Saved final predictions: {final_predictions_path}")

    stage3_manifest = {
        "top_k_exact": cfg.top_k_exact,
        "arbitration_llm_key": cfg.arbitration_llm_key,
        "final_predictions_tsv": str(final_predictions_path),
        "llm_arbitration_cases_tsv": str(conflict_cases_path),
        "merge_action_counts_tsv": str(action_counts_path),
    }
    update_manifest(project.output_root, {"stage3": stage3_manifest})
    return stage3_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: lexical matching + conflict resolution.")
    parser.add_argument("--config", type=str, required=True, help="Path to unified pipeline YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_pipeline_config(args.config)
    run_stage3(config)


if __name__ == "__main__":
    main()
