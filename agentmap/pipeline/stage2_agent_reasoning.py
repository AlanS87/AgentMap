"""
Stage 2 — Agent-Based Reasoning (AgentES / AgentEV / AgentSD).

IMPORTANT: this stage never sees gold labels. It reads only the
candidate pool produced by Stage 1 (`manifest["stage1"]["candidates_table"]`)
and produces raw predictions (`pred_iri`, `pred_relation`, plus the full
per-agent decision trace for transparency/debugging). Scoring against
gold happens later, in `evaluation/evaluate.py`.

(This used to be `full_pipeline.py::evaluate_one_case` /
`run_evaluation`, which mixed prediction and gold-comparison in the
same function for convenience during development. That mixing has
been removed here — see `evaluation/evaluate.py` for the scoring
logic that used to live inline.)

Usage:
    python -m pipeline.stage2_agent_reasoning --config configs/pipeline.example.yaml
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from agents.agent_es import Source as ESSource, Candidate as ESCandidate, run as run_agent_es
from agents.agent_ev import Source as EVSource, Candidate as EVCandidate, run as run_agent_ev
from agents.agent_sd_iterative import Source as SDSource, Candidate as SDCandidate, run as run_agent_sd
from agents.agent_sd_fallback import Source as SDFallbackSource, Candidate as SDFallbackCandidate, run as run_agent_sd_fallback

from pipeline.config import PipelineConfig, Stage2Config, build_pipeline_config, load_json, save_json, read_manifest, update_manifest


# =========================
# IO helpers
# =========================

def load_npy(path: str) -> np.ndarray:
    return np.load(path)


def append_jsonl(record: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Read back a JSONL file written by append_jsonl, tolerating a
    truncated/partially-written last line (e.g. the process was killed
    by SLURM walltime mid-write) by skipping any line that doesn't
    parse instead of raising.
    """
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def save_tsv(df: pd.DataFrame, path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, sep="\t", index=False)


def setup_logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("stage2_agent_reasoning")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(fmt="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def parse_list_cell(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, str):
            return [parsed]
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, str):
            return [parsed]
    except Exception:
        pass
    return [text]


def load_index_json(path: str) -> Dict[str, int]:
    obj = load_json(path)
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
        return {str(item["concept_iri"]): int(item["row_id"]) for item in obj}
    raise ValueError(f"Unsupported index format: {path}")


def get_embedding(iri: str, embeddings: np.ndarray, index_map: Dict[str, int]) -> Optional[np.ndarray]:
    row_id = index_map.get(iri)
    if row_id is None or row_id < 0 or row_id >= len(embeddings):
        return None
    return embeddings[row_id]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else -1.0


def choose_most_similar_iri_by_embedding(
    src_iri: str, candidate_iris: List[str],
    src_embeddings: np.ndarray, src_index_map: Dict[str, int],
    tgt_embeddings: np.ndarray, tgt_index_map: Dict[str, int],
) -> Optional[str]:
    if not candidate_iris:
        return None
    if len(candidate_iris) == 1:
        return candidate_iris[0]

    src_vec = get_embedding(src_iri, src_embeddings, src_index_map)
    if src_vec is None:
        return candidate_iris[0]

    best_iri, best_score = None, -2.0
    for iri in candidate_iris:
        tgt_vec = get_embedding(iri, tgt_embeddings, tgt_index_map)
        if tgt_vec is None:
            continue
        score = cosine_sim(src_vec, tgt_vec)
        if score > best_score:
            best_score, best_iri = score, iri
    return best_iri if best_iri is not None else candidate_iris[0]


VALID_TEXT_MODES = {"label_only", "label_synonyms"}


def apply_text_mode(fields: Dict[str, Any], text_mode: str) -> Dict[str, Any]:
    if text_mode not in VALID_TEXT_MODES:
        raise ValueError(f"Unsupported text_mode: {text_mode}. Choose from {sorted(VALID_TEXT_MODES)}")
    if text_mode == "label_only":
        return {"label": fields["label"], "synonyms": [], "definition": fields.get("definition", "")}
    return {"label": fields["label"], "synonyms": fields["synonyms"], "definition": fields.get("definition", "")}


def get_card_fields(cards: Dict[str, Dict[str, Any]], iri: str) -> Dict[str, Any]:
    item = cards.get(iri, {})
    return {
        "label": item.get("label", iri),
        "synonyms": item.get("synonyms", []) or [],
        "definition": item.get("definition", "") or "",
    }


def get_parents(taxonomy: Dict[str, Dict[str, List[str]]], iri: str) -> List[str]:
    return list(taxonomy.get(iri, {}).get("parents", []) or [])


def get_children(taxonomy: Dict[str, Dict[str, List[str]]], iri: str) -> List[str]:
    return list(taxonomy.get(iri, {}).get("children", []) or [])


def index_candidate_iris_by_src(candidates_df: pd.DataFrame, top_k: Optional[int]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for _, row in candidates_df.iterrows():
        src = str(row["src"]).strip()
        cand_list = parse_list_cell(row["candidates"])
        selected = cand_list[:top_k] if top_k is not None else cand_list
        out[src] = [item.get("iri", "") for item in selected if item.get("iri", "")]
    return out


# =========================
# Equivalence pipeline (AgentES + AgentEV) — prediction only, no gold
# =========================

def build_local_neighbourhood(
    src_iri: str, selected_iri: str, taxonomy: Dict[str, Dict[str, List[str]]],
    src_embeddings: np.ndarray, src_index_map: Dict[str, int],
    tgt_embeddings: np.ndarray, tgt_index_map: Dict[str, int],
) -> List[str]:
    chosen_parent = choose_most_similar_iri_by_embedding(
        src_iri, get_parents(taxonomy, selected_iri), src_embeddings, src_index_map, tgt_embeddings, tgt_index_map
    )
    chosen_child = choose_most_similar_iri_by_embedding(
        src_iri, get_children(taxonomy, selected_iri), src_embeddings, src_index_map, tgt_embeddings, tgt_index_map
    )
    local_iris = [selected_iri]
    if chosen_parent and chosen_parent not in local_iris:
        local_iris.append(chosen_parent)
    if chosen_child and chosen_child not in local_iris:
        local_iris.append(chosen_child)
    return local_iris


def run_equivalence_pipeline(
    src_iri: str, initial_candidate_iris: List[str],
    src_cards: Dict[str, Dict[str, Any]], tgt_cards: Dict[str, Dict[str, Any]],
    taxonomy: Dict[str, Dict[str, List[str]]],
    src_embeddings: np.ndarray, src_index_map: Dict[str, int],
    tgt_embeddings: np.ndarray, tgt_index_map: Dict[str, int],
    text_mode: str, es_llm_key: str, ev_llm_key: str, agent_max_retries: int,
) -> Dict[str, Any]:

    def to_agent_source(cls, iri, cards):
        f = apply_text_mode(get_card_fields(cards, iri), text_mode)
        return cls(label=f["label"], synonyms=f["synonyms"])

    def to_agent_candidates(cls, iris, cards):
        cands, id_to_iri = [], {}
        for idx, iri in enumerate(iris, start=1):
            cid = f"c{idx}"
            f = apply_text_mode(get_card_fields(cards, iri), text_mode)
            cands.append(cls(candidate_id=cid, label=f["label"], synonyms=f["synonyms"]))
            id_to_iri[cid] = iri
        return cands, id_to_iri

    finder_source = to_agent_source(ESSource, src_iri, src_cards)
    finder_candidates, finder_id_to_iri = to_agent_candidates(ESCandidate, initial_candidate_iris, tgt_cards)

    finder_result = run_agent_es(finder_source, finder_candidates, llm_key=es_llm_key, max_retries=agent_max_retries)
    finder_selected_iri = finder_id_to_iri.get(finder_result.selected)

    granularity_used = False
    gran_selected_iri = None
    local_iris: List[str] = []
    gran_result = None

    if finder_result.decision == "EQUIVALENCE_FOUND" and finder_selected_iri is not None:
        granularity_used = True
        local_iris = build_local_neighbourhood(
            src_iri, finder_selected_iri, taxonomy,
            src_embeddings, src_index_map, tgt_embeddings, tgt_index_map,
        )
        gran_source = to_agent_source(EVSource, src_iri, src_cards)
        gran_candidates, gran_id_to_iri = to_agent_candidates(EVCandidate, local_iris, tgt_cards)
        gran_result = run_agent_ev(gran_source, gran_candidates, llm_key=ev_llm_key, max_retries=agent_max_retries)
        gran_selected_iri = gran_id_to_iri.get(gran_result.selected)

    pred_iri = gran_selected_iri if granularity_used else finder_selected_iri
    pred_relation = "equivalence" if pred_iri is not None else None

    return {
        "eq_stage_found": pred_iri is not None,
        "eq_stage_selected_iri": pred_iri,
        "eq_stage_relation": pred_relation,

        "eq_finder_decision": finder_result.decision,
        "eq_finder_selected_iri": finder_selected_iri,
        "eq_finder_parse_status": finder_result.parse_status,
        "eq_finder_thought": finder_result.thought,
        "eq_finder_raw": finder_result.raw,

        "eq_granularity_used": granularity_used,
        "eq_granularity_selected_iri": gran_selected_iri,
        "eq_local_iris": local_iris,
        "eq_gran_parse_status": gran_result.parse_status if gran_result else "",
        "eq_gran_thought": gran_result.thought if gran_result else "",
        "eq_gran_raw": gran_result.raw if gran_result else "",
    }


# =========================
# Subsumption pipeline (AgentSD) — prediction only, no gold
# =========================

def collect_sub_fallback_iris(rounds: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for r in rounds:
        for iri in r.get("candidate_iris", []) or []:
            if iri and iri not in seen:
                seen.add(iri)
                out.append(iri)
    return out


def expand_parent_pool(current_iris: List[str], taxonomy: Dict[str, Dict[str, List[str]]], visited_iris: Set[str]) -> List[str]:
    next_pool: List[str] = []
    seen_this_round: Set[str] = set()
    for iri in current_iris:
        for parent_iri in get_parents(taxonomy, iri):
            if parent_iri not in visited_iris and parent_iri not in seen_this_round:
                seen_this_round.add(parent_iri)
                next_pool.append(parent_iri)
    return next_pool


def run_subsumption_pipeline(
    src_iri: str, initial_candidate_iris: List[str],
    taxonomy: Dict[str, Dict[str, List[str]]],
    src_cards: Dict[str, Dict[str, Any]], tgt_cards: Dict[str, Dict[str, Any]],
    max_calls: int, text_mode: str, sd_llm_key: str, agent_max_retries: int,
) -> Dict[str, Any]:

    def to_source(cls, iri, cards):
        raw = get_card_fields(cards, iri)
        f = apply_text_mode(raw, text_mode)
        return cls(label=f["label"], synonyms=f["synonyms"], definition=raw["definition"])

    def to_candidates(cls, iris, cards):
        cands, id_to_iri = [], {}
        for idx, iri in enumerate(iris, start=1):
            cid = f"c{idx}"
            raw = get_card_fields(cards, iri)
            f = apply_text_mode(raw, text_mode)
            cands.append(cls(candidate_id=cid, label=f["label"], synonyms=f["synonyms"], definition=raw["definition"]))
            id_to_iri[cid] = iri
        return cands, id_to_iri

    source = to_source(SDSource, src_iri, src_cards)

    current_iris = list(initial_candidate_iris)
    visited_iris: Set[str] = set(current_iris)
    rounds: List[Dict[str, Any]] = []
    found = False
    found_round = None
    final_selected_iri = None
    last_decision = last_selected_iri = last_selected_raw = last_parse_status = None
    stop_reason = None

    for call_idx in range(1, max_calls + 1):
        candidates, id_to_iri = to_candidates(SDCandidate, current_iris, tgt_cards)

        if not candidates:
            rounds.append({"round_index": call_idx, "candidate_count": 0, "candidate_iris": [],
                            "decision": "EMPTY_POOL", "selected": "NONE", "selected_iri": None,
                            "thought": "", "raw_output": "", "parse_status": ""})
            stop_reason = "empty_pool"
            break

        result = run_agent_sd(source, candidates, llm_key=sd_llm_key, max_retries=agent_max_retries)
        selected_iri = id_to_iri.get(result.selected) if isinstance(result.selected, str) else None

        rounds.append({
            "round_index": call_idx, "candidate_count": len(candidates), "candidate_iris": current_iris,
            "decision": result.decision, "selected": result.selected, "selected_iri": selected_iri,
            "thought": result.thought, "raw_output": result.raw, "parse_status": result.parse_status,
        })
        last_decision, last_selected_iri = result.decision, selected_iri
        last_selected_raw, last_parse_status = result.selected, result.parse_status

        if result.decision == "DIRECT_SUBSUMPTION" and selected_iri is not None:
            found, found_round, final_selected_iri = True, call_idx, selected_iri
            stop_reason = "direct_subsumption_selected"
            break

        if result.decision != "NOT_FOUND":
            stop_reason = "unparsed_or_unexpected_decision"
            break

        next_iris = expand_parent_pool(current_iris, taxonomy, visited_iris)
        if not next_iris:
            stop_reason = "not_found_no_more_parents"
            break
        visited_iris.update(next_iris)
        current_iris = next_iris

    fallback_used = False
    fallback_selected_iri = fallback_selected_raw = None
    fallback_raw = fallback_parse_status = fallback_thought = ""

    if not found:
        fallback_iris = collect_sub_fallback_iris(rounds)
        if fallback_iris:
            fb_source = to_source(SDFallbackSource, src_iri, src_cards)
            fb_candidates, fb_id_to_iri = to_candidates(SDFallbackCandidate, fallback_iris, tgt_cards)
            fb_result = run_agent_sd_fallback(fb_source, fb_candidates, llm_key=sd_llm_key, max_retries=agent_max_retries)

            fallback_selected_iri = fb_id_to_iri.get(fb_result.selected) if isinstance(fb_result.selected, str) else None
            fallback_raw, fallback_parse_status = fb_result.raw, fb_result.parse_status
            fallback_thought = getattr(fb_result, "thought", "")

            if fallback_selected_iri is not None:
                fallback_used = True
                fallback_selected_raw = fb_result.selected
                found, found_round, final_selected_iri = True, "fallback", fallback_selected_iri
                stop_reason = "fallback_best_subsumer"
                last_decision, last_selected_iri = "DIRECT_SUBSUMPTION", fallback_selected_iri
                last_selected_raw, last_parse_status = fb_result.selected, fb_result.parse_status

                rounds.append({
                    "round_index": "fallback", "candidate_count": len(fb_candidates), "candidate_iris": fallback_iris,
                    "decision": "FALLBACK_DIRECT_SUBSUMPTION", "selected": fb_result.selected,
                    "selected_iri": fallback_selected_iri, "thought": fallback_thought,
                    "raw_output": fb_result.raw, "parse_status": fb_result.parse_status,
                })

    return {
        "sub_stage_found": found,
        "sub_stage_selected_iri": final_selected_iri,
        "sub_stage_relation": "subsumption" if found else None,
        "sub_last_decision": last_decision,
        "sub_last_selected_iri": last_selected_iri,
        "sub_last_selected_raw": last_selected_raw,
        "sub_last_parse_status": last_parse_status,
        "sub_stop_reason": stop_reason,
        "sub_found_round": found_round,
        "sub_rounds": rounds,
        "sub_fallback_used": fallback_used,
        "sub_fallback_selected_iri": fallback_selected_iri,
        "sub_fallback_selected_raw": fallback_selected_raw,
        "sub_fallback_thought": fallback_thought,
        "sub_fallback_raw": fallback_raw,
        "sub_fallback_parse_status": fallback_parse_status,
    }


# =========================
# Per-case prediction (equivalence-first strategy, no gold anywhere)
# =========================

def predict_one_case(
    src_iri: str, initial_candidate_iris: List[str],
    taxonomy: Dict[str, Dict[str, List[str]]],
    src_cards: Dict[str, Dict[str, Any]], tgt_cards: Dict[str, Dict[str, Any]],
    src_embeddings: np.ndarray, src_index_map: Dict[str, int],
    tgt_embeddings: np.ndarray, tgt_index_map: Dict[str, int],
    sub_max_calls: int, text_mode: str,
    es_llm_key: str, ev_llm_key: str, sd_llm_key: str,
    agent_max_retries: int,
    enable_subsumption: bool = True,
) -> Dict[str, Any]:
    eq_result = run_equivalence_pipeline(
        src_iri=src_iri, initial_candidate_iris=initial_candidate_iris,
        src_cards=src_cards, tgt_cards=tgt_cards, taxonomy=taxonomy,
        src_embeddings=src_embeddings, src_index_map=src_index_map,
        tgt_embeddings=tgt_embeddings, tgt_index_map=tgt_index_map,
        text_mode=text_mode, es_llm_key=es_llm_key,
        ev_llm_key=ev_llm_key, agent_max_retries=agent_max_retries,
    )

    empty_sub_result = {
        "sub_stage_found": False, "sub_stage_selected_iri": None, "sub_stage_relation": None,
        "sub_last_decision": None, "sub_last_selected_iri": None, "sub_last_selected_raw": None,
        "sub_last_parse_status": None, "sub_stop_reason": None,
        "sub_found_round": None, "sub_rounds": [], "sub_fallback_used": False,
        "sub_fallback_selected_iri": None, "sub_fallback_selected_raw": None,
        "sub_fallback_thought": "", "sub_fallback_raw": "", "sub_fallback_parse_status": "",
    }

    if eq_result["eq_stage_found"]:
        pred_iri = eq_result["eq_stage_selected_iri"]
        pred_relation = "equivalence"
        sub_result = {**empty_sub_result, "sub_stop_reason": "eq_stage_blocked"}
    elif not enable_subsumption:
        # Traditional equivalence-only OM tasks (project.exhaustive_src +
        # stage2.enable_subsumption: false): AgentSD never runs — a
        # source concept AgentES/AgentEV didn't resolve is simply
        # unmatched, not searched for a broader subsumer.
        pred_iri = None
        pred_relation = None
        sub_result = {**empty_sub_result, "sub_stop_reason": "subsumption_disabled"}
    else:
        sub_result = run_subsumption_pipeline(
            src_iri=src_iri, initial_candidate_iris=initial_candidate_iris, taxonomy=taxonomy,
            src_cards=src_cards, tgt_cards=tgt_cards, max_calls=sub_max_calls,
            text_mode=text_mode, sd_llm_key=sd_llm_key, agent_max_retries=agent_max_retries,
        )
        pred_iri = sub_result["sub_stage_selected_iri"]
        pred_relation = "subsumption" if sub_result["sub_stage_found"] else None

    return {
        "src_iri": src_iri,
        "initial_candidate_iris": initial_candidate_iris,
        "pred_iri": pred_iri,
        "pred_relation": pred_relation,
        **eq_result,
        **sub_result,
    }


# =========================
# Stage entry point
# =========================

def run_stage2(config: PipelineConfig) -> Dict[str, Any]:
    project, cfg = config.project, config.stage2
    manifest = read_manifest(project.output_root)
    s1 = manifest["stage1"]

    output_dir = Path(project.output_root) / "agent_reasoning"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir)
    start_time = time.time()

    logger.info(
        f"Start Stage 2 | top_k_agent={cfg.top_k_agent} | sub_max_calls={cfg.sub_max_calls} | "
        f"text_mode={cfg.text_mode} | max_workers={cfg.max_workers} | "
        f"es_llm_key={cfg.es_llm_key} | ev_llm_key={cfg.ev_llm_key} | "
        f"sd_llm_key={cfg.sd_llm_key} | enable_subsumption={cfg.enable_subsumption} | "
        f"resume={cfg.resume}"
    )

    candidates_df = pd.read_csv(s1["candidates_table"], sep="\t")
    taxonomy = load_json(s1["tgt_taxonomy_file"])
    src_cards = load_json(s1["src_cards_file"])
    tgt_cards = load_json(s1["tgt_cards_file"])
    src_embeddings = load_npy(s1["src_vectors_file"])
    src_index_map = load_index_json(s1["src_embedding_index_file"])
    tgt_embeddings = load_npy(s1["tgt_vectors_file"])
    tgt_index_map = load_index_json(s1["tgt_embedding_index_file"])

    candidate_iris_by_src = index_candidate_iris_by_src(candidates_df, top_k=cfg.top_k_agent)
    all_src_iris = list(candidate_iris_by_src.keys())
    logger.info(f"Loaded {len(all_src_iris)} src concepts from Stage 1 candidate table.")

    results_jsonl_path = output_dir / "predictions.jsonl"
    skipped_jsonl_path = output_dir / "skipped.jsonl"

    # Resume support: a src concept already present in predictions.jsonl
    # from a previous (possibly walltime-killed) run of this same task is
    # skipped rather than recomputed. skipped.jsonl entries are NOT
    # treated as done — "empty candidate list" would just be skipped
    # again cheaply, and an exception may have been transient (e.g. a
    # momentary LLM server hiccup), so those src concepts are retried.
    already_done_src_iris: Set[str] = set()
    if cfg.resume:
        prior_predictions = load_jsonl(results_jsonl_path)
        already_done_src_iris = {r["src_iri"] for r in prior_predictions if r.get("src_iri")}
        logger.info(
            f"resume=true: found {len(already_done_src_iris)} already-completed src concepts "
            f"in existing {results_jsonl_path.name}; they will be skipped this run."
        )
    else:
        for p in (results_jsonl_path, skipped_jsonl_path):
            if p.exists():
                p.unlink()

    src_iris = [s for s in all_src_iris if s not in already_done_src_iris]
    logger.info(f"{len(src_iris)}/{len(all_src_iris)} src concepts remain to process this run.")

    def process_one(src_iri: str) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        initial_candidate_iris = candidate_iris_by_src.get(src_iri, [])
        if not initial_candidate_iris:
            return None, {"src_iri": src_iri, "reason": "Empty candidate list."}
        try:
            result = predict_one_case(
                src_iri=src_iri, initial_candidate_iris=initial_candidate_iris, taxonomy=taxonomy,
                src_cards=src_cards, tgt_cards=tgt_cards,
                src_embeddings=src_embeddings, src_index_map=src_index_map,
                tgt_embeddings=tgt_embeddings, tgt_index_map=tgt_index_map,
                sub_max_calls=cfg.sub_max_calls, text_mode=cfg.text_mode,
                es_llm_key=cfg.es_llm_key, ev_llm_key=cfg.ev_llm_key,
                sd_llm_key=cfg.sd_llm_key, agent_max_retries=cfg.agent_max_retries,
                enable_subsumption=cfg.enable_subsumption,
            )
            return result, None
        except Exception as e:
            return None, {"src_iri": src_iri, "reason": repr(e), "traceback": traceback.format_exc()}

    predictions: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as executor:
        futures = {executor.submit(process_one, s): s for s in src_iris}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Stage 2 ({cfg.max_workers} workers)"):
            result, skipped_record = future.result()
            if result is not None:
                predictions.append(result)
                append_jsonl(result, results_jsonl_path)
            if skipped_record is not None:
                skipped.append(skipped_record)
                append_jsonl(skipped_record, skipped_jsonl_path)
                logger.warning(f"Skipped | src_iri={skipped_record.get('src_iri')} | reason={skipped_record.get('reason')}")

            completed += 1
            if completed % cfg.log_every == 0:
                elapsed = time.time() - start_time
                logger.info(f"Progress | {completed}/{len(src_iris)} | avg_sec={elapsed/completed:.2f}")
            if completed % cfg.save_every == 0:
                # Re-read from disk (not just this run's in-memory `predictions`)
                # so the partial snapshot is correct under resume too.
                save_tsv(pd.DataFrame(load_jsonl(results_jsonl_path)), str(output_dir / "predictions.partial.tsv"))

    # Final predictions_df/skipped are read back from the jsonl files rather
    # than built from the in-memory `predictions`/`skipped` lists, since
    # under resume those lists only hold *this run's* newly computed rows —
    # the jsonl files hold the full history (prior runs' appended rows plus
    # this run's), which is what predictions.tsv/skipped.json should reflect.
    all_predictions = load_jsonl(results_jsonl_path)
    all_skipped = load_jsonl(skipped_jsonl_path)

    predictions_df = pd.DataFrame(all_predictions)
    predictions_tsv_path = output_dir / "predictions.tsv"
    save_tsv(predictions_df, str(predictions_tsv_path))
    save_json(all_skipped, str(output_dir / "skipped.json"))

    logger.info(
        f"Finished Stage 2 | this_run_predicted={len(predictions)} | this_run_skipped={len(skipped)} | "
        f"total_predicted={len(all_predictions)} | total_skipped={len(all_skipped)} | "
        f"elapsed_sec={time.time() - start_time:.2f}"
    )

    stage2_manifest = {
        "top_k_agent": cfg.top_k_agent,
        "sub_max_calls": cfg.sub_max_calls,
        "text_mode": cfg.text_mode,
        "es_llm_key": cfg.es_llm_key,
        "ev_llm_key": cfg.ev_llm_key,
        "sd_llm_key": cfg.sd_llm_key,
        "enable_subsumption": cfg.enable_subsumption,
        "resume": cfg.resume,
        "predictions_jsonl": str(results_jsonl_path),
        "predictions_tsv": str(predictions_tsv_path),
        "skipped_json": str(output_dir / "skipped.json"),
    }
    update_manifest(project.output_root, {"stage2": stage2_manifest})
    return stage2_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: AgentES/AgentEV/AgentSD reasoning (prediction only).")
    parser.add_argument("--config", type=str, required=True, help="Path to unified pipeline YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_pipeline_config(args.config)
    run_stage2(config)


if __name__ == "__main__":
    main()
