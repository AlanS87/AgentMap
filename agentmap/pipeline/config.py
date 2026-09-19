"""
Single entry point for loading the unified pipeline YAML config.

Design:
    - One YAML file describes every stage's hyperparameters.
    - Stage 1 writes a `manifest.json` into `project.output_root` listing
      every resource file it produced (cards, embeddings, taxonomy,
      candidate table, ...).
    - Stage 2 / Stage 3 / evaluation all read that manifest instead of
      each re-deriving (or worse, re-hardcoding) file paths. This is the
      only place path-chaining logic lives.

This intentionally keeps *no* gold-label information outside of
`project.reference_table_path`, which is only ever read by:
    - stage1  (to know which SrcEntity IRIs define the test set)
    - evaluation (to score predictions against gold)
Stage 2 and Stage 3 never see gold labels, by construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def save_json(data: Any, path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================
# Per-stage config dataclasses
# =========================

@dataclass
class ProjectConfig:
    task_name: str
    output_root: str
    # Required unless `exhaustive_src` is True — see that field's docstring.
    reference_table_path: Optional[str] = None
    src_iri_column: str = "SrcEntity"
    tgt_iri_column: str = "TgtEntity"
    relation_column: str = "relation"
    # When True, Stage 1 retrieves candidates for *every* concept in the
    # source ontology instead of only the SrcEntity column of
    # `reference_table_path` — i.e. traditional exhaustive OM matching
    # over two full ontologies, rather than scoring a pre-selected HOM
    # benchmark test set. `reference_table_path` becomes optional in
    # this mode: omit it entirely for pure inference (no evaluation),
    # or still provide one (with `relation` always "equivalence") to
    # score the exhaustive output — see
    # `evaluation/evaluate.py::compute_equivalence_alignment_metrics`,
    # which is the appropriate metric for this mode (unlike
    # `compute_basic_metrics`, it counts predictions for source concepts
    # absent from the reference table as false positives instead of
    # silently skipping them).
    exhaustive_src: bool = False

    @property
    def manifest_path(self) -> str:
        return str(Path(self.output_root) / "manifest.json")


@dataclass
class Stage1Config:
    src_ontology_name: str
    tgt_ontology_name: str
    src_owl_path: str
    tgt_owl_path: str
    jvm_memory: str = "8g"
    rebuild_cards: bool = False

    src_embedding_fields: List[str] = field(default_factory=lambda: ["label"])
    tgt_embedding_fields: List[str] = field(default_factory=lambda: ["label"])
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64
    normalize_embeddings: bool = True
    embedding_device: str = "cpu"
    rebuild_embedding_index: bool = True
    rebuild_embeddings: bool = False

    rebuild_taxonomy: bool = False

    # Size of the large candidate pool (C+) retrieved per source concept.
    # Stage 2 and Stage 3 each take a smaller top-k slice out of this same
    # pool (top_k_agent / top_k_exact below), so retrieval only runs once.
    retrieval_pool_size: int = 30
    retrieval_method: str = "hnsw"
    retrieval_use_gpu: bool = False
    retrieval_nlist: int = 50
    retrieval_nprobe: int = 50
    retrieval_hnsw_M: int = 32
    retrieval_hnsw_ef_construction: int = 200
    retrieval_hnsw_ef_search: int = 50


@dataclass
class Stage2Config:
    enabled: bool = True
    top_k_agent: int = 5  # size of C0, sliced from stage1's retrieval_pool_size
    sub_max_calls: int = 3
    text_mode: str = "label_synonyms"  # "label_only" | "label_synonyms"
    es_llm_key: str = "qwen_32b_vllm"
    ev_llm_key: str = "qwen_32b_vllm"
    sd_llm_key: str = "qwen_32b_vllm"
    agent_max_retries: int = 1
    max_workers: int = 8
    log_every: int = 20
    save_every: int = 50
    # When False, AgentSD never runs: a source concept AgentES/AgentEV
    # doesn't resolve is recorded as unmatched rather than falling
    # through to subsumption search. Set this to False for traditional
    # equivalence-only OM tasks (typically paired with
    # `project.exhaustive_src: true`).
    enable_subsumption: bool = True
    # When True, a Stage 2 run first reads any existing
    # `predictions.jsonl` in this task's output dir and skips src
    # concepts already present in it, appending newly computed
    # predictions instead of wiping and starting over. Meant for
    # exhaustive_src-scale runs (tens of thousands of source concepts,
    # many hours of LLM calls) that may not finish within one SLURM
    # walltime allocation: resubmitting the same job with `resume: true`
    # continues from wherever the previous run left off instead of
    # redoing every already-completed concept. Defaults to False so
    # existing behaviour (always start clean) is unchanged.
    resume: bool = False


@dataclass
class Stage3Config:
    enabled: bool = True
    top_k_exact: int = 20  # size of C+, sliced from stage1's retrieval_pool_size
    arbitration_llm_key: str = "qwen_32b_vllm"


@dataclass
class EvaluationConfig:
    enabled: bool = True
    score_agent_reasoning: bool = True
    score_final: bool = True


@dataclass
class PipelineConfig:
    project: ProjectConfig
    stage1: Stage1Config
    stage2: Stage2Config
    stage3: Stage3Config
    evaluation: EvaluationConfig


def _dataclass_from_dict(cls, raw: Dict[str, Any]):
    valid_fields = {f for f in cls.__dataclass_fields__}
    unknown = set(raw.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def build_pipeline_config(config_path: str) -> PipelineConfig:
    raw = load_yaml(config_path)

    for required in ["project", "stage1_candidates"]:
        if required not in raw:
            raise ValueError(f"Missing required config section: {required}")

    project = _dataclass_from_dict(ProjectConfig, raw["project"])
    stage1 = _dataclass_from_dict(Stage1Config, raw["stage1_candidates"])
    stage2 = _dataclass_from_dict(Stage2Config, raw.get("stage2_agent_reasoning", {}) or {})
    stage3 = _dataclass_from_dict(Stage3Config, raw.get("stage3_lexical_conflict", {}) or {})
    evaluation = _dataclass_from_dict(EvaluationConfig, raw.get("evaluation", {}) or {})

    if not project.exhaustive_src and not project.reference_table_path:
        raise ValueError(
            "project.reference_table_path is required unless project.exhaustive_src is true."
        )

    if stage2.top_k_agent > stage1.retrieval_pool_size:
        raise ValueError(
            f"stage2.top_k_agent ({stage2.top_k_agent}) cannot exceed "
            f"stage1.retrieval_pool_size ({stage1.retrieval_pool_size})."
        )
    if stage3.top_k_exact > stage1.retrieval_pool_size:
        raise ValueError(
            f"stage3.top_k_exact ({stage3.top_k_exact}) cannot exceed "
            f"stage1.retrieval_pool_size ({stage1.retrieval_pool_size})."
        )

    return PipelineConfig(
        project=project, stage1=stage1, stage2=stage2, stage3=stage3, evaluation=evaluation
    )


# =========================
# Manifest helpers
# =========================

def read_manifest(output_root: str) -> Dict[str, Any]:
    manifest_path = Path(output_root) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest.json found under {output_root}. "
            "Run Stage 1 (pipeline/stage1_prepare_candidates.py) first."
        )
    return load_json(str(manifest_path))


def update_manifest(output_root: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = Path(output_root) / "manifest.json"
    manifest = load_json(str(manifest_path)) if manifest_path.exists() else {}
    manifest.update(updates)
    save_json(manifest, str(manifest_path))
    return manifest
