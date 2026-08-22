"""
Unified config for the benchmark construction pipeline (HOM benchmark
construction, as described in the paper's "Benchmark Construction"
appendix).

This is a fixed 5-step sequential pipeline (unlike the AgentMap
pipeline's independently re-runnable stages), so one YAML file lists
every step's parameters and `run_benchmark_construction.py` always
runs them in order:

    1. clean_equivalence_reference  — A_eq_ref: clean 1-to-1 equivalence pairs
    2. identify_subsumption_deletions — which equivalence targets to delete
       for the OAEI-provided subsumption source concepts
    3. split_overlap                — partition S_overlap into disjoint
       S_eq_overlap / S_sub_overlap
    4. prune_ontology                — remove deleted targets from the
       ontology; ground-truth subsumption target = parent(deleted target)
    5. combine_test_table            — Ttest = Teq ∪ Tsub, the table
       AgentMap's `project.reference_table_path` points at

Each step function also works standalone (called directly with its own
arguments) — the config/orchestrator here is just a convenience layer
for running the whole chain from one file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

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


@dataclass
class Step1CleanEquivalenceConfig:
    """A_eq_ref: raw equivalence reference table -> clean 1-to-1 pairs."""
    raw_equivalence_path: str
    src_col: str = "SrcEntity"
    tgt_col: str = "TgtEntity"
    one_to_one_output: str = ""
    non_one_to_one_output: str = ""


@dataclass
class Step2IdentifyDeletionsConfig:
    """
    Which equivalence targets need to be removed from the ontology so a
    subsumption-only test case isn't trivially solvable by finding the
    (still-present) equivalent concept.

    `subsumption_source_tables` are the OAEI-provided files that define
    which source concepts were originally intended for subsumption
    evaluation (e.g. a subsumption test/train candidate split) — this
    step only reads their SrcEntity column, nothing else.
    `full_equivalence_path` is the *unfiltered* equivalence reference
    (before the 1-to-1 cleaning in step 1), since a source concept can
    have an equivalence target worth deleting even if that mapping
    isn't 1-to-1.
    """
    subsumption_source_tables: List[str]
    full_equivalence_path: str
    subsumption_source_col: str = "SrcEntity"
    equivalence_src_col: str = "SrcEntity"
    equivalence_tgt_col: str = "TgtEntity"
    output_path: str = ""


@dataclass
class Step3SplitOverlapConfig:
    """Partition S_overlap = S_eq ∩ S_sub into disjoint halves."""
    sub_candidates_path: str = ""   # output of step 2
    eq_candidates_path: str = ""    # one_to_one_output of step 1
    sub_candidates_col: str = "src concept"
    eq_candidates_col: str = "SrcEntity"
    sub_output_path: str = ""
    eq_output_path: str = ""
    overlap_pick_strategy: Literal["first", "random"] = "first"
    odd_overlap_to: Literal["A", "B"] = "A"
    random_state: int = 42


@dataclass
class Step4PruneOntologyConfig:
    """
    Remove deleted target concepts from the ontology; for each, the
    ground-truth subsumption target is its asserted parent(s) in the
    *original* (pre-pruning) ontology.
    """
    input_owl_path: str = ""
    deletion_table_path: str = ""  # sub_output_path of step 3
    output_owl_path: str = ""
    output_reference_table_path: str = ""
    src_col: str = "src concept"
    deleted_tgt_col: str = "deleted tgt concept"
    jvm_memory: str = "8g"


@dataclass
class Step5CombineConfig:
    """Ttest = Teq ∪ Tsub, in AgentMap's SrcEntity/TgtEntity/relation format."""
    eq_table_path: str = ""    # eq_output_path of step 3
    sub_reference_path: str = ""  # output_reference_table_path of step 4
    output_path: str = ""
    n_eqv: Optional[int] = None
    n_sub: Optional[int] = None
    sample_strategy: Literal["first", "random"] = "first"
    random_state: int = 42


@dataclass
class BenchmarkConfig:
    task_name: str
    output_root: str
    step1_clean_equivalence: Step1CleanEquivalenceConfig
    step2_identify_deletions: Step2IdentifyDeletionsConfig
    step3_split_overlap: Step3SplitOverlapConfig = field(default_factory=Step3SplitOverlapConfig)
    step4_prune_ontology: Step4PruneOntologyConfig = field(default_factory=Step4PruneOntologyConfig)
    step5_combine: Step5CombineConfig = field(default_factory=Step5CombineConfig)

    @property
    def manifest_path(self) -> str:
        return str(Path(self.output_root) / "benchmark_manifest.json")


def _dataclass_from_dict(cls, raw: Dict[str, Any]):
    valid_fields = set(cls.__dataclass_fields__)
    unknown = set(raw.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def _default_path(output_root: str, filename: str) -> str:
    return str(Path(output_root) / filename)


def build_benchmark_config(config_path: str) -> BenchmarkConfig:
    raw = load_yaml(config_path)

    for required in ["task_name", "output_root", "step1_clean_equivalence", "step2_identify_deletions"]:
        if required not in raw:
            raise ValueError(f"Missing required config section: {required}")

    task_name = raw["task_name"]
    output_root = raw["output_root"]

    step1 = _dataclass_from_dict(Step1CleanEquivalenceConfig, raw["step1_clean_equivalence"])
    step2 = _dataclass_from_dict(Step2IdentifyDeletionsConfig, raw["step2_identify_deletions"])
    step3 = _dataclass_from_dict(Step3SplitOverlapConfig, raw.get("step3_split_overlap", {}) or {})
    step4 = _dataclass_from_dict(Step4PruneOntologyConfig, raw.get("step4_prune_ontology", {}) or {})
    step5 = _dataclass_from_dict(Step5CombineConfig, raw.get("step5_combine", {}) or {})

    # Fill in default output paths / chain paths between steps, so the
    # YAML only needs to specify what's actually unique to this task
    # (raw input file locations) — everything downstream is derived.
    if not step1.one_to_one_output:
        step1.one_to_one_output = _default_path(output_root, f"{task_name}_eqv_reference_one_to_one.csv")
    if not step1.non_one_to_one_output:
        step1.non_one_to_one_output = _default_path(output_root, f"{task_name}_eqv_reference_non_one_to_one.csv")

    if not step2.output_path:
        step2.output_path = _default_path(output_root, f"{task_name}_src_with_deleted_eq_tgts.csv")

    if not step3.sub_candidates_path:
        step3.sub_candidates_path = step2.output_path
    if not step3.eq_candidates_path:
        step3.eq_candidates_path = step1.one_to_one_output
    if not step3.sub_output_path:
        step3.sub_output_path = _default_path(output_root, f"{task_name}_sub_table.csv")
    if not step3.eq_output_path:
        step3.eq_output_path = _default_path(output_root, f"{task_name}_eqv_table.csv")

    if not step4.deletion_table_path:
        step4.deletion_table_path = step3.sub_output_path
    if not step4.output_owl_path:
        step4.output_owl_path = _default_path(output_root, f"{task_name}_pruned_ontology.owl")
    if not step4.output_reference_table_path:
        step4.output_reference_table_path = _default_path(output_root, f"{task_name}_subsumption_reference.csv")

    if not step5.eq_table_path:
        step5.eq_table_path = step3.eq_output_path
    if not step5.sub_reference_path:
        step5.sub_reference_path = step4.output_reference_table_path
    if not step5.output_path:
        step5.output_path = _default_path(output_root, f"{task_name}_eqv_sub_table_all.csv")

    return BenchmarkConfig(
        task_name=task_name,
        output_root=output_root,
        step1_clean_equivalence=step1,
        step2_identify_deletions=step2,
        step3_split_overlap=step3,
        step4_prune_ontology=step4,
        step5_combine=step5,
    )
