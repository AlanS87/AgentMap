"""
One-click entry point for the benchmark construction pipeline.

Runs all 5 steps in order from one YAML config and writes a
`benchmark_manifest.json` pointing at every output — in particular,
`step5_combine.output_path` and `step4_prune_ontology.output_owl_path`
are exactly the two files AgentMap's own config needs
(`project.reference_table_path` and `stage1_candidates.tgt_owl_path`).

Usage:
    python -m benchmark.run_benchmark_construction --config configs/food.yaml
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from benchmark.clean_equivalence_reference import clean_equivalence_reference
from benchmark.combine_test_table import combine_test_table
from benchmark.config import BenchmarkConfig, build_benchmark_config, save_json
from benchmark.identify_subsumption_deletions import identify_subsumption_deletions
from benchmark.prune_ontology import prune_ontology
from benchmark.split_overlap import split_overlap


def run_benchmark_construction(config: BenchmarkConfig) -> Dict[str, Any]:
    print(f"=== Benchmark construction: {config.task_name} ===")

    print("\n--- Step 1: clean equivalence reference (A_eq_ref) ---")
    clean_equivalence_reference(
        raw_equivalence_path=config.step1_clean_equivalence.raw_equivalence_path,
        one_to_one_output=config.step1_clean_equivalence.one_to_one_output,
        non_one_to_one_output=config.step1_clean_equivalence.non_one_to_one_output,
        src_col=config.step1_clean_equivalence.src_col,
        tgt_col=config.step1_clean_equivalence.tgt_col,
    )

    print("\n--- Step 2: identify subsumption deletions ---")
    identify_subsumption_deletions(
        subsumption_source_tables=config.step2_identify_deletions.subsumption_source_tables,
        full_equivalence_path=config.step2_identify_deletions.full_equivalence_path,
        output_path=config.step2_identify_deletions.output_path,
        subsumption_source_col=config.step2_identify_deletions.subsumption_source_col,
        equivalence_src_col=config.step2_identify_deletions.equivalence_src_col,
        equivalence_tgt_col=config.step2_identify_deletions.equivalence_tgt_col,
    )

    print("\n--- Step 3: split S_overlap into disjoint halves ---")
    split_overlap(
        sub_candidates_path=config.step3_split_overlap.sub_candidates_path,
        eq_candidates_path=config.step3_split_overlap.eq_candidates_path,
        sub_output_path=config.step3_split_overlap.sub_output_path,
        eq_output_path=config.step3_split_overlap.eq_output_path,
        sub_candidates_col=config.step3_split_overlap.sub_candidates_col,
        eq_candidates_col=config.step3_split_overlap.eq_candidates_col,
        overlap_pick_strategy=config.step3_split_overlap.overlap_pick_strategy,
        odd_overlap_to=config.step3_split_overlap.odd_overlap_to,
        random_state=config.step3_split_overlap.random_state,
    )

    print("\n--- Step 4: prune ontology + derive subsumption ground truth ---")
    prune_ontology(
        input_owl_path=config.step4_prune_ontology.input_owl_path,
        deletion_table_path=config.step4_prune_ontology.deletion_table_path,
        output_owl_path=config.step4_prune_ontology.output_owl_path,
        output_reference_table_path=config.step4_prune_ontology.output_reference_table_path,
        src_col=config.step4_prune_ontology.src_col,
        deleted_tgt_col=config.step4_prune_ontology.deleted_tgt_col,
        jvm_memory=config.step4_prune_ontology.jvm_memory,
    )

    print("\n--- Step 5: combine into T_test = T_eq ∪ T_sub ---")
    combine_test_table(
        eq_table_path=config.step5_combine.eq_table_path,
        sub_reference_path=config.step5_combine.sub_reference_path,
        output_path=config.step5_combine.output_path,
        n_eqv=config.step5_combine.n_eqv,
        n_sub=config.step5_combine.n_sub,
        sample_strategy=config.step5_combine.sample_strategy,
        random_state=config.step5_combine.random_state,
    )

    manifest = {
        "task_name": config.task_name,
        "reference_table_path": config.step5_combine.output_path,
        "pruned_ontology_path": config.step4_prune_ontology.output_owl_path,
        "intermediate": {
            "one_to_one_equivalence": config.step1_clean_equivalence.one_to_one_output,
            "non_one_to_one_equivalence": config.step1_clean_equivalence.non_one_to_one_output,
            "deletion_candidates": config.step2_identify_deletions.output_path,
            "final_sub_source_list": config.step3_split_overlap.sub_output_path,
            "final_eq_source_list": config.step3_split_overlap.eq_output_path,
            "subsumption_reference_table": config.step4_prune_ontology.output_reference_table_path,
        },
    }
    save_json(manifest, config.manifest_path)

    print(f"\n=== Done. manifest: {config.manifest_path} ===")
    print(f"Feed into AgentMap as:")
    print(f"  project.reference_table_path = {manifest['reference_table_path']}")
    print(f"  stage1_candidates.tgt_owl_path = {manifest['pruned_ontology_path']}")

    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the benchmark construction pipeline end to end.")
    parser.add_argument("--config", type=str, required=True, help="Path to a benchmark construction YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_benchmark_config(args.config)
    run_benchmark_construction(config)


if __name__ == "__main__":
    main()
