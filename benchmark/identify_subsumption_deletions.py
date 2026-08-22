"""
Step 2 — identify which equivalence targets need to be deleted.

For every source concept that the OAEI-provided data originally
designated for *subsumption* evaluation, check whether it also has an
equivalence target in the (raw, not-yet-1-to-1-cleaned) equivalence
reference. If it does, that target concept is a "deletion candidate":
Step 4 will remove it from the ontology so a subsumption-only test case
on this source concept isn't trivially solvable by finding the
still-present equivalent concept, and its asserted parent becomes the
ground-truth subsumption target.

This step only reads the SrcEntity column of the subsumption source
tables — it does not use any subsumption target/relation information
from them, since the actual subsumption ground truth is derived later
(Step 4) from the ontology's own asserted parent relation, not copied
from the raw OAEI subsumption files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set

import pandas as pd

from benchmark.clean_equivalence_reference import read_table


def _collect_subsumption_source_concepts(
    subsumption_source_tables: List[str],
    subsumption_source_col: str,
) -> List[str]:
    frames = []
    for path in subsumption_source_tables:
        df = read_table(path)
        if subsumption_source_col not in df.columns:
            raise ValueError(f"Column '{subsumption_source_col}' not found in {path}")
        frames.append(df[[subsumption_source_col]])

    combined = pd.concat(frames, ignore_index=True).drop_duplicates()
    return combined[subsumption_source_col].astype(str).str.strip().tolist()


def identify_subsumption_deletions(
    subsumption_source_tables: List[str],
    full_equivalence_path: str,
    output_path: str,
    subsumption_source_col: str = "SrcEntity",
    equivalence_src_col: str = "SrcEntity",
    equivalence_tgt_col: str = "TgtEntity",
) -> pd.DataFrame:
    subsumption_srcs = _collect_subsumption_source_concepts(
        subsumption_source_tables, subsumption_source_col
    )

    eq_df = read_table(full_equivalence_path)
    missing = {equivalence_src_col, equivalence_tgt_col} - set(eq_df.columns)
    if missing:
        raise ValueError(f"Equivalence table missing required columns: {missing}")

    eq_map: Dict[str, Set[str]] = (
        eq_df[[equivalence_src_col, equivalence_tgt_col]]
        .astype(str)
        .groupby(equivalence_src_col)[equivalence_tgt_col]
        .apply(set)
        .to_dict()
    )

    rows = []
    for src in subsumption_srcs:
        deleted_targets = sorted(eq_map.get(src, set()))
        rows.append({
            "src concept": src,
            "deleted tgt concept": deleted_targets,
            "num deleted tgt concept": len(deleted_targets),
            "found in equivalence": len(deleted_targets) > 0,
        })

    result_df = pd.DataFrame(rows)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    n_with_deletions = int(result_df["found in equivalence"].sum()) if len(result_df) else 0
    print(f"[step2] Subsumption-designated source concepts: {len(result_df)}")
    print(f"[step2] ...of which also have an equivalence target to delete: {n_with_deletions}")
    print(f"[step2] Saved: {output_path}")

    return result_df
