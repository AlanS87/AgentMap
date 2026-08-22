"""
Step 3 — partition S_overlap into disjoint halves.

Corresponds to the paper's:
    "Source concepts may simultaneously appear in both equivalence and
     subsumption mappings. The overlapping source concept set is
     S_overlap = S_eq ∩ S_sub ... the overlapping concepts are
     partitioned into two disjoint subsets, S_eq_overlap ∪ S_sub_overlap
     = S_overlap, S_eq_overlap ∩ S_sub_overlap = ∅. This partition
     guarantees that every source concept appears exactly once in the
     benchmark."

Concepts that only ever appeared in one of the two input tables pass
through untouched; only the overlap is split (roughly in half, with
`odd_overlap_to` deciding which side gets the extra one when the
overlap count is odd).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Tuple

import pandas as pd

from benchmark.clean_equivalence_reference import read_table


def _clean_first_col(df: pd.DataFrame, first_col: str) -> pd.DataFrame:
    df = df.copy()
    df[first_col] = df[first_col].astype(str).str.strip()
    df = df[df[first_col] != ""].reset_index(drop=True)
    return df


def split_overlap(
    sub_candidates_path: str,
    eq_candidates_path: str,
    sub_output_path: str,
    eq_output_path: str,
    sub_candidates_col: str = "src concept",
    eq_candidates_col: str = "SrcEntity",
    overlap_pick_strategy: Literal["first", "random"] = "first",
    odd_overlap_to: Literal["A", "B"] = "A",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    `sub_candidates_path` (table A, "Step 2's output) and
    `eq_candidates_path` (table B, Step 1's one-to-one output) each
    list a set of source concepts. Concepts present in *both* get
    assigned to exactly one side.
    """
    df_a = _clean_first_col(read_table(sub_candidates_path), sub_candidates_col)
    df_b = _clean_first_col(read_table(eq_candidates_path), eq_candidates_col)

    if sub_candidates_col not in df_a.columns:
        raise ValueError(f"Column '{sub_candidates_col}' not found in {sub_candidates_path}")
    if eq_candidates_col not in df_b.columns:
        raise ValueError(f"Column '{eq_candidates_col}' not found in {eq_candidates_path}")

    a_list = df_a[sub_candidates_col].tolist()
    b_list = df_b[eq_candidates_col].tolist()

    a_set = set(a_list)
    b_set = set(b_list)

    a_only = [x for x in a_list if x not in b_set]
    b_only = [x for x in b_list if x not in a_set]

    overlap_base = [x for x in a_list if x in b_set]

    if overlap_pick_strategy == "random":
        overlap: List[str] = (
            pd.Series(overlap_base).sample(frac=1, random_state=random_state).tolist()
        )
    else:
        overlap = overlap_base

    half = len(overlap) // 2
    if len(overlap) % 2 == 0:
        overlap_for_a = overlap[:half]
        overlap_for_b = overlap[half:]
    elif odd_overlap_to == "A":
        overlap_for_a = overlap[: half + 1]
        overlap_for_b = overlap[half + 1:]
    else:
        overlap_for_a = overlap[:half]
        overlap_for_b = overlap[half:]

    selected_a_iris = set(a_only) | set(overlap_for_a)
    selected_b_iris = set(b_only) | set(overlap_for_b)

    new_a = df_a[df_a[sub_candidates_col].isin(selected_a_iris)].copy().reset_index(drop=True)
    new_b = df_b[df_b[eq_candidates_col].isin(selected_b_iris)].copy().reset_index(drop=True)

    for path in (sub_output_path, eq_output_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    new_a.to_csv(sub_output_path, index=False)
    new_b.to_csv(eq_output_path, index=False)

    print(f"[step3] Sub-only: {len(a_only)} | Eq-only: {len(b_only)} | Overlap: {len(overlap)}")
    print(f"[step3] Overlap assigned to sub: {len(overlap_for_a)} | to eq: {len(overlap_for_b)}")
    print(f"[step3] Final sub source count: {len(new_a)} -> {sub_output_path}")
    print(f"[step3] Final eq source count: {len(new_b)} -> {eq_output_path}")

    # Sanity check: the partition must actually be disjoint.
    overlap_after = set(new_a[sub_candidates_col]) & set(new_b[eq_candidates_col])
    if overlap_after:
        raise AssertionError(
            f"Partition failed to produce disjoint sets — {len(overlap_after)} "
            f"source concepts still appear on both sides: {sorted(overlap_after)[:5]}"
        )

    return new_a, new_b
