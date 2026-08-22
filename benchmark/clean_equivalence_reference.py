"""
Step 1 — clean the raw equivalence reference table.

Corresponds to the paper's:
    "A_eq_ref = the cleaned one-to-one equivalence reference alignment,
     obtained from the official equivalence mappings after removing
     one-to-many and many-to-one correspondences."

A source or target concept participating in more than one mapping row
is ambiguous for a 1-to-1 equivalence benchmark, so both directions are
checked: a row is kept only if its SrcEntity appears exactly once *and*
its TgtEntity appears exactly once in the whole table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


def read_table(path: str) -> pd.DataFrame:
    path_obj = Path(path)
    suffix = path_obj.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path_obj)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path_obj, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path_obj)

    raise ValueError(f"Unsupported file format: {suffix}")


def _classify_row(row, src_col: str, tgt_col: str, src_counts, tgt_counts) -> str:
    s_count = src_counts[row[src_col]]
    t_count = tgt_counts[row[tgt_col]]

    if s_count == 1 and t_count == 1:
        return "1_to_1"
    if s_count > 1 and t_count == 1:
        return "1_to_many"
    if s_count == 1 and t_count > 1:
        return "many_to_1"
    return "many_to_many"


def clean_equivalence_reference(
    raw_equivalence_path: str,
    one_to_one_output: str,
    non_one_to_one_output: str,
    src_col: str = "SrcEntity",
    tgt_col: str = "TgtEntity",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the raw equivalence reference table into:
        1. one-to-one mappings         (A_eq_ref, used downstream)
        2. everything else (1-to-many / many-to-1 / many-to-many),
           kept only for inspection — not used by later steps.
    """
    df = read_table(raw_equivalence_path)

    required_cols = {src_col, tgt_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Reference table missing required columns: {missing}")

    df = df[[src_col, tgt_col]].copy()

    df[src_col] = df[src_col].astype(str).str.strip()
    df[tgt_col] = df[tgt_col].astype(str).str.strip()
    df = df[(df[src_col] != "") & (df[tgt_col] != "")]
    df = df.dropna()
    df = df.drop_duplicates()

    src_counts = df[src_col].value_counts()
    tgt_counts = df[tgt_col].value_counts()

    one_to_one_mask = (df[src_col].map(src_counts) == 1) & (df[tgt_col].map(tgt_counts) == 1)

    one_to_one_df = df[one_to_one_mask].copy()
    non_one_to_one_df = df[~one_to_one_mask].copy()

    if non_one_to_one_df.empty:
        # pandas' `.apply(axis=1)` on an empty frame can return an empty
        # DataFrame instead of an empty Series in some versions, which
        # breaks a plain column assignment below — handle it explicitly.
        non_one_to_one_df["mapping_type"] = pd.Series(dtype=str)
    else:
        non_one_to_one_df["mapping_type"] = non_one_to_one_df.apply(
            _classify_row, axis=1, args=(src_col, tgt_col, src_counts, tgt_counts)
        )

    for path in (one_to_one_output, non_one_to_one_output):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    one_to_one_df.to_csv(one_to_one_output, index=False)
    non_one_to_one_df.to_csv(non_one_to_one_output, index=False)

    print(f"[step1] Total reference pairs: {len(df)}")
    print(f"[step1] One-to-one pairs: {len(one_to_one_df)}")
    print(f"[step1] Non-one-to-one pairs: {len(non_one_to_one_df)}")
    print(f"[step1] Saved: {one_to_one_output}")
    print(f"[step1] Saved: {non_one_to_one_output}")

    return one_to_one_df, non_one_to_one_df
