"""
Step 5 — combine into the final Ttest table.

Corresponds to the paper's:
    "T_test = T_eq ∪ T_sub"

Combines Step 3's final equivalence source list (SrcEntity/TgtEntity)
and Step 4's subsumption reference table (src concept/subsumption
references) into one table in AgentMap's expected
SrcEntity/TgtEntity/relation format. This output file is exactly what
AgentMap's `project.reference_table_path` should point at.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from benchmark.clean_equivalence_reference import read_table


def _select_rows(df: pd.DataFrame, n: Optional[int], sample_strategy: str, random_state: int, table_name: str) -> pd.DataFrame:
    if n is None:
        return df.reset_index(drop=True)
    if n < 0:
        raise ValueError(f"{table_name}: n must be >= 0 or None, got {n}.")
    if len(df) < n:
        raise ValueError(f"{table_name} has only {len(df)} valid rows, fewer than requested {n}.")

    if sample_strategy == "random":
        return df.sample(n=n, random_state=random_state).reset_index(drop=True)
    if sample_strategy == "first":
        return df.iloc[:n].reset_index(drop=True)
    raise ValueError(f"Unsupported sample_strategy='{sample_strategy}'. Expected 'first' or 'random'.")


def combine_test_table(
    eq_table_path: str,
    sub_reference_path: str,
    output_path: str,
    n_eqv: Optional[int] = None,
    n_sub: Optional[int] = None,
    sample_strategy: str = "first",
    random_state: int = 42,
) -> pd.DataFrame:
    eq_df = read_table(eq_table_path)
    sub_df_raw = read_table(sub_reference_path)

    required_eq = ["SrcEntity", "TgtEntity"]
    required_sub = ["src concept", "subsumption references"]
    for col in required_eq:
        if col not in eq_df.columns:
            raise ValueError(f"Column '{col}' not found in equivalence table: {eq_table_path}")
    for col in required_sub:
        if col not in sub_df_raw.columns:
            raise ValueError(f"Column '{col}' not found in subsumption reference table: {sub_reference_path}")

    eq_out = eq_df[["SrcEntity", "TgtEntity"]].copy()
    eq_out["relation"] = "equivalence"

    sub_out = sub_df_raw[["src concept", "subsumption references"]].rename(
        columns={"src concept": "SrcEntity", "subsumption references": "TgtEntity"}
    ).copy()
    sub_out["relation"] = "subsumption"

    eq_out = eq_out[
        (eq_out["SrcEntity"].astype(str).str.strip() != "") & (eq_out["TgtEntity"].astype(str).str.strip() != "")
    ].reset_index(drop=True)
    sub_out = sub_out[
        (sub_out["SrcEntity"].astype(str).str.strip() != "") & (sub_out["TgtEntity"].astype(str).str.strip() != "")
    ].reset_index(drop=True)

    eq_selected = _select_rows(eq_out, n_eqv, sample_strategy, random_state, "equivalence table")
    sub_selected = _select_rows(sub_out, n_sub, sample_strategy, random_state, "subsumption reference table")

    combined = pd.concat([eq_selected, sub_selected], ignore_index=True)

    # Sanity check: Step 3 guarantees this at the source-concept level,
    # but re-check it here since this is the file AgentMap actually reads.
    duplicated_src = combined[combined.duplicated(subset=["SrcEntity"], keep=False)]
    if not duplicated_src.empty:
        raise AssertionError(
            f"{duplicated_src['SrcEntity'].nunique()} SrcEntity values appear in both the "
            f"equivalence and subsumption portions of the combined table — Step 3's overlap "
            f"partition should have prevented this."
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)

    print(f"[step5] Equivalence rows: {len(eq_selected)} | Subsumption rows: {len(sub_selected)} | Total: {len(combined)}")
    print(f"[step5] Saved: {output_path}")

    return combined
