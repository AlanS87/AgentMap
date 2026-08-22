import pandas as pd
import pytest

from benchmark.combine_test_table import combine_test_table


def test_combines_and_labels_relations(tmp_path):
    eq_path = tmp_path / "eq.csv"
    sub_path = tmp_path / "sub_ref.csv"

    pd.DataFrame({"SrcEntity": ["s1", "s2"], "TgtEntity": ["t1", "t2"]}).to_csv(eq_path, index=False)
    pd.DataFrame({
        "src concept": ["s3"],
        "subsumption references": [["t3a", "t3b"]],
    }).to_csv(sub_path, index=False)

    output_path = tmp_path / "combined.csv"
    combined = combine_test_table(
        eq_table_path=str(eq_path),
        sub_reference_path=str(sub_path),
        output_path=str(output_path),
    )

    combined = combined.set_index("SrcEntity")
    assert combined.loc["s1", "relation"] == "equivalence"
    assert combined.loc["s3", "relation"] == "subsumption"
    assert len(combined) == 3
    assert output_path.exists()


def test_subsampling_respects_requested_counts(tmp_path):
    eq_path = tmp_path / "eq.csv"
    sub_path = tmp_path / "sub_ref.csv"

    pd.DataFrame({"SrcEntity": [f"s{i}" for i in range(10)], "TgtEntity": [f"t{i}" for i in range(10)]}).to_csv(eq_path, index=False)
    pd.DataFrame({"src concept": [f"u{i}" for i in range(10)], "subsumption references": [[f"v{i}"] for i in range(10)]}).to_csv(sub_path, index=False)

    combined = combine_test_table(
        eq_table_path=str(eq_path),
        sub_reference_path=str(sub_path),
        output_path=str(tmp_path / "combined.csv"),
        n_eqv=3,
        n_sub=2,
    )

    assert (combined["relation"] == "equivalence").sum() == 3
    assert (combined["relation"] == "subsumption").sum() == 2


def test_raises_if_same_source_in_both_tables(tmp_path):
    # This should never legitimately happen if Step 3 ran correctly —
    # simulate the failure mode directly to make sure it's caught.
    eq_path = tmp_path / "eq.csv"
    sub_path = tmp_path / "sub_ref.csv"

    pd.DataFrame({"SrcEntity": ["dup"], "TgtEntity": ["t1"]}).to_csv(eq_path, index=False)
    pd.DataFrame({"src concept": ["dup"], "subsumption references": [["t2"]]}).to_csv(sub_path, index=False)

    with pytest.raises(AssertionError):
        combine_test_table(
            eq_table_path=str(eq_path),
            sub_reference_path=str(sub_path),
            output_path=str(tmp_path / "combined.csv"),
        )
