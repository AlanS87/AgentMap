import pandas as pd

from benchmark.identify_subsumption_deletions import identify_subsumption_deletions


def test_finds_deletion_targets_for_subsumption_sources(tmp_path):
    sub_table_1 = tmp_path / "sub_test.tsv"
    sub_table_2 = tmp_path / "sub_train.tsv"
    eq_path = tmp_path / "full_eq.tsv"

    pd.DataFrame({"SrcEntity": ["s1", "s2"]}).to_csv(sub_table_1, sep="\t", index=False)
    pd.DataFrame({"SrcEntity": ["s2", "s3"]}).to_csv(sub_table_2, sep="\t", index=False)  # s2 duplicated across tables
    pd.DataFrame({
        "SrcEntity": ["s1", "s1", "s3"],
        "TgtEntity": ["t1", "t1b", "t3"],
        # s1 has two equivalence targets; s2 has none; s3 has one
    }).to_csv(eq_path, sep="\t", index=False)

    output_path = tmp_path / "deletions.csv"
    result = identify_subsumption_deletions(
        subsumption_source_tables=[str(sub_table_1), str(sub_table_2)],
        full_equivalence_path=str(eq_path),
        output_path=str(output_path),
    )

    result = result.set_index("src concept")
    assert set(result.loc["s1", "deleted tgt concept"]) == {"t1", "t1b"}
    assert result.loc["s1", "found in equivalence"] == True  # noqa: E712
    assert result.loc["s2", "deleted tgt concept"] == []
    assert result.loc["s2", "found in equivalence"] == False  # noqa: E712
    assert result.loc["s3", "deleted tgt concept"] == ["t3"]

    # s2 appeared in both subsumption source tables — must not be duplicated.
    assert len(result) == 3
    assert output_path.exists()
