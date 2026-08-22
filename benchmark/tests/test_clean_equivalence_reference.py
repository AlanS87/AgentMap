import pandas as pd

from benchmark.clean_equivalence_reference import clean_equivalence_reference


def test_keeps_only_strict_one_to_one_pairs(tmp_path):
    raw_path = tmp_path / "raw.csv"
    pd.DataFrame({
        "SrcEntity": ["s1", "s2", "s3", "s4", "s5"],
        "TgtEntity": ["t1", "t2", "t2", "t3", "t4"],
        #  s1-t1: 1-to-1
        #  s2-t2, s3-t2: t2 has two sources -> many_to_1 for both rows
        #  s4-t3: 1-to-1
        #  s5-t4: 1-to-1
    }).to_csv(raw_path, index=False)

    one_to_one_out = tmp_path / "one_to_one.csv"
    non_one_to_one_out = tmp_path / "non_one_to_one.csv"

    one_to_one_df, non_df = clean_equivalence_reference(
        raw_equivalence_path=str(raw_path),
        one_to_one_output=str(one_to_one_out),
        non_one_to_one_output=str(non_one_to_one_out),
    )

    assert set(one_to_one_df["SrcEntity"]) == {"s1", "s4", "s5"}
    assert set(non_df["SrcEntity"]) == {"s2", "s3"}
    assert (non_df["mapping_type"] == "many_to_1").all()
    assert one_to_one_out.exists() and non_one_to_one_out.exists()


def test_drops_duplicate_and_blank_rows(tmp_path):
    raw_path = tmp_path / "raw.csv"
    pd.DataFrame({
        "SrcEntity": ["s1", "s1", "s2", ""],
        "TgtEntity": ["t1", "t1", "t2", "t3"],
    }).to_csv(raw_path, index=False)

    one_to_one_df, _ = clean_equivalence_reference(
        raw_equivalence_path=str(raw_path),
        one_to_one_output=str(tmp_path / "a.csv"),
        non_one_to_one_output=str(tmp_path / "b.csv"),
    )

    assert len(one_to_one_df) == 2  # duplicate row + blank src row removed
    assert set(one_to_one_df["SrcEntity"]) == {"s1", "s2"}


def test_missing_column_raises(tmp_path):
    raw_path = tmp_path / "raw.csv"
    pd.DataFrame({"NotSrc": ["s1"], "NotTgt": ["t1"]}).to_csv(raw_path, index=False)

    try:
        clean_equivalence_reference(
            raw_equivalence_path=str(raw_path),
            one_to_one_output=str(tmp_path / "a.csv"),
            non_one_to_one_output=str(tmp_path / "b.csv"),
        )
        assert False, "expected a ValueError for missing columns"
    except ValueError:
        pass
