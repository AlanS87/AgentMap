import pandas as pd

from benchmark.split_overlap import split_overlap


def test_overlap_is_partitioned_disjointly(tmp_path):
    sub_path = tmp_path / "sub.csv"
    eq_path = tmp_path / "eq.csv"

    # sub-only: a1, a2 ; eq-only: b1, b2 ; overlap: o1, o2, o3, o4
    pd.DataFrame({"src concept": ["a1", "a2", "o1", "o2", "o3", "o4"]}).to_csv(sub_path, index=False)
    pd.DataFrame({"SrcEntity": ["b1", "b2", "o1", "o2", "o3", "o4"]}).to_csv(eq_path, index=False)

    sub_out = tmp_path / "sub_out.csv"
    eq_out = tmp_path / "eq_out.csv"

    new_sub, new_eq = split_overlap(
        sub_candidates_path=str(sub_path),
        eq_candidates_path=str(eq_path),
        sub_output_path=str(sub_out),
        eq_output_path=str(eq_out),
        overlap_pick_strategy="first",
        odd_overlap_to="A",
    )

    sub_set = set(new_sub["src concept"])
    eq_set = set(new_eq["SrcEntity"])

    # No source concept should end up on both sides.
    assert sub_set & eq_set == set()
    # Every original concept must still be present exactly once overall.
    assert sub_set | eq_set == {"a1", "a2", "b1", "b2", "o1", "o2", "o3", "o4"}
    # a1/a2 must stay with sub (never had a choice); b1/b2 must stay with eq.
    assert {"a1", "a2"} <= sub_set
    assert {"b1", "b2"} <= eq_set
    # 4-way overlap splits evenly, 2 and 2.
    assert len(sub_set) == 2 + 2
    assert len(eq_set) == 2 + 2


def test_odd_overlap_extra_goes_to_requested_side(tmp_path):
    sub_path = tmp_path / "sub.csv"
    eq_path = tmp_path / "eq.csv"

    pd.DataFrame({"src concept": ["o1", "o2", "o3"]}).to_csv(sub_path, index=False)
    pd.DataFrame({"SrcEntity": ["o1", "o2", "o3"]}).to_csv(eq_path, index=False)

    new_sub_a, new_eq_a = split_overlap(
        sub_candidates_path=str(sub_path), eq_candidates_path=str(eq_path),
        sub_output_path=str(tmp_path / "sub_a.csv"), eq_output_path=str(tmp_path / "eq_a.csv"),
        odd_overlap_to="A",
    )
    assert len(new_sub_a) == 2 and len(new_eq_a) == 1

    new_sub_b, new_eq_b = split_overlap(
        sub_candidates_path=str(sub_path), eq_candidates_path=str(eq_path),
        sub_output_path=str(tmp_path / "sub_b.csv"), eq_output_path=str(tmp_path / "eq_b.csv"),
        odd_overlap_to="B",
    )
    assert len(new_sub_b) == 1 and len(new_eq_b) == 2
