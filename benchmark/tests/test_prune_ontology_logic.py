"""
Tests `SubsumptionOntologyPruner.build_reference_table`'s parent
aggregation logic directly, using a fake ontology object that mimics
just the two DeepOnto calls this code relies on
(`get_owl_object` / `get_asserted_parents`), rather than a real OWL
file + JVM.
"""

import pandas as pd

from benchmark.prune_ontology import SubsumptionOntologyPruner


class _FakeIRI:
    def __init__(self, iri: str):
        self._iri = iri

    def getIRI(self):
        return self


class _FakeParent:
    def __init__(self, iri: str):
        self._iri = iri

    def getIRI(self):
        return self  # SubsumptionOntologyPruner does str(p.getIRI())

    def __str__(self):
        return self._iri


class _FakeOntology:
    """
    Minimal fake covering exactly the ontology surface this module uses:
    get_owl_object(iri) -> some class object;
    get_asserted_parents(cls) -> list of parent objects with getIRI().
    """

    def __init__(self, parents_by_iri):
        self._parents_by_iri = parents_by_iri

    def get_owl_object(self, iri):
        if iri not in self._parents_by_iri:
            raise KeyError(iri)
        return iri  # the "class object" here is just the IRI string itself

    def get_asserted_parents(self, cls_iri):
        return [_FakeParent(p) for p in self._parents_by_iri.get(cls_iri, [])]


def _make_builder(onto, deletion_rows):
    builder = SubsumptionOntologyPruner(
        input_owl_path="unused.owl",
        deletion_table_path="unused.csv",
        output_owl_path="unused_out.owl",
        output_reference_table_path="unused_ref.csv",
    )
    builder.onto = onto
    builder.df = pd.DataFrame(deletion_rows, columns=["src concept", "deleted tgt concept"])
    return builder


def test_reference_targets_are_the_union_of_asserted_parents():
    onto = _FakeOntology({
        "t1": ["p1", "p2"],
        "t1b": ["p2", "p3"],  # p2 shared with t1 -> union should dedupe it
    })
    builder = _make_builder(onto, [
        {"src concept": "s1", "deleted tgt concept": "t1"},
        {"src concept": "s1", "deleted tgt concept": "t1b"},
    ])

    ref_df = builder.build_reference_table().set_index("src concept")

    assert ref_df.loc["s1", "subsumption references"] == ["p1", "p2", "p3"]
    assert ref_df.loc["s1", "n_deleted_tgt_concepts"] == 2
    assert ref_df.loc["s1", "n_reference_parents"] == 3


def test_missing_parent_for_one_target_does_not_break_others():
    onto = _FakeOntology({
        "t1": ["p1"],
        # "t2" intentionally absent from the fake ontology
    })
    builder = _make_builder(onto, [
        {"src concept": "s1", "deleted tgt concept": "t1"},
        {"src concept": "s2", "deleted tgt concept": "t2"},
    ])

    ref_df = builder.build_reference_table().set_index("src concept")

    assert ref_df.loc["s1", "subsumption references"] == ["p1"]
    assert ref_df.loc["s2", "subsumption references"] == []
    assert ref_df.loc["s2", "n_reference_parents"] == 0
