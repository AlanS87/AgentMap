"""
Regression test for a real crash found running Stage 1 on NCIT-DOID:

    OntologyTaxonomy.__init__ (deeponto/onto/taxonomy.py) enriches the
    class hierarchy via an OWL reasoner, then looks up an rdfs:label for
    every resulting node via `onto.get_owl_object(iri)`. DOID has classes
    whose asserted subClassOf axioms point at an external ontology's IRI
    (e.g. a CHEBI term) that DOID itself never declares/bundles. DeepOnto
    0.9.3's `get_owl_object` raises an uncaught KeyError for such an IRI,
    which crashes the whole Stage 1 process with no informative
    traceback pointing at the real cause.

    Fix: `toolkit/build_taxonomy_index.py` no longer builds the hierarchy
    via `OntologyTaxonomy` at all. It reads each class's *asserted*
    parents/children directly (the same helpers
    `toolkit/build_concept_cards.py` already uses safely for the same
    ontology), which never needs to resolve a parent/child IRI back into
    a full OWL object — an external, undeclared IRI just becomes a
    parent/child value like any other, with no failed lookup anywhere in
    the process.

This test reproduces the exact shape of the crash with a minimal fake
ontology object (no JVM/real OWL file needed) and asserts
`build_taxonomy_index` handles it without raising.
"""

import sys
import types

# `toolkit/build_taxonomy_index.py` does `from deeponto import init_jvm` at
# module load time (see tests/test_toolkit_jvm_import_order.py for why this
# particular import has to stay at module level). The real `deeponto`
# package requires a JVM/Java installation and isn't necessarily present in
# every environment that runs this test suite. This test never touches the
# JVM at all — it calls `TaxonomyIndexBuilder.build_taxonomy_index()`
# directly against a fake ontology object, bypassing `load_ontology()` /
# `ensure_jvm()` entirely — so a bare no-op stub satisfying the import is
# sufficient here; it does not need to reproduce deeponto's real behavior
# the way test_toolkit_jvm_import_order.py's fake does.
if "deeponto" not in sys.modules:
    _fake_deeponto = types.ModuleType("deeponto")
    _fake_deeponto.init_jvm = lambda memory="8g": None
    sys.modules["deeponto"] = _fake_deeponto

from toolkit.build_taxonomy_index import TaxonomyIndexBuilder, TaxonomyBuildConfig

EXTERNAL_CHEBI_IRI = "http://purl.obolibrary.org/obo/CHEBI_22693"
DOID_CLASS_IRI = "http://purl.obolibrary.org/obo/DOID_0001816"


class _FakeOwlClass:
    def __init__(self, iri):
        self._iri = iri

    def getIRI(self):
        return self._iri


class _FakeOntology:
    """
    Mimics just enough of DeepOnto's Ontology interface for
    build_taxonomy_index.py's logic: `owl_classes` only contains classes
    this ontology actually declares (DOID's own classes) — the external
    CHEBI IRI is returned as an asserted parent but is deliberately NOT a
    key in `owl_classes`, exactly like a real dangling cross-ontology
    reference.
    """

    def __init__(self, parents_by_iri, children_by_iri):
        self.owl_classes = {DOID_CLASS_IRI: _FakeOwlClass(DOID_CLASS_IRI)}
        self._parents_by_iri = parents_by_iri
        self._children_by_iri = children_by_iri

    def get_asserted_parents(self, owl_class, named_only=True):
        return [_FakeOwlClass(iri) for iri in self._parents_by_iri.get(owl_class.getIRI(), [])]

    def get_asserted_children(self, owl_class, named_only=True):
        return [_FakeOwlClass(iri) for iri in self._children_by_iri.get(owl_class.getIRI(), [])]


def _make_builder() -> TaxonomyIndexBuilder:
    return TaxonomyIndexBuilder(
        TaxonomyBuildConfig(ontology_name="doid", owl_path="unused.owl", output_root="unused")
    )


def test_dangling_external_ontology_parent_iri_does_not_crash():
    # DOID_0001816 asserts a parent in CHEBI that this ontology never
    # declares — this is the exact real-world shape that crashed
    # DeepOnto's OntologyTaxonomy on the real DOID file.
    fake_onto = _FakeOntology(
        parents_by_iri={DOID_CLASS_IRI: [EXTERNAL_CHEBI_IRI]},
        children_by_iri={DOID_CLASS_IRI: []},
    )

    taxonomy_index = _make_builder().build_taxonomy_index(fake_onto)

    assert taxonomy_index[DOID_CLASS_IRI]["parents"] == [EXTERNAL_CHEBI_IRI]
    assert taxonomy_index[DOID_CLASS_IRI]["children"] == []
    # The external IRI is a value referenced *by* a real class, but it is
    # never itself iterated as one of this ontology's own classes (it's
    # not a key in owl_classes), so it correctly gets no entry of its own.
    assert EXTERNAL_CHEBI_IRI not in taxonomy_index


def test_normal_parent_child_and_sibling_relations_still_work():
    parent_iri = "http://purl.obolibrary.org/obo/DOID_0000001"
    sibling_iri = "http://purl.obolibrary.org/obo/DOID_0000002"

    class _FakeOntologyWithSiblings(_FakeOntology):
        def __init__(self):
            self.owl_classes = {
                DOID_CLASS_IRI: _FakeOwlClass(DOID_CLASS_IRI),
                parent_iri: _FakeOwlClass(parent_iri),
                sibling_iri: _FakeOwlClass(sibling_iri),
            }
            self._parents_by_iri = {
                DOID_CLASS_IRI: [parent_iri],
                sibling_iri: [parent_iri],
            }
            self._children_by_iri = {
                parent_iri: [DOID_CLASS_IRI, sibling_iri],
            }

    taxonomy_index = _make_builder().build_taxonomy_index(_FakeOntologyWithSiblings())

    assert taxonomy_index[DOID_CLASS_IRI]["parents"] == [parent_iri]
    assert taxonomy_index[DOID_CLASS_IRI]["siblings"] == [sibling_iri]
    assert sorted(taxonomy_index[parent_iri]["children"]) == sorted([DOID_CLASS_IRI, sibling_iri])
