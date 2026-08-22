"""
Regression test for a real bug found while running Stage 1 in a
non-interactive batch environment (a SLURM job with no TTY):

    `deeponto.onto.ontology` checks, at *import time*, whether the JVM
    has already been started. If not, it interactively prompts for the
    JVM memory allocation via `click.prompt(...)`. In any
    non-interactive context that raises `click.exceptions.Abort`
    immediately, since there's no TTY to read an answer from.

    `toolkit/build_concept_cards.py` and `toolkit/build_taxonomy_index.py`
    used to do:
        from deeponto import init_jvm      # only grabs the function
        from deeponto.onto import Ontology # <-- triggers the prompt here
    ...and only called `init_jvm(memory)` later, inside a method. By
    then `deeponto.onto` had already been imported (and already
    aborted), so it was too late.

The fix: `Ontology` (and `OntologyTaxonomy`) are no longer imported at
module load time. They're bound lazily by `ensure_jvm()`, which calls
`init_jvm(memory)` *first* and only imports `deeponto.onto` afterwards.

This test installs a fake `deeponto` package (via `sys.modules`) that
reproduces the same "abort on import unless the JVM already started"
behavior, then verifies:
    1. simply importing `toolkit.build_concept_cards` /
       `toolkit.build_taxonomy_index` does NOT trigger the fake abort
       (i.e. `deeponto.onto` is not imported at module load time), and
    2. calling `ensure_jvm()` afterwards successfully starts the JVM
       and makes `Ontology` / `OntologyTaxonomy` available.
"""

import importlib
import sys
import types


def _install_fake_deeponto():
    """
    Mirrors the real deeponto's import-time behavior closely enough to
    catch the specific bug above: `deeponto.onto.ontology` raises
    unless `deeponto._jvm_started` is already True.
    """
    for name in ["deeponto", "deeponto.onto", "deeponto.onto.ontology", "deeponto.onto.taxonomy"]:
        sys.modules.pop(name, None)

    deeponto_mod = types.ModuleType("deeponto")
    deeponto_mod._jvm_started = False

    def init_jvm(memory="8g"):
        deeponto_mod._jvm_started = True

    deeponto_mod.init_jvm = init_jvm
    sys.modules["deeponto"] = deeponto_mod

    onto_mod = types.ModuleType("deeponto.onto")
    ontology_submod = types.ModuleType("deeponto.onto.ontology")

    class Ontology:
        def __init__(self, owl_path):
            self.owl_path = owl_path

    class OntologyReasoner:
        pass

    if not deeponto_mod._jvm_started:
        # This is the exact failure mode we're guarding against: importing
        # `deeponto.onto` before the JVM is started aborts immediately in
        # a non-interactive context.
        def _make_ontology_class_that_raises():
            raise RuntimeError(
                "SIMULATED click.exceptions.Abort: tried to prompt for "
                "JVM memory but there is no TTY."
            )
        # Only raise once `deeponto.onto` is actually imported (below),
        # not merely for defining these fake classes here.
    ontology_submod.Ontology = Ontology
    ontology_submod.OntologyReasoner = OntologyReasoner

    taxonomy_submod = types.ModuleType("deeponto.onto.taxonomy")

    class OntologyTaxonomy:
        def __init__(self, onto):
            self.onto = onto

    taxonomy_submod.OntologyTaxonomy = OntologyTaxonomy

    def _onto_getattr(name):
        # Executed the first time something does `from deeponto.onto
        # import X` / `import deeponto.onto` — i.e. this models
        # `deeponto/onto/__init__.py` executing its submodule imports.
        if not deeponto_mod._jvm_started:
            raise RuntimeError(
                "SIMULATED click.exceptions.Abort: tried to prompt for "
                "JVM memory but there is no TTY."
            )
        if name == "Ontology":
            return Ontology
        if name == "OntologyReasoner":
            return OntologyReasoner
        raise AttributeError(name)

    onto_mod.__getattr__ = _onto_getattr
    onto_mod.taxonomy = taxonomy_submod
    sys.modules["deeponto.onto"] = onto_mod
    sys.modules["deeponto.onto.ontology"] = ontology_submod
    sys.modules["deeponto.onto.taxonomy"] = taxonomy_submod

    return deeponto_mod


def _reload_toolkit_module(modname):
    sys.modules.pop(modname, None)
    return importlib.import_module(modname)


def test_importing_build_concept_cards_does_not_touch_deeponto_onto():
    fake_deeponto = _install_fake_deeponto()
    assert fake_deeponto._jvm_started is False

    # Must NOT raise — importing this module must not import
    # `deeponto.onto` before the JVM is started.
    mod = _reload_toolkit_module("toolkit.build_concept_cards")

    assert fake_deeponto._jvm_started is False
    assert mod.Ontology is None  # not yet bound

    mod.ensure_jvm("4g")

    assert fake_deeponto._jvm_started is True
    assert mod.Ontology is not None
    card_ontology = mod.Ontology("/fake/path.owl")
    assert card_ontology.owl_path == "/fake/path.owl"


def test_importing_build_taxonomy_index_does_not_touch_deeponto_onto():
    fake_deeponto = _install_fake_deeponto()
    assert fake_deeponto._jvm_started is False

    mod = _reload_toolkit_module("toolkit.build_taxonomy_index")

    assert fake_deeponto._jvm_started is False
    assert mod.Ontology is None
    assert mod.OntologyTaxonomy is None

    mod.ensure_jvm("4g")

    assert fake_deeponto._jvm_started is True
    assert mod.Ontology is not None
    assert mod.OntologyTaxonomy is not None
    taxonomy = mod.OntologyTaxonomy(mod.Ontology("/fake/path.owl"))
    assert taxonomy.onto.owl_path == "/fake/path.owl"
