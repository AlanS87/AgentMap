"""
Same regression test as AgentMap's
`agentmap/tests/test_toolkit_jvm_import_order.py`, applied to
`benchmark/prune_ontology.py`: importing this module must not touch
`deeponto.onto` (which would trigger an interactive JVM-memory prompt
in a non-interactive context) until `ensure_jvm()` has actually run.
"""

import importlib
import sys
import types


def _install_fake_deeponto():
    for name in ["deeponto", "deeponto.onto", "deeponto.onto.ontology"]:
        sys.modules.pop(name, None)

    deeponto_mod = types.ModuleType("deeponto")
    deeponto_mod._jvm_started = False

    def init_jvm(memory="8g"):
        deeponto_mod._jvm_started = True

    deeponto_mod.init_jvm = init_jvm
    sys.modules["deeponto"] = deeponto_mod

    onto_mod = types.ModuleType("deeponto.onto")

    class Ontology:
        def __init__(self, owl_path):
            self.owl_path = owl_path

    class OntologyPruner:
        def __init__(self, onto):
            self.onto = onto

    def _onto_getattr(name):
        if not deeponto_mod._jvm_started:
            raise RuntimeError(
                "SIMULATED click.exceptions.Abort: tried to prompt for "
                "JVM memory but there is no TTY."
            )
        if name == "Ontology":
            return Ontology
        if name == "OntologyPruner":
            return OntologyPruner
        raise AttributeError(name)

    onto_mod.__getattr__ = _onto_getattr
    sys.modules["deeponto.onto"] = onto_mod

    return deeponto_mod


def test_importing_prune_ontology_does_not_touch_deeponto_onto():
    fake_deeponto = _install_fake_deeponto()
    assert fake_deeponto._jvm_started is False

    sys.modules.pop("benchmark.prune_ontology", None)
    mod = importlib.import_module("benchmark.prune_ontology")

    assert fake_deeponto._jvm_started is False
    assert mod.Ontology is None
    assert mod.OntologyPruner is None

    mod.ensure_jvm("4g")

    assert fake_deeponto._jvm_started is True
    assert mod.Ontology is not None
    assert mod.OntologyPruner is not None
    onto = mod.Ontology("/fake/path.owl")
    assert onto.owl_path == "/fake/path.owl"
