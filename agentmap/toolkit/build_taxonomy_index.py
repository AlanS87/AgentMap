from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, TYPE_CHECKING

from deeponto import init_jvm

from toolkit.build_concept_cards import (
    get_entity_iri,
    get_named_children,
    get_named_parents,
    get_owl_class_by_iri,
)

if TYPE_CHECKING:
    # Only imported for type checkers / IDEs. At runtime these names are
    # bound lazily by `ensure_jvm()` below — see the note there for why.
    from deeponto.onto import Ontology
    from deeponto.onto.taxonomy import OntologyTaxonomy


_JVM_INITIALIZED = False

# Bound lazily by ensure_jvm(), once the JVM is confirmed running.
Ontology = None
OntologyTaxonomy = None


def ensure_jvm(memory: str = "8g") -> None:
    """
    Starts the JVM (if not already started) and *only then* imports
    `deeponto.onto` / `deeponto.onto.taxonomy`.

    Why this order matters: `deeponto.onto.ontology` runs a
    JVM-already-started check at *import time*, and if the JVM isn't
    running yet it interactively asks for the JVM memory allocation via
    `click.prompt(...)`. That's harmless in a notebook/terminal, but in
    any non-interactive context — a SLURM batch job, CI, `nohup`, a
    piped/redirected stdin — there's no TTY to answer from, and
    `click.prompt` raises `click.exceptions.Abort` immediately,
    crashing the job before any of our own code runs.

    Calling `init_jvm(memory)` before the *first* `from deeponto.onto
    import ...` anywhere in the process avoids the prompt entirely: by
    the time `deeponto.onto` is imported, the JVM is already up, so its
    module-level check finds nothing to ask about.
    """
    global _JVM_INITIALIZED, Ontology, OntologyTaxonomy

    if not _JVM_INITIALIZED:
        init_jvm(memory)
        _JVM_INITIALIZED = True

    if Ontology is None:
        from deeponto.onto import Ontology as _Ontology
        from deeponto.onto.taxonomy import OntologyTaxonomy as _OntologyTaxonomy

        Ontology = _Ontology
        OntologyTaxonomy = _OntologyTaxonomy


def save_json(data: Any, output_path: str) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved JSON to: {output_file}")


def load_json(input_path: str) -> Any:
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_iri_list(values: List[Any]) -> List[str]:
    cleaned: List[str] = []
    seen: Set[str] = set()

    for value in values:
        if value is None:
            continue

        text = str(value).strip()
        if not text:
            continue

        if text in seen:
            continue

        seen.add(text)
        cleaned.append(text)

    return cleaned


@dataclass
class TaxonomyBuildConfig:
    ontology_name: str
    owl_path: str
    output_root: str
    jvm_memory: str = "8g"


@dataclass
class TaxonomyBuildPaths:
    taxonomy_dir: str
    taxonomy_file: str
    meta_file: str


@dataclass
class TaxonomyBuildResult:
    ontology_name: str
    taxonomy_index: Dict[str, Dict[str, List[str]]]
    paths: TaxonomyBuildPaths


class TaxonomyIndexBuilder:
    """
    Build a taxonomy index for the whole ontology.

    Output structure:
    {
        concept_iri: {
            "parents": [...],
            "children": [...],
            "siblings": [...]
        }
    }

    Parent/child relations are read directly from each class's *asserted*
    subclass axioms (`onto.get_asserted_parents`/`get_asserted_children`,
    the same helpers `toolkit/build_concept_cards.py` uses) rather than
    from DeepOnto's `deeponto.onto.taxonomy.OntologyTaxonomy`, which was
    used here originally. That class enriches the hierarchy via an OWL
    reasoner and then looks up an `rdfs:label` for every resulting node
    via `onto.get_owl_object(iri)` — which raises an uncaught `KeyError`
    for any IRI the reasoner returns that isn't a "real" declared entity
    in this ontology's own signature. This is not a hypothetical edge
    case: OBO ontologies routinely reference terms from other ontologies
    they don't bundle (e.g. DOID referencing a CHEBI IRI in a subclass
    axiom without including CHEBI itself), and DeepOnto 0.9.3 does not
    guard against it — the whole process crashes with no Python
    traceback pointing at the actual cause beyond a bare KeyError deep in
    its own internals. AgentMap never reads the label DeepOnto's
    OntologyTaxonomy computes in the first place (labels come from the
    concept cards, not from here), so building the hierarchy this way
    both sidesteps the crash entirely and drops a computation this code
    never used.
    """

    def __init__(self, config: TaxonomyBuildConfig):
        self.config = config

    def load_ontology(self) -> Ontology:
        ensure_jvm(self.config.jvm_memory)
        print(f"Loading ontology from: {self.config.owl_path}")
        return Ontology(self.config.owl_path)

    def get_all_class_iris(self, onto: Ontology) -> List[str]:
        """
        Try to get all class IRIs from the ontology object.
        This is intentionally kept simple and explicit.
        """
        class_iris: List[str] = []

        # DeepOnto ontology objects typically expose owl_classes.
        # We keep this logic defensive in case of minor version differences.
        if hasattr(onto, "owl_classes"):
            for cls in onto.owl_classes:
                iri = str(cls)
                class_iris.append(iri)

        class_iris = clean_iri_list(class_iris)

        if not class_iris:
            raise ValueError(
                "No class IRIs were extracted from the ontology. "
                "Please verify the ontology content and DeepOnto version."
            )

        return sorted(class_iris)

    def _get_parents(self, onto: Ontology, owl_class: Any) -> List[str]:
        return clean_iri_list([get_entity_iri(p) for p in get_named_parents(onto, owl_class)])

    def _get_children(self, onto: Ontology, owl_class: Any) -> List[str]:
        return clean_iri_list([get_entity_iri(c) for c in get_named_children(onto, owl_class)])

    def _build_siblings(
        self,
        concept_iri: str,
        parent_iris: List[str],
        parent_to_children: Dict[str, List[str]],
    ) -> List[str]:
        siblings: List[str] = []

        for parent_iri in parent_iris:
            for child_iri in parent_to_children.get(parent_iri, []):
                if child_iri != concept_iri:
                    siblings.append(child_iri)

        return clean_iri_list(siblings)

    def build_taxonomy_index(
        self,
        onto: Ontology,
    ) -> Dict[str, Dict[str, List[str]]]:
        print("Extracting all class IRIs...")
        all_class_iris = self.get_all_class_iris(onto)
        print(f"Found {len(all_class_iris)} class IRIs.")

        print("Collecting parent and child relations (asserted axioms)...")
        taxonomy_index: Dict[str, Dict[str, List[str]]] = {}
        parent_to_children: Dict[str, List[str]] = {}
        num_missing_owl_class = 0

        for i, concept_iri in enumerate(all_class_iris, start=1):
            if i % 500 == 0:
                print(f"Processed {i}/{len(all_class_iris)} concepts...")

            owl_class = get_owl_class_by_iri(onto, concept_iri)
            if owl_class is None:
                num_missing_owl_class += 1
                parents, children = [], []
            else:
                parents = self._get_parents(onto, owl_class)
                children = self._get_children(onto, owl_class)

            taxonomy_index[concept_iri] = {
                "parents": parents,
                "children": children,
                "siblings": [],
            }

            for parent_iri in parents:
                if parent_iri not in parent_to_children:
                    parent_to_children[parent_iri] = []
                parent_to_children[parent_iri].append(concept_iri)

        print(f"Missing OWL class count: {num_missing_owl_class}")

        print("Building sibling relations...")
        for concept_iri, record in taxonomy_index.items():
            siblings = self._build_siblings(
                concept_iri=concept_iri,
                parent_iris=record["parents"],
                parent_to_children=parent_to_children,
            )
            record["siblings"] = siblings

        return taxonomy_index

    def build_output_paths(self) -> TaxonomyBuildPaths:
        taxonomy_dir = Path(self.config.output_root) / self.config.ontology_name / "taxonomy"
        taxonomy_dir.mkdir(parents=True, exist_ok=True)

        return TaxonomyBuildPaths(
            taxonomy_dir=str(taxonomy_dir),
            taxonomy_file=str(taxonomy_dir / f"{self.config.ontology_name}_taxonomy_index.json"),
            meta_file=str(taxonomy_dir / f"{self.config.ontology_name}_taxonomy_meta.json"),
        )

    def outputs_exist(self) -> bool:
        paths = self.build_output_paths()
        return (
            Path(paths.taxonomy_file).exists()
            and Path(paths.meta_file).exists()
        )

    def run(self) -> TaxonomyBuildResult:
        print("Step 1: Loading ontology...")
        onto = self.load_ontology()

        print("Step 2: Building taxonomy index from asserted parent/child axioms...")
        taxonomy_index = self.build_taxonomy_index(onto)

        paths = self.build_output_paths()

        save_json(taxonomy_index, paths.taxonomy_file)

        num_nodes = len(taxonomy_index)
        num_parent_links = sum(len(v["parents"]) for v in taxonomy_index.values())
        num_child_links = sum(len(v["children"]) for v in taxonomy_index.values())
        num_sibling_links = sum(len(v["siblings"]) for v in taxonomy_index.values())

        meta = {
            "created_at": utc_now_iso(),
            "ontology_name": self.config.ontology_name,
            "owl_path": self.config.owl_path,
            "taxonomy_dir": paths.taxonomy_dir,
            "taxonomy_file": paths.taxonomy_file,
            "meta_file": paths.meta_file,
            "num_nodes": num_nodes,
            "num_parent_links": num_parent_links,
            "num_child_links": num_child_links,
            "num_sibling_links": num_sibling_links,
            "note": "Taxonomy index is built for the whole ontology.",
        }
        save_json(meta, paths.meta_file)

        print(f"Saved taxonomy index for {num_nodes} concepts.")

        return TaxonomyBuildResult(
            ontology_name=self.config.ontology_name,
            taxonomy_index=taxonomy_index,
            paths=paths,
        )

    def ensure_built(self, rebuild: bool = False) -> TaxonomyBuildResult:
        paths = self.build_output_paths()

        if not rebuild and self.outputs_exist():
            print(f"Taxonomy resources already exist for ontology: {self.config.ontology_name}")
            taxonomy_index = load_json(paths.taxonomy_file)
            return TaxonomyBuildResult(
                ontology_name=self.config.ontology_name,
                taxonomy_index=taxonomy_index,
                paths=paths,
            )

        return self.run()

# NOTE: this module is invoked programmatically by
# pipeline/stage1_prepare_candidates.py using paths and options from the
# unified YAML config (see configs/pipeline.example.yaml). There is no
# standalone demo `main()` here on purpose, so the module has no
# hardcoded example ontology/output paths.
