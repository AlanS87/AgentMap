from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from deeponto import init_jvm
from urllib.parse import unquote
import re

if TYPE_CHECKING:
    # Only imported for type checkers / IDEs. At runtime this name is
    # bound lazily by `ensure_jvm()` below — see the note there for why.
    from deeponto.onto import Ontology


LABEL_IRI = "http://www.w3.org/2000/01/rdf-schema#label"

SYNONYM_IRIS = [
    "http://www.geneontology.org/formats/oboInOwl#hasSynonym",
    "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
    "http://www.w3.org/2004/02/skos/core#exactMatch",
    "http://www.ebi.ac.uk/efo/alternative_term",
    "http://www.orpha.net/ORDO/Orphanet_#symbol",
    "http://purl.org/sig/ont/fma/synonym",
    "http://www.w3.org/2004/02/skos/core#prefLabel",
    "http://www.w3.org/2004/02/skos/core#altLabel",
    "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#P108",
    "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#P90",
]

MAX_PARENT_LABELS = 10
MAX_CHILD_LABELS = 10

_JVM_INITIALIZED = False

# Bound lazily by ensure_jvm(), once the JVM is confirmed running.
Ontology = None


def ensure_jvm(memory: str = "8g") -> None:
    """
    Starts the JVM (if not already started) and *only then* imports
    `deeponto.onto`.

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
    global _JVM_INITIALIZED, Ontology

    if not _JVM_INITIALIZED:
        init_jvm(memory)
        _JVM_INITIALIZED = True

    if Ontology is None:
        from deeponto.onto import Ontology as _Ontology

        Ontology = _Ontology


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


def clean_text_list(values: List[Any]) -> List[str]:
    cleaned: List[str] = []
    seen = set()

    for value in values:
        if value is None:
            continue

        text = str(value).strip()
        if not text:
            continue

        key = text.lower()
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(text)

    return cleaned


def extract_label_from_iri(iri: str) -> str:
    iri = str(iri).strip()

    if iri.startswith("<") and iri.endswith(">"):
        iri = iri[1:-1].strip()

    if "#" in iri:
        text = iri.rsplit("#", 1)[-1]
    else:
        text = iri.rstrip("/").rsplit("/", 1)[-1]

    text = unquote(text)
    text = text.replace("_", " ")
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def limit_text_list(values: List[Any], max_items: int) -> List[str]:
    return clean_text_list(values)[:max_items]


def get_entity_iri(entity: Any) -> str:
    if entity is None:
        return ""

    if hasattr(entity, "getIRI"):
        iri = str(entity.getIRI()).strip()
    elif hasattr(entity, "get_iri"):
        iri = str(entity.get_iri()).strip()
    elif hasattr(entity, "iri"):
        iri = str(entity.iri).strip()
    else:
        iri = str(entity).strip()

    if iri.startswith("<") and iri.endswith(">"):
        iri = iri[1:-1].strip()

    return iri


def get_owl_class_by_iri(onto: Ontology, iri: str) -> Optional[Any]:
    owl_classes = getattr(onto, "owl_classes", None)

    if isinstance(owl_classes, dict):
        return owl_classes.get(iri)

    return None


def get_named_parents(onto: Ontology, owl_class: Any) -> List[Any]:
    if hasattr(onto, "get_asserted_parents"):
        try:
            return list(onto.get_asserted_parents(owl_class, named_only=True))
        except TypeError:
            return list(onto.get_asserted_parents(owl_class))

    if hasattr(onto, "get_parents"):
        try:
            return list(onto.get_parents(owl_class, named_only=True))
        except TypeError:
            return list(onto.get_parents(owl_class))

    return []


def get_named_children(onto: Ontology, owl_class: Any) -> List[Any]:
    if hasattr(onto, "get_asserted_children"):
        try:
            return list(onto.get_asserted_children(owl_class, named_only=True))
        except TypeError:
            return list(onto.get_asserted_children(owl_class))

    if hasattr(onto, "get_children"):
        try:
            return list(onto.get_children(owl_class, named_only=True))
        except TypeError:
            return list(onto.get_children(owl_class))

    return []


@dataclass
class CardBuildPaths:
    cards_file: str
    global_index_file: str
    meta_file: str


@dataclass
class CardBuildResult:
    paths: CardBuildPaths
    concept_cards: Optional[Dict[str, Dict[str, Any]]] = None
    global_index: Optional[List[Dict[str, Any]]] = None
    built: bool = False
    meta: Optional[Dict[str, Any]] = None


@dataclass
class CardBuildConfig:
    ontology_name: str
    owl_path: str
    output_root: str
    jvm_memory: str = "8g"


@dataclass
class ConceptCard:
    iri: str
    label: str
    labels: List[str]
    synonyms: List[str]
    definition: str = ""
    parents: Optional[List[str]] = None
    children: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if data["parents"] is None:
            data["parents"] = []
        if data["children"] is None:
            data["children"] = []
        return data


@dataclass
class GlobalIndexEntry:
    row_id: int
    concept_iri: str
    label: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConceptCardBuilder:
    """
    Build concept cards for the whole ontology.

    Concept cards store natural language information:
    label, labels, synonyms, parents, children.

    Global index only stores row_id, concept_iri, and label.
    Embedding text should be constructed later in the preparation pipeline.
    """

    def __init__(self, config: CardBuildConfig):
        self.config = config

    def load_ontology(self) -> Ontology:
        ensure_jvm(self.config.jvm_memory)
        print(f"Loading ontology from: {self.config.owl_path}")
        return Ontology(self.config.owl_path)

    def build_label_and_synonym_lookups(
        self,
        onto: Ontology,
    ) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, List[str]]]:
        label_index, _ = onto.build_annotation_index([LABEL_IRI])
        synonym_index, _ = onto.build_annotation_index(SYNONYM_IRIS)

        owl_classes = getattr(onto, "owl_classes", None)
        if isinstance(owl_classes, dict):
            class_iris = set(owl_classes.keys())
        else:
            class_iris = set()

        all_iris = sorted(set(label_index.keys()) | set(synonym_index.keys()) | class_iris)

        label_lookup: Dict[str, str] = {}
        labels_lookup: Dict[str, List[str]] = {}
        synonyms_lookup: Dict[str, List[str]] = {}

        for iri in all_iris:
            raw_labels = list(label_index.get(iri, set()))
            raw_synonyms = list(synonym_index.get(iri, set()))

            labels = clean_text_list(raw_labels)
            synonyms = clean_text_list(raw_synonyms)

            if not labels:
                fallback_label = extract_label_from_iri(iri)
                if not fallback_label:
                    continue
                labels = [fallback_label]

            label = labels[0]
            synonyms = [s for s in synonyms if s.lower() != label.lower()]

            label_lookup[iri] = label
            labels_lookup[iri] = labels
            synonyms_lookup[iri] = synonyms

        return label_lookup, labels_lookup, synonyms_lookup

    def get_parent_labels(
        self,
        onto: Ontology,
        owl_class: Any,
        label_lookup: Dict[str, str],
    ) -> List[str]:
        parent_labels: List[str] = []

        raw_parents = get_named_parents(onto, owl_class)

        for parent in raw_parents:
            parent_iri = get_entity_iri(parent)
            parent_label = label_lookup.get(parent_iri, "").strip()

            if parent_label:
                parent_labels.append(parent_label)

            if len(clean_text_list(parent_labels)) >= MAX_PARENT_LABELS:
                break

        return limit_text_list(parent_labels, MAX_PARENT_LABELS)

    def get_child_labels(
        self,
        onto: Ontology,
        owl_class: Any,
        label_lookup: Dict[str, str],
    ) -> List[str]:
        child_labels: List[str] = []

        raw_children = get_named_children(onto, owl_class)

        for child in raw_children:
            child_iri = get_entity_iri(child)
            child_label = label_lookup.get(child_iri, "").strip()

            if child_label:
                child_labels.append(child_label)

            if len(clean_text_list(child_labels)) >= MAX_CHILD_LABELS:
                break

        return limit_text_list(child_labels, MAX_CHILD_LABELS)

    def build_concept_cards(self, onto: Ontology) -> Dict[str, Dict[str, Any]]:
        label_lookup, labels_lookup, synonyms_lookup = self.build_label_and_synonym_lookups(onto)

        concept_cards: Dict[str, Dict[str, Any]] = {}

        num_missing_owl_class = 0
        num_parent_failures = 0
        num_child_failures = 0

        for iri in sorted(label_lookup.keys()):
            label = label_lookup[iri]
            labels = labels_lookup[iri]
            synonyms = synonyms_lookup[iri]

            parents: List[str] = []
            children: List[str] = []

            owl_class = get_owl_class_by_iri(onto, iri)

            if owl_class is None:
                num_missing_owl_class += 1
            else:
                try:
                    parents = self.get_parent_labels(
                        onto=onto,
                        owl_class=owl_class,
                        label_lookup=label_lookup,
                    )
                except Exception as e:
                    num_parent_failures += 1
                    print(f"Warning: failed to get parents for {iri}: {e}")

                try:
                    children = self.get_child_labels(
                        onto=onto,
                        owl_class=owl_class,
                        label_lookup=label_lookup,
                    )
                except Exception as e:
                    num_child_failures += 1
                    print(f"Warning: failed to get children for {iri}: {e}")

            card = ConceptCard(
                iri=iri,
                label=label,
                labels=labels,
                synonyms=synonyms,
                definition="",
                parents=parents,
                children=children,
            )

            concept_cards[iri] = card.to_dict()

        print(f"Built {len(concept_cards)} concept cards.")
        print(f"Missing OWL class count: {num_missing_owl_class}")
        print(f"Parent extraction failure count: {num_parent_failures}")
        print(f"Child extraction failure count: {num_child_failures}")

        return concept_cards

    def build_global_index(
        self,
        concept_cards: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        sorted_iris = sorted(concept_cards.keys())
        global_index: List[Dict[str, Any]] = []

        for row_id, iri in enumerate(sorted_iris):
            card = concept_cards[iri]
            label = str(card.get("label", "")).strip()

            if not label:
                raise ValueError(f"Empty label found for IRI {iri}.")

            entry = GlobalIndexEntry(
                row_id=row_id,
                concept_iri=iri,
                label=label,
            )
            global_index.append(entry.to_dict())

        return global_index

    def build_output_paths(self) -> Tuple[Path, Path, Path]:
        cards_dir = Path(self.config.output_root) / self.config.ontology_name / "cards"
        cards_dir.mkdir(parents=True, exist_ok=True)

        cards_file = cards_dir / f"{self.config.ontology_name}_concept_cards.json"
        global_index_file = cards_dir / f"{self.config.ontology_name}_global_index.json"
        meta_file = cards_dir / f"{self.config.ontology_name}_cards_meta.json"

        return cards_file, global_index_file, meta_file

    def run(self) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], str, str]:
        print("Step 1: Loading ontology...")
        onto = self.load_ontology()

        print("Step 2: Building concept cards for the whole ontology...")
        concept_cards = self.build_concept_cards(onto)

        print("Step 3: Building global index...")
        global_index = self.build_global_index(concept_cards)

        cards_file, global_index_file, meta_file = self.build_output_paths()

        save_json(concept_cards, str(cards_file))
        save_json(global_index, str(global_index_file))

        meta = {
            "created_at": utc_now_iso(),
            "ontology_name": self.config.ontology_name,
            "owl_path": self.config.owl_path,
            "num_concept_cards": len(concept_cards),
            "num_global_index_entries": len(global_index),
            "max_parent_labels": MAX_PARENT_LABELS,
            "max_child_labels": MAX_CHILD_LABELS,
            "cards_file": cards_file.name,
            "global_index_file": global_index_file.name,
            "note": (
                "Concept cards are built for the whole ontology. "
                "Parents and children are stored as natural language labels only. "
                "Global index only stores row_id, concept_iri, and label. "
                "Embedding text should be constructed later in the preparation pipeline."
            ),
        }
        save_json(meta, str(meta_file))

        print(f"Saved {len(concept_cards)} concept cards.")
        print(f"Saved {len(global_index)} global index entries.")

        return concept_cards, global_index, str(cards_file), str(global_index_file)

    def ensure_built(self, rebuild: bool = False) -> CardBuildResult:
        cards_file, global_index_file, meta_file = self.build_output_paths()

        paths = CardBuildPaths(
            cards_file=str(cards_file),
            global_index_file=str(global_index_file),
            meta_file=str(meta_file),
        )

        if cards_file.exists() and global_index_file.exists() and meta_file.exists() and not rebuild:
            print(f"Card resources already exist for {self.config.ontology_name}, skipping rebuild.")
            meta = load_json(str(meta_file))
            return CardBuildResult(
                paths=paths,
                concept_cards=None,
                global_index=None,
                built=False,
                meta=meta,
            )

        concept_cards, global_index, _, _ = self.run()
        meta = load_json(str(meta_file))

        return CardBuildResult(
            paths=paths,
            concept_cards=concept_cards,
            global_index=global_index,
            built=True,
            meta=meta,
        )

# NOTE: this module is invoked programmatically by
# pipeline/stage1_prepare_candidates.py using paths and options from the
# unified YAML config (see configs/pipeline.example.yaml). There is no
# standalone demo `main()` here on purpose, so the module has no
# hardcoded example ontology/output paths.
