"""
Step 4 — prune the ontology and derive subsumption ground truth.

Corresponds to the paper's ontology transformation step:
    "For source concepts assigned to the subsumption benchmark, the
     equivalent target concepts remain present in the original ontology
     ... To obtain a unique ground truth, all target concepts
     participating in equivalence mappings are removed from the target
     ontology. Their child concepts are subsequently reattached to the
     removed concepts' parent nodes, preserving the taxonomy structure."
     "... the benchmark-supported subsumption correspondence becomes the
     nearest valid ancestor of the source concept."

Concretely, for each source concept's deleted target(s) (from Step 2,
filtered by Step 3), this module:
    1. looks up each deleted target's *asserted parents* in the
       original (pre-pruning) ontology — the union of those parents,
       across all of a source concept's deleted targets, becomes its
       ground-truth subsumption reference set;
    2. prunes every deleted target concept out of the ontology via
       DeepOnto's `OntologyPruner` (which reattaches children to
       parents automatically, preserving the taxonomy);
    3. reloads the pruned ontology to verify the targeted concepts are
       actually gone.

Import-order note: like `toolkit/build_concept_cards.py` in the
AgentMap package, `deeponto.onto` runs a JVM-already-started check at
*import time* and interactively prompts for JVM memory if it isn't —
which raises `click.exceptions.Abort` in any non-interactive context
(a batch job, no TTY). `Ontology`/`OntologyPruner` are therefore bound
lazily by `ensure_jvm()`, called before they're first used, rather than
imported at module load time.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Set, Tuple

import pandas as pd

from deeponto import init_jvm

if TYPE_CHECKING:
    from deeponto.onto import Ontology, OntologyPruner


_JVM_INITIALIZED = False
Ontology = None
OntologyPruner = None


def ensure_jvm(memory: str = "8g") -> None:
    """See the module docstring for why this must run before the first
    `from deeponto.onto import ...` anywhere in the process."""
    global _JVM_INITIALIZED, Ontology, OntologyPruner

    if not _JVM_INITIALIZED:
        init_jvm(memory)
        _JVM_INITIALIZED = True

    if Ontology is None:
        from deeponto.onto import Ontology as _Ontology
        from deeponto.onto import OntologyPruner as _OntologyPruner

        Ontology = _Ontology
        OntologyPruner = _OntologyPruner


def _parse_possible_list_cell(value) -> List[str]:
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return [str(v).strip().strip("'").strip('"') for v in value if str(v).strip()]

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    return [str(v).strip().strip("'").strip('"') for v in parsed if str(v).strip()]
            except Exception:
                pass
        return [value.strip().strip("'").strip('"')]

    text = str(value).strip()
    return [text] if text else []


def _class_exists(onto, class_iri: str) -> bool:
    try:
        onto.get_owl_object(class_iri)
        return True
    except Exception:
        return False


def _count_classes(onto) -> int:
    classes = onto.owl_classes
    return len(list(classes())) if callable(classes) else len(classes)


def _get_asserted_parent_iris(onto, class_iri: str) -> List[str]:
    try:
        cl = onto.get_owl_object(class_iri)
    except Exception:
        print(f"[step4][warning] Cannot resolve class IRI in ontology: {class_iri}")
        return []

    try:
        parents = onto.get_asserted_parents(cl)
    except Exception:
        print(f"[step4][warning] Failed to get parents for class: {class_iri}")
        return []

    parent_iris: List[str] = []
    for p in parents:
        try:
            parent_iris.append(str(p.getIRI()))
        except Exception:
            pass
    return sorted(set(parent_iris))


class SubsumptionOntologyPruner:
    """
    Loads `input_owl_path`, reads a deletion table (src concept ->
    deleted target concept(s)), derives each source concept's
    ground-truth subsumption reference set from the *original*
    ontology's asserted parents, prunes the deleted targets out, and
    saves both the pruned ontology and the reference table.
    """

    def __init__(
        self,
        input_owl_path: str,
        deletion_table_path: str,
        output_owl_path: str,
        output_reference_table_path: str,
        src_col: str = "src concept",
        deleted_tgt_col: str = "deleted tgt concept",
        jvm_memory: str = "8g",
    ) -> None:
        self.input_owl_path = Path(input_owl_path)
        self.deletion_table_path = Path(deletion_table_path)
        self.output_owl_path = Path(output_owl_path)
        self.output_reference_table_path = Path(output_reference_table_path)
        self.src_col = src_col
        self.deleted_tgt_col = deleted_tgt_col
        self.jvm_memory = jvm_memory

        self.onto = None
        self.df: pd.DataFrame | None = None

    def load(self) -> None:
        if not self.input_owl_path.exists():
            raise FileNotFoundError(f"OWL file not found: {self.input_owl_path}")
        if not self.deletion_table_path.exists():
            raise FileNotFoundError(f"Deletion table not found: {self.deletion_table_path}")

        ensure_jvm(self.jvm_memory)
        self.onto = Ontology(str(self.input_owl_path))

        suffix = self.deletion_table_path.suffix.lower()
        if suffix == ".csv":
            self.df = pd.read_csv(self.deletion_table_path)
        elif suffix in {".tsv", ".txt"}:
            self.df = pd.read_csv(self.deletion_table_path, sep="\t")
        elif suffix in {".xlsx", ".xls"}:
            self.df = pd.read_excel(self.deletion_table_path)
        else:
            raise ValueError(f"Unsupported table format: {suffix}")

        required_cols = {self.src_col, self.deleted_tgt_col}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        self.df = self.df[[self.src_col, self.deleted_tgt_col]].copy()
        self.df = self.df.dropna(subset=[self.src_col, self.deleted_tgt_col])
        self.df[self.src_col] = self.df[self.src_col].astype(str).str.strip()
        self.df[self.deleted_tgt_col] = self.df[self.deleted_tgt_col].apply(_parse_possible_list_cell)
        self.df = self.df.explode(self.deleted_tgt_col)
        self.df[self.deleted_tgt_col] = self.df[self.deleted_tgt_col].astype(str).str.strip()
        self.df = self.df[
            (self.df[self.src_col] != "")
            & (self.df[self.deleted_tgt_col] != "")
            & (self.df[self.deleted_tgt_col] != "nan")
        ].copy()
        self.df = self.df.drop_duplicates().reset_index(drop=True)

        print(f"[step4] Loaded {len(self.df)} src-target deletion pairs after normalization.")

    def build_reference_table(self) -> pd.DataFrame:
        assert self.df is not None

        src_to_deleted: Dict[str, Set[str]] = {}
        for _, row in self.df.iterrows():
            src_to_deleted.setdefault(row[self.src_col], set()).add(row[self.deleted_tgt_col])

        records = []
        for src, deleted_tgts in src_to_deleted.items():
            parent_set: Set[str] = set()
            for tgt in deleted_tgts:
                direct_parents = _get_asserted_parent_iris(self.onto, tgt)
                if not direct_parents:
                    print(f"[step4][warning] No asserted parent found for deleted target: {tgt}")
                parent_set.update(direct_parents)

            records.append({
                "src concept": src,
                "deleted tgt concepts": sorted(deleted_tgts),
                "subsumption references": sorted(parent_set),
                "n_deleted_tgt_concepts": len(deleted_tgts),
                "n_reference_parents": len(parent_set),
            })

        return pd.DataFrame(records)

    def _collect_prunable_iris(self) -> Tuple[List[str], List[str]]:
        assert self.df is not None
        all_iris = sorted(set(self.df[self.deleted_tgt_col].tolist()))
        existing = [i for i in all_iris if _class_exists(self.onto, i)]
        missing = [i for i in all_iris if not _class_exists(self.onto, i)]
        return existing, missing

    def prune_ontology(self) -> List[str]:
        existing_iris, missing_iris = self._collect_prunable_iris()

        print(f"[step4] Concepts requested for pruning: {len(existing_iris) + len(missing_iris)}")
        print(f"[step4] Found in ontology and prunable: {len(existing_iris)}")
        print(f"[step4] Missing from ontology: {len(missing_iris)}")
        if missing_iris:
            print(f"[step4] First 20 missing IRIs: {missing_iris[:20]}")
        if not existing_iris:
            raise ValueError("No valid concepts found for pruning in the ontology.")

        pruner = OntologyPruner(self.onto)
        pruner.prune(existing_iris)

        self.output_owl_path.parent.mkdir(parents=True, exist_ok=True)
        pruner.save_onto(str(self.output_owl_path))

        return existing_iris

    def verify_pruning(self, removed_iris: List[str]) -> None:
        print("[step4] Verifying pruning by reloading the saved ontology...")
        pruned_onto = Ontology(str(self.output_owl_path))

        still_exists = [i for i in removed_iris if _class_exists(pruned_onto, i)]
        removed_ok = len(removed_iris) - len(still_exists)

        print(f"[step4] Successfully removed: {removed_ok} / {len(removed_iris)}")
        if still_exists:
            print(f"[step4][warning] Still present after pruning (first 20): {still_exists[:20]}")

    def save_reference_table(self, ref_df: pd.DataFrame) -> None:
        self.output_reference_table_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = self.output_reference_table_path.suffix.lower()
        if suffix == ".csv":
            ref_df.to_csv(self.output_reference_table_path, index=False)
        elif suffix in {".xlsx", ".xls"}:
            ref_df.to_excel(self.output_reference_table_path, index=False)
        elif suffix == ".json":
            ref_df.to_json(self.output_reference_table_path, orient="records", indent=2, force_ascii=False)
        else:
            raise ValueError("Unsupported output format. Use .csv, .xlsx, or .json")

    def run(self) -> pd.DataFrame:
        self.load()

        original_count = _count_classes(self.onto)
        print(f"[step4] Original ontology class count: {original_count}")

        ref_df = self.build_reference_table()
        self.save_reference_table(ref_df)

        removed = self.prune_ontology()

        pruned_onto = Ontology(str(self.output_owl_path))
        pruned_count = _count_classes(pruned_onto)
        print(f"[step4] Pruned ontology class count: {pruned_count} (removed {original_count - pruned_count})")

        self.verify_pruning(removed)
        print(f"[step4] Saved pruned ontology: {self.output_owl_path}")
        print(f"[step4] Saved subsumption reference table: {self.output_reference_table_path}")

        return ref_df


def prune_ontology(
    input_owl_path: str,
    deletion_table_path: str,
    output_owl_path: str,
    output_reference_table_path: str,
    src_col: str = "src concept",
    deleted_tgt_col: str = "deleted tgt concept",
    jvm_memory: str = "8g",
) -> pd.DataFrame:
    builder = SubsumptionOntologyPruner(
        input_owl_path=input_owl_path,
        deletion_table_path=deletion_table_path,
        output_owl_path=output_owl_path,
        output_reference_table_path=output_reference_table_path,
        src_col=src_col,
        deleted_tgt_col=deleted_tgt_col,
        jvm_memory=jvm_memory,
    )
    return builder.run()
