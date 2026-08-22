"""
Stage 1 — Data Preprocessing and Candidate Retrieval.

Builds, for the src/tgt ontology pair:
    1. concept cards + global index         (toolkit.build_concept_cards)
    2. embedding-input text + vectors        (toolkit.build_embeddings)
    3. target-ontology taxonomy index        (toolkit.build_taxonomy_index)
    4. a large per-source candidate pool C+  (toolkit.global_retriever)

...for every SrcEntity IRI listed in `project.reference_table_path`
(or, when `project.exhaustive_src` is true, every concept in the
source ontology — traditional exhaustive OM matching over two full
ontologies, rather than a pre-selected HOM benchmark test set).

Output: every resource path is written to `<output_root>/manifest.json`,
which Stage 2 / Stage 3 / evaluation read from — no path is ever
re-derived or re-hardcoded downstream.

This stage does not read or use the gold TgtEntity / relation columns
of the reference table at all — only the SrcEntity column (when one is
used), purely to know which source concepts to retrieve candidates for.

Usage:
    python -m pipeline.stage1_prepare_candidates --config configs/pipeline.example.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from pipeline.config import (
    PipelineConfig,
    Stage1Config,
    ProjectConfig,
    build_pipeline_config,
    load_json,
    save_json,
    update_manifest,
)
from toolkit.build_concept_cards import CardBuildConfig, ConceptCardBuilder
from toolkit.build_embeddings import EmbeddingConfig, EmbeddingBuilder
from toolkit.build_taxonomy_index import TaxonomyBuildConfig, TaxonomyIndexBuilder
from toolkit.global_retriever import RetrieverConfig, GlobalRetriever


# =========================
# Small helpers
# =========================

def load_table(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table format: {suffix}")


def load_test_src_iris(reference_table_path: str, src_col: str) -> List[str]:
    df = load_table(reference_table_path)
    if src_col not in df.columns:
        raise ValueError(
            f"Column '{src_col}' not found in reference table. "
            f"Available columns: {list(df.columns)}"
        )

    src_iris: List[str] = []
    seen = set()
    for value in df[src_col].tolist():
        if pd.isna(value):
            continue
        iri = str(value).strip()
        if iri and iri not in seen:
            seen.add(iri)
            src_iris.append(iri)

    if not src_iris:
        raise ValueError(f"No valid IRIs found in column '{src_col}'.")
    return src_iris


ALLOWED_EMBEDDING_FIELDS = {"label", "synonyms", "parents", "children", "definition"}


def validate_embedding_fields(fields: List[str], name: str) -> List[str]:
    if not fields:
        raise ValueError(f"{name} cannot be empty. At least ['label'] is required.")
    if "label" not in fields:
        raise ValueError(f"{name} must contain 'label'.")
    invalid = [f for f in fields if f not in ALLOWED_EMBEDDING_FIELDS]
    if invalid:
        raise ValueError(f"Invalid fields in {name}: {invalid}. Allowed: {sorted(ALLOWED_EMBEDDING_FIELDS)}")
    seen, out = set(), []
    for f in fields:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def normalise_card_value(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    if isinstance(value, list):
        out, seen = [], set()
        for item in value:
            text = str(item).strip() if item is not None else ""
            if text and text.lower() not in seen:
                seen.add(text.lower())
                out.append(text)
        return out
    text = str(value).strip()
    return [text] if text else []


def build_embedding_text_from_card(card: Dict[str, Any], fields: List[str]) -> str:
    parts: List[str] = []
    for f in fields:
        values = normalise_card_value(card.get(f))
        if not values:
            continue
        if f == "label":
            parts.append(f"Label: {values[0]}")
        elif f == "synonyms":
            parts.append(f"Synonyms: {'; '.join(values)}")
        elif f == "parents":
            parts.append(f"Parents: {'; '.join(values)}")
        elif f == "children":
            parts.append(f"Children: {'; '.join(values)}")
        elif f == "definition":
            parts.append(f"Definition: {' '.join(values)}")
    text = "\n".join(parts).strip()
    if not text:
        raise ValueError(f"Empty embedding text generated for card: {card.get('iri', '')}")
    return text


def build_embedding_index_file(
    cards_file: str,
    global_index_file: str,
    output_path: str,
    fields: List[str],
    ontology_name: str,
) -> str:
    fields = validate_embedding_fields(fields, f"{ontology_name} embedding fields")
    concept_cards = load_json(cards_file)
    global_index = load_json(global_index_file)

    embedding_index: List[Dict[str, Any]] = []
    for item in global_index:
        concept_iri = item["concept_iri"]
        if concept_iri not in concept_cards:
            raise ValueError(f"IRI from global index not found in cards: {concept_iri}")
        card = concept_cards[concept_iri]
        embedding_index.append({
            "row_id": item["row_id"],
            "concept_iri": concept_iri,
            "label": item.get("label", ""),
            "text_fields": fields,
            "text_used": build_embedding_text_from_card(card, fields),
        })

    save_json(embedding_index, output_path)
    print(f"[stage1] Built embedding index for {ontology_name}: {output_path} ({len(embedding_index)} entries)")
    return output_path


# =========================
# Sub-stages
# =========================

def prepare_card_resources(project: ProjectConfig, cfg: Stage1Config) -> Dict[str, str]:
    print("\n=== Stage 1a: concept cards ===")
    src_result = ConceptCardBuilder(
        CardBuildConfig(
            ontology_name=cfg.src_ontology_name,
            owl_path=cfg.src_owl_path,
            output_root=project.output_root,
            jvm_memory=cfg.jvm_memory,
        )
    ).ensure_built(rebuild=cfg.rebuild_cards)

    tgt_result = ConceptCardBuilder(
        CardBuildConfig(
            ontology_name=cfg.tgt_ontology_name,
            owl_path=cfg.tgt_owl_path,
            output_root=project.output_root,
            jvm_memory=cfg.jvm_memory,
        )
    ).ensure_built(rebuild=cfg.rebuild_cards)

    return {
        "src_cards_file": src_result.paths.cards_file,
        "src_global_index_file": src_result.paths.global_index_file,
        "tgt_cards_file": tgt_result.paths.cards_file,
        "tgt_global_index_file": tgt_result.paths.global_index_file,
    }


def prepare_embedding_index_resources(
    project: ProjectConfig, cfg: Stage1Config, card_paths: Dict[str, str]
) -> Dict[str, str]:
    print("\n=== Stage 1b: embedding-input text ===")
    index_dir = Path(project.output_root) / "embedding_indices"
    index_dir.mkdir(parents=True, exist_ok=True)

    src_name = "_".join(cfg.src_embedding_fields)
    tgt_name = "_".join(cfg.tgt_embedding_fields)
    src_path = index_dir / f"{cfg.src_ontology_name}_embedding_index__{src_name}.json"
    tgt_path = index_dir / f"{cfg.tgt_ontology_name}_embedding_index__{tgt_name}.json"

    if cfg.rebuild_embedding_index or not src_path.exists():
        build_embedding_index_file(
            card_paths["src_cards_file"], card_paths["src_global_index_file"],
            str(src_path), cfg.src_embedding_fields, cfg.src_ontology_name,
        )
    if cfg.rebuild_embedding_index or not tgt_path.exists():
        build_embedding_index_file(
            card_paths["tgt_cards_file"], card_paths["tgt_global_index_file"],
            str(tgt_path), cfg.tgt_embedding_fields, cfg.tgt_ontology_name,
        )

    return {"src_embedding_index_file": str(src_path), "tgt_embedding_index_file": str(tgt_path)}


def prepare_embedding_resources(
    project: ProjectConfig, cfg: Stage1Config, embedding_index_paths: Dict[str, str]
) -> Dict[str, str]:
    print("\n=== Stage 1c: embeddings ===")

    def _build(ontology_name: str, index_file: str):
        return EmbeddingBuilder(
            EmbeddingConfig(
                ontology_name=ontology_name,
                output_root=project.output_root,
                global_index_file=index_file,
                model_name=cfg.embedding_model_name,
                batch_size=cfg.embedding_batch_size,
                normalize_embeddings=cfg.normalize_embeddings,
                device=cfg.embedding_device,
            )
        ).ensure_built(rebuild=cfg.rebuild_embeddings)

    src_result = _build(cfg.src_ontology_name, embedding_index_paths["src_embedding_index_file"])
    tgt_result = _build(cfg.tgt_ontology_name, embedding_index_paths["tgt_embedding_index_file"])

    return {
        "src_vectors_file": src_result.paths.vectors_file,
        "tgt_vectors_file": tgt_result.paths.vectors_file,
    }


def prepare_taxonomy_resources(project: ProjectConfig, cfg: Stage1Config) -> Dict[str, str]:
    print("\n=== Stage 1d: target-ontology taxonomy index ===")
    result = TaxonomyIndexBuilder(
        TaxonomyBuildConfig(
            ontology_name=cfg.tgt_ontology_name,
            owl_path=cfg.tgt_owl_path,
            output_root=project.output_root,
            jvm_memory=cfg.jvm_memory,
        )
    ).ensure_built(rebuild=cfg.rebuild_taxonomy)
    return {"tgt_taxonomy_file": result.paths.taxonomy_file}


def load_all_src_iris(src_embedding_index_path: str) -> List[str]:
    """
    For `project.exhaustive_src`: every concept in the source ontology
    that got a card + embedding in Stage 1a/1c, rather than a
    pre-selected `SrcEntity` list from a reference table.
    """
    src_embedding_index = load_json(src_embedding_index_path)
    return [item["concept_iri"] for item in src_embedding_index]


def run_candidate_retrieval(
    project: ProjectConfig,
    cfg: Stage1Config,
    resources: Dict[str, str],
) -> Dict[str, str]:
    print("\n=== Stage 1e: candidate retrieval (large pool C+) ===")

    if project.exhaustive_src:
        test_src_iris = load_all_src_iris(resources["src_embedding_index_file"])
        print(
            f"[stage1] exhaustive_src=true: retrieving candidates for all "
            f"{len(test_src_iris)} src ontology concepts (no reference table restriction)."
        )
    else:
        test_src_iris = load_test_src_iris(project.reference_table_path, project.src_iri_column)
        print(f"[stage1] {len(test_src_iris)} unique src IRIs to retrieve candidates for.")

    src_embedding_index = load_json(resources["src_embedding_index_file"])
    available = {item["concept_iri"] for item in src_embedding_index}
    valid_src_iris = [i for i in test_src_iris if i in available]
    missing_src_iris = [i for i in test_src_iris if i not in available]

    retrieval_dir = Path(project.output_root) / "retrieval"
    retrieval_dir.mkdir(parents=True, exist_ok=True)

    if missing_src_iris:
        with (retrieval_dir / "missing_src_iris_skipped.txt").open("w", encoding="utf-8") as f:
            f.write("\n".join(missing_src_iris) + "\n")
        print(f"[stage1] {len(missing_src_iris)} src IRIs missing from embedding index, skipped.")

    if not valid_src_iris:
        raise ValueError("No valid src IRIs available for retrieval.")

    retriever = GlobalRetriever(
        RetrieverConfig(
            src_vectors_path=resources["src_vectors_file"],
            tgt_vectors_path=resources["tgt_vectors_file"],
            src_index_path=resources["src_embedding_index_file"],
            tgt_index_path=resources["tgt_embedding_index_file"],
            tgt_cards_path=resources["tgt_cards_file"],
            method=cfg.retrieval_method,
            normalize=cfg.normalize_embeddings,
            use_gpu=cfg.retrieval_use_gpu,
            nlist=cfg.retrieval_nlist,
            nprobe=cfg.retrieval_nprobe,
            hnsw_M=cfg.retrieval_hnsw_M,
            hnsw_ef_construction=cfg.retrieval_hnsw_ef_construction,
            hnsw_ef_search=cfg.retrieval_hnsw_ef_search,
        )
    )

    results_json_path = retrieval_dir / "candidates.json"
    results_table_path = retrieval_dir / "candidates.tsv"

    retrieval_results = retriever.retrieve_many(src_iris=valid_src_iris, top_k=cfg.retrieval_pool_size)
    save_json(
        [
            {"src_iri": s, "candidates": [c.to_dict() for c in retrieval_results[s]]}
            for s in valid_src_iris
        ],
        str(results_json_path),
    )
    retriever.export_candidate_table(
        src_iris=valid_src_iris, output_path=str(results_table_path), top_k=cfg.retrieval_pool_size
    )

    print(f"[stage1] Saved candidate pool (size={cfg.retrieval_pool_size}) for {len(valid_src_iris)} src concepts.")

    return {
        "candidates_json": str(results_json_path),
        "candidates_table": str(results_table_path),
        "num_test_src_iris": len(valid_src_iris),
    }


# =========================
# Entry point
# =========================

def run_stage1(config: PipelineConfig) -> Dict[str, Any]:
    project, cfg = config.project, config.stage1
    Path(project.output_root).mkdir(parents=True, exist_ok=True)

    card_paths = prepare_card_resources(project, cfg)
    embedding_index_paths = prepare_embedding_index_resources(project, cfg, card_paths)
    embedding_paths = prepare_embedding_resources(project, cfg, embedding_index_paths)
    taxonomy_paths = prepare_taxonomy_resources(project, cfg)

    resources = {**card_paths, **embedding_index_paths, **embedding_paths, **taxonomy_paths}
    retrieval_paths = run_candidate_retrieval(project, cfg, resources)

    manifest = {
        "project": {
            "task_name": project.task_name,
            "output_root": project.output_root,
            "reference_table_path": project.reference_table_path,
            "src_iri_column": project.src_iri_column,
            "tgt_iri_column": project.tgt_iri_column,
            "relation_column": project.relation_column,
        },
        "stage1": {
            "src_ontology_name": cfg.src_ontology_name,
            "tgt_ontology_name": cfg.tgt_ontology_name,
            "retrieval_pool_size": cfg.retrieval_pool_size,
            **resources,
            **retrieval_paths,
        },
    }
    update_manifest(project.output_root, manifest)
    print(f"\n[stage1] manifest written to: {project.manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: build the candidate table.")
    parser.add_argument("--config", type=str, required=True, help="Path to unified pipeline YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_pipeline_config(args.config)
    run_stage1(config)


if __name__ == "__main__":
    main()
