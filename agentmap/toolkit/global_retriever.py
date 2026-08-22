from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import faiss
import numpy as np


RetrievalMethod = Literal["flat", "ivf", "hnsw"]


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return x / norms


def build_iri_to_row(global_index: List[dict]) -> Dict[str, int]:
    iri_to_row: Dict[str, int] = {}
    for row_id, item in enumerate(global_index):
        concept_iri = item["concept_iri"]
        iri_to_row[concept_iri] = row_id
    return iri_to_row


def build_row_to_iri(global_index: List[dict]) -> Dict[int, str]:
    row_to_iri: Dict[int, str] = {}
    for row_id, item in enumerate(global_index):
        row_to_iri[row_id] = item["concept_iri"]
    return row_to_iri


@dataclass
class Candidate:
    iri: str
    label: str
    synonyms: List[str]
    score: float
    row_id: int
    definition: str = ""
    parents: Optional[List[str]] = None
    children: Optional[List[str]] = None
    surface_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iri": self.iri,
            "label": self.label,
            "synonyms": self.synonyms,
            "score": self.score,
            "row_id": self.row_id,
            "definition": self.definition,
            "parents": self.parents or [],
            "children": self.children or [],
            "surface_text": self.surface_text,
        }


@dataclass
class RetrieverConfig:
    src_vectors_path: str
    tgt_vectors_path: str
    src_index_path: str
    tgt_index_path: str
    tgt_cards_path: str
    method: RetrievalMethod = "hnsw"
    normalize: bool = True
    use_gpu: bool = False
    nlist: int = 50
    nprobe: int = 50
    hnsw_M: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 50


class GlobalRetriever:
    def __init__(self, config: RetrieverConfig):
        self.config = config

        self.src_vectors = self._load_vectors(config.src_vectors_path)
        self.tgt_vectors = self._load_vectors(config.tgt_vectors_path)

        self.src_global_index = self._load_global_index(config.src_index_path)
        self.tgt_global_index = self._load_global_index(config.tgt_index_path)
        self.tgt_cards = self._load_cards(config.tgt_cards_path)

        self._validate_inputs()

        if self.config.normalize:
            self.src_vectors = normalize_embeddings(self.src_vectors)
            self.tgt_vectors = normalize_embeddings(self.tgt_vectors)

        self.src_iri_to_row = build_iri_to_row(self.src_global_index)
        self.tgt_row_to_iri = build_row_to_iri(self.tgt_global_index)

        self.index = self._build_index(self.tgt_vectors)

    @staticmethod
    def _load_vectors(path: str) -> np.ndarray:
        return np.load(path).astype(np.float32)

    @staticmethod
    def _load_global_index(path: str) -> List[dict]:
        data = load_json(path)
        if not isinstance(data, list):
            raise ValueError(f"Global index must be a list: {path}")
        return data

    @staticmethod
    def _load_cards(path: str) -> Dict[str, dict]:
        data = load_json(path)
        if not isinstance(data, dict):
            raise ValueError(f"Concept cards must be a dict: {path}")
        return data

    def _validate_inputs(self) -> None:
        if self.src_vectors.shape[0] != len(self.src_global_index):
            raise ValueError(
                "Source embeddings row count does not match source global index."
            )

        if self.tgt_vectors.shape[0] != len(self.tgt_global_index):
            raise ValueError(
                "Target embeddings row count does not match target global index."
            )

        if self.src_vectors.shape[1] != self.tgt_vectors.shape[1]:
            raise ValueError(
                "Source and target embedding dimensions do not match."
            )

    def _build_index(self, tgt: np.ndarray):
        method = self.config.method

        if method == "flat":
            return self._build_flat_ip_index(tgt, use_gpu=self.config.use_gpu)

        if method == "ivf":
            return self._build_ivf_index(
                tgt=tgt,
                nlist=self.config.nlist,
                nprobe=self.config.nprobe,
                use_gpu=self.config.use_gpu,
            )

        if method == "hnsw":
            return self._build_hnsw_index(
                tgt=tgt,
                M=self.config.hnsw_M,
                ef_construction=self.config.hnsw_ef_construction,
                ef_search=self.config.hnsw_ef_search,
            )

        raise ValueError(f"Unsupported retrieval method: {method}")

    @staticmethod
    def _build_flat_ip_index(tgt: np.ndarray, use_gpu: bool = False):
        dim = tgt.shape[1]
        cpu_index = faiss.IndexFlatIP(dim)

        if use_gpu:
            try:
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            except Exception:
                index = cpu_index
        else:
            index = cpu_index

        index.add(tgt)
        return index

    @staticmethod
    def _build_ivf_index(
        tgt: np.ndarray,
        nlist: int = 50,
        nprobe: int = 50,
        use_gpu: bool = False,
    ):
        dim = tgt.shape[1]
        safe_nlist = min(nlist, max(1, len(tgt) // 10 if len(tgt) >= 10 else 1))

        quantizer = faiss.IndexFlatIP(dim)
        cpu_index = faiss.IndexIVFFlat(
            quantizer,
            dim,
            safe_nlist,
            faiss.METRIC_INNER_PRODUCT,
        )
        cpu_index.train(tgt)

        if use_gpu:
            try:
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            except Exception:
                index = cpu_index
        else:
            index = cpu_index

        index.add(tgt)
        index.nprobe = min(nprobe, safe_nlist)
        return index

    @staticmethod
    def _build_hnsw_index(
        tgt: np.ndarray,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 50,
    ):
        dim = tgt.shape[1]
        index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
        index.add(tgt)
        return index

    def _search_by_rows(
        self,
        src_rows: np.ndarray,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if src_rows.ndim != 1:
            raise ValueError("src_rows must be a 1D integer array.")

        max_k = min(top_k, self.tgt_vectors.shape[0])
        src_matrix = self.src_vectors[src_rows]
        scores, indices = self.index.search(src_matrix, max_k)
        return scores, indices

    def _build_candidate(self, tgt_row: int, score: float) -> Candidate:
        iri = self.tgt_row_to_iri[tgt_row]
        card = self.tgt_cards.get(iri, {})

        return Candidate(
            iri=iri,
            label=card.get("label", ""),
            synonyms=card.get("synonyms", []),
            score=float(score),
            row_id=tgt_row,
            definition=card.get("definition", ""),
            parents=card.get("parents", []),
            children=card.get("children", []),
            surface_text=card.get("surface_text", ""),
        )

    def retrieve_one(
        self,
        src_iri: str,
        top_k: int = 5,
    ) -> List[Candidate]:
        if src_iri not in self.src_iri_to_row:
            raise KeyError(f"Source IRI not found in source global index: {src_iri}")

        src_row = self.src_iri_to_row[src_iri]
        scores, indices = self._search_by_rows(
            src_rows=np.array([src_row], dtype=np.int64),
            top_k=top_k,
        )

        candidates: List[Candidate] = []
        for tgt_row, score in zip(indices[0], scores[0]):
            if int(tgt_row) == -1:
                continue
            candidates.append(self._build_candidate(int(tgt_row), float(score)))

        return candidates

    def retrieve_many(
        self,
        src_iris: List[str],
        top_k: int = 5,
    ) -> Dict[str, List[Candidate]]:
        missing = [src_iri for src_iri in src_iris if src_iri not in self.src_iri_to_row]
        if missing:
            raise KeyError(
                f"{len(missing)} source IRIs not found in source global index. "
                f"Examples: {missing[:5]}"
            )

        src_rows = np.array(
            [self.src_iri_to_row[src_iri] for src_iri in src_iris],
            dtype=np.int64,
        )

        scores, indices = self._search_by_rows(src_rows=src_rows, top_k=top_k)

        results: Dict[str, List[Candidate]] = {}
        for i, src_iri in enumerate(src_iris):
            candidates: List[Candidate] = []

            for tgt_row, score in zip(indices[i], scores[i]):
                if int(tgt_row) == -1:
                    continue
                candidates.append(self._build_candidate(int(tgt_row), float(score)))

            results[src_iri] = candidates

        return results

    def export_candidate_table(
        self,
        src_iris: List[str],
        output_path: str,
        top_k: int = 10,
    ) -> None:
        results = self.retrieve_many(src_iris=src_iris, top_k=top_k)

        rows = []
        for src_iri in src_iris:
            candidate_dicts = [candidate.to_dict() for candidate in results[src_iri]]
            rows.append(
                {
                    "src": src_iri,
                    "candidates": json.dumps(candidate_dicts, ensure_ascii=False),
                }
            )

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        import pandas as pd

        df = pd.DataFrame(rows)
        suffix = output_file.suffix.lower()

        if suffix == ".csv":
            df.to_csv(output_file, index=False, encoding="utf-8")
        elif suffix == ".tsv":
            df.to_csv(output_file, index=False, sep="\t", encoding="utf-8")
        elif suffix in [".xlsx", ".xls"]:
            df.to_excel(output_file, index=False)
        else:
            raise ValueError("Output file must be .csv, .tsv, .xlsx, or .xls")

        print(f"Saved candidate table to: {output_file}")

# NOTE: this module is invoked programmatically by
# pipeline/stage1_prepare_candidates.py using paths and options from the
# unified YAML config (see configs/pipeline.example.yaml). There is no
# standalone demo `main()` here on purpose, so the module has no
# hardcoded example ontology/output paths.
