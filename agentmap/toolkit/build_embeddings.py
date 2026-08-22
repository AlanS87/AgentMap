from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Protocol

import numpy as np
from sentence_transformers import SentenceTransformer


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


def safe_model_dir_name(model_name: str) -> str:
    return (
        model_name
        .replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
    )


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return embeddings / norms


def is_openai_embedding_model(model_name: str) -> bool:
    return model_name.startswith("openai/")


def get_openai_model_name(model_name: str) -> str:
    return model_name.replace("openai/", "", 1)


@dataclass
class EmbeddingConfig:
    ontology_name: str
    output_root: str
    global_index_file: str
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    normalize_embeddings: bool = True
    device: str = "cpu"
    openai_max_retries: int = 5
    openai_retry_sleep: float = 2.0


@dataclass
class EmbeddingBuildPaths:
    embedding_dir: str
    vectors_file: str
    meta_file: str


@dataclass
class EmbeddingBuildResult:
    ontology_name: str
    embeddings_shape: tuple[int, int]
    paths: EmbeddingBuildPaths
    model_name: str
    normalize_embeddings: bool
    device: str
    global_index_file: str


class BaseEmbedder(Protocol):
    model_name: str
    backend_name: str

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        ...


class SentenceTransformerEmbedder:
    backend_name = "sentence_transformer"

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
        )
        return embeddings.astype(np.float32)


class OpenAIEmbedder:
    backend_name = "openai"

    def __init__(
        self,
        model_name: str,
        max_retries: int = 5,
        retry_sleep: float = 2.0,
    ):
        from openai import OpenAI

        self.model_name = get_openai_model_name(model_name)
        self.raw_model_name = model_name
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep

        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY is not set. Please set it before using OpenAI embeddings."
            )

        self.client = OpenAI()

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        all_embeddings: List[List[float]] = []

        total = len(texts)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = texts[start:end]

            print(f"Encoding OpenAI batch {start} to {end} / {total}")

            response = None
            last_error = None

            for attempt in range(1, self.max_retries + 1):
                try:
                    response = self.client.embeddings.create(
                        model=self.model_name,
                        input=batch,
                    )
                    break
                except Exception as e:
                    last_error = e
                    print(
                        f"OpenAI embedding request failed. "
                        f"Attempt {attempt}/{self.max_retries}. Error: {e}"
                    )
                    time.sleep(self.retry_sleep * attempt)

            if response is None:
                raise RuntimeError(
                    f"OpenAI embedding failed after {self.max_retries} attempts. "
                    f"Last error: {last_error}"
                )

            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        embeddings = np.array(all_embeddings, dtype=np.float32)

        if normalize_embeddings:
            embeddings = l2_normalize(embeddings).astype(np.float32)

        return embeddings


def create_embedder(config: EmbeddingConfig) -> BaseEmbedder:
    if is_openai_embedding_model(config.model_name):
        return OpenAIEmbedder(
            model_name=config.model_name,
            max_retries=config.openai_max_retries,
            retry_sleep=config.openai_retry_sleep,
        )

    return SentenceTransformerEmbedder(
        model_name=config.model_name,
        device=config.device,
    )


class EmbeddingBuilder:
    def __init__(self, config: EmbeddingConfig):
        self.config = config

    def load_global_index(self) -> List[Dict[str, Any]]:
        global_index = load_json(self.config.global_index_file)

        if not isinstance(global_index, list):
            raise ValueError("Global index must be a list of entries.")

        required_keys = {"row_id", "concept_iri", "label", "text_used"}

        for i, item in enumerate(global_index[:10]):
            missing = required_keys - set(item.keys())
            if missing:
                raise ValueError(
                    f"Global index entry {i} is missing keys: {sorted(missing)}"
                )

        return global_index

    def validate_global_index(self, global_index: List[Dict[str, Any]]) -> None:
        row_ids = [item["row_id"] for item in global_index]
        expected = list(range(len(global_index)))

        if row_ids != expected:
            raise ValueError(
                "Global index row_id sequence is invalid. "
                "It must be consecutive and aligned with file order."
            )

        for item in global_index:
            text_used = str(item.get("text_used", "")).strip()
            if not text_used:
                raise ValueError(
                    f"Empty text_used found for concept {item.get('concept_iri', '<unknown>')}."
                )

    def encode_from_global_index(
        self,
        global_index: List[Dict[str, Any]],
        embedder: BaseEmbedder,
    ) -> np.ndarray:
        texts = [str(item["text_used"]).strip() for item in global_index]

        embeddings = embedder.encode(
            texts=texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
        )

        if embeddings.shape[0] != len(global_index):
            raise ValueError(
                f"Embedding row count {embeddings.shape[0]} does not match "
                f"global index size {len(global_index)}."
            )

        return embeddings

    def build_output_paths(self) -> EmbeddingBuildPaths:
        model_dir_name = safe_model_dir_name(self.config.model_name)
        model_output_dir = (
            Path(self.config.output_root)
            / self.config.ontology_name
            / "embeddings"
            / model_dir_name
        )
        model_output_dir.mkdir(parents=True, exist_ok=True)

        return EmbeddingBuildPaths(
            embedding_dir=str(model_output_dir),
            vectors_file=str(model_output_dir / "vectors.npy"),
            meta_file=str(model_output_dir / "meta.json"),
        )

    def outputs_exist(self) -> bool:
        paths = self.build_output_paths()
        return Path(paths.vectors_file).exists() and Path(paths.meta_file).exists()

    def save_embeddings_and_meta(
        self,
        embeddings: np.ndarray,
        global_index: List[Dict[str, Any]],
        paths: EmbeddingBuildPaths,
        embedder: BaseEmbedder,
    ) -> None:
        np.save(paths.vectors_file, embeddings)

        model_dir_name = safe_model_dir_name(self.config.model_name)
        text_fields = global_index[0].get("text_fields", []) if global_index else []

        meta_info = {
            "created_at": utc_now_iso(),
            "ontology_name": self.config.ontology_name,
            "model_name": self.config.model_name,
            "resolved_model_name": embedder.model_name,
            "model_dir_name": model_dir_name,
            "backend_name": embedder.backend_name,
            "device": self.config.device,
            "batch_size": self.config.batch_size,
            "normalize_embeddings": self.config.normalize_embeddings,
            "text_fields": text_fields,
            "text_source": "text_used",
            "num_vectors": int(embeddings.shape[0]),
            "embedding_dim": int(embeddings.shape[1]),
            "embedding_dtype": str(embeddings.dtype),
            "vectors_file": paths.vectors_file,
            "meta_file": paths.meta_file,
            "global_index_file": self.config.global_index_file,
        }

        save_json(meta_info, paths.meta_file)

        print(f"Saved vectors to: {paths.vectors_file}")
        print(f"Saved meta to: {paths.meta_file}")
        print(f"Embeddings shape: {embeddings.shape}")

    def run(self) -> EmbeddingBuildResult:
        print("Step 1: Loading global index...")
        global_index = self.load_global_index()

        print("Step 2: Validating global index...")
        self.validate_global_index(global_index)

        print(f"Step 3: Loading embedding model: {self.config.model_name}")
        embedder = create_embedder(self.config)

        print("Step 4: Encoding texts from global index...")
        embeddings = self.encode_from_global_index(
            global_index=global_index,
            embedder=embedder,
        )

        print("Step 5: Saving embeddings and metadata...")
        paths = self.build_output_paths()
        self.save_embeddings_and_meta(
            embeddings=embeddings,
            global_index=global_index,
            paths=paths,
            embedder=embedder,
        )

        return EmbeddingBuildResult(
            ontology_name=self.config.ontology_name,
            embeddings_shape=tuple(embeddings.shape),
            paths=paths,
            model_name=self.config.model_name,
            normalize_embeddings=self.config.normalize_embeddings,
            device=self.config.device,
            global_index_file=self.config.global_index_file,
        )

    def ensure_built(self, rebuild: bool = False) -> EmbeddingBuildResult:
        paths = self.build_output_paths()

        if not rebuild and self.outputs_exist():
            print(
                f"Embedding resources already exist for ontology: "
                f"{self.config.ontology_name}, model: {self.config.model_name}"
            )

            vectors = np.load(paths.vectors_file)
            return EmbeddingBuildResult(
                ontology_name=self.config.ontology_name,
                embeddings_shape=tuple(vectors.shape),
                paths=paths,
                model_name=self.config.model_name,
                normalize_embeddings=self.config.normalize_embeddings,
                device=self.config.device,
                global_index_file=self.config.global_index_file,
            )

        return self.run()

# NOTE: this module is invoked programmatically by
# pipeline/stage1_prepare_candidates.py using paths and options from the
# unified YAML config (see configs/pipeline.example.yaml). There is no
# standalone demo `main()` here on purpose, so the module has no
# hardcoded example ontology/output paths.
