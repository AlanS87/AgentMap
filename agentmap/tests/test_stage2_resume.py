"""
Tests for Stage 2's `resume` support (pipeline.stage2_agent_reasoning.run_stage2).

Unlike test_stage2_logic.py (which exercises predict_one_case's control
flow in isolation), these tests drive the real run_stage2() entry point
against a minimal set of on-disk Stage 1 resources, with
`predict_one_case` itself monkeypatched — the thing under test here is
the resume bookkeeping (skip-already-done, append-not-overwrite,
merge-on-final-save), not the agent reasoning logic.
"""

import json

import numpy as np
import pandas as pd
import pytest

import pipeline.stage2_agent_reasoning as s2
from pipeline.config import PipelineConfig, ProjectConfig, Stage1Config, Stage2Config, Stage3Config, EvaluationConfig


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _build_stage1_resources(tmp_path):
    """
    Three src concepts (SRC:1/2/3), each with one candidate (TGT:1).
    Content is intentionally minimal/fake since predict_one_case is
    monkeypatched in these tests — only the file *shapes* need to be
    valid for run_stage2's loading code.
    """
    output_root = tmp_path / "results" / "resume_test"
    output_root.mkdir(parents=True)

    candidates_path = output_root / "candidates.tsv"
    pd.DataFrame(
        {
            "src": ["SRC:1", "SRC:2", "SRC:3"],
            "candidates": [json.dumps([{"iri": "TGT:1"}])] * 3,
        }
    ).to_csv(candidates_path, sep="\t", index=False)

    taxonomy_path = output_root / "taxonomy.json"
    _write_json(taxonomy_path, {"TGT:1": {"parents": [], "children": []}})

    src_cards_path = output_root / "src_cards.json"
    _write_json(src_cards_path, {f"SRC:{i}": {"label": f"src {i}", "synonyms": []} for i in (1, 2, 3)})

    tgt_cards_path = output_root / "tgt_cards.json"
    _write_json(tgt_cards_path, {"TGT:1": {"label": "tgt 1", "synonyms": []}})

    src_vectors_path = output_root / "src_vectors.npy"
    np.save(src_vectors_path, np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    src_index_path = output_root / "src_index.json"
    _write_json(
        src_index_path,
        [{"row_id": i, "concept_iri": f"SRC:{i + 1}", "label": f"src {i + 1}"} for i in range(3)],
    )

    tgt_vectors_path = output_root / "tgt_vectors.npy"
    np.save(tgt_vectors_path, np.array([[1.0, 0.0]]))
    tgt_index_path = output_root / "tgt_index.json"
    _write_json(tgt_index_path, [{"row_id": 0, "concept_iri": "TGT:1", "label": "tgt 1"}])

    manifest = {
        "stage1": {
            "candidates_table": str(candidates_path),
            "tgt_taxonomy_file": str(taxonomy_path),
            "src_cards_file": str(src_cards_path),
            "tgt_cards_file": str(tgt_cards_path),
            "src_vectors_file": str(src_vectors_path),
            "src_embedding_index_file": str(src_index_path),
            "tgt_vectors_file": str(tgt_vectors_path),
            "tgt_embedding_index_file": str(tgt_index_path),
        }
    }
    _write_json(output_root / "manifest.json", manifest)

    return output_root


def _make_config(output_root, resume: bool) -> PipelineConfig:
    return PipelineConfig(
        project=ProjectConfig(task_name="resume_test", output_root=str(output_root), exhaustive_src=True),
        stage1=Stage1Config(
            src_ontology_name="src", tgt_ontology_name="tgt",
            src_owl_path="unused.owl", tgt_owl_path="unused.owl",
        ),
        stage2=Stage2Config(top_k_agent=5, max_workers=2, log_every=1000, save_every=1000, resume=resume),
        stage3=Stage3Config(enabled=False),
        evaluation=EvaluationConfig(enabled=False),
    )


def _fake_predict_one_case(*, src_iri, **kwargs):
    return {
        "src_iri": src_iri,
        "pred_iri": "TGT:1",
        "pred_relation": "equivalence",
    }


def test_fresh_run_processes_every_src_concept(monkeypatch, tmp_path):
    output_root = _build_stage1_resources(tmp_path)
    monkeypatch.setattr(s2, "predict_one_case", _fake_predict_one_case)

    result = s2.run_stage2(_make_config(output_root, resume=False))

    predictions = s2.load_jsonl(output_root / "agent_reasoning" / "predictions.jsonl")
    assert {p["src_iri"] for p in predictions} == {"SRC:1", "SRC:2", "SRC:3"}
    assert result["resume"] is False


def test_resume_skips_already_completed_and_merges_on_save(monkeypatch, tmp_path):
    output_root = _build_stage1_resources(tmp_path)
    agent_output_dir = output_root / "agent_reasoning"
    agent_output_dir.mkdir(parents=True)

    # Simulate a previous, walltime-killed run that only got through SRC:1.
    predictions_path = agent_output_dir / "predictions.jsonl"
    s2.append_jsonl({"src_iri": "SRC:1", "pred_iri": "TGT:1", "pred_relation": "equivalence"}, predictions_path)

    def _fail_if_src1(*, src_iri, **kwargs):
        if src_iri == "SRC:1":
            raise AssertionError("resume=True must not recompute an already-completed src concept")
        return _fake_predict_one_case(src_iri=src_iri, **kwargs)

    monkeypatch.setattr(s2, "predict_one_case", _fail_if_src1)

    result = s2.run_stage2(_make_config(output_root, resume=True))

    assert result["resume"] is True

    # Final predictions.tsv/jsonl must contain the resumed row AND the two
    # newly computed ones — not just this run's fresh output.
    final_predictions = s2.load_jsonl(predictions_path)
    assert {p["src_iri"] for p in final_predictions} == {"SRC:1", "SRC:2", "SRC:3"}

    predictions_tsv = pd.read_csv(agent_output_dir / "predictions.tsv", sep="\t")
    assert set(predictions_tsv["src_iri"]) == {"SRC:1", "SRC:2", "SRC:3"}


def test_resume_with_no_prior_predictions_behaves_like_fresh_run(monkeypatch, tmp_path):
    # resume=True with nothing on disk yet (first-ever run of a task that
    # happens to have resume: true set) must not error and must process
    # every src concept, same as test_fresh_run_processes_every_src_concept.
    output_root = _build_stage1_resources(tmp_path)
    monkeypatch.setattr(s2, "predict_one_case", _fake_predict_one_case)

    s2.run_stage2(_make_config(output_root, resume=True))

    predictions = s2.load_jsonl(output_root / "agent_reasoning" / "predictions.jsonl")
    assert {p["src_iri"] for p in predictions} == {"SRC:1", "SRC:2", "SRC:3"}
