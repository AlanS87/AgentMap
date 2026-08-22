from pipeline.config import build_pipeline_config


def test_load_example_config():
    config = build_pipeline_config("configs/pipeline.example.yaml")

    assert config.project.task_name == "food"
    assert config.stage1.retrieval_pool_size == 30
    assert config.stage2.top_k_agent <= config.stage1.retrieval_pool_size
    assert config.stage3.top_k_exact <= config.stage1.retrieval_pool_size
    assert config.evaluation.enabled is True


def test_top_k_agent_cannot_exceed_pool_size(tmp_path):
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text(
        """
project:
  task_name: "t"
  output_root: "results/t"
  reference_table_path: "data/t.csv"
stage1_candidates:
  src_ontology_name: "a"
  tgt_ontology_name: "b"
  src_owl_path: "a.owl"
  tgt_owl_path: "b.owl"
  retrieval_pool_size: 5
stage2_agent_reasoning:
  top_k_agent: 10
"""
    )
    try:
        build_pipeline_config(str(bad_config))
        assert False, "expected a ValueError for top_k_agent > retrieval_pool_size"
    except ValueError:
        pass


def test_reference_table_path_required_unless_exhaustive_src(tmp_path):
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text(
        """
project:
  task_name: "t"
  output_root: "results/t"
stage1_candidates:
  src_ontology_name: "a"
  tgt_ontology_name: "b"
  src_owl_path: "a.owl"
  tgt_owl_path: "b.owl"
"""
    )
    try:
        build_pipeline_config(str(bad_config))
        assert False, "expected a ValueError: no reference_table_path and exhaustive_src is not set"
    except ValueError:
        pass


def test_exhaustive_src_does_not_require_reference_table_path(tmp_path):
    good_config = tmp_path / "good.yaml"
    good_config.write_text(
        """
project:
  task_name: "t"
  output_root: "results/t"
  exhaustive_src: true
stage1_candidates:
  src_ontology_name: "a"
  tgt_ontology_name: "b"
  src_owl_path: "a.owl"
  tgt_owl_path: "b.owl"
stage2_agent_reasoning:
  enable_subsumption: false
"""
    )
    config = build_pipeline_config(str(good_config))
    assert config.project.exhaustive_src is True
    assert config.project.reference_table_path is None
    assert config.stage2.enable_subsumption is False
