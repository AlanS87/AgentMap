"""
One-click entry point for the full AgentMap pipeline.

    Stage 1: candidate generation   (pipeline.stage1_prepare_candidates)
    Stage 2: agent reasoning        (pipeline.stage2_agent_reasoning)
    Stage 3: lexical + conflict     (pipeline.stage3_lexical_conflict)
    Eval:    score against gold     (evaluation.evaluate)

Everything is driven by one YAML file (see configs/pipeline.example.yaml).
Stage 2 requires an already-running vLLM server if any `..._llm_key` in
the config points at a `provider: vllm` entry in `llms/llm_config.py`
(see that file's module docstring for how to start one).

Usage:
    python -m pipeline.run_pipeline --config configs/pipeline.example.yaml
    python -m pipeline.run_pipeline --config configs/pipeline.example.yaml --stages 2,3
    python -m pipeline.run_pipeline --config configs/pipeline.example.yaml --no-eval
"""

from __future__ import annotations

import argparse
import time

from pipeline.config import build_pipeline_config
from pipeline.stage1_prepare_candidates import run_stage1
from pipeline.stage2_agent_reasoning import run_stage2
from pipeline.stage3_lexical_conflict import run_stage3
from evaluation.evaluate import evaluate_stage2, evaluate_stage3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full AgentMap pipeline end to end.")
    parser.add_argument("--config", type=str, required=True, help="Path to unified pipeline YAML.")
    parser.add_argument(
        "--stages", type=str, default="1,2,3",
        help="Comma-separated subset of stages to run, e.g. '2,3' to skip candidate generation.",
    )
    parser.add_argument(
        "--no-eval", action="store_true",
        help="Skip scoring against gold labels after each stage that produces predictions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages_to_run = {int(s.strip()) for s in args.stages.split(",") if s.strip()}
    config = build_pipeline_config(args.config)

    print("=" * 80)
    print(f"AgentMap pipeline | task: {config.project.task_name} | output_root: {config.project.output_root}")
    print(f"Stages to run: {sorted(stages_to_run)} | evaluation: {not args.no_eval}")
    print("=" * 80)

    t0 = time.time()

    if 1 in stages_to_run:
        run_stage1(config)

    if 2 in stages_to_run:
        if not config.stage2.enabled:
            print("[run_pipeline] Stage 2 is disabled in config (stage2_agent_reasoning.enabled: false), skipping.")
        else:
            run_stage2(config)
            if not args.no_eval and config.evaluation.enabled and config.evaluation.score_agent_reasoning:
                evaluate_stage2(config)

    if 3 in stages_to_run:
        if not config.stage3.enabled:
            print("[run_pipeline] Stage 3 is disabled in config (stage3_lexical_conflict.enabled: false), skipping.")
        else:
            run_stage3(config)
            if not args.no_eval and config.evaluation.enabled and config.evaluation.score_final:
                evaluate_stage3(config)

    print("=" * 80)
    print(f"Pipeline finished in {time.time() - t0:.1f}s. See {config.project.manifest_path} for all output paths.")
    print("=" * 80)


if __name__ == "__main__":
    main()
