"""
Environment self-check.

Run this right after `pip install -r requirements.txt` (and after
setting up Java for Stage 1) to get a clear pass/fail report instead
of discovering missing pieces one `ModuleNotFoundError` at a time.

Usage:
    python check_environment.py
    python check_environment.py --skip-java     # if you only plan to
                                                  # run Stage 2/3/evaluation
                                                  # on already-generated
                                                  # candidates
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    required: bool = True


def check_python_version() -> CheckResult:
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 10)
    return CheckResult(
        "Python version",
        ok,
        f"{sys.version.split()[0]} ({'>=3.10 required' if not ok else 'OK'})",
    )


def check_python_import(module_name: str, required: bool = True, purpose: str = "") -> CheckResult:
    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", "unknown version")
        detail = f"OK ({version})" + (f" — {purpose}" if purpose else "")
        return CheckResult(f"import {module_name}", True, detail, required=required)
    except ImportError as e:
        detail = f"NOT FOUND ({e})" + (f" — needed for: {purpose}" if purpose else "")
        return CheckResult(f"import {module_name}", False, detail, required=required)


def check_java() -> CheckResult:
    java_path = shutil.which("java")
    if not java_path:
        return CheckResult(
            "Java (JVM for Stage 1 / DeepOnto)",
            False,
            "`java` not found on PATH. Stage 1 (concept cards + taxonomy) needs "
            "Java 11+. See README.md 'Setup' for how to get one (conda openjdk, "
            "or a cluster module like `module load tools/openjdk/17.0.2`).",
        )

    try:
        result = subprocess.run(
            ["java", "-version"], capture_output=True, text=True, timeout=10
        )
        version_output = (result.stderr or result.stdout).strip().splitlines()[0]
    except Exception as e:
        return CheckResult("Java (JVM for Stage 1 / DeepOnto)", False, f"`java -version` failed: {e}")

    # version_output looks like: openjdk version "17.0.2" 2022-01-18
    major_version = None
    for token in version_output.replace('"', " ").split():
        if token[:1].isdigit():
            try:
                major_str = token.split(".")[0]
                major_version = int(major_str)
                break
            except ValueError:
                continue

    if major_version is not None and major_version < 11:
        return CheckResult(
            "Java (JVM for Stage 1 / DeepOnto)",
            False,
            f"Found {version_output}, but Java 11+ is required by DeepOnto.",
        )

    return CheckResult("Java (JVM for Stage 1 / DeepOnto)", True, f"OK ({version_output}) at {java_path}")


def check_openai_key() -> CheckResult:
    import os

    present = bool(os.getenv("OPENAI_API_KEY"))
    return CheckResult(
        "OPENAI_API_KEY env var",
        present,
        "set" if present else "not set — only required if any *_llm_key or "
        "embedding_model_name in your config uses an OpenAI provider",
        required=False,
    )


def print_report(results: List[CheckResult]) -> bool:
    width = max(len(r.name) for r in results) + 2
    all_required_ok = True

    print("\n" + "=" * 70)
    print("Environment check report")
    print("=" * 70)
    for r in results:
        status = "OK  " if r.ok else ("FAIL" if r.required else "SKIP")
        marker = "✓" if r.ok else ("✗" if r.required else "·")
        print(f"  [{marker}] {status}  {r.name:<{width}} {r.detail}")
        if r.required and not r.ok:
            all_required_ok = False
    print("=" * 70)

    if all_required_ok:
        print("All required checks passed. You should be able to run the pipeline.")
    else:
        print("Some required checks FAILED — fix those before running the pipeline.")
        print("(Optional checks failing is fine if you don't need that code path —")
        print(" e.g. Java isn't needed if you're only re-running Stage 2/3 on")
        print(" candidates someone else already generated.)")
    print()
    return all_required_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that the environment is ready to run the pipeline.")
    parser.add_argument("--skip-java", action="store_true", help="Skip the Java/JVM check (Stage 1 only).")
    parser.add_argument(
        "--skip-optional", action="store_true", help="Only run required checks (skip GPU-backend / OpenAI-only checks)."
    )
    args = parser.parse_args()

    results: List[CheckResult] = [check_python_version()]

    # Always required — used across every stage.
    results.append(check_python_import("pandas", purpose="all stages"))
    results.append(check_python_import("numpy", purpose="all stages"))
    results.append(check_python_import("yaml", purpose="pipeline.config (PyYAML)"))
    results.append(check_python_import("tqdm", purpose="progress bars in Stage 2/3"))

    # Stage 1 — candidate generation.
    if not args.skip_java:
        results.append(check_java())
    results.append(check_python_import("deeponto", purpose="Stage 1: concept cards + taxonomy"))
    results.append(check_python_import("sentence_transformers", purpose="Stage 1: local (non-OpenAI) embeddings"))
    results.append(check_python_import("faiss", purpose="Stage 1: candidate retrieval"))

    # Stage 2 / 3 — LLM agents.
    results.append(check_python_import("langchain_core", purpose="Stage 2/3: agent prompt chains"))
    results.append(check_python_import("langchain_openai", purpose="Stage 2/3: LLM client (vLLM or OpenAI)"))
    results.append(check_python_import("openai", required=False, purpose="OpenAI embeddings / OpenAI-backed llm_key entries"))

    if not args.skip_optional:
        results.append(check_openai_key())

    ok = print_report(results)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
