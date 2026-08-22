"""
Environment self-check for the benchmark construction module.

Usage:
    python check_environment.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    required: bool = True


def check_python_version() -> CheckResult:
    ok = sys.version_info[:2] >= (3, 10)
    return CheckResult("Python version", ok, f"{sys.version.split()[0]} ({'>=3.10 required' if not ok else 'OK'})")


def check_python_import(module_name: str) -> CheckResult:
    try:
        mod = __import__(module_name)
        return CheckResult(f"import {module_name}", True, f"OK ({getattr(mod, '__version__', 'unknown version')})")
    except ImportError as e:
        return CheckResult(f"import {module_name}", False, f"NOT FOUND ({e})")


def check_java() -> CheckResult:
    java_path = shutil.which("java")
    if not java_path:
        return CheckResult(
            "Java (JVM for Step 4 / DeepOnto)", False,
            "`java` not found on PATH. Step 4 (ontology pruning) needs Java 11+.",
        )
    try:
        result = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=10)
        version_output = (result.stderr or result.stdout).strip().splitlines()[0]
    except Exception as e:
        return CheckResult("Java (JVM for Step 4 / DeepOnto)", False, f"`java -version` failed: {e}")

    major_version = None
    for token in version_output.replace('"', " ").split():
        if token[:1].isdigit():
            try:
                major_version = int(token.split(".")[0])
                break
            except ValueError:
                continue

    if major_version is not None and major_version < 11:
        return CheckResult("Java (JVM for Step 4 / DeepOnto)", False, f"Found {version_output}, but Java 11+ is required.")
    return CheckResult("Java (JVM for Step 4 / DeepOnto)", True, f"OK ({version_output})")


def print_report(results: List[CheckResult]) -> bool:
    width = max(len(r.name) for r in results) + 2
    all_ok = True
    print("\n" + "=" * 70)
    print("Benchmark construction — environment check report")
    print("=" * 70)
    for r in results:
        marker = "✓" if r.ok else "✗"
        status = "OK  " if r.ok else "FAIL"
        print(f"  [{marker}] {status}  {r.name:<{width}} {r.detail}")
        if not r.ok:
            all_ok = False
    print("=" * 70)
    print("All checks passed." if all_ok else "Some checks FAILED — fix those before running the pipeline.")
    print()
    return all_ok


def main() -> None:
    results = [
        check_python_version(),
        check_python_import("pandas"),
        check_python_import("yaml"),
        check_java(),
        check_python_import("deeponto"),
    ]
    sys.exit(0 if print_report(results) else 1)


if __name__ == "__main__":
    main()
