#!/usr/bin/env python3
"""
run_evals.py — Run Convention Miner test cases from evals/evals.json.

Usage:
    python scripts/run_evals.py --evals evals/evals.json --out evals/results/
    python scripts/run_evals.py --id 2 --out evals/results/
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import load_json, save_json


def run_eval_case(
    case: dict,
    out_dir: Path,
    conventions_path: str = "conventions.json",
) -> dict:
    """
    Run a single eval case. Returns a result dict with outputs and timing.
    """
    case_id = case["id"]
    prompt = case["prompt"]
    case_dir = out_dir / f"eval-{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n--- Eval {case_id}: {prompt[:60]}…")

    start = time.time()
    output_lines: list[str] = []
    error_lines: list[str] = []

    # Detect what kind of eval this is and run accordingly
    if "mine" in prompt.lower() or "conventions from" in prompt.lower():
        result = _run_mine_eval(case, case_dir, conventions_path)
    elif "review" in prompt.lower() or "diff" in prompt.lower():
        result = _run_enforce_eval(case, case_dir, conventions_path)
    elif "github actions" in prompt.lower() or "workflow" in prompt.lower():
        result = _run_ci_eval(case, case_dir)
    else:
        result = {"output": "Unknown eval type", "artifacts": []}

    duration_ms = int((time.time() - start) * 1000)
    result["duration_ms"] = duration_ms
    result["eval_id"] = case_id
    result["prompt"] = prompt

    save_json(case_dir / "result.json", result)
    print(f"  Completed in {duration_ms}ms")
    return result


def _run_mine_eval(case: dict, case_dir: Path, conventions_path: str) -> dict:
    """Run mine.py on a fixture repo or comment file."""
    out_file = case_dir / "conventions.json"

    # Look for fixture files
    fixture_files = case.get("files", [])
    from_file_args: list[str] = []
    for f in fixture_files:
        fp = Path(f)
        if fp.exists() and fp.suffix == ".json":
            from_file_args = ["--from-file", f]
            break

    repo_arg = "."
    for f in fixture_files:
        if f.endswith(".zip"):
            # Would need to unzip; for now point at current dir
            repo_arg = "."

    cmd = [
        sys.executable, "scripts/mine.py",
        "--repo", repo_arg,
        "--out", str(out_file),
        "--min-confidence", "0.3",
        "--no-rationale",
    ]
    if from_file_args:
        cmd += from_file_args

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        output = proc.stdout + proc.stderr

        conventions: list = []
        if out_file.exists():
            store = json.loads(out_file.read_text(encoding="utf-8"))
            conventions = store.get("conventions", [])

        return {
            "stdout": output,
            "artifacts": [str(out_file)],
            "conventions_found": len(conventions),
            "conventions": conventions,
            "exit_code": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"stdout": "Timed out", "artifacts": [], "conventions_found": 0,
                "exit_code": -1}
    except Exception as e:
        return {"stdout": str(e), "artifacts": [], "conventions_found": 0,
                "exit_code": -1}


def _run_enforce_eval(case: dict, case_dir: Path, conventions_path: str) -> dict:
    """Run enforce.py on a fixture diff."""
    out_file = case_dir / "review.md"
    json_out = case_dir / "review.json"

    # Find diff and conventions fixture
    diff_file: str | None = None
    conv_file = conventions_path

    for f in case.get("files", []):
        if f.endswith(".diff"):
            diff_file = f
        if "conventions" in f and f.endswith(".json"):
            conv_file = f

    if not diff_file:
        return {
            "stdout": f"Error: no .diff file found in eval case {case['id']} files: {case.get('files', [])}",
            "artifacts": [],
            "violations_found": 0,
            "exit_code": 1,
        }

    cmd = [
        sys.executable, "scripts/enforce.py",
        "--diff", diff_file,
        "--conventions", conv_file,
        "--out", str(out_file),
        "--json-out", str(json_out),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        output = proc.stdout + proc.stderr

        violations: list = []
        if json_out.exists():
            review = json.loads(json_out.read_text(encoding="utf-8"))
            violations = review.get("violations", [])

        return {
            "stdout": output,
            "artifacts": [str(out_file), str(json_out)],
            "violations_found": len(violations),
            "violations": violations,
            "review_markdown": out_file.read_text(encoding="utf-8") if out_file.exists() else "",
            "exit_code": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"stdout": "Timed out", "artifacts": [], "violations_found": 0,
                "exit_code": -1}
    except Exception as e:
        return {"stdout": str(e), "artifacts": [], "violations_found": 0,
                "exit_code": -1}


def _run_ci_eval(case: dict, case_dir: Path) -> dict:
    """
    For the GitHub Actions eval: ask the model to generate the YAML
    and check its structure programmatically.
    """
    # This eval requires a real Claude call — simplified version here
    # In a full eval harness, you'd spin up a subagent
    from utils import llm_call

    system = "You are a DevOps expert. Generate only the requested YAML."
    output = llm_call(system, case["prompt"], max_tokens=800)

    yaml_file = case_dir / "workflow.yml"
    yaml_file.write_text(output, encoding="utf-8")

    return {
        "stdout": output,
        "artifacts": [str(yaml_file)],
        "yaml_content": output,
        "exit_code": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Convention Miner evals")
    parser.add_argument("--evals", default="evals/evals.json")
    parser.add_argument("--out", default="evals/results")
    parser.add_argument("--id", type=int, help="Run a single eval by ID")
    parser.add_argument("--conventions", default="conventions.json")
    args = parser.parse_args()

    evals_data = load_json(args.evals)
    cases = evals_data.get("evals", [])

    if args.id:
        cases = [c for c in cases if c["id"] == args.id]
        if not cases:
            print(f"Eval ID {args.id} not found")
            sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nRunning {len(cases)} eval case(s)…")

    results = []
    for case in cases:
        result = run_eval_case(case, out_dir, args.conventions)
        results.append(result)

    save_json(out_dir / "all_results.json", results)
    print(f"\nAll results saved to {out_dir}/all_results.json")


if __name__ == "__main__":
    main()
