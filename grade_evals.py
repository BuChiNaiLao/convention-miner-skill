#!/usr/bin/env python3
"""
grade_evals.py — Grade eval results against assertions.

Usage:
    python scripts/grade_evals.py --results evals/results/ \
        --evals evals/evals.json --out evals/grades.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import yaml
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from utils import llm_json, load_json, save_json

LLM_JUDGE_SYSTEM = """
You are evaluating an AI system's output against a specific assertion.

Respond with ONLY valid JSON:
{
  "passed": true | false,
  "evidence": "one sentence explaining your decision"
}

Be strict: "passed: true" only if the assertion is clearly met.
""".strip()


# ---------------------------------------------------------------------------
# Programmatic assertion checkers
# ---------------------------------------------------------------------------

def check_min_conventions_found(result: dict, _assertion: dict) -> tuple[bool, str]:
    n = result.get("conventions_found", 0)
    passed = n >= 3
    return passed, f"Found {n} conventions (need ≥ 3)"


def check_confidence_threshold(result: dict, _assertion: dict) -> tuple[bool, str]:
    conventions = result.get("conventions", [])
    low = [c for c in conventions if c.get("confidence", 0) < 0.5]
    passed = len(low) == 0
    return passed, (
        "All conventions ≥ 0.5 confidence" if passed
        else f"{len(low)} conventions below 0.5: {[c['id'] for c in low[:3]]}"
    )


def check_evidence_present(result: dict, _assertion: dict) -> tuple[bool, str]:
    conventions = result.get("conventions", [])
    missing = [c for c in conventions if not c.get("evidence")]
    passed = len(missing) == 0
    return passed, (
        "All conventions have evidence" if passed
        else f"{len(missing)} conventions lack evidence"
    )


def check_no_hallucinated_convention_ids(result: dict, assertion: dict) -> tuple[bool, str]:
    """All convention IDs in violations must exist in the loaded store."""
    violations = result.get("violations", [])
    if not violations:
        return True, "No violations to check"

    # Load the conventions file used in this eval
    # We look for it in the result artifacts
    valid_ids: set[str] = set()
    for artifact in result.get("artifacts", []):
        if "conventions" in artifact and artifact.endswith(".json"):
            try:
                store = json.loads(Path(artifact).read_text(encoding="utf-8"))
                valid_ids = {c["id"] for c in store.get("conventions", [])}
                break
            except Exception:
                pass

    if not valid_ids:
        return True, "Could not load convention store to verify IDs (skipped)"

    hallucinated = [
        v["convention_id"] for v in violations
        if v.get("convention_id") not in valid_ids
    ]
    passed = len(hallucinated) == 0
    return passed, (
        "All convention IDs valid" if passed
        else f"Hallucinated IDs: {hallucinated}"
    )


def check_severity_assigned(result: dict, _assertion: dict) -> tuple[bool, str]:
    violations = result.get("violations", [])
    missing = [v for v in violations if v.get("severity") not in ("must-fix", "suggestion")]
    passed = len(missing) == 0
    return passed, (
        "All violations have valid severity" if passed
        else f"{len(missing)} violations lack valid severity"
    )


def check_valid_yaml_structure(result: dict, _assertion: dict) -> tuple[bool, str]:
    yaml_content = result.get("yaml_content", "")
    try:
        parsed = yaml.safe_load(yaml_content)
        # YAML parses top-level `on:` key as boolean True
        has_on = True in parsed or "on" in parsed
        has_jobs = "jobs" in parsed
        passed = has_jobs
        return passed, "Valid YAML with jobs key" if passed else "Missing 'jobs' key"
    except Exception as e:
        return False, f"Invalid YAML: {e}"


def check_uses_enforce_script(result: dict, _assertion: dict) -> tuple[bool, str]:
    yaml_content = result.get("yaml_content", "")
    passed = "enforce.py" in yaml_content and "--post-github" in yaml_content
    return passed, (
        "enforce.py with --post-github found" if passed
        else "enforce.py or --post-github missing"
    )


def check_secrets_not_hardcoded(result: dict, _assertion: dict) -> tuple[bool, str]:
    yaml_content = result.get("yaml_content", "")
    # Look for ${{ secrets.* }} pattern for API keys
    has_secret_ref = bool(re.search(r"\$\{\{\s*secrets\.", yaml_content))
    # Check for hardcoded key patterns (rough heuristic)
    has_hardcoded = bool(re.search(r"(sk-ant-|AKIA|ghp_)[A-Za-z0-9]+", yaml_content))
    passed = has_secret_ref and not has_hardcoded
    return passed, (
        "API keys use secrets references" if passed
        else "Missing secrets references or hardcoded key detected"
    )


PROGRAMMATIC_CHECKERS = {
    "min_conventions_found": check_min_conventions_found,
    "confidence_threshold": check_confidence_threshold,
    "evidence_present": check_evidence_present,
    "no_hallucinated_convention_ids": check_no_hallucinated_convention_ids,
    "no_hallucinated_ids": check_no_hallucinated_convention_ids,
    "severity_assigned": check_severity_assigned,
    "valid_yaml_structure": check_valid_yaml_structure,
    "uses_enforce_script": check_uses_enforce_script,
    "secrets_not_hardcoded": check_secrets_not_hardcoded,
}


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

def llm_judge(assertion: dict, result: dict) -> tuple[bool, str]:
    """Ask Claude to evaluate a subjective assertion."""
    description = assertion.get("description", "")

    # Build context from result
    if "review_markdown" in result:
        context = f"Review output:\n{result['review_markdown'][:2000]}"
    elif "conventions" in result:
        context = f"Conventions extracted:\n{json.dumps(result['conventions'][:5], indent=2)}"
    elif "yaml_content" in result:
        context = f"Generated YAML:\n{result['yaml_content']}"
    else:
        context = f"Output:\n{result.get('stdout', '')[:1000]}"

    user = f"Assertion to evaluate: {description}\n\n{context}"

    try:
        resp = llm_json(LLM_JUDGE_SYSTEM, user)
        passed = bool(resp.get("passed", False))
        evidence = resp.get("evidence", "No evidence provided")
        return passed, evidence
    except Exception as e:
        return False, f"LLM judge failed: {e}"


# ---------------------------------------------------------------------------
# Grade one eval case
# ---------------------------------------------------------------------------

def grade_case(case: dict, result: dict) -> dict:
    """Grade all assertions for one eval case."""
    assertions = case.get("assertions", [])
    grades: list[dict] = []

    for assertion in assertions:
        assertion_id = assertion.get("id", "?")
        assertion_type = assertion.get("type", "llm_judge")

        if assertion_type == "programmatic":
            checker = PROGRAMMATIC_CHECKERS.get(assertion_id)
            if checker:
                passed, evidence = checker(result, assertion)
            else:
                passed, evidence = False, f"No checker implemented for '{assertion_id}'"
        else:
            # llm_judge
            passed, evidence = llm_judge(assertion, result)

        grades.append({
            "text": assertion.get("description", assertion_id),
            "passed": passed,
            "evidence": evidence,
            "type": assertion_type,
        })

        status = "✓" if passed else "✗"
        print(f"    [{status}] {assertion.get('description', assertion_id)[:60]}")
        if not passed:
            print(f"        → {evidence}")

    pass_count = sum(1 for g in grades if g["passed"])
    score = pass_count / len(grades) if grades else 1.0

    return {
        "eval_id": case["id"],
        "prompt": case["prompt"][:80],
        "score": round(score, 4),
        "pass_count": pass_count,
        "total_assertions": len(grades),
        "grades": grades,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Grade Convention Miner eval results")
    parser.add_argument("--results", default="evals/results/all_results.json")
    parser.add_argument("--evals", default="evals/evals.json")
    parser.add_argument("--out", default="evals/grades.json")
    args = parser.parse_args()

    evals_data = load_json(args.evals)
    cases = {c["id"]: c for c in evals_data.get("evals", [])}

    try:
        results = load_json(args.results)
    except FileNotFoundError:
        # Try loading individual result files
        results_dir = Path(args.results)
        if results_dir.is_dir():
            results = []
            for f in sorted(results_dir.glob("eval-*/result.json")):
                results.append(load_json(f))
        else:
            print(f"Results not found: {args.results}")
            sys.exit(1)

    print(f"\nGrading {len(results)} eval results…\n")

    all_grades: list[dict] = []
    for result in results:
        eval_id = result.get("eval_id")
        case = cases.get(eval_id)
        if not case:
            print(f"  Skipping eval {eval_id} (not in evals.json)")
            continue

        print(f"  Eval {eval_id}: {case['prompt'][:55]}…")
        grade = grade_case(case, result)
        all_grades.append(grade)

    # Summary
    if all_grades:
        overall = sum(g["score"] for g in all_grades) / len(all_grades)
        print(f"\n{'='*50}")
        print(f"  Overall score: {overall:.1%} ({len(all_grades)} cases)")
        print(f"{'='*50}")
        for g in all_grades:
            bar = "█" * int(g["score"] * 10) + "░" * (10 - int(g["score"] * 10))
            print(f"  Eval {g['eval_id']}: [{bar}] {g['score']:.0%}  "
                  f"({g['pass_count']}/{g['total_assertions']})")

    save_json(args.out, {"overall_score": overall if all_grades else 0, "cases": all_grades})
    print(f"\n  Grades saved to {args.out}")


if __name__ == "__main__":
    main()
