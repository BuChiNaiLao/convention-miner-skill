#!/usr/bin/env python3
"""
enforce.py — Convention Miner: ENFORCE phase

Loads a ConventionStore, parses a PR diff, selects relevant conventions,
calls Claude to identify violations, formats as markdown, and optionally
posts to GitHub.

Usage:
    python scripts/enforce.py --diff pr.diff --conventions conventions.json
    python scripts/enforce.py --diff pr.diff --conventions conventions.json \
        --post-github --pr 123 --repo owner/repo
    python scripts/enforce.py --diff pr.diff --conventions conventions.json \
        --out review.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    chunk_lines,
    cosine_similarity,
    embed_texts,
    llm_json,
    llm_call,
    load_json,
    parse_added_lines,
    save_json,
)

# ---------------------------------------------------------------------------
# Prompt templates (canonical copy in references/prompts.md)
# ---------------------------------------------------------------------------

REVIEW_SYSTEM = """
You are a code reviewer. You have the coding conventions this team enforces,
each backed by real examples from their PR history.

Your job: identify violations of these specific conventions in the PR diff.

Rules:
- ONLY flag violations of the provided conventions. Do NOT apply generic best
  practices that are not in the list.
- Cite the exact file path and line number.
- One sentence per violation (≤80 chars).
- Suggest a fix only if short (≤5 lines). Omit otherwise.
- Severity:
    "must-fix"   — clear violation, convention confidence ≥ 0.8
    "suggestion" — probable violation OR convention confidence < 0.8
- When in doubt, do NOT flag. False positives erode trust.

Return ONLY valid JSON — no markdown, no preamble:
{
  "pr_number": null,
  "conventions_checked": <int>,
  "violations": [
    {
      "convention_id": "...",
      "convention_rule": "...",
      "file": "...",
      "line_no": <int>,
      "explanation": "...",
      "suggested_fix": "..." | null,
      "severity": "must-fix" | "suggestion"
    }
  ],
  "skipped_reason": null | "..."
}
""".strip()

REVIEW_USER_TMPL = """
Team conventions ({n_conventions} rules):
{conventions_json}

PR diff — added lines only ({n_lines} lines):
{diff_text}

Review the diff. Return violations only. If no violations, return an empty list.
""".strip()

DIFF_SUMMARY_SYSTEM = """
Summarise this code diff in 2–3 sentences. Focus on: what layers of the system
are touched, what patterns or abstractions are used, what languages and file types
appear. Be factual, not evaluative. ≤60 words. Return plain text.
""".strip()


# ---------------------------------------------------------------------------
# Step 1: Load ConventionStore
# ---------------------------------------------------------------------------

def load_conventions(path: str) -> list[dict]:
    """Load and return the conventions list from a ConventionStore JSON."""
    store = load_json(path)
    conventions = store.get("conventions", [])
    print(f"  Loaded {len(conventions)} conventions from {path}")
    return conventions


# ---------------------------------------------------------------------------
# Step 2: Select relevant conventions
# ---------------------------------------------------------------------------

def filter_by_extension(
    conventions: list[dict],
    diff_files: list[str],
) -> list[dict]:
    """Keep conventions that apply to at least one file extension in the diff."""
    diff_exts = {Path(f).suffix.lower() for f in diff_files if Path(f).suffix}
    return [
        c for c in conventions
        if not c.get("applies_to")                        # universal rule
        or bool(diff_exts & set(c.get("applies_to", []))) # extension match
    ]


def semantic_filter(
    conventions: list[dict],
    diff_summary: str,
    top_k: int = 20,
) -> list[dict]:
    """
    Use embedding similarity to select the most relevant conventions for this diff.
    Falls back to returning all conventions if embedding fails.
    """
    if len(conventions) <= top_k:
        return conventions

    try:
        # Embed the diff summary and all convention rules in one batch
        texts = [diff_summary] + [c["rule"] for c in conventions]
        embeddings = embed_texts(texts)
        query_emb = embeddings[0]
        rule_embs = embeddings[1:]

        # Score each convention
        scored = [
            (cosine_similarity(query_emb, emb), i)
            for i, emb in enumerate(rule_embs)
        ]
        scored.sort(reverse=True)

        # Always include high-confidence conventions
        must_include = {i for i, c in enumerate(conventions) if c.get("confidence", 0) >= 0.9}
        top_indices = {i for _, i in scored[:top_k]}
        selected_indices = must_include | top_indices

        return [conventions[i] for i in sorted(selected_indices)]
    except Exception as e:
        print(f"  [semantic filter] failed ({e}), using all {len(conventions)} conventions")
        return conventions


def summarise_diff(added_lines: list[dict]) -> str:
    """Generate a short diff summary for semantic retrieval."""
    sample = added_lines[:100]  # first 100 lines is enough for a summary
    diff_text = "\n".join(
        f"{line['file']}:{line['line_no']} {line['content']}"
        for line in sample
    )
    try:
        return llm_call(DIFF_SUMMARY_SYSTEM, diff_text, max_tokens=150)
    except Exception:
        # Fallback: return file list
        files = list({line["file"] for line in added_lines})
        return "Changes in: " + ", ".join(files[:10])


def select_relevant_conventions(
    conventions: list[dict],
    added_lines: list[dict],
    max_conventions: int = 20,
) -> list[dict]:
    """Full convention selection pipeline."""
    diff_files = list({line["file"] for line in added_lines})

    # 1. Extension filter
    filtered = filter_by_extension(conventions, diff_files)
    print(f"  After extension filter: {len(filtered)} conventions")

    # 2. Semantic filter (only when >max_conventions remain)
    if len(filtered) > max_conventions:
        diff_summary = summarise_diff(added_lines)
        filtered = semantic_filter(filtered, diff_summary, top_k=max_conventions)
        print(f"  After semantic filter: {len(filtered)} conventions")

    return filtered


# ---------------------------------------------------------------------------
# Step 3: Review with LLM
# ---------------------------------------------------------------------------

def review_chunk(
    chunk: list[dict],
    conventions: list[dict],
    chunk_index: int,
) -> list[dict]:
    """
    Review one chunk of added lines against the conventions.
    Returns a list of violation dicts.
    """
    conventions_json = json.dumps(
        [
            {
                "id": c["id"],
                "rule": c["rule"],
                "category": c.get("category"),
                "confidence": c.get("confidence"),
                "rationale": c.get("rationale"),
                "violation_examples": c.get("violation_examples", [])[:2],
                "compliant_examples": c.get("compliant_examples", [])[:2],
            }
            for c in conventions
        ],
        indent=2,
    )

    diff_text = "\n".join(
        f"{line['file']}:{line['line_no']} | {line['content']}"
        for line in chunk
    )

    user = REVIEW_USER_TMPL.format(
        n_conventions=len(conventions),
        conventions_json=conventions_json,
        n_lines=len(chunk),
        diff_text=diff_text,
    )

    try:
        result = llm_json(REVIEW_SYSTEM, user)
        violations = result.get("violations", [])
        print(f"  Chunk {chunk_index}: {len(violations)} violations found")
        return violations
    except Exception as e:
        print(f"  [chunk {chunk_index}] review failed: {e}")
        return []


def review_diff(
    added_lines: list[dict],
    conventions: list[dict],
    pr_number: int | None = None,
) -> dict:
    """
    Full review pipeline. Chunks large diffs, deduplicates violations.
    Returns a ReviewResult dict.
    """
    chunks = chunk_lines(added_lines, chunk_size=200)
    print(f"  Reviewing {len(added_lines)} lines in {len(chunks)} chunk(s)…")

    all_violations: list[dict] = []
    for i, chunk in enumerate(chunks):
        violations = review_chunk(chunk, conventions, i)
        all_violations.extend(violations)

    # Deduplicate: same file+line from different chunks
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for v in all_violations:
        key = (v.get("file"), v.get("line_no"), v.get("convention_id"))
        if key not in seen:
            seen.add(key)
            deduped.append(v)

    # Sort: must-fix first, then by file+line
    deduped.sort(key=lambda v: (
        0 if v.get("severity") == "must-fix" else 1,
        v.get("file", ""),
        v.get("line_no", 0),
    ))

    skipped = None
    if len(added_lines) > 500:
        skipped = f"Diff is large ({len(added_lines)} lines). Top {len(conventions)} conventions applied."

    return {
        "pr_number": pr_number,
        "conventions_checked": len(conventions),
        "violations": deduped,
        "skipped_reason": skipped,
    }


# ---------------------------------------------------------------------------
# Step 4: Format as markdown
# ---------------------------------------------------------------------------

def format_review_markdown(result: dict, store_path: str = "conventions.json") -> str:
    """Render a ReviewResult as a GitHub-ready markdown comment."""
    violations = result.get("violations", [])
    n_checked = result.get("conventions_checked", 0)
    skipped = result.get("skipped_reason")

    must_fix = [v for v in violations if v.get("severity") == "must-fix"]
    suggestions = [v for v in violations if v.get("severity") == "suggestion"]

    lines: list[str] = []
    lines.append("## Convention Miner review")
    lines.append("")

    if not violations:
        lines.append(
            f"> ✅ No violations found · Checked against {n_checked} team conventions"
        )
        if skipped:
            lines.append(f"\n> ⚠️ {skipped}")
        lines.append(f"\n---\n_[View rule book]({store_path})_")
        return "\n".join(lines)

    lines.append(
        f"> Checked against **{n_checked}** team conventions · "
        f"**{len(violations)}** violation(s) found"
    )
    if skipped:
        lines.append(f"\n> ⚠️ {skipped}")

    if must_fix:
        lines.append("")
        lines.append("### 🔴 Must fix")
        lines.append("")
        for v in must_fix:
            lines.extend(_format_violation(v))

    if suggestions:
        lines.append("")
        lines.append("### 💡 Suggestions")
        lines.append("")
        for v in suggestions:
            lines.extend(_format_violation(v))

    lines.append("")
    lines.append("---")
    lines.append(
        f"_Convention Miner · {n_checked} rules checked · "
        f"[View rule book]({store_path})_"
    )

    return "\n".join(lines)


def _format_violation(v: dict) -> list[str]:
    """Format a single violation as markdown lines."""
    file_loc = f"`{v.get('file', '?')}:{v.get('line_no', '?')}`"
    rule_id = v.get("convention_id", "?")
    rule_text = v.get("convention_rule", "")
    explanation = v.get("explanation", "")
    fix = v.get("suggested_fix")

    lines = [
        f"**{file_loc}** — _{rule_id}_",
        f"{explanation}",
        f"> Convention: _{rule_text}_",
    ]

    if fix:
        lines.append("```")
        lines.append(fix)
        lines.append("```")

    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Step 5: Post to GitHub
# ---------------------------------------------------------------------------

def post_github_review(
    review_markdown: str,
    repo_slug: str,
    pr_number: int,
) -> None:
    """Post the review as a PR comment. Always uses COMMENT (never REQUEST_CHANGES)."""
    try:
        from utils import get_github_repo
    except ImportError:
        print("  [github] PyGithub not installed; skipping post")
        return

    repo = get_github_repo(repo_slug)
    pr = repo.get_pull(pr_number)
    pr.create_issue_comment(review_markdown)
    print(f"  Posted review to PR #{pr_number} in {repo_slug}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    # Fix Windows console encoding for emoji/unicode output
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Convention Miner — ENFORCE phase",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--diff", required=True,
                        help="Path to the unified diff file (PR diff)")
    parser.add_argument("--conventions", default="conventions.json",
                        help="Path to ConventionStore JSON (from mine.py)")
    parser.add_argument("--out",
                        help="Write review markdown to this file (optional)")
    parser.add_argument("--post-github", action="store_true",
                        help="Post review to GitHub PR")
    parser.add_argument("--pr", type=int,
                        help="PR number (required with --post-github)")
    parser.add_argument("--repo",
                        help="owner/repo slug (required with --post-github)")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="Only enforce conventions above this threshold")
    parser.add_argument("--max-conventions", type=int, default=20,
                        help="Max conventions to send to the LLM per chunk")
    parser.add_argument("--json-out",
                        help="Also write ReviewResult JSON to this path")
    args = parser.parse_args()

    print(f"\n Convention Miner — ENFORCE")
    print(f"  Diff         : {args.diff}")
    print(f"  Conventions  : {args.conventions}\n")

    # --- Load diff ---
    diff_text = Path(args.diff).read_text(encoding="utf-8", errors="ignore")
    added_lines = parse_added_lines(diff_text)
    print(f"  Parsed diff: {len(added_lines)} added lines across "
          f"{len({l['file'] for l in added_lines})} files\n")

    if not added_lines:
        print("No added lines found in diff. Nothing to review.")
        sys.exit(0)

    # --- Load conventions ---
    all_conventions = load_conventions(args.conventions)
    conventions = [
        c for c in all_conventions
        if c.get("confidence", 0) >= args.min_confidence
    ]
    print(f"  After confidence filter (≥{args.min_confidence}): "
          f"{len(conventions)} conventions\n")

    if not conventions:
        print("No conventions meet the confidence threshold. "
              "Lower --min-confidence or re-run mine.py.")
        sys.exit(0)

    # --- Select relevant conventions ---
    print("Selecting relevant conventions…")
    relevant = select_relevant_conventions(
        conventions, added_lines, args.max_conventions
    )
    print(f"  Selected {len(relevant)} conventions for review\n")

    # --- Review ---
    print("Reviewing diff…")
    pr_number = args.pr if args.post_github else None
    result = review_diff(added_lines, relevant, pr_number=pr_number)
    violations = result["violations"]

    # --- JSON output ---
    if args.json_out:
        save_json(args.json_out, result)

    # --- Format markdown ---
    review_md = format_review_markdown(result, store_path=args.conventions)

    # --- Print to stdout ---
    print()
    print("=" * 60)
    print(review_md)
    print("=" * 60)

    # --- Write to file ---
    if args.out:
        Path(args.out).write_text(review_md, encoding="utf-8")
        print(f"\n  Review written to {args.out}")

    # --- Post to GitHub ---
    if args.post_github:
        if not args.pr or not args.repo:
            print("  [error] --pr and --repo are required with --post-github")
            sys.exit(1)
        post_github_review(review_md, args.repo, args.pr)

    # --- Summary ---
    must_fix = [v for v in violations if v.get("severity") == "must-fix"]
    suggestions = [v for v in violations if v.get("severity") != "must-fix"]
    print(f"\n Done! {len(must_fix)} must-fix · {len(suggestions)} suggestions")

    # Exit with non-zero if there are must-fix violations (useful for CI)
    if must_fix:
        sys.exit(2)


if __name__ == "__main__":
    main()
