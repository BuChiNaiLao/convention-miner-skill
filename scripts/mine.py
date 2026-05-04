#!/usr/bin/env python3
"""
mine.py — Convention Miner: MINE phase

Collects PR review comments + git history, extracts team conventions via LLM,
clusters near-duplicates, scores confidence, and writes conventions.json.

Usage:
    python scripts/mine.py --repo . --since 180d --out conventions.json
    python scripts/mine.py --repo owner/repo --github --since 90d --out conv.json
    python scripts/mine.py --from-file comments.json --out conventions.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Make sure scripts/ is importable when run directly
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    cluster_by_similarity,
    compute_confidence,
    embed_texts,
    llm_json,
    load_json,
    make_convention_id,
    save_json,
)

# ---------------------------------------------------------------------------
# Prompt templates (kept here for easy iteration; canonical copy in references/prompts.md)
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = """
You are a code convention extractor. Your job is to identify recurring rules a
software team implicitly enforces, based on their PR review comments.

Return only generalizable rules — not bug fixes, not one-off opinions. A rule
qualifies if:
- It appears in multiple comments, OR
- It uses explicit normative language ("always", "never", "we use X for Y",
  "don't do this", "our convention is", "please use X instead")

For each rule:
- Write it as a single imperative sentence (≤120 chars)
- Assign a category from: naming | architecture | error_handling | testing |
  security | style | dependency | documentation
- Estimate confidence 0.0–1.0 based on how clearly the comments state the rule
- List the 0-based indices of the input comments that support it
- Optionally infer rationale (why does the team do this) if the comments make it clear

IMPORTANT: Do NOT invent rules. Skip one-off bug reports or personal opinions.
Return ONLY valid JSON — no markdown, no preamble.

Response schema:
{
  "conventions": [
    {
      "rule": "...",
      "category": "...",
      "rationale": "..." | null,
      "evidence_index": [0, 3, 7],
      "confidence": 0.85
    }
  ],
  "skipped_count": 4
}
""".strip()

EXTRACTION_USER_TMPL = """
Here are {n} PR review comments. Extract coding conventions.

Comments:
{comments_json}
""".strip()

RATIONALE_SYSTEM = """
Given a coding convention and supporting PR review comments, write ONE sentence
(≤100 chars) explaining WHY the team follows this rule. Focus on practical benefits
(observability, safety, maintainability). If the reason is unclear, return null.

Return ONLY valid JSON: {"rationale": "..." | null}
""".strip()

STYLE_MINING_SYSTEM = """
You are analysing code files to infer implicit style conventions.
Look at naming patterns, file organisation, import styles, error handling patterns,
and common structural choices. Return conventions in the same format as PR extraction.

Return ONLY valid JSON matching this schema:
{
  "conventions": [
    {
      "rule": "...",
      "category": "...",
      "rationale": null,
      "evidence_index": [],
      "confidence": 0.5
    }
  ],
  "skipped_count": 0
}
""".strip()


# ---------------------------------------------------------------------------
# Step 1: Collect signals
# ---------------------------------------------------------------------------

def collect_github_comments(
    repo_slug: str,
    since: datetime,
    max_prs: int = 500,
) -> list[dict]:
    """Fetch PR review comments from GitHub API."""
    try:
        from utils import get_github_repo
        repo = get_github_repo(repo_slug)
    except (ImportError, EnvironmentError) as e:
        print(f"  [github] {e}")
        return []

    comments: list[dict] = []
    pr_count = 0

    print(f"  Fetching PRs from {repo_slug} since {since.date()}…")
    for pr in repo.get_pulls(state="closed", sort="updated", direction="desc"):
        if pr.updated_at < since:
            break
        if pr_count >= max_prs:
            break
        pr_count += 1

        for comment in pr.get_review_comments():
            if comment.created_at < since:
                continue
            comments.append({
                "pr_number": pr.number,
                "author": comment.user.login,
                "body": comment.body[:500],           # truncate long comments
                "path": comment.path,
                "diff_hunk": comment.diff_hunk[:300],
                "date": comment.created_at.date().isoformat(),
            })

        # Also grab top-level PR review bodies (general comments)
        for review in pr.get_reviews():
            if review.body and len(review.body) > 20:
                comments.append({
                    "pr_number": pr.number,
                    "author": review.user.login,
                    "body": review.body[:500],
                    "path": "",
                    "diff_hunk": "",
                    "date": review.submitted_at.date().isoformat(),
                })

    print(f"  Collected {len(comments)} comments from {pr_count} PRs")
    return comments


def collect_local_git_comments(repo_path: str, since: datetime) -> list[dict]:
    """
    Extract convention-relevant signals from git log messages.
    Less signal than PR comments — use as supplement.
    """
    try:
        import git
    except ImportError:
        print("  [git] gitpython not installed; skipping local git analysis")
        return []

    repo = git.Repo(repo_path)
    comments: list[dict] = []

    for commit in repo.iter_commits(since=since.isoformat()):
        msg = commit.message.strip()
        # Only commits that look like they fix conventions (heuristic)
        if any(kw in msg.lower() for kw in
               ["convention", "style", "lint", "fix:", "refactor", "cleanup"]):
            comments.append({
                "pr_number": 0,
                "author": commit.author.name,
                "body": msg[:300],
                "path": "",
                "diff_hunk": "",
                "date": datetime.fromtimestamp(commit.committed_date).date().isoformat(),
            })

    print(f"  Collected {len(comments)} convention-relevant git commits")
    return comments


def collect_code_samples(repo_path: str, max_files: int = 30) -> list[dict]:
    """
    Sample existing code files to infer style conventions.
    Used as fallback when PR comments are sparse (<50).
    """
    path = Path(repo_path)
    extensions = [".py", ".ts", ".tsx", ".js", ".go", ".java", ".rb"]
    files: list[Path] = []

    for ext in extensions:
        files.extend(path.rglob(f"*{ext}"))
        if len(files) >= max_files:
            break

    # Skip vendor / generated directories
    skip_dirs = {"node_modules", ".git", "dist", "build", "__pycache__", "vendor"}
    files = [f for f in files if not any(p in skip_dirs for p in f.parts)][:max_files]

    samples: list[dict] = []
    for f in files:
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")[:2000]
            samples.append({"path": str(f.relative_to(path)), "content": content})
        except OSError:
            continue

    print(f"  Sampled {len(samples)} code files")
    return samples


# ---------------------------------------------------------------------------
# Step 2: Extract conventions with LLM
# ---------------------------------------------------------------------------

BATCH_SIZE = 20   # comments per LLM call


def extract_from_comments_batch(
    batch: list[dict],
    batch_index: int,
) -> tuple[int, list[dict], list[dict]]:
    """
    Extract conventions from one batch of comments.
    Returns (batch_index, raw_candidates, original_batch).
    """
    comments_json = json.dumps(
        [{"index": i, **c} for i, c in enumerate(batch)],
        indent=2,
    )
    user = EXTRACTION_USER_TMPL.format(n=len(batch), comments_json=comments_json)

    try:
        result = llm_json(EXTRACTION_SYSTEM, user)
        candidates = result.get("conventions", [])
        # Resolve evidence_index → actual comment dicts
        for c in candidates:
            c["_source_batch"] = batch_index
            c["_evidence_comments"] = [
                batch[i] for i in c.get("evidence_index", [])
                if i < len(batch)
            ]
        return batch_index, candidates, batch
    except Exception as e:
        print(f"  [batch {batch_index}] extraction failed: {e}")
        return batch_index, [], batch


def extract_from_code_samples(samples: list[dict]) -> list[dict]:
    """Infer conventions from code style (fallback for sparse comment sets)."""
    if not samples:
        return []

    # Send 5 files at a time
    all_candidates: list[dict] = []
    for i in range(0, len(samples), 5):
        chunk = samples[i : i + 5]
        user = "Code files:\n\n" + "\n\n---\n\n".join(
            f"# {s['path']}\n{s['content']}" for s in chunk
        )
        try:
            result = llm_json(STYLE_MINING_SYSTEM, user)
            for c in result.get("conventions", []):
                c["_evidence_comments"] = []
            all_candidates.extend(result.get("conventions", []))
        except Exception as e:
            print(f"  [code samples batch {i}] failed: {e}")

    return all_candidates


def extract_all_conventions(
    comments: list[dict],
    code_samples: list[dict],
    max_workers: int = 4,
) -> list[dict]:
    """
    Extract from comments in parallel batches.
    Falls back to code samples if comments are sparse.
    """
    all_candidates: list[dict] = []

    if len(comments) >= 50:
        print(f"  Extracting from {len(comments)} comments in batches of {BATCH_SIZE}…")
        batches = [
            comments[i : i + BATCH_SIZE]
            for i in range(0, len(comments), BATCH_SIZE)
        ]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(extract_from_comments_batch, b, i): i
                for i, b in enumerate(batches)
            }
            for future in as_completed(futures):
                idx, candidates, _ = future.result()
                print(f"    Batch {idx}: {len(candidates)} candidate conventions")
                all_candidates.extend(candidates)
    else:
        print(f"  Sparse comments ({len(comments)} < 50). "
              "Extracting what we can + falling back to code style analysis.")
        if comments:
            _, candidates, _ = extract_from_comments_batch(comments, 0)
            all_candidates.extend(candidates)

    if len(comments) < 50 and code_samples:
        print("  Running code-style fallback…")
        style_candidates = extract_from_code_samples(code_samples)
        print(f"  Code style: {len(style_candidates)} additional candidates")
        all_candidates.extend(style_candidates)

    return all_candidates


# ---------------------------------------------------------------------------
# Step 3: Cluster and deduplicate
# ---------------------------------------------------------------------------

def merge_cluster(
    candidates: list[dict],
    cluster_indices: list[int],
) -> dict | None:
    """Merge a cluster of similar candidates into one canonical convention."""
    members = [candidates[i] for i in cluster_indices]
    if not members:
        return None

    # Pick the member with highest LLM-assigned confidence as canonical text
    best = max(members, key=lambda c: c.get("confidence", 0))

    # Merge evidence across all members
    all_evidence: list[dict] = []
    seen_prs: set[int] = set()
    for m in members:
        for ev in m.get("_evidence_comments", []):
            pr = ev.get("pr_number", 0)
            if pr and pr not in seen_prs:
                all_evidence.append(ev)
                seen_prs.add(pr)

    # Count distinct authors
    authors = {ev.get("author", "") for ev in all_evidence if ev.get("author")}

    # Compute recency
    dates = [date.fromisoformat(ev["date"]) for ev in all_evidence if ev.get("date")]
    last_seen = max(dates) if dates else date.today()
    first_seen = min(dates) if dates else date.today()
    days_since_last = (date.today() - last_seen).days

    confidence = compute_confidence(
        evidence_count=len(all_evidence),
        author_count=len(authors),
        days_since_last=days_since_last,
    )

    rule = best.get("rule", "")
    convention_id = make_convention_id(rule)

    return {
        "id": convention_id,
        "category": best.get("category", "style"),
        "rule": rule,
        "rationale": best.get("rationale"),
        "confidence": confidence,
        "evidence": [
            {
                "pr_number": ev.get("pr_number", 0),
                "comment_body": ev.get("body", "")[:300],
                "author": ev.get("author", ""),
                "date": ev.get("date", ""),
            }
            for ev in all_evidence
        ],
        "first_seen": first_seen.isoformat(),
        "last_seen": last_seen.isoformat(),
        "author_count": max(len(authors), 1),
        "applies_to": _infer_extensions(all_evidence),
        "violation_examples": [],
        "compliant_examples": [],
    }


def _infer_extensions(evidence: list[dict]) -> list[str]:
    """Guess which file extensions this convention applies to."""
    ext_counts: dict[str, int] = {}
    for ev in evidence:
        path = ev.get("path", "")
        if path:
            ext = Path(path).suffix.lower()
            if ext:
                ext_counts[ext] = ext_counts.get(ext, 0) + 1

    # Only include extensions that appear in ≥ 30% of evidence
    threshold = max(1, len(evidence) * 0.3)
    return [ext for ext, count in ext_counts.items() if count >= threshold]


def cluster_and_merge(candidates: list[dict]) -> list[dict]:
    """Embed all candidate rules, cluster by similarity, merge each cluster."""
    if not candidates:
        return []

    rules = [c.get("rule", "") for c in candidates]
    print(f"  Embedding {len(rules)} candidate rules…")
    embeddings = embed_texts(rules)

    print("  Clustering…")
    clusters = cluster_by_similarity(embeddings, threshold=0.85)
    print(f"  {len(candidates)} candidates → {len(clusters)} clusters")

    merged: list[dict] = []
    for cluster in clusters:
        convention = merge_cluster(candidates, cluster)
        if convention:
            merged.append(convention)

    # Sort by confidence descending
    merged.sort(key=lambda c: c["confidence"], reverse=True)
    return merged


# ---------------------------------------------------------------------------
# Step 4: Enrich rationale (optional, high-confidence only)
# ---------------------------------------------------------------------------

def enrich_rationale(conventions: list[dict]) -> list[dict]:
    """
    Fill in rationale for high-confidence conventions that lack one.
    Low-priority: skip if API budget is tight.
    """
    to_enrich = [
        c for c in conventions
        if c.get("rationale") is None and c.get("confidence", 0) >= 0.8
    ]

    if not to_enrich:
        return conventions

    print(f"  Enriching rationale for {len(to_enrich)} high-confidence conventions…")

    for c in to_enrich:
        evidence_snippets = "\n".join(
            f'- PR #{ev["pr_number"]} ({ev["author"]}): "{ev["comment_body"]}"'
            for ev in c.get("evidence", [])[:3]
        )
        user = f"Convention: {c['rule']}\n\nEvidence:\n{evidence_snippets}"
        try:
            result = llm_json(RATIONALE_SYSTEM, user)
            c["rationale"] = result.get("rationale")
        except Exception:
            pass  # Rationale is optional — don't fail the run

    return conventions


# ---------------------------------------------------------------------------
# Step 5: Build and save ConventionStore
# ---------------------------------------------------------------------------

def build_store(
    conventions: list[dict],
    repo: str,
    commit_range: str,
    since: date,
    comments_scanned: int,
) -> dict:
    languages = list({
        Path(ext).suffix.lstrip(".")
        for c in conventions
        for ext in c.get("applies_to", [])
    })

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        "repo": repo,
        "commit_range": commit_range,
        "since_date": since.isoformat(),
        "conventions": conventions,
        "stats": {
            "pr_comments_scanned": comments_scanned,
            "conventions_found": len(conventions),
            "mean_confidence": (
                round(sum(c["confidence"] for c in conventions) / len(conventions), 4)
                if conventions else 0.0
            ),
            "languages_covered": languages,
        },
    }


def get_commit_range(repo_path: str, since: datetime) -> str:
    """Get first..HEAD commit range for the period."""
    try:
        import git
        repo = git.Repo(repo_path)
        commits = list(repo.iter_commits(since=since.isoformat()))
        if commits:
            return f"{commits[-1].hexsha[:7]}..HEAD"
    except Exception:
        pass
    return "unknown..HEAD"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_since(since_str: str) -> datetime:
    """Parse '180d', '6m', '2024-01-01', etc."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if since_str.endswith("d"):
        return now - timedelta(days=int(since_str[:-1]))
    if since_str.endswith("m"):
        return now - timedelta(days=int(since_str[:-1]) * 30)
    return datetime.fromisoformat(since_str)


def main() -> None:
    # Fix Windows console encoding for emoji/unicode output
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Convention Miner — MINE phase",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo", default=".", help="Local path or owner/repo slug")
    parser.add_argument("--github", action="store_true",
                        help="Fetch comments from GitHub API (requires GITHUB_TOKEN)")
    parser.add_argument("--since", default="180d",
                        help="Lookback period: e.g. 180d, 6m, 2024-01-01")
    parser.add_argument("--out", default="conventions.json",
                        help="Output path for ConventionStore JSON")
    parser.add_argument("--from-file",
                        help="Skip collection and load comments from a JSON file")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="Only include conventions above this threshold (default 0.5)")
    parser.add_argument("--no-rationale", action="store_true",
                        help="Skip rationale enrichment (faster, cheaper)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel LLM workers for batch extraction")
    args = parser.parse_args()

    since_dt = parse_since(args.since)
    print(f"\n Convention Miner — MINE")
    print(f"  Repo    : {args.repo}")
    print(f"  Since   : {since_dt.date()}")
    print(f"  Output  : {args.out}\n")

    # --- Collect ---
    if args.from_file:
        print(f"Loading comments from {args.from_file}…")
        comments = load_json(args.from_file)
        code_samples: list[dict] = []
    else:
        comments = []
        if args.github:
            comments = collect_github_comments(args.repo, since_dt)
        elif "/" not in args.repo or Path(args.repo).exists():
            comments += collect_local_git_comments(args.repo, since_dt)

        code_samples = collect_code_samples(args.repo) if len(comments) < 50 else []

    print(f"\nTotal signals: {len(comments)} comments, {len(code_samples)} code files\n")

    # --- Extract ---
    print("Extracting conventions…")
    candidates = extract_all_conventions(comments, code_samples, args.workers)
    print(f"  Raw candidates: {len(candidates)}\n")

    if not candidates:
        print("No candidates extracted. Check your data sources and try --from-file.")
        sys.exit(0)

    # --- Cluster ---
    print("Clustering and merging…")
    conventions = cluster_and_merge(candidates)
    print(f"  After clustering: {len(conventions)} conventions\n")

    # --- Filter by confidence ---
    before = len(conventions)
    conventions = [c for c in conventions if c["confidence"] >= args.min_confidence]
    print(f"  After confidence filter (≥{args.min_confidence}): "
          f"{len(conventions)} conventions (removed {before - len(conventions)})\n")

    # --- Enrich rationale ---
    if not args.no_rationale:
        conventions = enrich_rationale(conventions)

    # --- Build store ---
    commit_range = get_commit_range(args.repo, since_dt) \
                   if Path(args.repo).exists() else "unknown..HEAD"

    store = build_store(
        conventions=conventions,
        repo=args.repo,
        commit_range=commit_range,
        since=since_dt.date(),
        comments_scanned=len(comments),
    )

    save_json(args.out, store)

    # --- Summary ---
    print(f"\n Done!")
    print(f"  {len(conventions)} conventions extracted")
    if conventions:
        print(f"  Mean confidence: {store['stats']['mean_confidence']}")
        print(f"\n  Top 5 conventions:")
        for c in conventions[:5]:
            bar = "█" * int(c["confidence"] * 10) + "░" * (10 - int(c["confidence"] * 10))
            print(f"    [{bar}] {c['confidence']:.2f}  {c['rule'][:70]}")


if __name__ == "__main__":
    main()
