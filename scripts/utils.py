"""
utils.py — shared helpers for Convention Miner.

Imported by mine.py and enforce.py. Nothing here should have side effects at
import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import anthropic

# ---------------------------------------------------------------------------
# Anthropic client (lazy singleton)
# ---------------------------------------------------------------------------

_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY is not set")
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# LLM call helpers
# ---------------------------------------------------------------------------

SONNET = "claude-sonnet-4-5"


def llm_call(
    system: str,
    user: str,
    *,
    model: str = SONNET,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    retries: int = 2,
) -> str:
    """
    Call Claude and return the text content.
    Retries once on malformed JSON hint (appends correction note).
    """
    client = get_client()
    messages: list[dict] = [{"role": "user", "content": user}]

    for attempt in range(retries + 1):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=messages,
            )
            return resp.content[0].text
        except anthropic.APIError as e:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"  [retry {attempt+1}] API error: {e}. Waiting {wait}s…")
            time.sleep(wait)

    raise RuntimeError("llm_call exhausted retries")  # unreachable


def llm_json(
    system: str,
    user: str,
    *,
    model: str = SONNET,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> Any:
    """
    Call Claude expecting a JSON response. Strips markdown fences.
    Retries once with an explicit correction note if parsing fails.
    """
    raw = llm_call(system, user, model=model, temperature=temperature,
                   max_tokens=max_tokens)
    try:
        return _parse_json(raw)
    except json.JSONDecodeError:
        # Retry with explicit correction
        correction = (
            user + "\n\n---\nYour previous response was not valid JSON. "
            "Return ONLY the JSON object with no markdown fences, "
            "no preamble, and no trailing text."
        )
        raw2 = llm_call(system, correction, model=model, temperature=temperature,
                        max_tokens=max_tokens)
        return _parse_json(raw2)


def _parse_json(text: str) -> Any:
    """Strip ``` fences and parse."""
    text = text.strip()
    # Remove ```json … ``` or ``` … ```
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Embedding + cosine similarity
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts using the Anthropic embeddings endpoint.
    Returns a list of float vectors (one per text).

    Note: Anthropic's embedding model returns 1536-dim vectors.
    """
    client = get_client()
    # Batch in groups of 96 (API limit)
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), 96):
        batch = texts[i : i + 96]
        resp = client.embeddings.create(
            model="voyage-3",   # Anthropic-hosted Voyage embeddings
            input=batch,
        )
        all_embeddings.extend([item.embedding for item in resp.embeddings])
    return all_embeddings


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Agglomerative clustering (no sklearn dependency)
# ---------------------------------------------------------------------------

def cluster_by_similarity(
    embeddings: list[list[float]],
    threshold: float = 0.85,
) -> list[list[int]]:
    """
    Simple greedy agglomerative clustering.
    Returns groups of indices. Items within a group are similar (>= threshold).
    """
    n = len(embeddings)
    assigned = [-1] * n
    clusters: list[list[int]] = []

    for i in range(n):
        if assigned[i] != -1:
            continue
        # Start a new cluster with i
        cluster_id = len(clusters)
        clusters.append([i])
        assigned[i] = cluster_id
        for j in range(i + 1, n):
            if assigned[j] != -1:
                continue
            sim = cosine_similarity(embeddings[i], embeddings[j])
            if sim >= threshold:
                clusters[cluster_id].append(j)
                assigned[j] = cluster_id

    return clusters


# ---------------------------------------------------------------------------
# Convention ID generation (stable slug)
# ---------------------------------------------------------------------------

def make_convention_id(rule: str) -> str:
    """
    Stable, human-readable ID from the rule text.
    Normalise → first 8 words → kebab-case → 6-char hash suffix for uniqueness.

    e.g. "Use logger.error(exc) for all caught exceptions." → "use-logger-error-for-all-caught-exceptions-a3f2b1"
    """
    # Normalise
    normalised = rule.lower()
    normalised = re.sub(r"[^\w\s]", " ", normalised)   # remove punctuation
    normalised = re.sub(r"\s+", " ", normalised).strip()

    words = normalised.split()[:8]
    slug = "-".join(words)

    # 6-char hash for uniqueness
    suffix = hashlib.md5(rule.encode()).hexdigest()[:6]
    return f"{slug}-{suffix}"


# ---------------------------------------------------------------------------
# Date / JSON serialisation helpers
# ---------------------------------------------------------------------------

class DateEncoder(json.JSONEncoder):
    """JSON encoder that handles date and datetime objects."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (date, datetime)):
            return obj.isoformat()
        return super().default(obj)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, cls=DateEncoder)
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# GitHub helpers (optional — only imported when GITHUB_TOKEN is set)
# ---------------------------------------------------------------------------

def get_github_repo(repo_slug: str):  # type: ignore[return]
    """
    Return a PyGithub Repository object.
    Raises ImportError if PyGithub is not installed.
    Raises EnvironmentError if GITHUB_TOKEN is not set.
    """
    try:
        from github import Github
    except ImportError:
        raise ImportError("PyGithub is required for GitHub integration. "
                          "Run: pip install PyGithub")
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise EnvironmentError("GITHUB_TOKEN is not set")
    return Github(token).get_repo(repo_slug)


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

def compute_confidence(
    evidence_count: int,
    author_count: int,
    days_since_last: int,
) -> float:
    """
    Heuristic confidence score. See SKILL.md for rationale.

    - evidence_count: number of supporting comments (capped at 5 for scoring)
    - author_count: distinct authors (capped at 3 for scoring)
    - days_since_last: days since the most recent evidence (lower = more recent = better)
    """
    evidence_score = min(evidence_count, 5) / 5 * 0.3
    author_score   = min(author_count, 3) / 3 * 0.4
    recency_score  = max(0.0, 1.0 - days_since_last / 365) * 0.3
    return round(evidence_score + author_score + recency_score, 4)


# ---------------------------------------------------------------------------
# Diff parsing helpers (used by enforce.py)
# ---------------------------------------------------------------------------

def parse_added_lines(diff_text: str) -> list[dict]:
    """
    Parse a unified diff and return only added lines.
    Returns list of {file, line_no, content} dicts.
    """
    added: list[dict] = []
    current_file = ""
    target_line = 0

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("+++ "):
            # +++ b/src/foo.py  →  src/foo.py
            current_file = raw_line[6:].strip() if raw_line.startswith("+++ b/") \
                           else raw_line[4:].strip()
        elif raw_line.startswith("@@ "):
            # @@ -a,b +c,d @@ → target starts at c
            m = re.search(r"\+(\d+)", raw_line)
            target_line = int(m.group(1)) - 1 if m else 0
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            target_line += 1
            added.append({
                "file": current_file,
                "line_no": target_line,
                "content": raw_line[1:],  # strip leading +
            })
        elif not raw_line.startswith("-"):
            target_line += 1  # context line

    return added


def chunk_lines(lines: list[dict], chunk_size: int = 200) -> list[list[dict]]:
    """Split added lines into chunks for LLM review (avoids huge prompts)."""
    return [lines[i : i + chunk_size] for i in range(0, len(lines), chunk_size)]
