---
name: convention-miner
description: >
  Use when the user wants to extract coding standards from a repo, auto-review a
  PR against team-specific (not generic) rules, build a living rule book from past
  reviews, audit why the AI reviewer keeps flagging "wrong" things, or onboard a
  new teammate by showing them unwritten team norms. Also trigger when the user
  says things like "our reviewer always complains about X", "make the AI know our
  style", "review this PR", or "what are our coding conventions".
---

# Convention Miner

Mine the unwritten rules your team actually follows — not generic lint rules —
and use them to review new code automatically.

## Dependencies

| Type | Packages |
|------|----------|
| Required | `gitpython`, `pygithub`, `anthropic` |
| Used by evals | `pyyaml` |
| Optional | `tree-sitter` (AST parsing), `chromadb` (vector store for large repos) |

## What this skill does

Most AI code reviewers apply universal best practices. They miss the rules that
live only in your team's muscle memory: "we always wrap DB calls in the
repository layer", "error messages go through the i18n helper even in internal
tools", "never import from a sibling module — go through the index". These rules
appear constantly in PR review comments but nowhere in any config file.

Convention Miner has two phases:

```
MINE phase   git log + PR comments + code samples → ConventionStore
ENFORCE phase  new PR diff + ConventionStore → structured review comment
```

Run MINE once (or on a schedule). Run ENFORCE on every PR.

---

## Quick start

```bash
# 1. Mine conventions from the last 6 months of PRs
python scripts/mine.py --repo . --since 180d --out conventions.json

# 2. Review a PR diff against the mined conventions
python scripts/enforce.py --diff pr_123.diff --conventions conventions.json

# 3. Optionally post the review to GitHub
python scripts/enforce.py --diff pr_123.diff --conventions conventions.json \
  --post-github --pr 123 --repo owner/repo
```

---

## Data model

Every mined convention is a `Convention` object. Keep this schema in mind when
reading or writing code — it is the lingua franca of the whole pipeline.

```python
class Convention(BaseModel):
    id: str                    # stable slug, e.g. "error-handling-logger"
    category: ConventionCategory
    rule: str                  # one sentence, imperative, ≤120 chars
    rationale: str | None      # why the team does this (inferred)
    confidence: float          # 0.0–1.0
    evidence: list[EvidenceRef]
    first_seen: date
    last_seen: date
    author_count: int          # distinct PR authors who reinforced this rule
    violation_examples: list[str]  # code snippets that break the rule
    compliant_examples: list[str]  # code snippets that follow it

class ConventionCategory(str, Enum):
    NAMING        = "naming"
    ARCHITECTURE  = "architecture"
    ERROR_HANDLING = "error_handling"
    TESTING       = "testing"
    SECURITY      = "security"
    STYLE         = "style"
    DEPENDENCY    = "dependency"
    DOCUMENTATION = "documentation"

class EvidenceRef(BaseModel):
    pr_number: int
    comment_body: str          # the original reviewer comment
    author: str
    date: date
```

Full Pydantic schemas with validators: see `references/schemas.md`.

---

## MINE phase

### Step 1 — Collect raw signals

Three signal sources, in descending signal quality:

| Source | Signal quality | Why |
|---|---|---|
| PR review comments (inline) | ★★★ | Explicit "this violates our rule" feedback |
| PR review comments (general) | ★★☆ | Often contain the rule but less localised |
| Commit message patterns | ★☆☆ | Implicit — inferred from what changed |
| Code style distribution | ★☆☆ | What the majority of files do |

Always collect PR comments first. Code style is a fallback when comments are sparse.

**Collecting PR comments (GitHub API):**

```python
# scripts/mine.py — collect phase (see full implementation there)
from github import Github

g = Github(os.environ["GITHUB_TOKEN"])
repo = g.get_repo("owner/repo")

comments = []
for pr in repo.get_pulls(state="closed", sort="updated", direction="desc"):
    if pr.updated_at < cutoff:
        break
    for review in pr.get_reviews():
        for comment in pr.get_review_comments():
            comments.append({
                "pr": pr.number,
                "author": comment.user.login,
                "body": comment.body,
                "path": comment.path,
                "diff_hunk": comment.diff_hunk,
                "date": comment.created_at.date(),
            })
```

**Collecting git history (local):**

```python
import git

repo = git.Repo(".")
for commit in repo.iter_commits(since="6 months ago"):
    # diff to parent, collect changed files and hunks
    ...
```

For large repos (>10k commits), use `--since` to limit scope. 6 months is a
good default — conventions drift; old comments may describe abandoned patterns.

### Step 2 — Extract conventions with LLM

Send batches of ~20 comments to the model with this prompt structure.
The model returns structured JSON — parse with Pydantic.

**System prompt (in `references/prompts.md`):**
> You are a code convention extractor. Given a list of PR review comments,
> identify recurring rules the team enforces. Return only rules that appear
> in multiple comments or that are stated with explicit normative language
> ("always", "never", "we use X for Y", "don't do this"). Ignore opinions
> about specific bugs — only extract generalizable rules.

**Output format:** See `references/schemas.md § LLMExtractionResponse`.

**Batching strategy:**
- Group comments by file extension first (`.py` rules stay separate from `.ts`)
- Batch size: 20 comments → ~3k tokens per call, cheap and parallelisable
- Run batches concurrently with `asyncio.gather`

### Step 3 — Cluster and deduplicate

Raw LLM output contains duplicates and near-duplicates.
Use embedding similarity to cluster, then pick the best representative.

```python
# Embed each candidate rule text
embeddings = embed_batch([c.rule for c in candidates])

# Agglomerative clustering at cosine similarity threshold 0.85
clusters = cluster(embeddings, threshold=0.85)

# Per cluster: merge evidence lists, take the highest-confidence rule text,
# compute author_count, set confidence = min(1.0, len(evidence) / 5)
merged = [merge_cluster(c) for c in clusters]
```

**Confidence scoring heuristic:**

```
confidence = min(1.0,
    0.3 * min(len(evidence), 5) / 5    # evidence volume (max 0.3)
  + 0.4 * min(author_count, 3) / 3     # multi-author agreement (max 0.4)
  + 0.3 * recency_score                # how recent (max 0.3)
)
```

Only surface conventions with `confidence >= 0.5` in reviews. Store all of them
in the ConventionStore — humans can inspect low-confidence ones.

### Step 4 — Persist to ConventionStore

```json
// conventions.json — human-readable, git-committable
{
  "generated_at": "2025-04-01T12:00:00Z",
  "repo": "owner/repo",
  "commit_range": "abc123..def456",
  "conventions": [ ...Convention objects... ],
  "stats": {
    "pr_comments_scanned": 1842,
    "conventions_found": 34,
    "mean_confidence": 0.73
  }
}
```

Commit `conventions.json` to the repo. Treat it like a lockfile — review diffs
when it changes. For large repos, use `chromadb` as a vector store instead
(see `references/vector-store.md`).

---

## ENFORCE phase

### Step 1 — Parse the PR diff

```python
import unidiff

patch = unidiff.PatchSet.from_filename("pr.diff")
changed_lines = []
for pf in patch:
    for hunk in pf:
        for line in hunk:
            if line.is_added:
                changed_lines.append({
                    "file": pf.path,
                    "line_no": line.target_line_no,
                    "content": str(line),
                })
```

Only review **added lines** (lines starting with `+`). Reviewing removed lines
produces noise — the team already approved the deletion.

### Step 2 — Select relevant conventions

Don't send all conventions to the LLM. Filter first:

```python
def relevant_conventions(diff_files: list[str], store: ConventionStore) -> list[Convention]:
    # 1. Filter by file extension match
    exts = {Path(f).suffix for f in diff_files}
    candidates = [c for c in store if c.applies_to_extensions(exts)]

    # 2. Semantic similarity: embed the diff summary, retrieve top-K
    if len(candidates) > 20:
        diff_summary = summarise_diff(diff_files)  # cheap LLM call
        candidates = semantic_search(diff_summary, candidates, k=20)

    # 3. Always include high-confidence conventions regardless
    must_include = [c for c in store if c.confidence >= 0.9]

    return dedupe(must_include + candidates)
```

This keeps the review prompt focused and cheap.

### Step 3 — Generate review with LLM

**Review prompt template (in `references/prompts.md`):**

> You are a code reviewer. The following are coding conventions this team
> enforces, each with real examples from past PRs. Review the diff below
> and flag any lines that violate these conventions.
>
> For each violation, output:
> - which convention is violated (by id)
> - the exact file path and line number
> - a one-sentence explanation referencing the convention
> - a suggested fix (≤5 lines of code)
> - severity: "must-fix" | "suggestion"
>
> Only flag violations you are confident about. Do not invent new conventions
> not in the list. Do not flag things that are stylistic preferences not
> covered by the conventions.

**Output schema:** `ReviewResult` — see `references/schemas.md`.

### Step 4 — Format and post

```python
# Format as GitHub review comment markdown
comment = format_review(result)  # see scripts/enforce.py

# Post via GitHub API
pr.create_review(
    body=comment,
    event="COMMENT",  # never "REQUEST_CHANGES" — leave that to humans
)
```

**Always use `COMMENT`, never `REQUEST_CHANGES`.** The tool is advisory.
Blocking merges based on automated reviews erodes trust fast.

---

## Output format

Reviews ALWAYS follow this template:

```markdown
## Convention Miner review

> Checked against {N} team conventions · {M} violations found

### Must fix

**`src/services/user.py:42`** — _error-handling-logger_
The team uses `logger.error(exc)` for all exceptions (enforced in PR #234, #289).
```python
# suggested fix
logger.error(exc)
raise
```

### Suggestions

**`src/api/routes.py:88`** — _db-calls-in-repository_
Database queries should live in the `repository/` layer, not in route handlers.
Evidence: PR #178, #203, #301 (3 authors).

---
_Conventions last updated: 2025-04-01 · [View full rule book](conventions.json)_
```

---

## CI/CD integration

### GitHub Actions

```yaml
# .github/workflows/convention-review.yml
name: Convention review
on: [pull_request]

jobs:
  review:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }

      - name: Generate diff
        run: git diff origin/${{ github.base_ref }}...HEAD > pr.diff

      - name: Run Convention Miner
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
        run: |
          pip install -r requirements.txt
          python scripts/enforce.py \
            --diff pr.diff \
            --conventions conventions.json \
            --post-github \
            --pr ${{ github.event.pull_request.number }} \
            --repo ${{ github.repository }}
```

### Keeping conventions fresh

Run the MINE phase on a schedule (weekly is enough for most teams):

```yaml
on:
  schedule:
    - cron: "0 3 * * 1"  # every Monday at 03:00 UTC
```

The script updates `conventions.json` and opens a PR with the diff for humans
to review. This keeps the rule book honest.

---

## Evaluation

For measuring quality, see `evals/evals.json` for test cases and
`references/eval-guide.md` for the rubric.

Key metrics to track:

| Metric | Target | How to measure |
|---|---|---|
| Precision | >0.80 | Human labels on 50-comment sample |
| Recall | >0.70 | Known-violation test cases |
| False positive rate | <0.15 | % of review comments marked "not useful" |
| Convention stability | >0.85 | Jaccard similarity between weekly runs |

---

## Troubleshooting

**"No conventions found"** — PR comment history is too sparse. Need at least
~50 review comments for reliable extraction. Fall back to code-style analysis
(see `references/fallback-style-mining.md`).

**"Too many false positives"** — Lower `confidence` threshold to `0.7` and
increase `author_count` minimum to `2`. The rule must be corroborated by at
least two different reviewers to be enforced.

**"Reviews are too slow"** — The enforce step should take <10s. If it's
slower, the diff is too large (>500 changed lines). Split the diff by directory
and run convention groups in parallel.

**Monorepo with multiple languages** — Partition the ConventionStore by
language/service. Pass `--scope packages/api` to enforce only relevant rules.

---

## File index

```
convention-miner/
├── SKILL.md                  ← you are here
├── scripts/
│   ├── mine.py               ← MINE phase entry point
│   ├── enforce.py            ← ENFORCE phase entry point
│   └── utils.py              ← shared helpers (embed, cluster, github)
├── references/
│   ├── schemas.md            ← full Pydantic schemas + JSON examples
│   ├── prompts.md            ← all LLM prompt templates
│   ├── eval-guide.md         ← evaluation rubric and grading criteria
│   ├── vector-store.md       ← chromadb setup for large repos
│   └── fallback-style-mining.md  ← when PR comments are sparse
├── evals/
│   └── evals.json            ← test cases
└── assets/
    └── github-actions.yml     ← copy-paste CI template
```

Read `references/schemas.md` next if you're implementing the pipeline.
Read `references/prompts.md` next if you're tuning extraction quality.
