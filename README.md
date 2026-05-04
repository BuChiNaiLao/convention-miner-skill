<div align="center">

# Convention Miner

**Mine & Enforce Your Team's Unwritten Coding Rules**

*A Claude Code Skill that extracts implicit coding conventions from PR history and enforces them on every new diff.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-Skill-orange.svg)](https://claude.ai/code)

</div>

---

## What it does

Most AI code reviewers enforce *generic* best practices. Convention Miner enforces **your team's actual rules** — the ones that live only in PR review comments:

```
"We always use logger.error, never print()"        → enforced
"DB queries belong in the repository layer"         → enforced
"Don't import from sibling modules directly"        → enforced
"Every public function needs a docstring"           → enforced
```

Convention Miner has **two phases**:

| Phase | Input | Output | When to run |
|-------|-------|--------|-------------|
| **MINE** | Git history + PR comments | `conventions.json` — your team's rule book | Once, then weekly |
| **ENFORCE** | New PR diff + `conventions.json` | Structured review comment | On every PR |

```
┌─────────────────────────────────────────────────────────┐
│                     MINE phase                          │
│                                                         │
│  PR comments ──┐                                        │
│                ├──→ LLM extraction ──→ Cluster ──→ conventions.json
│  Git history ──┘                                        │
│                                                         │
├─────────────────────────────────────────────────────────┤
│                    ENFORCE phase                        │
│                                                         │
│  PR diff ──┐                                            │
│            ├──→ Convention selection ──→ LLM review ──→ Review comment
│  conventions.json ─┘                                    │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Mine conventions from your repo

```bash
# From GitHub PR comments (requires GITHUB_TOKEN)
python scripts/mine.py --repo owner/repo --github --since 180d --out conventions.json

# From a local repo's git history
python scripts/mine.py --repo . --since 180d --out conventions.json

# From pre-collected comments (no API needed)
python scripts/mine.py --from-file scripts/sample_comments.json --out conventions.json
```

### 3. Review a PR diff

```bash
python scripts/enforce.py \
  --diff your_pr.diff \
  --conventions conventions.json
```

### 4. Post review to GitHub

```bash
python scripts/enforce.py \
  --diff your_pr.diff \
  --conventions conventions.json \
  --post-github --pr 42 --repo owner/repo
```

---

## Sample Output

```markdown
## Convention Miner review

> Checked against **6** team conventions · **2** violation(s) found

### Must fix

**`src/services/user.py:21`** — _error-handling-logger_
Use logger.error(exc) for all caught exceptions, never print().
```python
logger.error(f"Failed to get user: {e}")
```

**`src/api/routes/user_routes.py:14`** — _db-calls-in-repository_
All database queries must live in the repository layer, not in route handlers.
> Convention: Database queries should live in the repository/ layer
```

---

## Data Model

Every convention is a structured object with evidence:

```json
{
  "id": "error-handling-logger-a3f2b1",
  "category": "error_handling",
  "rule": "Use logger.error(exc) for all caught exceptions, never print().",
  "confidence": 0.92,
  "author_count": 4,
  "evidence": [
    {
      "pr_number": 234,
      "author": "alice",
      "comment_body": "Please use logger.error here — print() won't show up in our Datadog alerts."
    }
  ]
}
```

Full schema: [references/schemas.md](references/schemas.md)

---

## CI/CD Integration

Copy the workflow templates from [`assets/github-actions.yml`](assets/github-actions.yml) to automate:

- **On every PR**: `enforce.py` posts a review comment with violations
- **Weekly**: `mine.py` refreshes `conventions.json` and opens a PR for human review

```yaml
# .github/workflows/convention-review.yml
- name: Run Convention Miner
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
    GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
  run: |
    python scripts/enforce.py \
      --diff pr.diff \
      --conventions conventions.json \
      --post-github \
      --pr ${{ github.event.pull_request.number }} \
      --repo ${{ github.repository }}
```

---

## Project Structure

```
convention-miner-skill/
├── SKILL.md                  ← Claude Code skill definition
├── README.md                 ← You are here
├── LICENSE                   ← MIT
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── mine.py               ← MINE phase CLI
│   ├── enforce.py            ← ENFORCE phase CLI
│   ├── utils.py              ← Shared helpers (embed, cluster, LLM, GitHub)
│   └── sample_comments.json  ← 12 example PR comments for demo
│
├── references/
│   ├── schemas.md            ← Pydantic data models
│   ├── prompts.md            ← LLM prompt templates
│   ├── eval-guide.md         ← Evaluation rubric
│   ├── vector-store.md       ← ChromaDB setup for large repos
│   └── fallback-style-mining.md  ← Code-style analysis when PR comments are sparse
│
├── evals/
│   ├── evals.json            ← Test cases
│   └── fixtures/             ← Test fixtures (diffs, conventions)
│
├── assets/
│   └── github-actions.yml    ← CI/CD workflow templates (ENFORCE + MINE + Bootstrap)
│
├── conventions_sample.json   ← Example ConventionStore (6 conventions)
└── pr_violation.diff         ← Example diff with violations to test against
```

---

## How it works

### MINE phase

1. **Collect** — Fetches PR review comments from GitHub API, or analyzes local git history
2. **Extract** — Sends comment batches to Claude; LLM identifies recurring rules with category, confidence, and evidence indices
3. **Cluster** — Embeds rule text with Anthropic embeddings, clusters near-duplicates at cosine similarity 0.85
4. **Score** — Computes confidence: `0.3*evidence + 0.4*author_agreement + 0.3*recency`
5. **Store** — Writes `conventions.json` with full evidence chains

### ENFORCE phase

1. **Parse** — Extracts added lines from the unified diff
2. **Select** — Filters conventions by file extension and semantic similarity (top 20)
3. **Review** — Claude reviews the diff against selected conventions, returns structured violations
4. **Format** — Renders as GitHub-ready markdown with must-fix / suggestion severity

---

## Evaluation

Run the built-in eval suite:

```bash
python run_evals.py --evals evals/evals.json --out evals/results/
python grade_evals.py --results evals/results/ --out evals/grades.json
```

| Metric | Target | How to measure |
|--------|--------|----------------|
| Extraction precision | >= 0.80 | Human labels on 50-convention sample |
| Review precision | >= 0.80 | % of flagged violations that are real |
| False positive rate | <= 0.15 | % of review comments marked "not useful" |
| Convention stability | >= 0.85 | Jaccard similarity between runs |

Full evaluation guide: [references/eval-guide.md](references/eval-guide.md)

---

## Large Repos (200+ conventions)

For repos with many conventions, use ChromaDB as a vector store for fast semantic search:

```bash
pip install chromadb
```

See [references/vector-store.md](references/vector-store.md) for setup.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "No conventions found" | Need ~50+ PR review comments. Try `--from-file` with collected data, or let code-style fallback kick in. |
| "Too many false positives" | Lower `--min-confidence` to 0.7, ensure `author_count >= 2` |
| "Reviews are too slow" | Split diff by directory, or limit to top 20 conventions |
| "Monorepo" | Partition ConventionStore by language/service |

---

## License

[MIT](LICENSE)
