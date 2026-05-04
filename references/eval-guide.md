# Evaluation Guide

How to measure whether Convention Miner is working. Two dimensions: extraction
quality (MINE phase) and review quality (ENFORCE phase).

---

## Metrics overview

| Metric | Phase | Target | Meaning |
|---|---|---|---|
| Extraction precision | MINE | ≥ 0.80 | Of extracted conventions, % that are real team rules |
| Extraction recall | MINE | ≥ 0.70 | Of actual team rules, % that were found |
| Review precision | ENFORCE | ≥ 0.80 | Of flagged violations, % that humans agree are real |
| Review recall | ENFORCE | ≥ 0.65 | Of real violations in test diffs, % that were flagged |
| False positive rate | ENFORCE | ≤ 0.15 | % of review comments marked "not useful" by reviewers |
| Convention stability | MINE | ≥ 0.85 | Jaccard similarity between runs on same data |

---

## MINE phase evaluation

### Human labelling protocol

1. Take a random sample of 50 mined conventions.
2. For each, ask a senior team member (not involved in mining): "Is this a rule
   your team actually enforces?"
3. Responses: Yes / No / "We used to but stopped" (counts as No).
4. Precision = Yes / 50.

### Recall estimation

Recall requires a gold set. Build one by asking 2–3 senior engineers:
"List 10 rules you'd tell a new hire about our codebase." Then run mining and
check coverage.

This is expensive to do thoroughly — prioritise precision in practice. Low
precision destroys trust; low recall is an acceptable tradeoff.

### Convention stability test

Run MINE twice on the same date range. Compare resulting convention IDs.

```python
def jaccard(set_a: set, set_b: set) -> float:
    return len(set_a & set_b) / len(set_a | set_b)

ids_run1 = {c["id"] for c in store_1["conventions"]}
ids_run2 = {c["id"] for c in store_2["conventions"]}
stability = jaccard(ids_run1, ids_run2)
```

Target: ≥ 0.85. Below 0.70 means the clustering or ID generation is unstable —
check `utils.py:make_id()` for non-determinism.

---

## ENFORCE phase evaluation

### Test case fixtures

Test diffs live in `evals/fixtures/`. Each fixture has:

```
evals/fixtures/
├── pr_001/
│   ├── pr.diff             ← the diff to review
│   ├── conventions.json    ← the ConventionStore to use
│   └── expected.json       ← ground-truth violations
```

`expected.json` format:

```json
{
  "violations": [
    {
      "file": "src/services/user.py",
      "line_no": 42,
      "convention_id": "error-handling-logger",
      "severity": "must-fix"
    }
  ],
  "true_negatives": ["src/api/routes.py:88"]
}
```

### Assertion types

**Programmatic assertions** (fast, deterministic):
- `conventions_found_count` — len(store.conventions) >= N
- `no_hallucinated_ids` — all violation.convention_id values exist in store
- `line_numbers_valid` — all cited line numbers exist in the diff
- `json_schema_valid` — output parses against ReviewResult schema

**LLM-judge assertions** (for content quality):
- `violation_explanation_clear` — "Is this explanation understandable to a developer unfamiliar with the codebase?"
- `fix_is_applicable` — "If applied, would this suggested fix actually satisfy the convention?"
- `no_extra_conventions` — "Does the review flag any issues not covered by the provided conventions?"

### Grading rubric for LLM judge

```
For each LLM-judge assertion:
  PASS  = clear yes, no caveats
  FAIL  = clear no
  SKIP  = assertion not applicable to this test case

Overall test case score = PASS / (PASS + FAIL)
```

### Interpreting results

| Score | Meaning | Action |
|---|---|---|
| ≥ 0.85 | Good | Ship it |
| 0.70–0.84 | Acceptable | Monitor false positive rate in production |
| 0.55–0.69 | Needs work | Tune prompts in `references/prompts.md` |
| < 0.55 | Broken | Check data pipeline first, then prompts |

---

## Running evals

```bash
# Run all test cases
python scripts/run_evals.py --evals evals/evals.json --out evals/results/

# Run a single test case
python scripts/run_evals.py --id 1 --out evals/results/

# Grade results (outputs pass/fail per assertion)
python scripts/grade_evals.py --results evals/results/ --out evals/grades.json
```

See `scripts/run_evals.py` and `scripts/grade_evals.py` for implementation.

---

## Common failure modes

**High false positive rate (>20%)** — most common cause: conventions extracted
from one-off reviewer opinions rather than repeated rules. Increase the evidence
threshold: require `author_count >= 2` before enforcing a rule.

**Low recall (<60%)** — conventions being filtered out before the review prompt.
Check `enforce.py:relevant_conventions()` — the semantic search might be
excluding rules with low embedding similarity to the diff summary.

**Unstable convention IDs** — `make_id()` uses the rule text to generate a slug.
If the LLM rephrases the same rule differently across runs, IDs diverge. Fix by
normalising rule text before slugging: lowercase, strip punctuation, truncate
to first 8 words.

**JSON schema errors from LLM** — add explicit JSON schema to the system prompt
(the Pydantic model serialised with `model_json_schema()`). Models follow
explicit schemas more reliably than prose descriptions.
