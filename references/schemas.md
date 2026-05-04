# Schemas

Full data models for Convention Miner. All runtime validation uses Pydantic v2.

---

## Convention (core object)

```python
from pydantic import BaseModel, Field, field_validator
from enum import Enum
from datetime import date

class ConventionCategory(str, Enum):
    NAMING         = "naming"
    ARCHITECTURE   = "architecture"
    ERROR_HANDLING = "error_handling"
    TESTING        = "testing"
    SECURITY       = "security"
    STYLE          = "style"
    DEPENDENCY     = "dependency"
    DOCUMENTATION  = "documentation"

class EvidenceRef(BaseModel):
    pr_number:    int
    comment_body: str          # original reviewer comment, truncated to 300 chars
    author:       str          # GitHub login
    date:         date

class Convention(BaseModel):
    id:                  str            # kebab-case slug, stable across runs
    category:            ConventionCategory
    rule:                str            # imperative sentence, ≤120 chars
    rationale:           str | None = None
    confidence:          float          # 0.0–1.0
    evidence:            list[EvidenceRef]
    first_seen:          date
    last_seen:           date
    author_count:        int
    applies_to:          list[str]      # file extensions e.g. [".py", ".pyi"]
    violation_examples:  list[str] = [] # short code snippets
    compliant_examples:  list[str] = []

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        return max(0.0, min(1.0, v))

    @field_validator("rule")
    @classmethod
    def rule_is_imperative(cls, v: str) -> str:
        if len(v) > 120:
            raise ValueError("rule must be ≤120 chars")
        return v

    def applies_to_extensions(self, exts: set[str]) -> bool:
        if not self.applies_to:
            return True   # universal rule
        return bool(exts & set(self.applies_to))
```

---

## ConventionStore (top-level file)

```python
class StoreStats(BaseModel):
    pr_comments_scanned:  int
    conventions_found:    int
    mean_confidence:      float
    languages_covered:    list[str]

class ConventionStore(BaseModel):
    schema_version:  str = "1.0"
    generated_at:    str           # ISO-8601 datetime
    repo:            str           # "owner/repo"
    commit_range:    str           # "abc123..def456"
    since_date:      date
    conventions:     list[Convention]
    stats:           StoreStats
```

**Example `conventions.json`:**

```json
{
  "schema_version": "1.0",
  "generated_at": "2025-04-01T03:00:00Z",
  "repo": "acme/backend",
  "commit_range": "a1b2c3..d4e5f6",
  "since_date": "2024-10-01",
  "stats": {
    "pr_comments_scanned": 1842,
    "conventions_found": 34,
    "mean_confidence": 0.73,
    "languages_covered": ["python", "typescript"]
  },
  "conventions": [
    {
      "id": "error-handling-logger",
      "category": "error_handling",
      "rule": "Use logger.error(exc) for all caught exceptions, never print() or bare raise.",
      "rationale": "Ensures errors are captured by the logging pipeline and have stack traces.",
      "confidence": 0.92,
      "applies_to": [".py"],
      "author_count": 4,
      "first_seen": "2024-11-03",
      "last_seen": "2025-03-28",
      "evidence": [
        {
          "pr_number": 234,
          "comment_body": "Please use logger.error here — print() won't show up in our alerts.",
          "author": "alice",
          "date": "2024-11-03"
        },
        {
          "pr_number": 289,
          "comment_body": "Same here, always logger.error so Datadog picks it up.",
          "author": "bob",
          "date": "2024-12-14"
        }
      ],
      "violation_examples": ["except Exception as e:\n    print(e)"],
      "compliant_examples": ["except Exception as e:\n    logger.error(e)\n    raise"]
    }
  ]
}
```

---

## LLMExtractionResponse

What the LLM returns during the MINE phase. Parsed and validated before merging
into the ConventionStore.

```python
class CandidateConvention(BaseModel):
    rule:           str
    category:       ConventionCategory
    rationale:      str | None = None
    evidence_index: list[int]     # indices into the input comment batch
    confidence:     float         # LLM's self-assessed confidence

class LLMExtractionResponse(BaseModel):
    conventions:    list[CandidateConvention]
    skipped_count:  int   # comments the LLM judged as non-rule (bug-specific, etc.)
```

**Notes:**
- `evidence_index` maps back to the batch array. The pipeline resolves these
  into full `EvidenceRef` objects after parsing.
- If the LLM returns `confidence > 1.0` or `< 0.0`, clamp silently — models
  occasionally hallucinate out-of-range floats.

---

## ReviewResult

Output of the ENFORCE phase. Serialised to JSON before formatting as markdown.

```python
class Severity(str, Enum):
    MUST_FIX   = "must-fix"
    SUGGESTION = "suggestion"

class Violation(BaseModel):
    convention_id:   str
    convention_rule: str           # denormalised for readability
    file:            str
    line_no:         int
    explanation:     str           # ≤ 80 chars
    suggested_fix:   str | None    # short code snippet
    severity:        Severity

class ReviewResult(BaseModel):
    pr_number:          int | None
    conventions_checked: int
    violations:         list[Violation]
    skipped_reason:     str | None  # e.g. "diff too large, scoped to top 20 conventions"
```

**Example output:**

```json
{
  "pr_number": 412,
  "conventions_checked": 18,
  "violations": [
    {
      "convention_id": "error-handling-logger",
      "convention_rule": "Use logger.error(exc) for all caught exceptions.",
      "file": "src/services/user.py",
      "line_no": 42,
      "explanation": "Bare print() won't appear in Datadog alerts.",
      "suggested_fix": "except Exception as e:\n    logger.error(e)\n    raise",
      "severity": "must-fix"
    }
  ],
  "skipped_reason": null
}
```

---

## evals.json schema

```json
{
  "skill_name": "convention-miner",
  "evals": [
    {
      "id": 1,
      "prompt": "Mine conventions from the sample repo at fixtures/sample-repo and review the diff at fixtures/pr_001.diff",
      "expected_output": "At least 3 conventions extracted; review flags the logger.error violation at line 42",
      "files": ["fixtures/sample-repo.zip", "fixtures/pr_001.diff"],
      "assertions": [
        {
          "id": "conventions_found",
          "description": "At least 3 conventions extracted with confidence >= 0.5",
          "type": "programmatic"
        },
        {
          "id": "violation_detected",
          "description": "Review output mentions error-handling-logger violation",
          "type": "llm_judge"
        },
        {
          "id": "no_hallucinated_rules",
          "description": "All cited convention IDs exist in conventions.json",
          "type": "programmatic"
        }
      ]
    }
  ]
}
```
