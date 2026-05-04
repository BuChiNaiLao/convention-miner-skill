# Fallback: Style Mining from Code

When a repo has fewer than 50 PR review comments in the lookback window,
the extraction signal is too weak to produce reliable conventions. This guide
covers the fallback: inferring implicit conventions directly from the code.

---

## When this kicks in

`mine.py` triggers the fallback automatically when `len(comments) < 50`.
You can also run it explicitly:

```bash
python scripts/mine.py --repo . --since 365d --no-github --out conventions.json
# If <50 comments found, code-style analysis runs automatically
```

Or force code-style-only:

```bash
python scripts/mine.py --repo . --from-file /dev/null --out conventions.json
# Empty comment file → pure code style analysis
```

---

## What gets analysed

### 1. Naming patterns

Extract all identifiers (functions, variables, classes) and measure
distribution across naming conventions:

```python
import ast, re
from pathlib import Path
from collections import Counter

def analyse_naming(repo_path: str) -> dict:
    patterns = Counter()
    for py_file in Path(repo_path).rglob("*.py"):
        try:
            tree = ast.parse(py_file.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
                if re.match(r'^[a-z][a-z0-9_]*$', name):
                    patterns["snake_case_functions"] += 1
                elif re.match(r'^[a-z][a-zA-Z0-9]*$', name):
                    patterns["camelCase_functions"] += 1
            elif isinstance(node, ast.ClassDef):
                if re.match(r'^[A-Z][a-zA-Z0-9]*$', node.name):
                    patterns["PascalCase_classes"] += 1
    return dict(patterns)
```

If >80% of functions are snake_case → emit convention with confidence 0.7.

### 2. Import organisation

```python
def analyse_imports(repo_path: str) -> list[str]:
    """Detect common import patterns."""
    conventions = []
    relative_count = 0
    absolute_count = 0

    for py_file in Path(repo_path).rglob("*.py"):
        try:
            tree = ast.parse(py_file.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    relative_count += 1
                else:
                    absolute_count += 1

    total = relative_count + absolute_count
    if total > 0:
        rel_pct = relative_count / total
        if rel_pct > 0.8:
            conventions.append("Prefer relative imports over absolute imports.")
        elif rel_pct < 0.2:
            conventions.append("Prefer absolute imports over relative imports.")

    return conventions
```

### 3. Error handling patterns

```python
def analyse_error_handling(repo_path: str) -> list[str]:
    """Check how exceptions are typically handled."""
    logger_count = 0
    print_count = 0
    bare_raise_count = 0

    for py_file in Path(repo_path).rglob("*.py"):
        content = py_file.read_text(errors="ignore")
        # Rough heuristics (not full AST — fast)
        in_except = False
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("except"):
                in_except = True
            elif in_except:
                if "logger." in stripped:
                    logger_count += 1
                    in_except = False
                elif "print(" in stripped:
                    print_count += 1
                    in_except = False
                elif stripped == "raise":
                    bare_raise_count += 1
                    in_except = False
                elif stripped and not stripped.startswith("#"):
                    in_except = False

    total = logger_count + print_count
    conventions = []
    if total > 0:
        if logger_count / total > 0.75:
            conventions.append(
                "Use logger.* for exception logging in except blocks, not print()."
            )
        elif print_count / total > 0.75:
            conventions.append(
                "Use print() for exception output (non-standard; consider switching to logger)."
            )
    return conventions
```

### 4. File structure patterns

```python
def analyse_file_structure(repo_path: str) -> list[str]:
    """Detect directory layout conventions."""
    path = Path(repo_path)
    conventions = []

    # Check for co-located tests
    test_files = list(path.rglob("test_*.py"))
    colocated = sum(
        1 for f in test_files
        if not any(p == "tests" for p in f.parts)
    )
    top_level = len(test_files) - colocated

    if test_files:
        if colocated / len(test_files) > 0.7:
            conventions.append(
                "Place test files alongside the module they test (co-located), not in a top-level tests/ directory."
            )
        elif top_level / len(test_files) > 0.7:
            conventions.append(
                "Place all test files in the top-level tests/ directory."
            )

    # Check for __init__.py-based packages
    init_files = list(path.rglob("__init__.py"))
    if init_files:
        conventions.append(
            "Use __init__.py to mark package boundaries and expose the public API."
        )

    return conventions
```

---

## Confidence calibration for code-style conventions

Code-style conventions extracted from files are inherently lower-confidence
than those from explicit reviewer comments. Apply a 0.2 discount:

| Source | Base confidence |
|---|---|
| PR review comment (3+ authors) | 0.85–0.95 |
| PR review comment (1–2 authors) | 0.60–0.80 |
| Code style (>80% consistency) | 0.55–0.70 |
| Code style (60–80% consistency) | 0.40–0.55 |

Conventions below 0.50 are stored but not enforced by default (shown only
in `--verbose` mode of enforce.py).

---

## Transparency in output

When conventions come from style analysis, always surface this in the
ConventionStore:

```json
{
  "id": "snake-case-naming-b2c8d5",
  "category": "naming",
  "rule": "Use snake_case for all Python variable and function names.",
  "rationale": "Inferred from code style: 94% of function names use snake_case.",
  "confidence": 0.65,
  "evidence": [],
  "_source": "code_style_analysis"
}
```

And in ENFORCE output, flag style-inferred rules visually:

```markdown
**`src/auth.py:14`** — _snake-case-naming_ ⚠️ inferred rule
`userId` should be `user_id` (snake_case).
> _This rule was inferred from code style, not explicit reviewer comments.
> Confidence: 0.65_
```

---

## TypeScript / Go / other languages

The same principle applies. For TypeScript:

```bash
# Use ESLint AST dump for more reliable analysis than regex
npx eslint --print-ast src/ > ast_dump.json
```

Then analyse the AST for:
- `const` vs `let` preference
- Interface vs type alias usage
- Arrow function vs function declaration
- Import style (named vs default exports)

Pass the AST dump to the LLM with `STYLE_MINING_SYSTEM` prompt and let it
do the pattern recognition.
