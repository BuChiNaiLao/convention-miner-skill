# Vector Store (Large Repo Setup)

For repos with >200 conventions, replace the in-memory JSON store with
ChromaDB. This enables fast semantic search without embedding everything
on every ENFORCE run.

## When to use this

Switch from `conventions.json` to ChromaDB when:
- Convention count exceeds ~200 (JSON file approach still works but
  semantic filtering becomes slow)
- You want persistent incremental updates (add new conventions without
  re-embedding the whole store)
- Multiple services share one convention store (monorepo)

For most teams (20–80 conventions), stick with the default JSON approach.

---

## Setup

```bash
pip install chromadb
```

ChromaDB runs embedded (no server needed) — it writes to a local directory.

---

## Initialise the store

```python
import chromadb
from chromadb.utils.embedding_functions import (
    AnthropicEmbeddingFunction,
)
import os

# Persistent store — survives restarts
client = chromadb.PersistentClient(path=".convention-store")

embed_fn = AnthropicEmbeddingFunction(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    model_name="voyage-3",
)

collection = client.get_or_create_collection(
    name="conventions",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)
```

---

## Writing conventions

```python
def upsert_convention(collection, convention: dict) -> None:
    """Add or update a convention in the vector store."""
    collection.upsert(
        ids=[convention["id"]],
        documents=[convention["rule"]],        # embedded text
        metadatas=[{
            "category":   convention["category"],
            "confidence": convention["confidence"],
            "applies_to": ",".join(convention.get("applies_to", [])),
            "author_count": convention["author_count"],
        }],
    )

# Write all conventions from a JSON store
import json
store = json.load(open("conventions.json"))
for c in store["conventions"]:
    upsert_convention(collection, c)

print(f"Upserted {collection.count()} conventions")
```

---

## Querying (replaces semantic_filter in enforce.py)

```python
def retrieve_relevant_conventions(
    collection,
    diff_summary: str,
    diff_extensions: list[str],
    top_k: int = 20,
    min_confidence: float = 0.5,
) -> list[dict]:
    """
    Retrieve the most relevant conventions for this diff.
    Filters by extension and confidence before semantic ranking.
    """
    # Build metadata filter
    where_conditions = {"confidence": {"$gte": min_confidence}}

    results = collection.query(
        query_texts=[diff_summary],
        n_results=min(top_k, collection.count()),
        where=where_conditions,
        include=["documents", "metadatas", "distances"],
    )

    conventions = []
    for i, conv_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i]
        applies_to = meta.get("applies_to", "").split(",") if meta.get("applies_to") else []

        # Post-filter by extension
        if applies_to and not any(ext in diff_extensions for ext in applies_to):
            continue

        conventions.append({
            "id": conv_id,
            "rule": results["documents"][0][i],
            "category": meta.get("category"),
            "confidence": meta.get("confidence"),
            "applies_to": applies_to,
            # Note: full convention details (evidence, examples) must be
            # loaded from conventions.json or a separate metadata store
        })

    return conventions
```

**Important**: ChromaDB stores only what you put in the `metadatas` dict.
If you need the full `evidence` list and `violation_examples` at review time,
keep a parallel `conventions.json` as the source of truth and use ChromaDB
only for retrieval. Join on `id` to get the full object:

```python
# Load full store for joining
full_store = {c["id"]: c for c in json.load(open("conventions.json"))["conventions"]}

# After retrieval:
full_conventions = [full_store[c["id"]] for c in retrieved if c["id"] in full_store]
```

---

## Incremental updates (weekly mine run)

On a new mine run, don't rebuild the whole store — upsert the delta:

```python
import json
from datetime import date

old_store = json.load(open("conventions.json"))
new_store  = json.load(open("conventions_new.json"))

old_ids = {c["id"] for c in old_store["conventions"]}
new_ids = {c["id"] for c in new_store["conventions"]}

added   = new_ids - old_ids
updated = {c["id"] for c in new_store["conventions"]
           if c["id"] in old_ids
           and c["confidence"] != {x["id"]: x for x in old_store["conventions"]}.get(c["id"], {}).get("confidence")}
removed = old_ids - new_ids

print(f"Delta: +{len(added)} added, ~{len(updated)} updated, -{len(removed)} removed")

for c in new_store["conventions"]:
    if c["id"] in added | updated:
        upsert_convention(collection, c)

if removed:
    collection.delete(ids=list(removed))
```

---

## Collection stats

```python
print(f"Conventions in store : {collection.count()}")
print(f"Store path           : .convention-store/")

# Peek at stored items
sample = collection.peek(limit=3)
for i, cid in enumerate(sample["ids"]):
    print(f"  {cid}: {sample['documents'][i][:60]}…")
```

---

## Migrating back to JSON

If you outgrow ChromaDB or want portability:

```python
# Export everything from ChromaDB back to JSON format
all_items = collection.get(include=["documents", "metadatas"])
for i, cid in enumerate(all_items["ids"]):
    print(cid, all_items["documents"][i])
```
