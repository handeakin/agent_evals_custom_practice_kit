"""Fingerprints: which code and which dataset a results file was made with.

The runner saves them in results/<label>.json (config.code_hash, config.dataset_hash). CI
recomputes them from the repo: if they differ, the results were made with different code
and are stale. Standard library only, so CI doesn't need the agent's dependencies.
"""

import hashlib
from pathlib import Path

ROOT = Path(__file__).parent.parent
CODE_DIRS = ["agent", "db"]  # the code being measured (tools, prompts, database)


def _hash_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def code_hash() -> str:
    """Hash of every .py file in agent/ and db/: changes when a prompt, tool or the db code changes."""
    return _hash_files([p for d in CODE_DIRS for p in (ROOT / d).rglob("*.py")
                        if "__pycache__" not in p.parts])


def dataset_hash(dataset: str) -> str | None:
    """Hash of dataset/<name>.jsonl plus the data the database is built from."""
    path = Path(dataset) if dataset.endswith(".jsonl") else ROOT / "dataset" / f"{dataset}.jsonl"
    if not path.exists():
        return None
    data = [ROOT / "dataset" / f for f in ("orders.json", "customers.json", "docs.json")]
    return _hash_files([path, *[p for p in data if p.exists()]])
