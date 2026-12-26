#!/usr/bin/env python3
"""Generate deterministic SHA-256 manifest.json for PC-000405 repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    files: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel == "manifest.json" or rel.startswith(".git/"):
            continue
        if p.suffix == ".pyc" or "__pycache__" in p.parts:
            continue
        files[rel] = sha256_file(p)
    manifest = {
        "problem": "PC-000405",
        "repo": "xiaohuang-6/pc-405-picocavity-mode-volume",
        "file_count": len(files),
        "files": files,
    }
    out = root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"MANIFEST_WRITTEN file_count={len(files)} out=manifest.json")


if __name__ == "__main__":
    main()
