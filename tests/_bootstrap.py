"""Ensure src/ and scripts/ are importable when running tests directly or via unittest discover."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for rel in ("src", "scripts"):
    target = str(REPO_ROOT / rel)
    if target not in sys.path:
        sys.path.insert(0, target)
