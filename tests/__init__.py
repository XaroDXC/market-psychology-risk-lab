"""Test package bootstrap so unittest works without PYTHONPATH or pip install."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"

for path in (SRC_DIR, SCRIPTS_DIR):
    p_str = str(path)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)
