"""Repository hygiene linter for market-psychology-risk-lab.

Checks:
1. Zero em dashes (U+2014) and zero en dashes (U+2013) across all text files.
2. Zero semicolons (';') in Markdown prose outside fenced code blocks and inline code.
3. Zero private/proprietary leak tokens across all files (including playbooks/, docs/, artifacts/).
4. Zero third-party Python dependencies across src/ and scripts/ (strict stdlib AST audit).
5. Explicit synthetic provenance tags in preregistration.yaml, artifacts/episodes.json,
   artifacts/lab_report.json, and assets/equity_comparison.svg.
6. Sealed preregistration.yaml SHA-256 matches preregistration.sha256.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

EM_DASH = "\u2014"
EN_DASH = "\u2013"

# Constructed by parts so this linter file does not contain raw sensitive substrings.
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "XaroTrading" + "Heart",
    "XaroTrading" + "Brain",
    "trading_" + "numbers.json",
    "state/" + "paper",
    "BEGIN " + "PRIVATE KEY",
    "sk-" + "ant-",
    "ghp" + "_",
    "t.me/" + "+",
    "binance_api_" + "secret",
)

LOCAL_MODULES = frozenset({"risklab", "hygiene_lint", "tests", "_bootstrap"})

TEXT_SUFFIXES = frozenset(
    {
        ".py",
        ".md",
        ".yaml",
        ".yml",
        ".json",
        ".svg",
        ".toml",
        ".txt",
        ".sha256",
        ".gitattributes",
        ".gitignore",
    }
)

SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "build", "dist"})
INLINE_CODE_RE = re.compile(r"`[^`]*`")


def canonical_lf_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def iter_repo_text_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in ("LICENSE", ".gitignore", ".gitattributes"):
            files.append(path)
    return files


def _check_markdown_prose_semicolons(rel: str, text: str) -> list[str]:
    errs: list[str] = []
    in_fence = False
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        prose = INLINE_CODE_RE.sub("", line)
        if ";" in prose:
            errs.append(f"Forbidden semicolon in Markdown prose {rel}:{line_no}")
    return errs


def _check_stdlib_only_imports(repo_root: Path) -> list[str]:
    errs: list[str] = []
    allowed = set(sys.stdlib_module_names) | LOCAL_MODULES | {"__future__"}
    for sub in ("src", "scripts"):
        folder = repo_root / sub
        if not folder.exists():
            continue
        for py_path in sorted(folder.rglob("*.py")):
            if any(part in SKIP_DIRS for part in py_path.parts):
                continue
            rel = py_path.relative_to(repo_root).as_posix()
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                errs.append(f"SyntaxError parsing {rel}: {exc}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in allowed:
                            errs.append(f"Forbidden non-stdlib import '{top}' in {rel}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        if top not in allowed:
                            errs.append(f"Forbidden non-stdlib import '{top}' in {rel}:{node.lineno}")
    return errs


def lint_repository(repo_root: Path) -> list[str]:
    errors: list[str] = []

    for path in iter_repo_text_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"Non-UTF8 text file: {rel} ({exc})")
            continue

        if EM_DASH in text:
            for line_no, line in enumerate(text.splitlines(), start=1):
                if EM_DASH in line:
                    errors.append(f"Forbidden em dash (U+2014) in {rel}:{line_no}")

        if EN_DASH in text:
            for line_no, line in enumerate(text.splitlines(), start=1):
                if EN_DASH in line:
                    errors.append(f"Forbidden en dash (U+2013) in {rel}:{line_no}")

        if path.suffix.lower() == ".md":
            errors.extend(_check_markdown_prose_semicolons(rel, text))

        lowered = text.lower()
        for token in FORBIDDEN_TOKENS:
            if token.lower() in lowered:
                errors.append(f"Forbidden leak token found in {rel}")

    # Verify zero third-party dependencies in src/ and scripts/.
    errors.extend(_check_stdlib_only_imports(repo_root))

    # Verify preregistration.yaml SHA-256 lock and synthetic tag.
    prereg = repo_root / "preregistration.yaml"
    prereg_sha = repo_root / "preregistration.sha256"
    if not prereg.exists():
        errors.append("Missing preregistration.yaml")
    elif "synthetic: true" not in prereg.read_text(encoding="utf-8"):
        errors.append("preregistration.yaml missing 'synthetic: true'")

    if not prereg_sha.exists():
        errors.append("Missing preregistration.sha256")
    elif prereg.exists():
        expected = prereg_sha.read_text(encoding="utf-8").strip().splitlines()[0].split()[0].lower()
        actual = canonical_lf_sha256(prereg)
        if actual != expected:
            errors.append(
                f"preregistration.yaml SHA-256 mismatch: expected {expected}, got {actual}"
            )

    # Verify artifacts/episodes.json synthetic provenance when present.
    episodes_file = repo_root / "artifacts" / "episodes.json"
    if episodes_file.exists():
        data = json.loads(episodes_file.read_text(encoding="utf-8"))
        if data.get("synthetic") is not True:
            errors.append("artifacts/episodes.json missing top-level synthetic=true")
        episodes = data.get("episodes", [])
        expected_ids = {
            "crowd_panic_news_lag",
            "contrarian_regime_break_failure",
            "dual_model_correlated_trap",
        }
        actual_ids = {ep.get("id") for ep in episodes if isinstance(ep, dict)}
        if actual_ids != expected_ids:
            errors.append(f"Unexpected episode IDs in episodes.json: {sorted(actual_ids)}")
        for ep in episodes:
            if ep.get("synthetic") is not True:
                errors.append(f"Episode {ep.get('id')} missing synthetic=true")

    # Verify artifacts/lab_report.json synthetic provenance when present.
    report_file = repo_root / "artifacts" / "lab_report.json"
    if report_file.exists():
        rep = json.loads(report_file.read_text(encoding="utf-8"))
        if rep.get("synthetic") is not True:
            errors.append("artifacts/lab_report.json missing top-level synthetic=true")
        for section in ("playbooks_matrix", "forward_veto", "two_bucket_risk", "live_9_gates"):
            sec_obj = rep.get(section)
            if not isinstance(sec_obj, dict) or sec_obj.get("synthetic") is not True:
                errors.append(f"artifacts/lab_report.json section '{section}' missing synthetic=true")
        tickets = rep.get("trade_tickets", [])
        if len(tickets) < 3:
            errors.append(f"artifacts/lab_report.json expected >=3 trade_tickets, got {len(tickets)}")
        for idx, tkt in enumerate(tickets):
            if not isinstance(tkt, dict) or tkt.get("synthetic") is not True:
                errors.append(f"artifacts/lab_report.json trade_tickets[{idx}] missing synthetic=true")

    # Verify assets/equity_comparison.svg synthetic provenance when present.
    svg_file = repo_root / "assets" / "equity_comparison.svg"
    if svg_file.exists():
        svg_text = svg_file.read_text(encoding="utf-8")
        if "SYNTHETIC" not in svg_text.upper():
            errors.append("assets/equity_comparison.svg missing synthetic provenance badge")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint market-psychology-risk-lab hygiene invariants.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root path",
    )
    parser.add_argument(
        "--write-prereg-sha",
        action="store_true",
        help="Write preregistration.sha256 from current preregistration.yaml before linting",
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()

    if args.write_prereg_sha:
        digest = canonical_lf_sha256(root / "preregistration.yaml")
        (root / "preregistration.sha256").write_text(
            f"{digest}  preregistration.yaml\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Sealed preregistration.sha256: {digest}")
        return 0

    errors = lint_repository(root)
    if errors:
        for err in errors:
            print(f"LINT ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"HYGIENE LINT PASS ({len(iter_repo_text_files(root))} files checked, "
        f"0 em/en dashes, 0 prose semicolons, 0 leaks, 0 external deps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
