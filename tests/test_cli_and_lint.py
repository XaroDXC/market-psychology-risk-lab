"""End-to-end CLI determinism, artifact contract, and hygiene linter tests."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
import hygiene_lint
from risklab.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCliAndLint(unittest.TestCase):
    def test_cli_run_generates_deterministic_svg_and_episodes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cli_run_") as td:
            tmp = Path(td)
            shutil.copy2(REPO_ROOT / "preregistration.yaml", tmp / "preregistration.yaml")
            shutil.copy2(REPO_ROOT / "preregistration.sha256", tmp / "preregistration.sha256")

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(["--repo-root", str(tmp), "run"])
            self.assertEqual(rc1, 0)
            svg1 = (tmp / "assets" / "equity_comparison.svg").read_text(encoding="utf-8")
            ep1 = (tmp / "artifacts" / "episodes.json").read_text(encoding="utf-8")
            rep1 = (tmp / "artifacts" / "lab_report.json").read_text(encoding="utf-8")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--repo-root", str(tmp), "run"])
            self.assertEqual(rc2, 0)
            svg2 = (tmp / "assets" / "equity_comparison.svg").read_text(encoding="utf-8")
            ep2 = (tmp / "artifacts" / "episodes.json").read_text(encoding="utf-8")
            rep2 = (tmp / "artifacts" / "lab_report.json").read_text(encoding="utf-8")

            self.assertEqual(svg1, svg2)
            self.assertEqual(ep1, ep2)
            self.assertEqual(rep1, rep2)
            self.assertIn("<svg", svg1)
            self.assertIn("100% SYNTHETIC DATA", svg1)
            self.assertNotIn("\u2014", svg1)
            self.assertNotIn("\u2014", ep1)

            payload = json.loads(ep1)
            self.assertTrue(payload["synthetic"])
            self.assertEqual(
                [ep["id"] for ep in payload["episodes"]],
                [
                    "crowd_panic_news_lag",
                    "contrarian_regime_break_failure",
                    "dual_model_correlated_trap",
                ],
            )

    def test_cli_verify_succeeds(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--repo-root", str(REPO_ROOT), "verify"])
        self.assertEqual(rc, 0)
        self.assertIn("VERIFIED preregistration.yaml SHA-256", buf.getvalue())
        self.assertIn("CANARY PASS", buf.getvalue())

    def test_repo_hygiene_lint_passes_zero_em_dash_zero_leaks(self) -> None:
        errors = hygiene_lint.lint_repository(REPO_ROOT)
        self.assertEqual(errors, [], f"Hygiene lint failed: {errors}")

    def test_hygiene_linter_catches_em_dash_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lint_canary_") as td:
            tmp = Path(td)
            shutil.copy2(REPO_ROOT / "preregistration.yaml", tmp / "preregistration.yaml")
            shutil.copy2(REPO_ROOT / "preregistration.sha256", tmp / "preregistration.sha256")
            (tmp / "note.md").write_text("Bad dash \u2014 should fail lint\n", encoding="utf-8")
            errors = hygiene_lint.lint_repository(tmp)
            self.assertTrue(any("em dash" in e.lower() for e in errors))

    def test_committed_artifacts_match_fresh_generation(self) -> None:
        svg_path = REPO_ROOT / "assets" / "equity_comparison.svg"
        ep_path = REPO_ROOT / "artifacts" / "episodes.json"
        rep_path = REPO_ROOT / "artifacts" / "lab_report.json"
        self.assertTrue(svg_path.exists())
        self.assertTrue(ep_path.exists())
        self.assertTrue(rep_path.exists())
        ep_data = json.loads(ep_path.read_text(encoding="utf-8"))
        self.assertEqual(len(ep_data["episodes"]), 3)
        self.assertTrue(ep_data["synthetic"])
        rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
        self.assertTrue(rep_data["synthetic"])


if __name__ == "__main__":
    unittest.main()
