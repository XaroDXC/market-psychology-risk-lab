"""Tests for OOSVaultVerifier, TrialRegistry quarantine, causality proofs, and leakage canary."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.hygiene import (
    OOSVaultTamperError,
    OOSVaultVerifier,
    TrialRegistry,
    canonical_lf_sha256,
    parse_simple_yaml,
    verify_causal_append_only,
    verify_leakage_canary,
)
from risklab.psychology_signals import (
    AbstainCashPolicy,
    ContrarianExhaustionPolicy,
    OverfitContrarianPolicy,
    TrendFollowerPolicy,
)
from risklab.synthetic_market import generate_synthetic_market

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bars = generate_synthetic_market(seed=20260417)

    def test_oos_vault_verifies_sealed_preregistration_and_unlocks_oos(self) -> None:
        verifier = OOSVaultVerifier(
            prereg_path=REPO_ROOT / "preregistration.yaml",
            sha256_path=REPO_ROOT / "preregistration.sha256",
        )
        oos_bars, sha = verifier.unlock_oos_slice(self.bars)
        self.assertEqual(len(oos_bars), 252)
        self.assertEqual(oos_bars[0].index, 756)
        self.assertEqual(oos_bars[-1].index, 1007)
        self.assertEqual(len(sha), 64)

    def test_oos_vault_rejects_one_byte_preregistration_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vault_tamper_") as td:
            tmp = Path(td)
            prereg = tmp / "preregistration.yaml"
            sha_file = tmp / "preregistration.sha256"
            shutil.copy2(REPO_ROOT / "preregistration.yaml", prereg)
            shutil.copy2(REPO_ROOT / "preregistration.sha256", sha_file)

            # Mutate a single digit in commission_bps after sealing.
            mutated = prereg.read_text(encoding="utf-8").replace('commission_bps: "4.0"', 'commission_bps: "1.0"')
            prereg.write_text(mutated, encoding="utf-8")

            verifier = OOSVaultVerifier(prereg_path=prereg, sha256_path=sha_file)
            with self.assertRaises(OOSVaultTamperError):
                verifier.unlock_oos_slice(self.bars)

    def test_oos_vault_rejects_overlapping_splits_or_missing_synthetic_flag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vault_bad_") as td:
            tmp = Path(td)
            prereg = tmp / "preregistration.yaml"
            bad_yaml = (
                "synthetic: false\n"
                "total_bars: 1008\n"
                "splits:\n"
                "  in_sample_start: 0\n"
                "  in_sample_end: 503\n"
                "  walk_forward_start: 504\n"
                "  walk_forward_end: 755\n"
                "  locked_oos_start: 756\n"
                "  locked_oos_end: 1007\n"
            )
            prereg.write_text(bad_yaml, encoding="utf-8")
            sha = canonical_lf_sha256(prereg)
            with self.assertRaises(OOSVaultTamperError):
                OOSVaultVerifier(prereg_path=prereg, expected_sha256=sha).verify()

            overlap_yaml = bad_yaml.replace("synthetic: false", "synthetic: true").replace(
                "walk_forward_start: 504", "walk_forward_start: 490"
            )
            prereg.write_text(overlap_yaml, encoding="utf-8")
            sha2 = canonical_lf_sha256(prereg)
            with self.assertRaises(OOSVaultTamperError):
                OOSVaultVerifier(prereg_path=prereg, expected_sha256=sha2).verify()

    def test_append_only_causality_byte_match_all_policies(self) -> None:
        factories = (
            ContrarianExhaustionPolicy,
            TrendFollowerPolicy,
            OverfitContrarianPolicy,
            AbstainCashPolicy,
        )
        for factory in factories:
            proof = verify_causal_append_only(factory, self.bars, prefix_len=504)
            self.assertTrue(proof.passed, f"Causality failed for {proof.policy_name}")
            self.assertEqual(proof.prefix_sha256, proof.extended_prefix_sha256)
            self.assertEqual(proof.prefix_sha256, proof.mutated_future_prefix_sha256)
            self.assertIsNone(proof.first_divergent_bar)

    def test_mutation_leakage_canary_catches_one_bar_lookahead(self) -> None:
        canary = verify_leakage_canary(self.bars, prefix_len=504)
        self.assertTrue(canary.canary_caught_leak)
        self.assertEqual(canary.first_divergent_bar, 503)
        self.assertTrue(
            canary.prefix_sha256 != canary.extended_prefix_sha256
            or canary.prefix_sha256 != canary.mutated_future_prefix_sha256
        )

    def test_trial_registry_quarantines_overfit_decay(self) -> None:
        reg = TrialRegistry()
        rec = reg.register_trial(
            trial_id="t_overfit",
            policy_name="overfit_sim",
            params={"k": 1},
            is_return_pct=Decimal("35.00"),
            wf_return_pct=Decimal("1.20"),
            oos_return_pct=Decimal("-14.50"),
            gross_total_return_pct=Decimal("18.00"),
            net_total_return_pct=Decimal("10.00"),
            friction_drag_pct=Decimal("8.00"),
            max_drawdown_pct=Decimal("22.00"),
            kill_switch_tripped=False,
            trade_count=60,
            is_sharpe_proxy=Decimal("2.40"),
            oos_sharpe_proxy=Decimal("-1.20"),
        )
        self.assertEqual(rec.status, "QUARANTINED_OVERFIT")

    def test_trial_registry_quarantines_friction_fragile_candidate(self) -> None:
        reg = TrialRegistry()
        rec = reg.register_trial(
            trial_id="t_friction",
            policy_name="churn_sim",
            params={"k": 2},
            is_return_pct=Decimal("2.00"),
            wf_return_pct=Decimal("0.50"),
            oos_return_pct=Decimal("0.20"),
            gross_total_return_pct=Decimal("12.50"),
            net_total_return_pct=Decimal("-2.10"),
            friction_drag_pct=Decimal("14.60"),
            max_drawdown_pct=Decimal("5.00"),
            kill_switch_tripped=False,
            trade_count=120,
            is_sharpe_proxy=Decimal("0.60"),
            oos_sharpe_proxy=Decimal("0.40"),
        )
        self.assertEqual(rec.status, "QUARANTINED_FRICTION_FRAGILE")

    def test_trial_registry_escalates_multiple_testing_haircut(self) -> None:
        reg = TrialRegistry(multiple_testing_base_haircut=Decimal("0.30"))
        haircuts = []
        for idx in range(1, 6):
            rec = reg.register_trial(
                trial_id=f"t_{idx}",
                policy_name="candidate",
                params={"idx": idx},
                is_return_pct=Decimal("3.00"),
                wf_return_pct=Decimal("2.00"),
                oos_return_pct=Decimal("2.00"),
                gross_total_return_pct=Decimal("7.50"),
                net_total_return_pct=Decimal("7.00"),
                friction_drag_pct=Decimal("0.50"),
                max_drawdown_pct=Decimal("4.00"),
                kill_switch_tripped=False,
                trade_count=15,
                is_sharpe_proxy=Decimal("0.80"),
                oos_sharpe_proxy=Decimal("0.50"),
            )
            haircuts.append(rec.multiple_testing_haircut)
        self.assertTrue(all(haircuts[i] < haircuts[i + 1] for i in range(len(haircuts) - 1)))
        # Early trial passes 0.50 - 0.2079 > 0, later trial fails 0.50 - 0.5375 <= 0!
        self.assertEqual(reg.records[0].status, "ACCEPTED")
        self.assertEqual(reg.records[-1].status, "QUARANTINED_MULTIPLE_TESTING")

    def test_simple_yaml_parser_handles_nested_blocks_and_comments(self) -> None:
        sample = (
            "# top comment\n"
            "synthetic: true\n"
            "seed: 42 # inline comment\n"
            "nested:\n"
            '  rate: "0.01"\n'
            "  inner:\n"
            "    flag: false\n"
        )
        parsed = parse_simple_yaml(sample)
        self.assertTrue(parsed["synthetic"])
        self.assertEqual(parsed["seed"], 42)
        self.assertEqual(parsed["nested"]["rate"], "0.01")
        self.assertFalse(parsed["nested"]["inner"]["flag"])


if __name__ == "__main__":
    unittest.main()
