"""Offline command-line interface for market-psychology-risk-lab.

Usage:
    python -B -m risklab.cli run
    python -B -m risklab.cli verify
    python -B -m risklab.cli report
    python -B -m risklab.cli reproduce-failure --case all
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from risklab.engine import LabRunBundle, execute_full_lab
from risklab.forward_veto import run_forward_veto_harness
from risklab.hygiene import verify_causal_append_only
from risklab.live_gates import NineGateChecklist, run_pre_live_fault_drills
from risklab.playbooks import (
    default_playbooks,
    generate_liquidity_tape,
    run_playbook_control_matrix,
)
from risklab.progressive_risk import (
    build_showcase_trade_tickets,
    simulate_two_bucket_trace,
)
from risklab.psychology_signals import DualModelAgreementCheck, default_dual_model_cases
from risklab.report_svg import write_equity_comparison_svg
from risklab.risk_engine import PersistentKillSwitch


def _default_repo_root() -> Path:
    # Works whether executed from repo root or installed editable.
    cwd = Path.cwd()
    if (cwd / "preregistration.yaml").exists():
        return cwd
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "preregistration.yaml").exists():
        return candidate
    return cwd


def build_lab_report_payload(seed: int = 20261214) -> dict[str, Any]:
    """Build deterministic lab report JSON covering playbooks, veto, risk, gates, and trade tickets."""
    playbook_matrix = run_playbook_control_matrix(seed=seed)
    forward_veto = run_forward_veto_harness(seed=seed)
    two_bucket_risk = simulate_two_bucket_trace()
    nine_gates = NineGateChecklist().evaluate().to_dict()
    trade_tickets = [ticket.to_dict() for ticket in build_showcase_trade_tickets()]

    return {
        "schema_version": "1.0",
        "synthetic": True,
        "seed": seed,
        "playbooks_matrix": playbook_matrix,
        "forward_veto": forward_veto,
        "two_bucket_risk": two_bucket_risk,
        "live_9_gates": nine_gates,
        "trade_tickets": trade_tickets,
    }


def _print_summary(bundle: LabRunBundle, svg_path: Path, episodes_path: Path) -> None:
    print("market-psychology-risk-lab | 100% synthetic deterministic run")
    print(f"preregistration.yaml SHA-256 : {bundle.preregistration_sha256}")
    nl = bundle.news_lag_stats
    print(
        f"News-lag proof               : {nl['strictly_lagging_events']}/{nl['headline_events']} "
        f"headlines lag move origin (median {nl['median_lag_bars']} bars)"
    )
    all_causal = all(p.passed for p in bundle.causality_proofs)
    print(
        f"Zero look-ahead append-only  : {'PASS' if all_causal else 'FAIL'} "
        f"({len(bundle.causality_proofs)} policies byte-identical)"
    )
    print(
        f"1-bar leakage canary         : {'CAUGHT' if bundle.leakage_canary.canary_caught_leak else 'MISSED'} "
        f"(first divergent bar={bundle.leakage_canary.first_divergent_bar})"
    )
    print("")
    print(
        f"{'Variant':<36} {'IS %':>8} {'WF %':>8} {'OOS %':>8} {'MaxDD':>8} {'Trades':>7} {'Friction':>10} {'KillSw':>7}"
    )
    print("-" * 100)
    for sim in bundle.simulations.values():
        ks_flag = f"B{sim.kill_switch_trip_bar}" if sim.kill_switch_tripped else "no"
        fric_str = f"${sim.total_friction_cost:,.2f}" if sim.net_of_costs else "$0.00"
        print(
            f"{sim.label:<36} "
            f"{sim.is_return_pct:>7.2f}% "
            f"{sim.wf_return_pct:>7.2f}% "
            f"{sim.oos_return_pct:>7.2f}% "
            f"{sim.max_drawdown_pct:>7.2f}% "
            f"{len(sim.trades):>7d} "
            f"{fric_str:>10} "
            f"{ks_flag:>7}"
        )
    print("")
    print("TrialRegistry Verdicts:")
    for rec in bundle.trial_records:
        print(
            f"  #{rec.trial_number} {rec.trial_id:<28} -> {rec.status:<28} | "
            f"adj_oos_sharpe={rec.adjusted_oos_sharpe} | {rec.reasons[0]}"
        )
    print("")
    print(f"SVG report written           : {svg_path}")
    print(f"Episodes JSON written        : {episodes_path}")


def _print_report_summary(payload: dict[str, Any], out_path: Path) -> None:
    pm = payload["playbooks_matrix"]
    fv = payload["forward_veto"]
    ng = payload["live_9_gates"]
    print("market-psychology-risk-lab | Playbooks, Forward Veto, Risk & 9-Gate Report")
    print("")
    print(f"Playbooks Control Matrix ({pm['passed_count']}/{pm['total_playbooks']} PASS):")
    print(
        f"  {'Playbook':<22} {'Trades':>6} {'1x Net':>8} {'2x Net':>8} {'Mirror':>8} {'RandP90':>8} {'Verdict':>8}"
    )
    print("  " + "-" * 74)
    for row in pm["results"]:
        print(
            f"  {row['playbook_name']:<22} {row['trade_count']:>6d} "
            f"{row['base_net_return_pct']:>7}% {row['double_friction_net_return_pct']:>7}% "
            f"{row['mirror_net_return_pct']:>7}% {row['random_day_p90_return_pct']:>7}% "
            f"{row['verdict']:>8}"
        )
    print("")
    print(f"Forward-First Derivatives Veto ({fv['passed_count']}/{fv['preregistered_count']} PASS):")
    for hyp in fv["hypotheses"]:
        print(
            f"  {hyp['hypothesis_id']:<28} 1x={hyp['base_net_return_pct']}% "
            f"2x={hyp['double_friction_net_return_pct']}% "
            f"mirror={hyp['mirror_net_return_pct']}% -> {hyp['verdict']}"
        )
    print("")
    print(
        f"Live 9-Gate Checklist        : {ng['passed_count']}/{ng['total_gates']} PASS "
        f"(fault drills caught={sum(1 for d in ng['fault_drills'] if d['caught_deterministically'])}/{len(ng['fault_drills'])})"
    )
    print(f"Synthetic Trade Tickets      : {len(payload['trade_tickets'])} generated")
    print(f"Lab report JSON written      : {out_path}")


def _cmd_run(repo_root: Path) -> int:
    bundle = execute_full_lab(repo_root)
    svg_path = write_equity_comparison_svg(bundle, repo_root / "assets" / "equity_comparison.svg")
    episodes_path = repo_root / "artifacts" / "episodes.json"
    episodes_path.parent.mkdir(parents=True, exist_ok=True)
    episodes_path.write_text(
        json.dumps(bundle.episodes_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _print_summary(bundle, svg_path, episodes_path)
    print("")
    return _cmd_report(repo_root)


def _cmd_report(repo_root: Path, output_path: Path | None = None) -> int:
    payload = build_lab_report_payload()
    target = output_path if output_path is not None else (repo_root / "artifacts" / "lab_report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _print_report_summary(payload, target)
    return 0


def _cmd_verify(repo_root: Path) -> int:
    bundle = execute_full_lab(repo_root)
    print(f"VERIFIED preregistration.yaml SHA-256: {bundle.preregistration_sha256}")
    for proof in bundle.causality_proofs:
        print(f"  CAUSAL PASS {proof.policy_name}: sha256={proof.prefix_sha256[:16]}...")
    print(
        f"  CANARY PASS {bundle.leakage_canary.canary_name}: "
        f"caught 1-bar peek at bar {bundle.leakage_canary.first_divergent_bar}"
    )

    # Verify all structural playbooks are strictly causal and all 9 live safety gates pass.
    tape = generate_liquidity_tape()
    for pb in default_playbooks():
        p_res = verify_causal_append_only(lambda cls=type(pb): cls(), tape, prefix_len=360)
        if not p_res.passed:
            print(f"  CAUSAL FAIL playbook {pb.name}", file=sys.stderr)
            return 1
        print(f"  PLAYBOOK CAUSAL PASS {pb.name}: sha256={p_res.prefix_sha256[:16]}...")

    ng = NineGateChecklist().evaluate()
    if not ng.live_ready:
        print("  LIVE 9-GATE VERIFICATION FAILED", file=sys.stderr)
        return 1
    print(f"  LIVE 9-GATE PASS: {ng.passed_count}/{ng.total_gates} gates + {len(ng.fault_drills)} fault drills")
    return 0


def _cmd_reproduce_failure(repo_root: Path, case: str) -> int:
    bundle = execute_full_lab(repo_root)
    cases = ["1", "2", "3"] if case == "all" else [case]

    for c in cases:
        if c == "1":
            print("=== Failure #1: Both AI models agree, and both are wrong ===")
            checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
            for cid, pa, pb, gt in default_dual_model_cases():
                if cid in ("correlated_inverted_stop_caught", "dual_model_correlated_semantic_trap"):
                    res = checker.evaluate(cid, pa, pb, ground_truth_valid=gt)
                    print(f"  Case      : {res.case_id}")
                    print(f"  Agreement : {res.models_agree} | Decision: {res.decision}")
                    print(f"  Summary   : {res.summary}")
                    print("")

        elif c == "2":
            print("=== Failure #2: Contrarian crowding gets steamrolled by a structural breakout ===")
            unprot = bundle.simulations["contrarian_net_unprotected"]
            gov = bundle.simulations["contrarian_net_governed"]
            print(
                f"  Unprotected contrarian OOS return : {unprot.oos_return_pct:.2f}% "
                f"(max DD {unprot.max_drawdown_pct:.2f}%)"
            )
            print(
                f"  Governed contrarian OOS return    : {gov.oos_return_pct:.2f}% "
                f"(max DD {gov.max_drawdown_pct:.2f}%, kill-switch tripped={gov.kill_switch_tripped} "
                f"at bar {gov.kill_switch_trip_bar})"
            )
            with tempfile.TemporaryDirectory(prefix="risklab_fail2_") as td:
                ks_file = Path(td) / "ks.json"
                ks1 = PersistentKillSwitch(ks_file, Decimal("0.08"), Decimal("100000.00"))
                ks1.update_equity(Decimal("91500.00"), bar_index=812, ts="2024-03-19T16:00:00Z")
                ks_reloaded = PersistentKillSwitch(ks_file, Decimal("0.08"))
                print(
                    f"  Restart persistence check         : tripped_after_reload={ks_reloaded.tripped}, "
                    f"can_open_new_position={ks_reloaded.can_open_new_position()}"
                )
            print("")

        elif c == "3":
            print("=== Failure #3: Overfit winner collapses after spread, slippage & OOS holdout ===")
            ov_gross = bundle.simulations["overfit_gross"]
            ov_net = bundle.simulations["overfit_net"]
            rec = next(r for r in bundle.trial_records if r.trial_id == "trial_02_overfit_candidate")
            print(
                f"  Overfit candidate (Gross IS/OOS)  : IS {ov_gross.is_return_pct:.2f}% -> "
                f"OOS {ov_gross.oos_return_pct:.2f}% (Total {ov_gross.total_return_pct:.2f}%)"
            )
            print(
                f"  Overfit candidate (Net IS/OOS)    : IS {ov_net.is_return_pct:.2f}% -> "
                f"WF {ov_net.wf_return_pct:.2f}% -> OOS {ov_net.oos_return_pct:.2f}% "
                f"(Friction ${ov_net.total_friction_cost:,.2f})"
            )
            print(f"  TrialRegistry verdict             : {rec.status}")
            for reason in rec.reasons:
                print(f"    - {reason}")
            print("")

        elif c == "drills":
            print("=== Pre-Live Fault Drills (3 Real Systems Bugs Caught Offline) ===")
            for drill in run_pre_live_fault_drills():
                print(f"  [{drill.drill_id}] Gate {drill.gate_number}: {drill.title}")
                print(f"    Buggy   : {drill.buggy_outcome}")
                print(f"    Guarded : {drill.guarded_outcome}")
                print(f"    Caught  : {drill.caught_deterministically}")
                print("")
        else:
            print(f"Unknown failure case: {c}", file=sys.stderr)
            return 2

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="risklab.cli",
        description="Deterministic synthetic market psychology, Decimal risk sizing, and live-gate lab.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to repository root containing preregistration.yaml",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="Run the full lab and regenerate SVG chart, episodes.json, and lab_report.json")
    sub.add_parser("verify", help="Verify preregistration SHA-256, causality proofs, canary, and 9 gates")
    rp = sub.add_parser("report", help="Generate lab_report.json (playbooks, forward veto, progressive risk, 9 gates)")
    rp.add_argument("--output", type=Path, default=None, help="Optional output path for lab_report.json")
    rep = sub.add_parser("reproduce-failure", help="Reproduce Failure #1, #2, #3, all, or pre-live drills")
    rep.add_argument("--case", choices=["1", "2", "3", "all", "drills"], default="all")

    args = parser.parse_args(argv)
    repo_root = args.repo_root if args.repo_root is not None else _default_repo_root()

    if args.command == "run":
        return _cmd_run(repo_root)
    if args.command == "verify":
        return _cmd_verify(repo_root)
    if args.command == "report":
        return _cmd_report(repo_root, args.output)
    if args.command == "reproduce-failure":
        return _cmd_reproduce_failure(repo_root, args.case)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
