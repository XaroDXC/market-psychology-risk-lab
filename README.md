# market-psychology-risk-lab

[![CI](https://github.com/XaroDXC/market-psychology-risk-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/XaroDXC/market-psychology-risk-lab/actions/workflows/ci.yml)

Zero-dependency Python 3.11+ synthetic market psychology, two-bucket `Decimal` risk sizing, immutable forward-veto, and 9-gate live safety lab.

![Synthetic Equity Comparison: In-Sample vs Walk-Forward vs Locked OOS](assets/equity_comparison.svg)

## Why I Built This Lab

This repository holds the sanitized, open-source proof modules from my main personal market research project. Everything here runs offline on seeded synthetic data (`synthetic: true`) with zero paid APIs and zero external packages.

Three plain rules guide the code:

1. **Crowd positioning moves first, while headlines explain what already happened.** Across the 4-year synthetic tape, 13 of 13 wire headlines land 2 to 5 bars after the panic low, euphoria peak, or breakout origin already printed (median lag is 3 bars).
2. **History is a blind veto filter, never a place to curve-fit parameters.** Every playbook and derivatives idea must survive base friction, 2x friction stress, exact mirror inversion, and a random-day placebo before moving forward.
3. **Capital protection comes before any entry signal.** Two-bucket `Decimal` round-down math keeps a protected reserve floor isolated from working capital, ignores floating paper profits when sizing risk, and enforces nine hard safety gates before real orders are ever allowed.

## Core Modules at a Glance

| Module | What It Proves (100% Synthetic, Zero External Deps) | Deterministic Result |
| --- | --- | --- |
| **5 Liquidity-Psychology Playbooks** (`src/risklab/playbooks/`) | Order Block Retest, Breaker Trap, Stop-Hunt Wick Sweep, Expansion Candle, and S/R Flip tested against base friction, 2x friction, mirror inversion, and random-day placebo | **4 of 5 vetoed** (`breaker_trap` flips from `+0.25%` at 1x to `-4.10%` at 2x). Only `wick_sweep` (`+6.61%` at 1x, `+5.21%` at 2x) passes all four controls. |
| **Two-Bucket Progressive Risk Engine** (`src/risklab/progressive_risk.py`) | Exact `Decimal` (`ROUND_DOWN`) engine separating protected reserve (`$15,000`) from active working capital (`$10,000`), smooth drawdown brake, min closed-trade guard (`12`), and house-money scaling strictly from closed profit | Reserve stays at `$15,000.00` across all 20 trace steps. Adding `+$2,400` floating profit changes risk size by `$0.00`. Builds 3 realistic isolated-margin trade tickets (`BTCUSDT-PERP`, `ETHUSDT-PERP`, `SOLUSDT-PERP`). |
| **Universal Venue Adapter + Immutable Forward Veto** (`venue_adapter.py`, `forward_veto.py`) | Exchange-agnostic `VenueAdapter` ABC + `SyntheticDerivativesVenue` + append-only SQLite `TrialRegistry` protected by `BEFORE UPDATE` and `BEFORE DELETE` triggers | Pre-registers 3 derivatives templates before evaluation. `cross_exchange_dislocation` auto-vetoes at 2x friction (`+0.11%` -> `-2.20%`), `funding_oi_crowding` fails controls (`-6.71%`), and `liquidation_cascade_fade` survives (`+7.03%` at 1x, `+4.97%` at 2x). |
| **9 Live Safety Gates + 3 Fault Drills** (`docs/LIVE_9_GATES.md`, `src/risklab/live_gates.py`) | Programmatic 9-gate live checklist + reproducible drills for three real pre-live bugs (cancel-before-confirm stop gap, manual reduction remainder, quiet 7-hour intake breaker) | **9/9 gates pass** and **3/3 fault drills** catch the broken behavior cleanly offline. |

## Playbooks Control Matrix (Seed `20261214`, 720 Synthetic Bars)

Why most textbook chart patterns bleed out without liquidity-context filtering:

| Playbook | Liquidity Context | Trades | Win Rate | Gross % | 1x Net % | 2x Net % | Mirror % | Random p90 % | Verdict |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `order_block_retest` | no | 25 | `48.00%` | `-1.10%` | `-3.76%` | `-5.68%` | `+3.12%` | `+7.10%` | `VETOED` |
| `breaker_trap` | no | 56 | `51.79%` | `+4.94%` | `+0.25%` | `-4.10%` | `-10.05%` | `+2.48%` | `VETOED` |
| `wick_sweep` | yes | 17 | `70.59%` | `+7.64%` | `+6.61%` | `+5.21%` | `-5.73%` | `+3.33%` | `PASS` |
| `expansion_candle` | no | 12 | `41.67%` | `-3.03%` | `-4.04%` | `-4.40%` | `+4.56%` | `+3.32%` | `VETOED` |
| `sr_flip` | no | 53 | `45.28%` | `-3.19%` | `-9.06%` | `-12.88%` | `+6.48%` | `+3.69%` | `VETOED` |

Notice `breaker_trap`: 56 trades produce `+4.94%` gross and `+0.25%` after 1x costs, then collapse to `-4.10%` under 2x friction (`$832.96` in total costs). All five playbooks also pass strict append-only causality checks with zero look-ahead.

## Forward-First Derivatives Veto (Immutable SQLite Registry)

Every hypothesis spec is canonically hashed (`SHA-256`) and committed to SQLite before a single tick runs. SQLite triggers block any `UPDATE` or `DELETE` so failed hypotheses remain permanently on the record:

| Hypothesis Template | Events | Win Rate | Gross % | 1x Net % | 2x Net % | Mirror % | Random p90 % | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `liquidation_cascade_fade` | 15 | `66.67%` | `+9.13%` | `+7.03%` | `+4.97%` | `-10.46%` | `+2.97%` | `PASS_TO_FORWARD_PAPER` |
| `cross_exchange_dislocation` | 18 | `50.00%` | `+2.48%` | `+0.11%` | `-2.20%` | `-4.69%` | `+0.41%` | `VETOED_DOUBLE_FRICTION` |
| `funding_oi_crowding` | 11 | `36.36%` | `-5.36%` | `-6.71%` | `-8.04%` | `+4.03%` | `+2.37%` | `VETOED_CONTROLS` |

## Multi-Regime 4-Year Simulation Summary (Seed `20260417`, 1,008 Synthetic Bars, `$100,000` Start)

| Strategy / Variant | In-Sample (Y1-Y2) | Walk-Forward (Y3) | Locked OOS (Y4) | Max DD | Trades | Friction Cost | Kill-Switch | TrialRegistry Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| Contrarian (Gross, Unprotected) | `+38.77%` | `+3.71%` | `-13.03%` | `17.60%` | 41 | `$0.00` | off | Gross reference |
| Contrarian (Net, No Kill-Switch) | `+34.67%` | `+2.75%` | `-13.65%` | `18.31%` | 41 | `$4,482.88` | off | Unprotected reference |
| Contrarian (Net + Kill-Switch) | `+34.67%` | `+2.75%` | `-7.03%` | `8.16%` | 27 | `$2,929.74` | Bar 832 | `QUARANTINED_RISK_BREACH` |
| Overfit Candidate (Gross) | `+41.28%` | `+4.38%` | `-27.67%` | `38.74%` | 139 | `$0.00` | off | Gross reference |
| Overfit Candidate (Net) | `+27.67%` | `-0.23%` | `-30.50%` | `41.11%` | 139 | `$22,433.30` | off | `QUARANTINED_OVERFIT` |
| Trend Follower (Net + Kill-Switch) | `+36.75%` | `+19.86%` | `+21.33%` | `3.69%` | 27 | `$3,536.78` | none | `ACCEPTED` (synthetic) |
| Abstain / Cash Baseline | `0.00%` | `0.00%` | `0.00%` | `0.00%` | 0 | `$0.00` | none | `BASELINE_BENCHMARK` |

## Quickstart (Zero Paid API, Zero External Packages)

Linux / macOS:

```bash
PYTHONPATH=src python -B -m risklab.cli run
PYTHONPATH=src python -B -m risklab.cli verify
python -B -m unittest discover -s tests -v
python -B scripts/hygiene_lint.py
```

Windows PowerShell:

```powershell
$env:PYTHONPATH="src"; python -B -m risklab.cli run; python -B -m risklab.cli verify
python -B -m unittest discover -s tests -v
python -B scripts/hygiene_lint.py
```

Running `run` regenerates all three byte-identical offline artifacts in one pass:
- `assets/equity_comparison.svg`: vector comparison chart across In-Sample, Walk-Forward, and Locked OOS.
- `artifacts/episodes.json`: 3 structured market-regime, news-lag, and dual-model failure episodes.
- `artifacts/lab_report.json`: full playbook matrix, immutable forward-veto outcomes, two-bucket risk trace, 9-gate check report, and 3 synthetic exchange trade tickets.

## Reproducible Failures and Pre-Live Safety Spec

- [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md): 5 reproducible backtest, AI-parsing, friction, and pre-live execution failure modes, runnable offline with one command (`python -B -m risklab.cli reproduce-failure --case all` and `--case drills`).
- [docs/LIVE_9_GATES.md](docs/LIVE_9_GATES.md): full public specification of the 9 safety gates required before live money.

## Package Structure

- `src/risklab/playbooks/`: 5 structural liquidity-psychology playbooks (`order_block_retest.py`, `breaker_trap.py`, `wick_sweep.py`, `expansion_candle.py`, `sr_flip.py`) and the 4-way control harness (`controls.py`).
- `src/risklab/progressive_risk.py`: two-bucket `Decimal` (`ROUND_DOWN`) progressive risk engine, drawdown brake, closed-profit house-money scaling, and isolated-margin exchange trade ticket calculator.
- `src/risklab/venue_adapter.py`: exchange-agnostic `VenueAdapter` ABC and `SyntheticDerivativesVenue` reference implementation.
- `src/risklab/forward_veto.py`: trigger-locked append-only SQLite `TrialRegistry` and Forward-First derivatives veto harness.
- `src/risklab/live_gates.py`: programmatic `NineGateChecklist`, runtime guards, and 3 pre-live fault drills.
- `src/risklab/synthetic_market.py`, `psychology_signals.py`, `risk_engine.py`, `hygiene.py`, `engine.py`, `report_svg.py`, `cli.py`: 4-year multi-regime simulator, exact risk sizing, persistent kill-switch, causality proofs, leakage canary, and unified CLI.
- `scripts/hygiene_lint.py`: CI linter checking zero em/en dashes, zero prose semicolons, zero leak tokens, zero external imports, synthetic provenance tags, and sealed SHA-256 locks.

## What This Lab Proves (and What It Does Not)

**What this lab proves:**
- Exact risk math, restart-durable kill-switches, immutable trial pre-registration, append-only causality proofs, and nine live execution gates verified by plain code.
- Why turnover, 2x friction, regime breaks, and missing execution guards break naive strategies before live capital is ever touched.

**What this lab deliberately does NOT prove:**
- **Not live market alpha.** Every candle, liquidation tick, basis spread, and trade ticket here is 100% synthetic (`synthetic: true`). Real exchanges have tail gaps, outages, sudden liquidity holes, and regime shifts far harsher than any seeded tape.
- **No private production data.** No private channels, external handles, live balances, production thresholds, or API secrets appear anywhere in this repository.
- **AI-assisted implementation under my structure and verification.** I used AI tools to move faster on coding and test expansion while owning the architecture, risk bounds, failure drills, and mechanical verification.

## Companion Repositories and Portfolio

- [`event-inbox-ledger`](https://github.com/XaroDXC/event-inbox-ledger): append-only versioned SQLite inbox, `Decimal` risk-first sizing, and SHA-256 release gate.
- [`fail-closed-eval-kit`](https://github.com/XaroDXC/fail-closed-eval-kit): offline dual-model extraction and plain-code invariant evaluation harness.
- Portfolio and interactive walkthroughs: [daniel-arnaut.pages.dev](https://daniel-arnaut.pages.dev)
