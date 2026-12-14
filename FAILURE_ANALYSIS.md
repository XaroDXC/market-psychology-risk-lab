# Failure Analysis

Every failure mode documented here is 100% deterministic, uses synthetic data only (`synthetic: true`), reproduces offline in under 1 second, and is locked to automated unit tests in `tests/test_failure_cases.py` and `tests/test_live_9_gates.py`.

---

## Failure #1: Both AI models agree, and both are wrong

### What fails
Running two independent LLM extractors and requiring agreement is useful as a noise filter, yet two models still share correlated blind spots:

1. **Correlated geometry error (caught by plain code checks):** Both `model_a` and `model_b` extract an identical trade from a noisy synthetic alert where target and stop were swapped (`LONG SYNA` at `100.00`, `stop_price = 104.50` above entry). Agreement says `models_agree = True`. Plain Python validation (`validate_proposal_invariants`) catches `INVERTED_STOP_LONG` and rejects the proposal (`REJECT_INVARIANT`).
2. **Correlated semantic trap (escapes agreement and numeric checks):** Given a synthetic recap note (*"Synthetic post-move recap: crowd chased the breakout yesterday, do NOT short SYNA at 142.00, yesterday's failed stop was 146.50, desk is flat now"*), both models miss the negation and output `SHORT SYNA`, entry `142.00`, stop `146.50`, `risk_fraction = 0.01`, `intent = "active"`. Both agree, and `146.50 > 142.00` passes numeric geometry.

### Architectural lesson
- Never let model consensus bypass plain code checks.
- Treat dual-model agreement as a filter, not proof of correctness. Labeled holdouts, explicit intent classification (`active` vs `recap` vs `cancelled`), and hard downstream risk caps stay mandatory.

### 1-Command Reproduction and Linked Tests
```bash
PYTHONPATH=src python -B -m risklab.cli reproduce-failure --case 1
python -B -m unittest tests.test_failure_cases.TestReproducibleFailures.test_failure_1_dual_models_agree_and_both_wrong_invariant_catch tests.test_failure_cases.TestReproducibleFailures.test_failure_1b_dual_models_correlated_semantic_trap_requires_holdout -v
```

---

## Failure #2: Contrarian crowding gets steamrolled by a structural breakout

### What fails
`ContrarianExhaustionPolicy` performs well across In-Sample mean-reversion cycles (`+34.67%` net in Years 1-2, `+2.75%` net in Walk-Forward Year 3). Then Locked Out-of-Sample Year 4 enters a sustained `structural_breakout_trend` (bars 790 to 905, price climbs `+95.53%` from `126.36` to `247.07` while `crowd_positioning` stays crowded up to `+2.6983`).

Every brief pause candle looks overbought to a contrarian signal, triggering repeated SHORT entries that get squeezed through stops:
- **Unprotected Contrarian (Net, No Kill-Switch):** loses `-13.65%` on Locked OOS (`-16.96%` during the breakout window alone) with `18.31%` max drawdown.
- **Governed Contrarian (Net + Persistent Kill-Switch):** exact `Decimal` (`ROUND_DOWN`) sizing caps each stop loss, and the disk-backed `PersistentKillSwitch` trips at **Bar 832** (`2024-03-13T16:00:00Z`), flattening open risk and capping max drawdown at **`8.16%`** (`-7.03%` OOS).

### Restart persistence proof
A kill-switch held only in memory disappears if a worker restarts. `PersistentKillSwitch` writes atomic JSON sealed with a SHA-256 hash (`state_sha256`). Reloading the file keeps `tripped = True` and `can_open_new_position() == False` until an operator calls `acknowledge_and_reset(...)` with an operator ID and audit reason. Editing a single byte on disk raises `KillSwitchIntegrityError`.

### 1-Command Reproduction and Linked Test
```bash
PYTHONPATH=src python -B -m risklab.cli reproduce-failure --case 2
python -B -m unittest tests.test_failure_cases.TestReproducibleFailures.test_failure_2_contrarian_steamrolled_by_breakout_saved_by_persistent_kill_switch -v
```

---

## Failure #3: Overfit winner collapses after spread, slippage, and OOS holdout

### What fails
`OverfitContrarianPolicy` has zero look-ahead bias (it passes `verify_causal_append_only`), yet shows how easily turnover and curve-fitting fool a gross backtest:
- Tight thresholds (`crowd_entry_threshold = 1.05`, `stop_atr_multiplier = 0.95`) memorize noisy In-Sample swings and print the highest gross In-Sample return in the lab at **`+41.28%` gross IS** (`+6.66%` gross over all 4 years).
- Applying explicit execution costs (`4.0 bps` commission, `3.0 bps` half-spread, `5.0 bps` entry/exit slippage, `8.0 bps` stop slippage) across `139` trades burns **`$22,433.30`** (`22.43%` of starting equity), flipping 4-year return from `+6.66%` gross to **`-11.48%` net**.
- On the SHA-256-sealed Locked OOS holdout, the overfit candidate collapses from `+27.67%` net IS to **`-30.50%` net OOS** with **`41.11%` max drawdown**.
- `TrialRegistry` logs the trial, applies the multiple-testing haircut, and assigns **`QUARANTINED_OVERFIT`**.

### 1-Command Reproduction and Linked Test
```bash
PYTHONPATH=src python -B -m risklab.cli reproduce-failure --case 3
python -B -m unittest tests.test_failure_cases.TestReproducibleFailures.test_failure_3_overfit_winner_collapses_after_friction_and_oos_quarantined -v
```

---

## Failure #4: Thin edges bleed out under 2x friction stress

### What fails
Two independent modules demonstrate why surviving 1x friction is not enough:
- In the **5-Playbook Control Matrix** (`src/risklab/playbooks/controls.py`), raw `BreakerTrapPlaybook` fires `56` trades and prints `+4.94%` gross and `+0.25%` net at 1x friction. Doubling transaction costs burns `$832.96` and flips it to **`-4.10%`**, triggering automatic `VETOED`. Overall, **4 of 5** textbook patterns fail once 2x friction and control tests run.
- In the **Forward-First Derivatives Harness** (`src/risklab/forward_veto.py`), `cross_exchange_dislocation` captures `+2.48%` gross and `+0.11%` at 1x friction across 18 ticks, then flips to **`-2.20%`** at 2x friction and auto-vetoes (`VETOED_DOUBLE_FRICTION`) inside an immutable SQLite registry where failed hypotheses cannot be updated or deleted.

---

## Failure #5: Three real pre-live systems bugs caught by fault drills

Before enabling real exchange orders, blind review and fault drills caught three unglamorous systems bugs that cause real losses in production. Full details live in [docs/LIVE_9_GATES.md](docs/LIVE_9_GATES.md):

1. **Cancel-before-confirm stop gap (Gate 1):** Cancelling the old stop before confirming the new stop left `0` active stops when the new order errored. `VenueAdapter.replace_stop_order_safe` confirms the new stop `OPEN` first so active stop count never drops below `1`.
2. **Manual position reduction leaving an unguarded remainder (Gate 4):** Manually trimming a `1.00` unit position down to `0.25` left a stale `1.00` stop mismatched with live size. `reconcile_manual_reduction_guard` catches the mismatch immediately, emergency-closes the unguarded `0.25` remainder to `0`, and sweeps orphan orders.
3. **Quiet 7-hour intake circuit-breaker (Gate 6):** Two consecutive morning feed timeouts tripped a quiet pause that blocked setups for 420 minutes with `0` alerts. `LoudIntakeCircuitBreaker` cuts silent outage time to `0` minutes by firing an immediate `CRITICAL` alert plus recurring escalation heartbeats.

### 1-Command Reproduction and Linked Tests
```bash
PYTHONPATH=src python -B -m risklab.cli reproduce-failure --case drills
python -B -m unittest tests.test_live_9_gates -v
```
