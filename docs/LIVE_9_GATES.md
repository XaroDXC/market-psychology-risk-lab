# Nine Safety Gates Before Real Money

Before letting any trading module touch live exchange orders, the execution layer must clear nine hard gates verified by automated tests and fault drills in `src/risklab/live_gates.py`.

AI tools can help draft modules and patches quickly, while plain code enforces every boundary. Nothing is considered ready for real capital until each failure mode is reproduced deterministically offline first.

## Trade Lifecycle Across the 9 Gates

```text
  [Upstream Feed / Playbook Signal]
                 |
                 v
  Gate 6: Loud Intake Circuit-Breaker  ---> [2 timeouts -> immediate CRITICAL alert + heartbeat]
                 |
                 v
  Gate 8: Feed Health Guard            ---> [stale > 30s | skew > 500ms | seq gap -> HALT]
                 |
                 v
  Gate 9: Telegram + Local Kill-Switch ---> [atomic SHA-256 disk halt -> BLOCK across restarts]
                 |
                 v
  Gate 7: Exact Decimal Risk Engine    ---> [ROUND_DOWN lots, reserve untouched, max_loss <= budget]
                 |
                 v
  Gate 3: Margin + Hedge Pre-Check     ---> [must confirm ISOLATED + HEDGE on venue]
                 |
                 v
  Gate 2: Idempotent Client Order IDs  ---> [SHA-256 client_order_id stops retry double-fills]
                 |
                 v
  Gate 1: Stop-Before-Cancel Swap      ---> [new stop confirmed OPEN before old stop cancelled]
                 |
                 v
  Gate 4 & 5: Reconciliation Sweep     ---> [manual reduction remainder -> emergency close + orphan sweep]
```

## The 9 Hard Gates

### Gate 1: Stop-Before-Cancel Replacement
When tightening or moving a protective stop, the adapter places and confirms the new `STOP_MARKET` reduce-only order as `OPEN` on the venue before sending any cancel for the old stop. If the venue rejects or times out on the replacement order, the old stop stays active so the position never sits unguarded even for a fraction of a second.

### Gate 2: Deterministic Idempotent Order IDs
Every order carries a deterministic `client_order_id` derived from strategy ID, symbol, side, intent, and event sequence (`VenueAdapter.make_idempotent_client_order_id`). If a network timeout causes a retry, the venue adapter recognizes the existing order ID and suppresses duplicates instead of opening double size.

### Gate 3: Isolated Margin and Hedge-Mode Pre-Entry Verification
Before opening a new position, the adapter checks that the symbol uses `ISOLATED` margin and `HEDGE` position mode. Cross-margin or mismatched position modes are blocked immediately so a single trade can never drag down the wider account or collide with opposing hedge legs.

### Gate 4: Manual Position-Reduction Unguarded-Remainder Emergency Close
If an operator manually reduces a position inside the exchange UI, the live position quantity can drop out of sync with the linked stop order or fall below safe stop lot rules. The reconciliation guard (`reconcile_manual_reduction_guard`) catches any quantity mismatch immediately, closes the unguarded remainder via reduce-only market exit, and clears stale linked orders.

### Gate 5: Orphan-Order Cleanup
Whenever a position hits target, stops out, or closes manually, stale reduce-only stop or take-profit orders left sitting on the book are swept and cancelled by `cleanup_orphan_orders`. No ghost order is allowed to stay open after a position goes flat.

### Gate 6: Loud Intake Circuit-Breaker Alerting
When upstream timeouts trip the intake circuit-breaker (`LoudIntakeCircuitBreaker`), incoming setups stop cleanly so half-captured messages are never processed. Just as important, the breaker fires an immediate `CRITICAL` alert and repeats periodic escalation heartbeats until an operator acknowledges the incident.

### Gate 7: Exact Decimal Round-Down Sizing and Hard Max-Loss Cap
All prices, rates, balances, and quantities are enforced as exact `Decimal` values. Float inputs raise `TypeError`. Lot sizes floor strictly downward (`ROUND_DOWN`), worst-case stop loss including fees, stop slippage, and funding impact never exceeds the risk budget, and the protected reserve bucket stays isolated from working capital.

### Gate 8: Stale-Snapshot, Clock-Skew, and Feed-Gap Halt
`FeedHealthGuard` blocks new entries whenever the latest market snapshot is older than the freshness limit, local-to-venue clock skew exceeds safe bounds, or incoming sequence numbers skip bars. Missing data is treated as a stop signal rather than something to guess around.

### Gate 9: Telegram and Local Panic Kill-Switch
Either a Telegram command or a local command can trip `DualChannelPanicSwitch`. The halted state writes atomically to disk with a SHA-256 integrity hash (`PersistentKillSwitch`), survives process restarts, blocks new entries, and refuses to re-arm without an explicit operator ID and audit reason.

## Three Real Pre-Live Bugs Caught by Fault Drills

All three bugs below are reproduced deterministically offline in `tests/test_live_9_gates.py` and `src/risklab/live_gates.py`:

1. **Cancel-before-confirm stop gap (`bug_1_cancel_before_confirm_stop_gap`)**
   A naive stop update cancelled the old exchange stop before confirming the new stop had landed. When the new placement errored, the open position was left with zero active stops. Gate 1 eliminates the window by confirming the replacement stop `OPEN` first and leaving the old stop intact on any error.

2. **Manual position reduction leaving an unguarded remainder (`bug_2_manual_reduction_unguarded_remainder`)**
   Manually closing part of a position on the exchange shrank live size from `1.00` to `0.25` while the linked stop quantity stayed stale at `1.00`. Gate 4 detects any mismatch between open position size and active stop coverage, emergency-closes the unguarded remainder to `0`, and sweeps orphan orders.

3. **Quiet 7-hour intake circuit-breaker (`bug_3_quiet_seven_hour_intake_breaker`)**
   Two consecutive morning feed timeouts tripped an intake pause that stayed silent for 7 hours (420 minutes) without alerting loudly enough. Gate 6 keeps the pause intact while cutting silent outage time to 0 minutes through an immediate `CRITICAL` alert plus recurring escalation heartbeats.

## Running the Automated Verification

```bash
python -B -m unittest tests.test_live_9_gates -v
PYTHONPATH=src python -B -m risklab.cli run
```
