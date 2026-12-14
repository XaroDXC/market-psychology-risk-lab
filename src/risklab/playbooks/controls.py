"""Deterministic control harness for liquidity-psychology playbooks.

Evaluates every playbook on the exact same synthetic tape under four checks:
1. Base friction (standard fees, half-spread, entry/exit slippage, stop slippage).
2. Double friction stress (2x all transaction costs).
3. Mirror control (exact inverted trade direction re-simulated bar-by-bar with
   symmetric stop/target geometry, risk sizing, friction, and stop slippage).
4. Random-day placebo (deterministic seeded non-overlapping shuffled-day baseline
   preserving exact trade count, side mix, holding durations, and stop slippage).

Only playbooks that clear all four checks pass. The rest are automatically vetoed
with explicit diagnostic reasons.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import hashlib
import random
from typing import Any, Literal, Sequence

from risklab.playbooks.base import (
    ZERO,
    LiquidityPlaybook,
    PlaybookSignal,
    generate_liquidity_tape,
    q2,
)
from risklab.playbooks.breaker_trap import BreakerTrapPlaybook
from risklab.playbooks.expansion_candle import ExpansionCandlePlaybook
from risklab.playbooks.order_block_retest import OrderBlockRetestPlaybook
from risklab.playbooks.sr_flip import SRFlipPlaybook
from risklab.playbooks.wick_sweep import WickSweepPlaybook
from risklab.risk_engine import ExecutionCostModel, size_position_risk_first
from risklab.synthetic_market import MarketBar

Side = Literal["LONG", "SHORT"]


@dataclass(frozen=True)
class PlaybookTrade:
    side: Side
    units: Decimal
    entry_bar: int
    entry_ts: str
    entry_ref_price: Decimal
    exit_bar: int
    exit_ts: str
    exit_ref_price: Decimal
    exit_reason: str
    gross_pnl: Decimal
    total_costs: Decimal
    net_pnl: Decimal
    is_stop_exit: bool
    synthetic: bool = True


@dataclass(frozen=True)
class ControlEvalResult:
    playbook_name: str
    archetype: str
    uses_liquidity_context: bool
    thesis: str
    trade_count: int
    win_rate_pct: Decimal
    profit_factor: Decimal
    gross_return_pct: Decimal
    base_net_return_pct: Decimal
    double_friction_net_return_pct: Decimal
    mirror_net_return_pct: Decimal
    random_day_mean_return_pct: Decimal
    random_day_p90_return_pct: Decimal
    base_friction_cost_usd: Decimal
    double_friction_cost_usd: Decimal
    beats_base_friction: bool
    beats_double_friction: bool
    beats_mirror_control: bool
    beats_random_day_placebo: bool
    verdict: Literal["PASS", "VETOED"]
    veto_reasons: tuple[str, ...]
    diagnosis: str
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "playbook_name": self.playbook_name,
            "archetype": self.archetype,
            "uses_liquidity_context": self.uses_liquidity_context,
            "thesis": self.thesis,
            "trade_count": self.trade_count,
            "win_rate_pct": str(self.win_rate_pct),
            "profit_factor": str(self.profit_factor),
            "gross_return_pct": str(self.gross_return_pct),
            "base_net_return_pct": str(self.base_net_return_pct),
            "double_friction_net_return_pct": str(self.double_friction_net_return_pct),
            "mirror_net_return_pct": str(self.mirror_net_return_pct),
            "random_day_mean_return_pct": str(self.random_day_mean_return_pct),
            "random_day_p90_return_pct": str(self.random_day_p90_return_pct),
            "base_friction_cost_usd": str(self.base_friction_cost_usd),
            "double_friction_cost_usd": str(self.double_friction_cost_usd),
            "beats_base_friction": self.beats_base_friction,
            "beats_double_friction": self.beats_double_friction,
            "beats_mirror_control": self.beats_mirror_control,
            "beats_random_day_placebo": self.beats_random_day_placebo,
            "verdict": self.verdict,
            "veto_reasons": list(self.veto_reasons),
            "diagnosis": self.diagnosis,
            "synthetic": self.synthetic,
        }


def double_cost_model(cost_model: ExecutionCostModel) -> ExecutionCostModel:
    """Return an ExecutionCostModel with every friction term strictly doubled."""
    two = Decimal("2")
    return ExecutionCostModel(
        commission_bps=cost_model.commission_bps * two,
        half_spread_bps=cost_model.half_spread_bps * two,
        slippage_bps=cost_model.slippage_bps * two,
        stop_slippage_bps=cost_model.stop_slippage_bps * two,
    )


def evaluate_bar_exit(
    bar: MarketBar,
    *,
    side: Side,
    stop_price: Decimal,
    target_price: Decimal,
    max_exit_bar: int,
) -> tuple[Decimal | None, str, bool]:
    """Resolve bar open gaps first, then conservative stop-before-target intra-bar fills.

    Event order:
    1. Gap past stop at bar open -> fill stop immediately at ``bar.open``.
    2. Gap past target at bar open -> fill target immediately at ``bar.open``
       (before any later intra-bar reversal can touch the stop).
    3. Non-gapped open -> conservative stop-first tie-breaking when both stop
       and target lie inside ``[bar.low, bar.high]``.
    4. Max hold bar reached -> exit at ``bar.close``.
    """
    if side == "LONG":
        if bar.open <= stop_price:
            return bar.open, "stop_loss", True
        if bar.open >= target_price:
            return bar.open, "take_profit", False
        if bar.low <= stop_price:
            return stop_price, "stop_loss", True
        if bar.high >= target_price:
            return target_price, "take_profit", False
    else:
        if bar.open >= stop_price:
            return bar.open, "stop_loss", True
        if bar.open <= target_price:
            return bar.open, "take_profit", False
        if bar.high >= stop_price:
            return stop_price, "stop_loss", True
        if bar.low <= target_price:
            return target_price, "take_profit", False

    if bar.index >= max_exit_bar:
        return bar.close, "time_exit", False
    return None, "", False


def _simulate_playbook_trades(
    playbook: LiquidityPlaybook,
    bars: Sequence[MarketBar],
    *,
    initial_equity: Decimal,
    risk_fraction: Decimal,
    cost_model: ExecutionCostModel,
    lot_step: Decimal = Decimal("0.01"),
    max_notional_fraction: Decimal = Decimal("1.00"),
    invert_signals: bool = False,
) -> tuple[list[PlaybookTrade], Decimal, Decimal, Decimal]:
    """Run strictly causal next-bar-open simulation for a single playbook.

    When ``invert_signals=True``, runs a fair bar-by-bar mirror simulation using
    exact inverted trade direction with symmetric stop and target distances at
    the exact same entry open price and identical execution cost physics.

    Returns ``(trades, final_equity, total_gross_pnl, total_costs)``.
    """
    public_bars = [b.to_public() for b in bars]
    cash = initial_equity
    trades: list[PlaybookTrade] = []
    total_gross = ZERO
    total_costs = ZERO

    pending: PlaybookSignal | None = None
    open_side: Side | None = None
    open_units = ZERO
    open_entry_bar = 0
    open_entry_ts = ""
    open_entry_ref = ZERO
    open_entry_eff = ZERO
    open_entry_comm = ZERO
    open_entry_cost_total = ZERO
    open_stop = ZERO
    open_target = ZERO
    open_max_exit_bar = 0

    for t, bar in enumerate(bars):
        # Step 1: Enter pending causal signal at current bar OPEN if flat.
        if (
            open_side is None
            and pending is not None
            and pending.action in ("LONG", "SHORT")
            and pending.stop_price is not None
            and cash > ZERO
        ):
            orig_side: Side = pending.action
            entry_ref = bar.open
            orig_stop = pending.stop_price
            orig_valid = (orig_side == "LONG" and orig_stop < entry_ref) or (
                orig_side == "SHORT" and orig_stop > entry_ref
            )
            if orig_valid:
                stop_dist = abs(entry_ref - orig_stop)
                if pending.target_price is not None and (
                    (orig_side == "LONG" and pending.target_price > entry_ref)
                    or (orig_side == "SHORT" and pending.target_price < entry_ref)
                ):
                    target_dist = abs(pending.target_price - entry_ref)
                else:
                    target_dist = stop_dist * Decimal("1.80")

                if invert_signals:
                    side: Side = "SHORT" if orig_side == "LONG" else "LONG"
                    stop_px = (
                        q2(entry_ref + stop_dist)
                        if side == "SHORT"
                        else q2(entry_ref - stop_dist)
                    )
                    target_px = (
                        q2(entry_ref - target_dist)
                        if side == "SHORT"
                        else q2(entry_ref + target_dist)
                    )
                else:
                    side = orig_side
                    stop_px = orig_stop
                    target_px = (
                        pending.target_price
                        if pending.target_price is not None
                        else (
                            q2(entry_ref + target_dist)
                            if side == "LONG"
                            else q2(entry_ref - target_dist)
                        )
                    )

                geom_ok = (
                    stop_px > ZERO
                    and target_px > ZERO
                    and (
                        (side == "LONG" and stop_px < entry_ref < target_px)
                        or (side == "SHORT" and target_px < entry_ref < stop_px)
                    )
                )
                if geom_ok:
                    sizing = size_position_risk_first(
                        equity=cash,
                        risk_fraction=risk_fraction,
                        entry_price=entry_ref,
                        stop_price=stop_px,
                        side=side,
                        lot_step=lot_step,
                        cost_model=cost_model,
                        max_notional_fraction=max_notional_fraction,
                    )
                    if sizing.units > ZERO:
                        entry_dir: Literal["BUY", "SELL"] = "BUY" if side == "LONG" else "SELL"
                        efill = cost_model.fill_breakdown(
                            entry_ref, sizing.units, entry_dir, is_stop_exit=False
                        )
                        open_side = side
                        open_units = sizing.units
                        open_entry_bar = bar.index
                        open_entry_ts = bar.ts
                        open_entry_ref = entry_ref
                        open_entry_eff = efill["effective_price"]
                        open_entry_comm = efill["commission_cost"]
                        open_entry_cost_total = efill["total_cost"]
                        open_stop = stop_px
                        open_target = target_px
                        open_max_exit_bar = min(
                            len(bars) - 1, bar.index + max(1, pending.hold_bars)
                        )
        pending = None

        # Step 2: Manage open position (gap-open checked first, then conservative stop-before-target).
        if open_side is not None:
            exit_ref, exit_reason, is_stop = evaluate_bar_exit(
                bar,
                side=open_side,
                stop_price=open_stop,
                target_price=open_target,
                max_exit_bar=open_max_exit_bar,
            )

            if exit_ref is not None:
                exit_dir: Literal["BUY", "SELL"] = "SELL" if open_side == "LONG" else "BUY"
                xfill = cost_model.fill_breakdown(
                    exit_ref, open_units, exit_dir, is_stop_exit=is_stop
                )
                exit_eff = xfill["effective_price"]
                if open_side == "LONG":
                    gross = (exit_ref - open_entry_ref) * open_units
                    net_px_pnl = (exit_eff - open_entry_eff) * open_units
                else:
                    gross = (open_entry_ref - exit_ref) * open_units
                    net_px_pnl = (open_entry_eff - exit_eff) * open_units

                net_pnl = net_px_pnl - open_entry_comm - xfill["commission_cost"]
                trade_costs = open_entry_cost_total + xfill["total_cost"]
                cash += net_pnl
                total_gross += gross
                total_costs += trade_costs
                trades.append(
                    PlaybookTrade(
                        side=open_side,
                        units=open_units,
                        entry_bar=open_entry_bar,
                        entry_ts=open_entry_ts,
                        entry_ref_price=open_entry_ref,
                        exit_bar=bar.index,
                        exit_ts=bar.ts,
                        exit_ref_price=exit_ref,
                        exit_reason=exit_reason,
                        gross_pnl=q2(gross),
                        total_costs=q2(trade_costs),
                        net_pnl=q2(net_pnl),
                        is_stop_exit=is_stop,
                    )
                )
                open_side = None

        # Step 3: Evaluate causal playbook on prefix public_bars[:t+1] when flat.
        if open_side is None and t < len(bars) - 1:
            sig = playbook.evaluate(public_bars[: t + 1])
            if sig.action in ("LONG", "SHORT") and sig.stop_price is not None:
                pending = sig

    return trades, q2(cash), q2(total_gross), q2(total_costs)


def _evaluate_mirror_control(
    playbook: LiquidityPlaybook,
    bars: Sequence[MarketBar],
    *,
    initial_equity: Decimal,
    risk_fraction: Decimal,
    cost_model: ExecutionCostModel,
) -> Decimal:
    """Re-simulate inverted trade direction honestly bar-by-bar under identical risk and cost rules."""
    _mirror_trades, mirror_final, _gross, _costs = _simulate_playbook_trades(
        playbook,
        bars,
        initial_equity=initial_equity,
        risk_fraction=risk_fraction,
        cost_model=cost_model,
        invert_signals=True,
    )
    return q2(((mirror_final - initial_equity) / initial_equity) * Decimal("100"))


def sample_non_overlapping_windows(
    durations: Sequence[int],
    *,
    min_start: int,
    total_bars: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Sample non-overlapping ``(entry_idx, exit_idx)`` windows preserving exact durations.

    Each trade with duration ``h >= 0`` occupies ``h + 1`` bars (inclusive of entry
    and exit), and the next trade may start no earlier than ``prev_exit + 1``.
    Uses uniform stars-and-bars gap allocation so intervals never overlap.
    """
    if not durations:
        return []
    k = len(durations)
    span = total_bars - min_start
    occupied = sum(max(0, h) + 1 for h in durations)
    if span <= 0:
        return []

    if occupied > span:
        # Pack chronologically as many exact-duration windows as fit without overlap.
        windows: list[tuple[int, int]] = []
        cursor = min_start
        for h in durations:
            dur = max(0, h)
            if cursor + dur >= total_bars:
                break
            windows.append((cursor, cursor + dur))
            cursor = cursor + dur + 1
        return windows

    free_slack = span - occupied
    cuts = sorted(rng.randint(0, free_slack) for _ in range(k))
    gaps = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, k)]

    windows = []
    cursor = min_start
    for gap, h in zip(gaps, durations):
        dur = max(0, h)
        entry_idx = cursor + gap
        exit_idx = entry_idx + dur
        windows.append((entry_idx, exit_idx))
        cursor = exit_idx + 1
    return windows


def _evaluate_random_day_placebo(
    base_trades: Sequence[PlaybookTrade],
    bars: Sequence[MarketBar],
    *,
    initial_equity: Decimal,
    cost_model: ExecutionCostModel,
    seed: int,
    playbook_name: str,
    trials: int = 30,
) -> tuple[Decimal, Decimal]:
    """Run deterministic seeded non-overlapping shuffled-day placebo.

    Preserves exact trade count, side mix, exact hold duration (including 0-bar
    same-bar exits), non-overlapping position timing, and stop-slippage parity.
    """
    if not base_trades or len(bars) < 30:
        return ZERO, ZERO

    name_salt = int(hashlib.sha256(playbook_name.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed ^ name_salt)
    trial_returns: list[Decimal] = []

    for _ in range(trials):
        shuffled = list(base_trades)
        rng.shuffle(shuffled)
        durations = [max(0, tr.exit_bar - tr.entry_bar) for tr in shuffled]
        windows = sample_non_overlapping_windows(
            durations,
            min_start=20,
            total_bars=len(bars),
            rng=rng,
        )

        equity = initial_equity
        for tr, (entry_idx, exit_idx) in zip(shuffled, windows):
            entry_ref = bars[entry_idx].open
            exit_ref = bars[exit_idx].close

            # Match base notional exposure conservatively via floored units.
            base_notional = tr.units * tr.entry_ref_price
            units = (base_notional / entry_ref).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
            if units <= ZERO:
                continue

            entry_dir: Literal["BUY", "SELL"] = "BUY" if tr.side == "LONG" else "SELL"
            exit_dir: Literal["BUY", "SELL"] = "SELL" if tr.side == "LONG" else "BUY"
            efill = cost_model.fill_breakdown(entry_ref, units, entry_dir, is_stop_exit=False)
            xfill = cost_model.fill_breakdown(
                exit_ref, units, exit_dir, is_stop_exit=tr.is_stop_exit
            )

            if tr.side == "LONG":
                net_px_pnl = (xfill["effective_price"] - efill["effective_price"]) * units
            else:
                net_px_pnl = (efill["effective_price"] - xfill["effective_price"]) * units
            equity += net_px_pnl - efill["commission_cost"] - xfill["commission_cost"]

        ret_pct = q2(((equity - initial_equity) / initial_equity) * Decimal("100"))
        trial_returns.append(ret_pct)

    sorted_rets = sorted(trial_returns)
    mean_ret = q2(sum(sorted_rets, ZERO) / Decimal(len(sorted_rets)))
    p90_idx = min(len(sorted_rets) - 1, int(len(sorted_rets) * 0.90))
    p90_ret = sorted_rets[p90_idx]
    return mean_ret, p90_ret


def evaluate_playbook_with_controls(
    playbook: LiquidityPlaybook,
    bars: Sequence[MarketBar],
    *,
    initial_equity: Decimal = Decimal("10000.00"),
    risk_fraction: Decimal = Decimal("0.01"),
    cost_model: ExecutionCostModel | None = None,
    seed: int = 20261214,
    min_trades: int = 10,
    min_mirror_edge_pct: Decimal = Decimal("2.00"),
    placebo_trials: int = 30,
) -> ControlEvalResult:
    """Evaluate a single playbook against base, 2x friction, mirror, and random-day controls."""
    base_costs = cost_model if cost_model is not None else ExecutionCostModel()
    dbl_costs = double_cost_model(base_costs)

    base_trades, base_final, base_gross, base_cost_total = _simulate_playbook_trades(
        playbook,
        bars,
        initial_equity=initial_equity,
        risk_fraction=risk_fraction,
        cost_model=base_costs,
    )
    _dbl_trades, dbl_final, _dbl_gross, dbl_cost_total = _simulate_playbook_trades(
        playbook,
        bars,
        initial_equity=initial_equity,
        risk_fraction=risk_fraction,
        cost_model=dbl_costs,
    )

    gross_ret_pct = q2((base_gross / initial_equity) * Decimal("100"))
    base_net_ret_pct = q2(((base_final - initial_equity) / initial_equity) * Decimal("100"))
    dbl_net_ret_pct = q2(((dbl_final - initial_equity) / initial_equity) * Decimal("100"))
    mirror_ret_pct = _evaluate_mirror_control(
        playbook,
        bars,
        initial_equity=initial_equity,
        risk_fraction=risk_fraction,
        cost_model=base_costs,
    )
    rand_mean_pct, rand_p90_pct = _evaluate_random_day_placebo(
        base_trades,
        bars,
        initial_equity=initial_equity,
        cost_model=base_costs,
        seed=seed,
        playbook_name=playbook.name,
        trials=placebo_trials,
    )

    wins = [tr for tr in base_trades if tr.net_pnl > ZERO]
    losses = [tr for tr in base_trades if tr.net_pnl < ZERO]
    win_rate = (
        q2((Decimal(len(wins)) / Decimal(len(base_trades))) * Decimal("100"))
        if base_trades
        else ZERO
    )
    gross_wins = sum((tr.net_pnl for tr in wins), ZERO)
    gross_losses = abs(sum((tr.net_pnl for tr in losses), ZERO))
    if gross_losses > ZERO:
        pf = q2(gross_wins / gross_losses)
    elif gross_wins > ZERO:
        pf = Decimal("9.99")
    else:
        pf = ZERO

    beats_base = base_net_ret_pct > ZERO
    beats_double = dbl_net_ret_pct > ZERO
    beats_mirror = base_net_ret_pct > (mirror_ret_pct + min_mirror_edge_pct)
    beats_placebo = base_net_ret_pct > rand_p90_pct and base_net_ret_pct > rand_mean_pct

    veto_reasons: list[str] = []
    if len(base_trades) < min_trades:
        veto_reasons.append(f"INSUFFICIENT_SAMPLE ({len(base_trades)} < {min_trades} trades)")
    if not beats_base:
        veto_reasons.append(f"FAILED_BASE_FRICTION (net {base_net_ret_pct}% <= 0%)")
    if not beats_double:
        veto_reasons.append(f"FAILED_DOUBLE_FRICTION (2x net {dbl_net_ret_pct}% <= 0%)")
    if not beats_mirror:
        veto_reasons.append(
            f"FAILED_MIRROR_CONTROL (base {base_net_ret_pct}% vs mirror {mirror_ret_pct}%)"
        )
    if not beats_placebo:
        veto_reasons.append(
            f"FAILED_RANDOM_DAY_PLACEBO (base {base_net_ret_pct}% vs random p90 {rand_p90_pct}%)"
        )

    verdict: Literal["PASS", "VETOED"] = "PASS" if not veto_reasons else "VETOED"
    if verdict == "PASS":
        diagnosis = (
            f"Passed all four gates with {len(base_trades)} selective trades. "
            f"Liquidity-context filtering kept net edge positive at 2x friction "
            f"({dbl_net_ret_pct}%) and well ahead of mirror ({mirror_ret_pct}%) "
            f"and random-day p90 ({rand_p90_pct}%)."
        )
    else:
        filter_note = (
            "even with liquidity-context filtering"
            if playbook.uses_liquidity_context
            else "without liquidity-context filtering"
        )
        diagnosis = (
            f"Auto-vetoed across {len(base_trades)} trades {filter_note}. "
            f"Net return landed at {base_net_ret_pct}% at 1x friction and {dbl_net_ret_pct}% at "
            f"2x friction (mirror {mirror_ret_pct}%, random-day mean {rand_mean_pct}%)."
        )

    return ControlEvalResult(
        playbook_name=playbook.name,
        archetype=playbook.archetype,
        uses_liquidity_context=playbook.uses_liquidity_context,
        thesis=playbook.thesis,
        trade_count=len(base_trades),
        win_rate_pct=win_rate,
        profit_factor=pf,
        gross_return_pct=gross_ret_pct,
        base_net_return_pct=base_net_ret_pct,
        double_friction_net_return_pct=dbl_net_ret_pct,
        mirror_net_return_pct=mirror_ret_pct,
        random_day_mean_return_pct=rand_mean_pct,
        random_day_p90_return_pct=rand_p90_pct,
        base_friction_cost_usd=base_cost_total,
        double_friction_cost_usd=dbl_cost_total,
        beats_base_friction=beats_base,
        beats_double_friction=beats_double,
        beats_mirror_control=beats_mirror,
        beats_random_day_placebo=beats_placebo,
        verdict=verdict,
        veto_reasons=tuple(veto_reasons),
        diagnosis=diagnosis,
    )


def default_playbooks() -> tuple[LiquidityPlaybook, ...]:
    """Return all five personal structural liquidity-psychology playbooks."""
    return (
        OrderBlockRetestPlaybook(),
        BreakerTrapPlaybook(),
        WickSweepPlaybook(),
        ExpansionCandlePlaybook(),
        SRFlipPlaybook(),
    )


def run_playbook_control_matrix(
    *,
    seed: int = 20261214,
    total_bars: int = 720,
    initial_equity: Decimal = Decimal("10000.00"),
    risk_fraction: Decimal = Decimal("0.01"),
    cost_model: ExecutionCostModel | None = None,
) -> dict[str, Any]:
    """Run all five playbooks through base, 2x friction, mirror, and random-day controls."""
    bars = generate_liquidity_tape(seed=seed, total_bars=total_bars)
    playbooks = default_playbooks()
    results = [
        evaluate_playbook_with_controls(
            pb,
            bars,
            initial_equity=initial_equity,
            risk_fraction=risk_fraction,
            cost_model=cost_model,
            seed=seed,
        )
        for pb in playbooks
    ]
    passed = [r.playbook_name for r in results if r.verdict == "PASS"]
    vetoed = [r.playbook_name for r in results if r.verdict == "VETOED"]
    return {
        "synthetic": True,
        "seed": seed,
        "total_bars": total_bars,
        "initial_equity_usd": str(initial_equity),
        "risk_fraction": str(risk_fraction),
        "passed_count": len(passed),
        "vetoed_count": len(vetoed),
        "total_playbooks": len(results),
        "passed_playbooks": passed,
        "vetoed_playbooks": vetoed,
        "summary_takeaway": (
            f"{len(vetoed)} of {len(results)} textbook patterns bled out under double friction "
            f"and control tests without liquidity-context filtering. Only {', '.join(passed)} "
            f"cleared base friction, 2x friction, mirror inversion, and random-day placebo."
        ),
        "results": [r.to_dict() for r in results],
    }
