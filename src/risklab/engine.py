"""Deterministic causal simulation engine, lab evaluation runner, and episode builder."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
import tempfile
from typing import Any, Callable, Literal, Sequence

from risklab.hygiene import (
    CausalityProofResult,
    LeakageCanaryResult,
    OOSVaultVerifier,
    TrialRecord,
    TrialRegistry,
    verify_causal_append_only,
    verify_leakage_canary,
)
from risklab.psychology_signals import (
    AbstainCashPolicy,
    ContrarianExhaustionPolicy,
    DualCheckResult,
    DualModelAgreementCheck,
    OverfitContrarianPolicy,
    SignalDecision,
    SignalSource,
    TrendFollowerPolicy,
    default_dual_model_cases,
)
from risklab.risk_engine import (
    ExecutionCostModel,
    PersistentKillSwitch,
    size_position_risk_first,
)
from risklab.synthetic_market import (
    MarketBar,
    generate_synthetic_market,
    summarize_news_lag,
)

CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")
ZERO = Decimal("0")


def _q2(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_HALF_UP)


def _q4(val: Decimal) -> Decimal:
    return val.quantize(FOUR_DP, rounding=ROUND_HALF_UP)


@dataclass
class OpenPosition:
    side: Literal["LONG", "SHORT"]
    units: Decimal
    entry_price: Decimal
    stop_price: Decimal
    entry_bar: int
    entry_ts: str
    entry_cost_total: Decimal


@dataclass(frozen=True)
class TradeRecord:
    side: Literal["LONG", "SHORT"]
    units: Decimal
    entry_bar: int
    entry_ts: str
    entry_price: Decimal
    exit_bar: int
    exit_ts: str
    exit_price: Decimal
    exit_reason: str
    gross_pnl: Decimal
    total_costs: Decimal
    net_pnl: Decimal
    regime_at_entry: str


@dataclass(frozen=True)
class SimulationResult:
    policy_name: str
    label: str
    net_of_costs: bool
    kill_switch_enabled: bool
    initial_equity: Decimal
    final_equity: Decimal
    equity_curve: tuple[Decimal, ...]
    trades: tuple[TradeRecord, ...]
    total_commission: Decimal
    total_spread_cost: Decimal
    total_slippage_cost: Decimal
    max_drawdown_pct: Decimal
    kill_switch_tripped: bool
    kill_switch_trip_bar: int | None
    kill_switch_trip_ts: str | None
    is_return_pct: Decimal
    wf_return_pct: Decimal
    oos_return_pct: Decimal
    total_return_pct: Decimal
    is_sharpe_proxy: Decimal
    oos_sharpe_proxy: Decimal
    synthetic: bool = True

    @property
    def total_friction_cost(self) -> Decimal:
        return self.total_commission + self.total_spread_cost + self.total_slippage_cost


def _sharpe_proxy(equity_slice: Sequence[Decimal]) -> Decimal:
    """Annualized return-to-volatility proxy over a slice of daily equity values."""
    if len(equity_slice) < 3:
        return ZERO
    rets: list[float] = []
    for i in range(1, len(equity_slice)):
        prev = float(equity_slice[i - 1])
        curr = float(equity_slice[i])
        if prev > 0.0:
            rets.append((curr - prev) / prev)
    if len(rets) < 2:
        return ZERO
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    std = math.sqrt(var)
    if std <= 1e-12:
        return ZERO
    ann = (mean_r / std) * math.sqrt(252.0)
    return _q4(Decimal(str(round(ann, 6))))


def _period_return_pct(start_eq: Decimal, end_eq: Decimal) -> Decimal:
    if start_eq <= ZERO:
        return ZERO
    return _q2(((end_eq - start_eq) / start_eq) * Decimal("100"))


def run_simulation(
    *,
    policy: SignalSource,
    bars: Sequence[MarketBar],
    splits: dict[str, int],
    initial_equity: Decimal,
    risk_per_trade: Decimal,
    lot_step: Decimal,
    max_notional_fraction: Decimal,
    cost_model: ExecutionCostModel,
    kill_switch_limit: Decimal | None,
    kill_switch_path: Path | None = None,
    label: str | None = None,
) -> SimulationResult:
    """Run strictly causal next-bar-open backtest with exact Decimal sizing and costs."""
    public_bars = [b.to_public() for b in bars]
    cash = initial_equity
    position: OpenPosition | None = None
    trades: list[TradeRecord] = []
    equity_curve: list[Decimal] = []

    total_commission = ZERO
    total_spread = ZERO
    total_slippage = ZERO

    peak_equity = initial_equity
    max_dd = ZERO

    tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None
    kill_switch: PersistentKillSwitch | None = None
    if kill_switch_limit is not None:
        if kill_switch_path is None:
            tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="risklab_ks_")
            ks_file = Path(tmp_dir_ctx.name) / f"{policy.name}_kill_switch.json"
        else:
            ks_file = kill_switch_path
        kill_switch = PersistentKillSwitch(
            state_path=ks_file,
            max_drawdown_limit=kill_switch_limit,
            initial_equity=initial_equity,
            persist_on_tick=False,
        )

    pending_decision: SignalDecision | None = None
    net_of_costs = (
        cost_model.commission_bps > ZERO
        or cost_model.half_spread_bps > ZERO
        or cost_model.slippage_bps > ZERO
        or cost_model.stop_slippage_bps > ZERO
    )

    try:
        for t, bar in enumerate(bars):
            # Step 1: Execute previous bar's causal decision at today's OPEN.
            if pending_decision is not None and pending_decision.action != "HOLD":
                desired = pending_decision.action
                # Favorable-only causal trailing stop ratchet when holding same direction.
                if (
                    position is not None
                    and desired == position.side
                    and pending_decision.stop_price is not None
                ):
                    if position.side == "LONG" and pending_decision.stop_price < bar.open:
                        position.stop_price = max(position.stop_price, pending_decision.stop_price)
                    elif position.side == "SHORT" and pending_decision.stop_price > bar.open:
                        position.stop_price = min(position.stop_price, pending_decision.stop_price)

                if position is not None and (
                    desired == "FLAT" or desired != position.side
                ):
                    exit_dir: Literal["BUY", "SELL"] = "SELL" if position.side == "LONG" else "BUY"
                    fill = cost_model.fill_breakdown(
                        bar.open,
                        position.units,
                        exit_dir,
                        is_stop_exit=False,
                    )
                    exit_eff = fill["effective_price"]
                    total_commission += fill["commission_cost"]
                    total_spread += fill["spread_cost"]
                    total_slippage += fill["slippage_cost"]

                    if position.side == "LONG":
                        gross = (bar.open - position.entry_price) * position.units
                        net_price_pnl = (exit_eff - position.entry_price) * position.units
                    else:
                        gross = (position.entry_price - bar.open) * position.units
                        net_price_pnl = (position.entry_price - exit_eff) * position.units

                    exit_comm = fill["commission_cost"]
                    net_pnl = net_price_pnl - exit_comm - position.entry_cost_total
                    cash += net_pnl
                    trades.append(
                        TradeRecord(
                            side=position.side,
                            units=position.units,
                            entry_bar=position.entry_bar,
                            entry_ts=position.entry_ts,
                            entry_price=position.entry_price,
                            exit_bar=bar.index,
                            exit_ts=bar.ts,
                            exit_price=_q2(exit_eff),
                            exit_reason=pending_decision.reason,
                            gross_pnl=_q2(gross),
                            total_costs=_q2(position.entry_cost_total + fill["total_cost"]),
                            net_pnl=_q2(net_pnl),
                            regime_at_entry=bars[position.entry_bar].regime,
                        )
                    )
                    position = None

                # Open new position if flat, signal is directional, and kill-switch allows it.
                can_open = kill_switch.can_open_new_position() if kill_switch is not None else True
                if position is None and can_open and desired in ("LONG", "SHORT") and pending_decision.stop_price is not None:
                    entry_ref = bar.open
                    stop_ref = pending_decision.stop_price
                    stop_valid = (
                        (desired == "LONG" and stop_ref < entry_ref)
                        or (desired == "SHORT" and stop_ref > entry_ref)
                    )
                    if stop_valid and cash > ZERO:
                        sizing = size_position_risk_first(
                            equity=cash,
                            risk_fraction=risk_per_trade,
                            entry_price=entry_ref,
                            stop_price=stop_ref,
                            side=desired,
                            lot_step=lot_step,
                            cost_model=cost_model,
                            max_notional_fraction=max_notional_fraction,
                        )
                        if sizing.units > ZERO:
                            entry_dir: Literal["BUY", "SELL"] = "BUY" if desired == "LONG" else "SELL"
                            fill = cost_model.fill_breakdown(
                                entry_ref,
                                sizing.units,
                                entry_dir,
                                is_stop_exit=False,
                            )
                            total_commission += fill["commission_cost"]
                            total_spread += fill["spread_cost"]
                            total_slippage += fill["slippage_cost"]
                            # Note: effective_entry_price already embeds entry spread & slippage,
                            # so only entry commission is subtracted separately on close.
                            position = OpenPosition(
                                side=desired,
                                units=sizing.units,
                                entry_price=fill["effective_price"],
                                stop_price=stop_ref,
                                entry_bar=bar.index,
                                entry_ts=bar.ts,
                                entry_cost_total=fill["commission_cost"],
                            )

            # Step 2: Check protective stop intrabar (with honest gap-through-stop fill).
            if position is not None:
                stop_hit = (
                    (position.side == "LONG" and bar.low <= position.stop_price)
                    or (position.side == "SHORT" and bar.high >= position.stop_price)
                )
                if stop_hit:
                    if position.side == "LONG":
                        stop_ref_fill = min(bar.open, position.stop_price)
                        exit_dir = "SELL"
                    else:
                        stop_ref_fill = max(bar.open, position.stop_price)
                        exit_dir = "BUY"

                    fill = cost_model.fill_breakdown(
                        stop_ref_fill,
                        position.units,
                        exit_dir,
                        is_stop_exit=True,
                    )
                    exit_eff = fill["effective_price"]
                    total_commission += fill["commission_cost"]
                    total_spread += fill["spread_cost"]
                    total_slippage += fill["slippage_cost"]

                    if position.side == "LONG":
                        gross = (stop_ref_fill - position.entry_price) * position.units
                        net_price_pnl = (exit_eff - position.entry_price) * position.units
                    else:
                        gross = (position.entry_price - stop_ref_fill) * position.units
                        net_price_pnl = (position.entry_price - exit_eff) * position.units

                    net_pnl = net_price_pnl - fill["commission_cost"] - position.entry_cost_total
                    cash += net_pnl
                    trades.append(
                        TradeRecord(
                            side=position.side,
                            units=position.units,
                            entry_bar=position.entry_bar,
                            entry_ts=position.entry_ts,
                            entry_price=position.entry_price,
                            exit_bar=bar.index,
                            exit_ts=bar.ts,
                            exit_price=_q2(exit_eff),
                            exit_reason="hard_stop_loss",
                            gross_pnl=_q2(gross),
                            total_costs=_q2(position.entry_cost_total + fill["total_cost"]),
                            net_pnl=_q2(net_pnl),
                            regime_at_entry=bars[position.entry_bar].regime,
                        )
                    )
                    position = None

            # Step 3: Mark to market at close and check persistent kill-switch.
            unrealized = ZERO
            if position is not None:
                if position.side == "LONG":
                    unrealized = (bar.close - position.entry_price) * position.units - position.entry_cost_total
                else:
                    unrealized = (position.entry_price - bar.close) * position.units - position.entry_cost_total
            mtm_equity = max(Decimal("0.01"), _q2(cash + unrealized))

            if mtm_equity > peak_equity:
                peak_equity = mtm_equity
            dd = (peak_equity - mtm_equity) / peak_equity if peak_equity > ZERO else ZERO
            if dd > max_dd:
                max_dd = dd

            if kill_switch is not None:
                was_tripped = kill_switch.tripped
                now_tripped = kill_switch.update_equity(
                    mtm_equity,
                    bar_index=bar.index,
                    ts=bar.ts,
                )
                # Flatten any open risk immediately when kill-switch trips.
                if now_tripped and not was_tripped and position is not None:
                    exit_dir = "SELL" if position.side == "LONG" else "BUY"
                    fill = cost_model.fill_breakdown(
                        bar.close,
                        position.units,
                        exit_dir,
                        is_stop_exit=True,
                    )
                    exit_eff = fill["effective_price"]
                    total_commission += fill["commission_cost"]
                    total_spread += fill["spread_cost"]
                    total_slippage += fill["slippage_cost"]
                    if position.side == "LONG":
                        gross = (bar.close - position.entry_price) * position.units
                        net_price_pnl = (exit_eff - position.entry_price) * position.units
                    else:
                        gross = (position.entry_price - bar.close) * position.units
                        net_price_pnl = (position.entry_price - exit_eff) * position.units
                    net_pnl = net_price_pnl - fill["commission_cost"] - position.entry_cost_total
                    cash += net_pnl
                    trades.append(
                        TradeRecord(
                            side=position.side,
                            units=position.units,
                            entry_bar=position.entry_bar,
                            entry_ts=position.entry_ts,
                            entry_price=position.entry_price,
                            exit_bar=bar.index,
                            exit_ts=bar.ts,
                            exit_price=_q2(exit_eff),
                            exit_reason="kill_switch_flatten",
                            gross_pnl=_q2(gross),
                            total_costs=_q2(position.entry_cost_total + fill["total_cost"]),
                            net_pnl=_q2(net_pnl),
                            regime_at_entry=bars[position.entry_bar].regime,
                        )
                    )
                    position = None
                    mtm_equity = max(Decimal("0.01"), _q2(cash))
                    dd = (peak_equity - mtm_equity) / peak_equity if peak_equity > ZERO else ZERO
                    if dd > max_dd:
                        max_dd = dd

            equity_curve.append(mtm_equity)

            # Step 4: Ask policy for next bar's decision using ONLY causal prefix public_bars[:t+1].
            pending_decision = policy.decide(public_bars[: t + 1])

        is_end = splits["in_sample_end"]
        wf_end = splits["walk_forward_end"]
        oos_end = splits["locked_oos_end"]

        is_ret = _period_return_pct(equity_curve[0], equity_curve[is_end])
        wf_ret = _period_return_pct(equity_curve[is_end], equity_curve[wf_end])
        oos_ret = _period_return_pct(equity_curve[wf_end], equity_curve[oos_end])
        total_ret = _period_return_pct(equity_curve[0], equity_curve[oos_end])

        is_sharpe = _sharpe_proxy(equity_curve[: is_end + 1])
        oos_sharpe = _sharpe_proxy(equity_curve[wf_end : oos_end + 1])

        return SimulationResult(
            policy_name=policy.name,
            label=label or policy.name,
            net_of_costs=net_of_costs,
            kill_switch_enabled=kill_switch is not None,
            initial_equity=initial_equity,
            final_equity=equity_curve[-1],
            equity_curve=tuple(equity_curve),
            trades=tuple(trades),
            total_commission=_q2(total_commission),
            total_spread_cost=_q2(total_spread),
            total_slippage_cost=_q2(total_slippage),
            max_drawdown_pct=_q2(max_dd * Decimal("100")),
            kill_switch_tripped=kill_switch.tripped if kill_switch is not None else False,
            kill_switch_trip_bar=kill_switch.tripped_at_bar if kill_switch is not None else None,
            kill_switch_trip_ts=kill_switch.tripped_at_ts if kill_switch is not None else None,
            is_return_pct=is_ret,
            wf_return_pct=wf_ret,
            oos_return_pct=oos_ret,
            total_return_pct=total_ret,
            is_sharpe_proxy=is_sharpe,
            oos_sharpe_proxy=oos_sharpe,
        )
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


@dataclass(frozen=True)
class LabRunBundle:
    preregistration_sha256: str
    config: dict[str, Any]
    bars: tuple[MarketBar, ...]
    news_lag_stats: dict[str, Any]
    causality_proofs: tuple[CausalityProofResult, ...]
    leakage_canary: LeakageCanaryResult
    simulations: dict[str, SimulationResult]
    trial_records: tuple[TrialRecord, ...]
    dual_model_results: tuple[DualCheckResult, ...]
    episodes_payload: dict[str, Any]


def _build_episodes_payload(
    *,
    bars: Sequence[MarketBar],
    prereg_sha256: str,
    seed: int,
    simulations: dict[str, SimulationResult],
    dual_results: Sequence[DualCheckResult],
    news_lag_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build 3 crisp deterministic episodes for portfolio Module 02 timeline."""
    # Episode 1: crowd_panic_news_lag (first panic reversion segment bars 45..84)
    ep1_bars = bars[47:77]
    ep1_headline_bar = next(b for b in bars[45:85] if b.headline_ts is not None)
    ep1_origin_bar = bars[ep1_headline_bar.move_origin_index] if ep1_headline_bar.move_origin_index is not None else ep1_bars[0]
    ep1_sample_sizing = size_position_risk_first(
        equity=Decimal("100000.00"),
        risk_fraction=Decimal("0.01"),
        entry_price=ep1_origin_bar.close,
        stop_price=_q2(ep1_origin_bar.close * Decimal("0.95")),
        side="LONG",
        lot_step=Decimal("0.01"),
        cost_model=ExecutionCostModel(),
    )

    episode_1 = {
        "id": "crowd_panic_news_lag",
        "title": "Crowd Panic Capitulation vs Lagging Headlines",
        "regime": "crowd_panic_reversion",
        "synthetic": True,
        "window_bars": {"start": ep1_bars[0].index, "end": ep1_bars[-1].index},
        "move_origin": {
            "bar_index": ep1_origin_bar.index,
            "ts": ep1_origin_bar.ts,
            "close": str(ep1_origin_bar.close),
            "crowd_positioning": str(ep1_origin_bar.crowd_positioning),
        },
        "headline_event": {
            "bar_index": ep1_headline_bar.index,
            "headline_ts": ep1_headline_bar.headline_ts,
            "news_lag_bars": ep1_headline_bar.news_lag_bars,
            "headline_text": ep1_headline_bar.headline_text,
            "close_at_headline": str(ep1_headline_bar.close),
        },
        "risk_first_sizing_trace": {
            "equity": "100000.00",
            "risk_budget": str(ep1_sample_sizing.risk_budget),
            "entry_price": str(ep1_origin_bar.close),
            "stop_price": str(_q2(ep1_origin_bar.close * Decimal("0.95"))),
            "units_round_down": str(ep1_sample_sizing.units),
            "worst_case_loss_at_stop": str(_q2(ep1_sample_sizing.worst_case_loss_at_stop)),
            "loss_within_budget": ep1_sample_sizing.worst_case_loss_at_stop <= ep1_sample_sizing.risk_budget,
        },
        "dataset_news_lag_summary": news_lag_stats,
        "series": [
            {
                "bar_index": b.index,
                "ts": b.ts,
                "close": str(b.close),
                "crowd_positioning": str(b.crowd_positioning),
                "headline_ts": b.headline_ts,
                "news_lag_bars": b.news_lag_bars,
            }
            for b in ep1_bars[::2]
        ],
        "takeaway": (
            "Synthetic capitulation bottomed and started reverting before the mainstream panic "
            "headline arrived three bars later. Positioning and hard Decimal risk sizing act on "
            "observable market stress rather than lagging narratives."
        ),
    }

    # Episode 2: contrarian_regime_break_failure (Locked OOS structural breakout bars 790..905)
    ep2_bars = bars[790:906]
    contrarian_net = simulations["contrarian_net_governed"]
    contrarian_unprotected = simulations["contrarian_net_unprotected"]
    trend_net = simulations["trend_follower_net"]

    ep2_start = 790
    ep2_end = 905
    unprotected_slice_ret = _period_return_pct(
        contrarian_unprotected.equity_curve[ep2_start],
        contrarian_unprotected.equity_curve[ep2_end],
    )
    governed_slice_ret = _period_return_pct(
        contrarian_net.equity_curve[ep2_start],
        contrarian_net.equity_curve[ep2_end],
    )
    trend_slice_ret = _period_return_pct(
        trend_net.equity_curve[ep2_start],
        trend_net.equity_curve[ep2_end],
    )

    episode_2 = {
        "id": "contrarian_regime_break_failure",
        "title": "Contrarian Fade Steamrolled by Structural Breakout (Kill-Switch Save)",
        "regime": "structural_breakout_trend",
        "split": "locked_oos",
        "synthetic": True,
        "window_bars": {"start": ep2_start, "end": ep2_end},
        "price_move": {
            "start_ts": ep2_bars[0].ts,
            "start_close": str(ep2_bars[0].close),
            "end_ts": ep2_bars[-1].ts,
            "end_close": str(ep2_bars[-1].close),
            "price_change_pct": str(_period_return_pct(ep2_bars[0].close, ep2_bars[-1].close)),
            "max_crowd_positioning": str(max(b.crowd_positioning for b in ep2_bars)),
        },
        "comparison": {
            "unprotected_contrarian_return_pct": str(unprotected_slice_ret),
            "unprotected_contrarian_max_dd_pct": str(contrarian_unprotected.max_drawdown_pct),
            "governed_contrarian_return_pct": str(governed_slice_ret),
            "governed_contrarian_max_dd_pct": str(contrarian_net.max_drawdown_pct),
            "kill_switch_tripped": contrarian_net.kill_switch_tripped,
            "kill_switch_trip_bar": contrarian_net.kill_switch_trip_bar,
            "kill_switch_trip_ts": contrarian_net.kill_switch_trip_ts,
            "trend_follower_return_pct": str(trend_slice_ret),
        },
        "series": [
            {
                "bar_index": b.index,
                "ts": b.ts,
                "close": str(b.close),
                "crowd_positioning": str(b.crowd_positioning),
                "governed_contrarian_equity": str(contrarian_net.equity_curve[b.index]),
                "unprotected_contrarian_equity": str(contrarian_unprotected.equity_curve[b.index]),
                "trend_follower_equity": str(trend_net.equity_curve[b.index]),
            }
            for b in ep2_bars[::6]
        ],
        "takeaway": (
            "During a structural breakout, crowd positioning stays crowded while price keeps "
            "squeezing higher. Hard Decimal stop sizing plus a persistent drawdown kill-switch "
            "halts new entries across restarts and caps losses when the contrarian thesis breaks."
        ),
    }

    # Episode 3: dual_model_correlated_trap
    by_id = {r.case_id: r for r in dual_results}
    inv_case = by_id["correlated_inverted_stop_caught"]
    sem_case = by_id["dual_model_correlated_semantic_trap"]

    episode_3 = {
        "id": "dual_model_correlated_trap",
        "title": "Dual-Model Agreement Still Fails on Correlated Errors",
        "regime": "evaluation_governance",
        "synthetic": True,
        "cases": [
            {
                "stage": "caught_by_plain_code_invariant",
                "result": inv_case.to_dict(),
                "lesson": (
                    "Both AI readers agreed on an inverted LONG stop above entry. "
                    "Dual voting passed; deterministic plain-code geometry failed closed."
                ),
            },
            {
                "stage": "escaped_agreement_and_numeric_invariants",
                "result": sem_case.to_dict(),
                "lesson": (
                    "Both AI readers misread a negated post-move recap as an active SHORT "
                    "with syntactically valid numbers. Only labeled holdout testing and "
                    "explicit intent classification expose correlated semantic errors."
                ),
            },
        ],
        "benchmark_counts": {
            "total_cases": len(dual_results),
            "accepted": sum(1 for r in dual_results if r.decision == "ACCEPT"),
            "rejected_disagreement": sum(1 for r in dual_results if r.decision == "REJECT_DISAGREEMENT"),
            "rejected_invariant": sum(1 for r in dual_results if r.decision == "REJECT_INVARIANT"),
            "correlated_caught_by_invariant": sum(1 for r in dual_results if r.correlated_error_caught_by_invariant),
            "correlated_missed_by_all_checks": sum(1 for r in dual_results if r.correlated_error_missed_by_all_checks),
        },
        "takeaway": (
            "Two models agreeing is a filter, not proof of correctness. Plain-code invariants "
            "catch correlated numeric bugs, while labeled holdout suites and hard risk caps "
            "contain correlated semantic errors."
        ),
    }

    return {
        "schema_version": "1.0",
        "synthetic": True,
        "generator_seed": seed,
        "preregistration_sha256": prereg_sha256,
        "episodes": [episode_1, episode_2, episode_3],
    }


def execute_full_lab(
    repo_root: str | Path,
) -> LabRunBundle:
    """Verify preregistration vault, prove zero look-ahead, simulate policies, and build reports."""
    root = Path(repo_root)
    verifier = OOSVaultVerifier(
        prereg_path=root / "preregistration.yaml",
        sha256_path=root / "preregistration.sha256",
    )
    verified = verifier.verify()
    cfg = verified.config

    seed = int(cfg["generator_seed"])
    total_bars = int(cfg["total_bars"])
    bars = generate_synthetic_market(seed=seed, total_bars=total_bars)
    # Explicitly unlock locked OOS slice through vault verifier.
    _oos_bars, verified_sha = verifier.unlock_oos_slice(bars)

    splits = {k: int(v) for k, v in cfg["splits"].items()}
    port = cfg["portfolio"]
    fric = cfg["friction"]
    pol_cfg = cfg["policies"]
    q_cfg = cfg["quarantine"]

    initial_equity = Decimal(str(port["initial_equity"]))
    risk_per_trade = Decimal(str(port["risk_per_trade"]))
    lot_step = Decimal(str(port["lot_step"]))
    max_notional = Decimal(str(port["max_notional_fraction"]))
    ks_limit = Decimal(str(port["max_drawdown_kill_switch"]))

    cost_model = ExecutionCostModel(
        commission_bps=Decimal(str(fric["commission_bps"])),
        half_spread_bps=Decimal(str(fric["half_spread_bps"])),
        slippage_bps=Decimal(str(fric["slippage_bps"])),
        stop_slippage_bps=Decimal(str(fric["stop_slippage_bps"])),
    )

    def make_contrarian() -> ContrarianExhaustionPolicy:
        c = pol_cfg["contrarian"]
        return ContrarianExhaustionPolicy(
            lookback=int(c["lookback"]),
            crowd_entry_threshold=Decimal(str(c["crowd_entry_threshold"])),
            crowd_exit_threshold=Decimal(str(c["crowd_exit_threshold"])),
            stop_atr_multiplier=Decimal(str(c["stop_atr_multiplier"])),
        )

    def make_trend() -> TrendFollowerPolicy:
        c = pol_cfg["trend_follower"]
        return TrendFollowerPolicy(
            fast_window=int(c["fast_window"]),
            slow_window=int(c["slow_window"]),
            breakout_window=int(c["breakout_window"]),
            stop_atr_multiplier=Decimal(str(c["stop_atr_multiplier"])),
        )

    def make_overfit() -> OverfitContrarianPolicy:
        c = pol_cfg["overfit_candidate"]
        return OverfitContrarianPolicy(
            lookback=int(c["lookback"]),
            crowd_entry_threshold=Decimal(str(c["crowd_entry_threshold"])),
            crowd_exit_threshold=Decimal(str(c["crowd_exit_threshold"])),
            stop_atr_multiplier=Decimal(str(c["stop_atr_multiplier"])),
            reversion_bias_window=int(c["reversion_bias_window"]),
        )

    def make_abstain() -> AbstainCashPolicy:
        return AbstainCashPolicy()

    # 1. Prove zero look-ahead via append-only byte-match + mutation canary.
    prefix_len = splits["walk_forward_start"]
    factories: list[Callable[[], SignalSource]] = [
        make_contrarian,
        make_trend,
        make_overfit,
        make_abstain,
    ]
    causality_proofs = tuple(
        verify_causal_append_only(factory, bars, prefix_len=prefix_len)
        for factory in factories
    )
    if not all(p.passed for p in causality_proofs):
        raise RuntimeError("Causality verification failed for one or more policies")

    leakage_canary = verify_leakage_canary(bars, prefix_len=prefix_len)
    if not leakage_canary.canary_caught_leak:
        raise RuntimeError("Leakage mutation canary failed to catch 1-bar look-ahead")

    # 2. Simulate all variants transparently.
    simulations: dict[str, SimulationResult] = {
        "contrarian_gross_unprotected": run_simulation(
            policy=make_contrarian(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=ExecutionCostModel.zero(),
            kill_switch_limit=None,
            label="Contrarian (Gross, Unprotected)",
        ),
        "contrarian_net_unprotected": run_simulation(
            policy=make_contrarian(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=cost_model,
            kill_switch_limit=None,
            label="Contrarian (Net, No Kill-Switch)",
        ),
        "contrarian_net_governed": run_simulation(
            policy=make_contrarian(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=cost_model,
            kill_switch_limit=ks_limit,
            label="Contrarian (Net + Kill-Switch)",
        ),
        "overfit_gross": run_simulation(
            policy=make_overfit(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=ExecutionCostModel.zero(),
            kill_switch_limit=None,
            label="Overfit Candidate (Gross)",
        ),
        "overfit_net": run_simulation(
            policy=make_overfit(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=cost_model,
            kill_switch_limit=None,
            label="Overfit Candidate (Net, Quarantined)",
        ),
        "trend_follower_gross": run_simulation(
            policy=make_trend(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=ExecutionCostModel.zero(),
            kill_switch_limit=None,
            label="Trend Follower (Gross)",
        ),
        "trend_follower_net": run_simulation(
            policy=make_trend(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=cost_model,
            kill_switch_limit=ks_limit,
            label="Trend Follower (Net + Kill-Switch)",
        ),
        "abstain_cash": run_simulation(
            policy=make_abstain(),
            bars=bars,
            splits=splits,
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            lot_step=lot_step,
            max_notional_fraction=max_notional,
            cost_model=cost_model,
            kill_switch_limit=ks_limit,
            label="Abstain / Cash Baseline",
        ),
    }

    # 3. Evaluate through TrialRegistry with multiple-testing & overfit quarantine.
    registry = TrialRegistry(
        min_is_return_for_overfit_check_pct=Decimal(str(q_cfg["min_is_return_for_overfit_check_pct"])),
        min_oos_to_is_retention=Decimal(str(q_cfg["min_oos_to_is_retention"])),
        min_oos_return_pct=Decimal(str(q_cfg["min_oos_return_pct"])),
        multiple_testing_base_haircut=Decimal(str(q_cfg["multiple_testing_base_haircut"])),
        min_active_trades=int(q_cfg["min_active_trades"]),
    )

    def _drag_pct(sim: SimulationResult) -> Decimal:
        return _q2((sim.total_friction_cost / sim.initial_equity) * Decimal("100"))

    registry.register_trial(
        trial_id="trial_01_contrarian_governed",
        policy_name="contrarian_exhaustion",
        params=pol_cfg["contrarian"],
        is_return_pct=simulations["contrarian_net_governed"].is_return_pct,
        wf_return_pct=simulations["contrarian_net_governed"].wf_return_pct,
        oos_return_pct=simulations["contrarian_net_governed"].oos_return_pct,
        gross_total_return_pct=simulations["contrarian_gross_unprotected"].total_return_pct,
        net_total_return_pct=simulations["contrarian_net_governed"].total_return_pct,
        friction_drag_pct=_drag_pct(simulations["contrarian_net_governed"]),
        max_drawdown_pct=simulations["contrarian_net_governed"].max_drawdown_pct,
        kill_switch_tripped=simulations["contrarian_net_governed"].kill_switch_tripped,
        trade_count=len(simulations["contrarian_net_governed"].trades),
        is_sharpe_proxy=simulations["contrarian_net_governed"].is_sharpe_proxy,
        oos_sharpe_proxy=simulations["contrarian_net_governed"].oos_sharpe_proxy,
    )
    registry.register_trial(
        trial_id="trial_02_overfit_candidate",
        policy_name="overfit_contrarian_candidate",
        params=pol_cfg["overfit_candidate"],
        is_return_pct=simulations["overfit_net"].is_return_pct,
        wf_return_pct=simulations["overfit_net"].wf_return_pct,
        oos_return_pct=simulations["overfit_net"].oos_return_pct,
        gross_total_return_pct=simulations["overfit_gross"].total_return_pct,
        net_total_return_pct=simulations["overfit_net"].total_return_pct,
        friction_drag_pct=_drag_pct(simulations["overfit_net"]),
        max_drawdown_pct=simulations["overfit_net"].max_drawdown_pct,
        kill_switch_tripped=simulations["overfit_net"].kill_switch_tripped,
        trade_count=len(simulations["overfit_net"].trades),
        is_sharpe_proxy=simulations["overfit_net"].is_sharpe_proxy,
        oos_sharpe_proxy=simulations["overfit_net"].oos_sharpe_proxy,
    )
    registry.register_trial(
        trial_id="trial_03_trend_follower",
        policy_name="trend_follower",
        params=pol_cfg["trend_follower"],
        is_return_pct=simulations["trend_follower_net"].is_return_pct,
        wf_return_pct=simulations["trend_follower_net"].wf_return_pct,
        oos_return_pct=simulations["trend_follower_net"].oos_return_pct,
        gross_total_return_pct=simulations["trend_follower_gross"].total_return_pct,
        net_total_return_pct=simulations["trend_follower_net"].total_return_pct,
        friction_drag_pct=_drag_pct(simulations["trend_follower_net"]),
        max_drawdown_pct=simulations["trend_follower_net"].max_drawdown_pct,
        kill_switch_tripped=simulations["trend_follower_net"].kill_switch_tripped,
        trade_count=len(simulations["trend_follower_net"].trades),
        is_sharpe_proxy=simulations["trend_follower_net"].is_sharpe_proxy,
        oos_sharpe_proxy=simulations["trend_follower_net"].oos_sharpe_proxy,
    )
    registry.register_trial(
        trial_id="trial_04_abstain_cash",
        policy_name="abstain_cash",
        params={},
        is_return_pct=simulations["abstain_cash"].is_return_pct,
        wf_return_pct=simulations["abstain_cash"].wf_return_pct,
        oos_return_pct=simulations["abstain_cash"].oos_return_pct,
        gross_total_return_pct=ZERO,
        net_total_return_pct=ZERO,
        friction_drag_pct=ZERO,
        max_drawdown_pct=ZERO,
        kill_switch_tripped=False,
        trade_count=0,
        is_sharpe_proxy=ZERO,
        oos_sharpe_proxy=ZERO,
        is_baseline=True,
    )

    # 4. Evaluate Dual-Model Agreement + Plain-Code Invariants.
    dual_checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
    dual_results = tuple(
        dual_checker.evaluate(case_id, prop_a, prop_b, ground_truth_valid=gt)
        for case_id, prop_a, prop_b, gt in default_dual_model_cases()
    )

    news_lag_stats = summarize_news_lag(bars)
    episodes_payload = _build_episodes_payload(
        bars=bars,
        prereg_sha256=verified_sha,
        seed=seed,
        simulations=simulations,
        dual_results=dual_results,
        news_lag_stats=news_lag_stats,
    )

    return LabRunBundle(
        preregistration_sha256=verified_sha,
        config=cfg,
        bars=tuple(bars),
        news_lag_stats=news_lag_stats,
        causality_proofs=causality_proofs,
        leakage_canary=leakage_canary,
        simulations=simulations,
        trial_records=registry.records,
        dual_model_results=dual_results,
        episodes_payload=episodes_payload,
    )
