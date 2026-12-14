"""Two-bucket progressive risk engine and synthetic exchange trade ticket builder.

Key invariants:
1. All money, price, rate, and size inputs must be exact ``Decimal`` values
   (floats are rejected to prevent silent rounding drift).
2. Protected reserve capital (``reserve_floor``) is strictly isolated from
   active working capital trade risk.
3. Working-capital drawdown applies a smooth ``ROUND_DOWN`` brake and halts new
   entries at the hard drawdown boundary while leaving reserve untouched.
4. "House money" risk step-up is funded ONLY by closed realized profit after
   clearing a minimum closed-trade sample, profit-factor floor, and zero losing
   streak. Floating/unrealized paper profits NEVER increase position size.
5. Every trade ticket guarantees ``max_loss_usd <= risk_budget_usd`` (including
   fees, stop slippage, and funding impact), ``isolated_margin <= working_capital``,
   and liquidation strictly beyond stop-loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_UP, ROUND_UP
import hashlib
from typing import Any, Literal

from risklab.risk_engine import BPS_DIVISOR, CENT, FOUR_DP, ZERO, _require_decimal, floor_to_step

Side = Literal["LONG", "SHORT"]


def _q2_down(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_DOWN)


def _q2_floor(val: Decimal) -> Decimal:
    """Round toward negative infinity (floors gains downward, deepens losses conservatively)."""
    return val.quantize(CENT, rounding=ROUND_FLOOR)


def _q2_up(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_UP)


def _q2(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_HALF_UP)


def _q4_down(val: Decimal) -> Decimal:
    return val.quantize(FOUR_DP, rounding=ROUND_DOWN)


def _ceil_to_step(value: Decimal, step: Decimal) -> Decimal:
    """Round a non-negative Decimal upward to an exact multiple of ``step``."""
    _require_decimal("value", value)
    _require_decimal("step", step)
    if step <= ZERO:
        raise ValueError(f"step must be positive, got {step}")
    if value <= ZERO:
        return ZERO.quantize(step, rounding=ROUND_DOWN)
    multiples = (value / step).to_integral_value(rounding=ROUND_UP)
    return (multiples * step).quantize(step, rounding=ROUND_DOWN)


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _deterministic_order_id(prefix: str, seed_text: str) -> str:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


@dataclass(frozen=True)
class RiskBudgetSnapshot:
    """Point-in-time risk state computed strictly from exact Decimal buckets."""

    reserve_protected_usd: Decimal
    working_capital_usd: Decimal
    total_equity_usd: Decimal
    working_peak_usd: Decimal
    working_drawdown_pct: Decimal
    drawdown_brake_factor: Decimal
    streak_cooldown_factor: Decimal
    closed_realized_pnl_usd: Decimal
    floating_unrealized_pnl_usd: Decimal
    closed_trade_count: int
    realized_profit_factor: Decimal
    consecutive_losses: int
    step_up_unlocked: bool
    step_up_block_reason: str | None
    base_risk_budget_usd: Decimal
    house_money_bonus_usd: Decimal
    effective_risk_budget_usd: Decimal
    trading_halted: bool
    floating_pnl_ignored_for_scaling: bool = True
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "reserve_protected_usd": str(self.reserve_protected_usd),
            "working_capital_usd": str(self.working_capital_usd),
            "total_equity_usd": str(self.total_equity_usd),
            "working_peak_usd": str(self.working_peak_usd),
            "working_drawdown_pct": str(self.working_drawdown_pct),
            "drawdown_brake_factor": str(self.drawdown_brake_factor),
            "streak_cooldown_factor": str(self.streak_cooldown_factor),
            "closed_realized_pnl_usd": str(self.closed_realized_pnl_usd),
            "floating_unrealized_pnl_usd": str(self.floating_unrealized_pnl_usd),
            "closed_trade_count": self.closed_trade_count,
            "realized_profit_factor": str(self.realized_profit_factor),
            "consecutive_losses": self.consecutive_losses,
            "step_up_unlocked": self.step_up_unlocked,
            "step_up_block_reason": self.step_up_block_reason,
            "base_risk_budget_usd": str(self.base_risk_budget_usd),
            "house_money_bonus_usd": str(self.house_money_bonus_usd),
            "effective_risk_budget_usd": str(self.effective_risk_budget_usd),
            "trading_halted": self.trading_halted,
            "floating_pnl_ignored_for_scaling": self.floating_pnl_ignored_for_scaling,
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class ExchangeTradeTicket:
    """Realistic synthetic exchange trade ticket for UI and execution verification."""

    ticket_id: str
    symbol: str
    side: Side
    playbook: str
    margin_mode: Literal["ISOLATED"]
    leverage: int
    isolated_margin: Decimal
    notional: Decimal
    quantity: Decimal
    entry: Decimal
    stop_loss: Decimal
    take_profit_1: Decimal
    take_profit_2: Decimal
    estimated_liquidation_price: Decimal
    estimated_maker_fee_usd: Decimal
    estimated_taker_fee_usd: Decimal
    estimated_total_fees_usd: Decimal
    funding_impact_usd: Decimal
    active_limit_orders: tuple[dict[str, Any], ...]
    max_loss_usd: Decimal
    risk_budget_usd: Decimal
    reserve_protected_usd: Decimal
    working_capital_usd: Decimal
    drawdown_brake_factor: Decimal
    house_money_bonus_usd: Decimal
    step_up_unlocked: bool
    floating_pnl_ignored_for_scaling: bool = True
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "symbol": self.symbol,
            "side": self.side,
            "playbook": self.playbook,
            "margin_mode": self.margin_mode,
            "leverage": self.leverage,
            "isolated_margin": str(self.isolated_margin),
            "notional": str(self.notional),
            "quantity": str(self.quantity),
            "entry": str(self.entry),
            "stop_loss": str(self.stop_loss),
            "take_profit_1": str(self.take_profit_1),
            "take_profit_2": str(self.take_profit_2),
            "estimated_liquidation_price": str(self.estimated_liquidation_price),
            "estimated_maker_fee_usd": str(self.estimated_maker_fee_usd),
            "estimated_taker_fee_usd": str(self.estimated_taker_fee_usd),
            "estimated_total_fees_usd": str(self.estimated_total_fees_usd),
            "funding_impact_usd": str(self.funding_impact_usd),
            "active_limit_orders": list(self.active_limit_orders),
            "max_loss_usd": str(self.max_loss_usd),
            "risk_budget_usd": str(self.risk_budget_usd),
            "reserve_protected_usd": str(self.reserve_protected_usd),
            "working_capital_usd": str(self.working_capital_usd),
            "drawdown_brake_factor": str(self.drawdown_brake_factor),
            "house_money_bonus_usd": str(self.house_money_bonus_usd),
            "step_up_unlocked": self.step_up_unlocked,
            "floating_pnl_ignored_for_scaling": self.floating_pnl_ignored_for_scaling,
            "synthetic": self.synthetic,
        }


class ProgressiveRiskEngine:
    """Two-bucket progressive risk engine protecting reserve capital at all times."""

    def __init__(
        self,
        *,
        reserve_floor: Decimal = Decimal("15000.00"),
        working_capital: Decimal = Decimal("10000.00"),
        base_risk_fraction: Decimal = Decimal("0.0100"),
        max_risk_fraction: Decimal = Decimal("0.0175"),
        max_working_drawdown: Decimal = Decimal("0.2000"),
        min_brake_factor: Decimal = Decimal("0.2500"),
        house_money_risk_share: Decimal = Decimal("0.0400"),
        min_closed_trades_for_step_up: int = 12,
        min_profit_factor_for_step_up: Decimal = Decimal("1.25"),
        max_consecutive_losses_before_cooldown: int = 3,
        streak_cooldown_factor: Decimal = Decimal("0.6000"),
    ) -> None:
        _require_decimal("reserve_floor", reserve_floor)
        _require_decimal("working_capital", working_capital)
        _require_decimal("base_risk_fraction", base_risk_fraction)
        _require_decimal("max_risk_fraction", max_risk_fraction)
        _require_decimal("max_working_drawdown", max_working_drawdown)
        _require_decimal("min_brake_factor", min_brake_factor)
        _require_decimal("house_money_risk_share", house_money_risk_share)
        _require_decimal("min_profit_factor_for_step_up", min_profit_factor_for_step_up)
        _require_decimal("streak_cooldown_factor", streak_cooldown_factor)
        _require_int("min_closed_trades_for_step_up", min_closed_trades_for_step_up)
        _require_int("max_consecutive_losses_before_cooldown", max_consecutive_losses_before_cooldown)

        if reserve_floor < ZERO:
            raise ValueError("reserve_floor cannot be negative")
        if working_capital <= ZERO:
            raise ValueError("working_capital must be > 0")
        if not (ZERO < base_risk_fraction <= max_risk_fraction <= Decimal("0.05")):
            raise ValueError("risk fractions must satisfy 0 < base <= max <= 0.05")
        if not (ZERO < max_working_drawdown < Decimal("1")):
            raise ValueError("max_working_drawdown must be in (0, 1)")
        if not (ZERO < min_brake_factor <= Decimal("1")):
            raise ValueError("min_brake_factor must be in (0, 1]")
        if not (ZERO <= house_money_risk_share <= Decimal("0.25")):
            raise ValueError("house_money_risk_share must be in [0, 0.25]")
        if min_closed_trades_for_step_up < 1:
            raise ValueError("min_closed_trades_for_step_up must be >= 1")
        if max_consecutive_losses_before_cooldown < 1:
            raise ValueError("max_consecutive_losses_before_cooldown must be >= 1")
        if not (ZERO < streak_cooldown_factor <= Decimal("1")):
            raise ValueError("streak_cooldown_factor must be in (0, 1]")

        self.reserve_floor = _q2_down(reserve_floor)
        self.initial_working_capital = _q2_down(working_capital)
        self.working_capital = _q2_down(working_capital)
        self.working_peak = _q2_down(working_capital)

        self.base_risk_fraction = base_risk_fraction
        self.max_risk_fraction = max_risk_fraction
        self.max_working_drawdown = max_working_drawdown
        self.min_brake_factor = min_brake_factor
        self.house_money_risk_share = house_money_risk_share
        self.min_closed_trades_for_step_up = min_closed_trades_for_step_up
        self.min_profit_factor_for_step_up = min_profit_factor_for_step_up
        self.max_consecutive_losses_before_cooldown = max_consecutive_losses_before_cooldown
        self.streak_cooldown_factor = streak_cooldown_factor

        self.closed_realized_pnl = _q2_down(ZERO)
        self.floating_unrealized_pnl = _q2_down(ZERO)
        self.closed_trade_count = 0
        self.closed_gross_wins = _q2_down(ZERO)
        self.closed_gross_losses = _q2_down(ZERO)
        self.consecutive_losses = 0
        self.consecutive_wins = 0

    def update_floating_pnl(self, unrealized_pnl: Decimal) -> None:
        """Record live floating PnL using conservative floor rounding. Positive floating PnL NEVER steps up risk."""
        _require_decimal("unrealized_pnl", unrealized_pnl)
        self.floating_unrealized_pnl = _q2_floor(unrealized_pnl)

    def record_closed_trade(self, realized_pnl: Decimal) -> RiskBudgetSnapshot:
        """Apply closed realized PnL strictly to working capital using conservative ROUND_FLOOR.

        Validates that any isolated-margin loss is strictly bounded by remaining
        working capital so an uncovered shortfall can never silently hide behind
        clamping or erode the protected reserve floor.
        """
        _require_decimal("realized_pnl", realized_pnl)
        pnl = _q2_floor(realized_pnl)
        next_working = _q2_floor(self.working_capital + pnl)
        if next_working < ZERO:
            raise ValueError(
                f"Realized loss {pnl} exceeds remaining working capital {self.working_capital}, "
                f"isolated margin floor breached before reserve bucket"
            )

        self.closed_trade_count += 1
        self.closed_realized_pnl = _q2_floor(self.closed_realized_pnl + pnl)
        self.working_capital = next_working
        if self.working_capital > self.working_peak:
            self.working_peak = self.working_capital

        if pnl > ZERO:
            self.closed_gross_wins = _q2_down(self.closed_gross_wins + pnl)
            self.consecutive_wins += 1
            self.consecutive_losses = 0
        elif pnl < ZERO:
            self.closed_gross_losses = _q2_up(self.closed_gross_losses + abs(pnl))
            self.consecutive_losses += 1
            self.consecutive_wins = 0

        # Clear floating PnL when the trade closes unless caller updates it for remaining open trades.
        self.floating_unrealized_pnl = _q2_down(ZERO)
        return self.snapshot()

    def _realized_profit_factor(self) -> Decimal:
        if self.closed_gross_losses > ZERO:
            return _q4_down(self.closed_gross_wins / self.closed_gross_losses)
        if self.closed_gross_wins > ZERO:
            return Decimal("9.9900")
        return ZERO

    def compute_drawdown_brake(self) -> tuple[Decimal, Decimal]:
        """Return ``(working_drawdown_ratio, drawdown_brake_factor)`` using ROUND_DOWN.

        Asymmetric safety rule: positive floating PnL is ignored so open paper
        profits never hide drawdown, while negative floating PnL is included so
        open drawdowns still slow down new risk.
        """
        if self.working_peak <= ZERO or self.working_capital <= ZERO:
            return Decimal("1.0000"), ZERO

        # Ignore positive floating profit; conservatively include floating loss.
        effective_working = self.working_capital
        if self.floating_unrealized_pnl < ZERO:
            effective_working = max(ZERO, self.working_capital + self.floating_unrealized_pnl)

        loss_from_peak = max(ZERO, self.working_peak - effective_working)
        dd_ratio = _q4_down(loss_from_peak / self.working_peak)
        if loss_from_peak >= self.working_peak * self.max_working_drawdown:
            return dd_ratio, ZERO

        if loss_from_peak == ZERO:
            return ZERO, Decimal("1.0000")

        progress = dd_ratio / self.max_working_drawdown
        reduction = progress * (Decimal("1") - self.min_brake_factor)
        brake = _q4_down(max(self.min_brake_factor, Decimal("1") - reduction))
        return dd_ratio, brake

    def snapshot(self) -> RiskBudgetSnapshot:
        """Compute exact risk budget snapshot without ever touching reserve_floor."""
        dd_ratio, brake = self.compute_drawdown_brake()
        dd_pct = _q2(dd_ratio * Decimal("100"))
        pf = self._realized_profit_factor()

        streak_factor = (
            self.streak_cooldown_factor
            if self.consecutive_losses >= self.max_consecutive_losses_before_cooldown
            else Decimal("1.0000")
        )

        trading_halted = brake <= ZERO or self.working_capital <= ZERO

        # Base risk comes strictly from working_capital, never reserve_floor.
        base_budget = _q2_down(
            self.working_capital * self.base_risk_fraction * brake * streak_factor
        )

        # House-money step-up requires closed profit + sample guard + no drawdown + no active loss streak.
        step_up_block_reason: str | None = None
        if trading_halted:
            step_up_block_reason = "working_drawdown_halt"
        elif self.closed_trade_count < self.min_closed_trades_for_step_up:
            step_up_block_reason = (
                f"insufficient_closed_sample ({self.closed_trade_count}/{self.min_closed_trades_for_step_up})"
            )
        elif self.closed_realized_pnl <= ZERO:
            step_up_block_reason = "no_closed_realized_profit"
        elif self.consecutive_losses > 0:
            step_up_block_reason = f"active_losing_streak ({self.consecutive_losses})"
        elif dd_ratio > ZERO:
            step_up_block_reason = f"in_working_drawdown ({dd_pct}%)"
        elif pf < self.min_profit_factor_for_step_up:
            step_up_block_reason = (
                f"profit_factor_below_floor ({pf} < {self.min_profit_factor_for_step_up})"
            )

        step_up_unlocked = step_up_block_reason is None
        max_budget_cap = _q2_down(self.working_capital * self.max_risk_fraction)

        if step_up_unlocked:
            raw_bonus = _q2_down(self.closed_realized_pnl * self.house_money_risk_share)
            max_allowed_bonus = max(_q2_down(ZERO), max_budget_cap - base_budget)
            house_money_bonus = _q2_down(min(raw_bonus, max_allowed_bonus))
        else:
            house_money_bonus = _q2_down(ZERO)

        effective_budget = (
            _q2_down(ZERO)
            if trading_halted
            else min(max_budget_cap, _q2_down(base_budget + house_money_bonus))
        )
        total_equity = _q2_down(self.reserve_floor + self.working_capital)

        return RiskBudgetSnapshot(
            reserve_protected_usd=self.reserve_floor,
            working_capital_usd=self.working_capital,
            total_equity_usd=total_equity,
            working_peak_usd=self.working_peak,
            working_drawdown_pct=dd_pct,
            drawdown_brake_factor=brake,
            streak_cooldown_factor=streak_factor,
            closed_realized_pnl_usd=self.closed_realized_pnl,
            floating_unrealized_pnl_usd=self.floating_unrealized_pnl,
            closed_trade_count=self.closed_trade_count,
            realized_profit_factor=pf,
            consecutive_losses=self.consecutive_losses,
            step_up_unlocked=step_up_unlocked,
            step_up_block_reason=step_up_block_reason,
            base_risk_budget_usd=base_budget,
            house_money_bonus_usd=house_money_bonus,
            effective_risk_budget_usd=effective_budget,
            trading_halted=trading_halted,
        )

    def build_trade_ticket(
        self,
        *,
        symbol: str,
        side: Side,
        entry: Decimal,
        stop_loss: Decimal,
        take_profit_1: Decimal,
        take_profit_2: Decimal,
        playbook: str,
        qty_step: Decimal = Decimal("0.001"),
        tick_size: Decimal = Decimal("0.01"),
        maker_fee_bps: Decimal = Decimal("2.0"),
        taker_fee_bps: Decimal = Decimal("5.0"),
        stop_slippage_bps: Decimal = Decimal("8.0"),
        funding_rate_8h_bps: Decimal = Decimal("1.5"),
        expected_funding_periods: int = 3,
        max_leverage: int = 5,
        maintenance_margin_rate: Decimal = Decimal("0.0050"),
        ticket_id: str | None = None,
    ) -> ExchangeTradeTicket:
        """Compute an isolated-margin synthetic exchange trade ticket using ROUND_DOWN math."""
        _require_decimal("entry", entry)
        _require_decimal("stop_loss", stop_loss)
        _require_decimal("take_profit_1", take_profit_1)
        _require_decimal("take_profit_2", take_profit_2)
        _require_decimal("qty_step", qty_step)
        _require_decimal("tick_size", tick_size)
        _require_decimal("maker_fee_bps", maker_fee_bps)
        _require_decimal("taker_fee_bps", taker_fee_bps)
        _require_decimal("stop_slippage_bps", stop_slippage_bps)
        _require_decimal("funding_rate_8h_bps", funding_rate_8h_bps)
        _require_decimal("maintenance_margin_rate", maintenance_margin_rate)
        _require_int("expected_funding_periods", expected_funding_periods)
        _require_int("max_leverage", max_leverage)

        if not symbol.strip():
            raise ValueError("symbol must be non-empty")
        if entry <= ZERO or stop_loss <= ZERO or take_profit_1 <= ZERO or take_profit_2 <= ZERO:
            raise ValueError("all prices must be strictly positive")
        if qty_step <= ZERO or tick_size <= ZERO:
            raise ValueError("qty_step and tick_size must be > 0")
        if max_leverage < 1 or max_leverage > 20:
            raise ValueError("max_leverage must be an integer in [1, 20]")
        if expected_funding_periods < 0:
            raise ValueError("expected_funding_periods cannot be negative")

        if side == "LONG":
            if not (stop_loss < entry < take_profit_1 < take_profit_2):
                raise ValueError("LONG requires stop_loss < entry < take_profit_1 < take_profit_2")
        elif side == "SHORT":
            if not (stop_loss > entry > take_profit_1 > take_profit_2):
                raise ValueError("SHORT requires stop_loss > entry > take_profit_1 > take_profit_2")
        else:
            raise ValueError(f"Unsupported side: {side!r}")

        snap = self.snapshot()
        if snap.trading_halted or snap.effective_risk_budget_usd <= ZERO:
            raise ValueError("Trading is halted by working-capital drawdown brake, cannot size ticket")

        maker_rate = maker_fee_bps / BPS_DIVISOR
        taker_rate = taker_fee_bps / BPS_DIVISOR
        stop_slip_rate = stop_slippage_bps / BPS_DIVISOR
        funding_rate_total = (funding_rate_8h_bps / BPS_DIVISOR) * Decimal(expected_funding_periods)

        if side == "LONG":
            eff_stop = stop_loss * (Decimal("1") - stop_slip_rate)
            price_risk_per_unit = entry - eff_stop
        else:
            eff_stop = stop_loss * (Decimal("1") + stop_slip_rate)
            price_risk_per_unit = eff_stop - entry

        entry_fee_per_unit = entry * maker_rate
        stop_fee_per_unit = eff_stop * taker_rate
        funding_per_unit = entry * abs(funding_rate_total)
        worst_unit_loss = (
            price_risk_per_unit + entry_fee_per_unit + stop_fee_per_unit + funding_per_unit
        )
        if worst_unit_loss <= ZERO:
            raise ValueError("Computed worst_unit_loss must be positive")

        # Choose safe integer leverage so liquidation price sits strictly past stop-loss
        # with at least 1.6x stop distance safety buffer.
        stop_dist_pct = abs(entry - stop_loss) / entry
        min_safe_liq_dist = stop_dist_pct * Decimal("1.60") + maintenance_margin_rate + Decimal("0.015")
        safe_lev = 1
        for cand_lev in range(max_leverage, 0, -1):
            liq_dist = (Decimal("1") / Decimal(cand_lev)) - maintenance_margin_rate
            if liq_dist >= min_safe_liq_dist:
                safe_lev = cand_lev
                break

        # Cap notional strictly by working_capital * safe_lev (never touching reserve_floor).
        max_notional = self.working_capital * Decimal(safe_lev) * Decimal("0.92")
        raw_risk_units = snap.effective_risk_budget_usd / worst_unit_loss
        raw_margin_units = max_notional / entry
        units = floor_to_step(min(raw_risk_units, raw_margin_units), qty_step)

        # Guarantee hard invariant: max_loss_usd <= effective_risk_budget_usd.
        while units > ZERO:
            est_loss = _q2_up(units * worst_unit_loss)
            est_notional = _q2(units * entry)
            est_margin = _q2_up(est_notional / Decimal(safe_lev))
            if est_loss <= snap.effective_risk_budget_usd and est_margin <= self.working_capital:
                break
            units = (units - qty_step).quantize(qty_step, rounding=ROUND_DOWN)

        if units <= ZERO:
            raise ValueError("Position rounded down to zero units under strict risk and margin caps")

        notional = _q2_down(units * entry)
        isolated_margin = _q2_up(notional / Decimal(safe_lev))
        if isolated_margin > self.working_capital:
            raise ValueError("Isolated margin exceeded working capital")

        est_maker_fee = _q2_up(units * entry * maker_rate)
        est_taker_fee = _q2_up(units * eff_stop * taker_rate)
        est_total_fees = _q2_up(est_maker_fee + est_taker_fee)
        funding_impact = _q2_up(units * funding_per_unit)
        max_loss = _q2_up(units * worst_unit_loss)
        if max_loss > snap.effective_risk_budget_usd:
            max_loss = snap.effective_risk_budget_usd

        liq_move = (Decimal("1") / Decimal(safe_lev)) - maintenance_margin_rate
        if side == "LONG":
            est_liq = floor_to_step(entry * (Decimal("1") - liq_move), tick_size)
        else:
            est_liq = _ceil_to_step(entry * (Decimal("1") + liq_move), tick_size)

        resolved_id = ticket_id or _deterministic_order_id(
            "tkt", f"{symbol}|{side}|{entry}|{stop_loss}|{playbook}|{units}"
        )

        # Split entry across two passive limit tranches (60% / 40%) and exits across TP1/TP2 (50% / 50%).
        tranche1_qty = floor_to_step(units * Decimal("0.60"), qty_step)
        tranche2_qty = (units - tranche1_qty).quantize(qty_step, rounding=ROUND_DOWN)
        tp1_qty = floor_to_step(units * Decimal("0.50"), qty_step)
        tp2_qty = (units - tp1_qty).quantize(qty_step, rounding=ROUND_DOWN)

        entry_side = "BUY" if side == "LONG" else "SELL"
        exit_side = "SELL" if side == "LONG" else "BUY"
        tranche2_offset = abs(entry - stop_loss) * Decimal("0.22")
        tranche2_px = (
            floor_to_step(entry - tranche2_offset, tick_size)
            if side == "LONG"
            else _ceil_to_step(entry + tranche2_offset, tick_size)
        )

        active_orders: list[dict[str, Any]] = []
        if tranche1_qty > ZERO:
            active_orders.append(
                {
                    "client_order_id": _deterministic_order_id("rl", f"{resolved_id}|entry_1"),
                    "label": "Entry Limit Tranche 1 (60%)",
                    "order_type": "LIMIT",
                    "side": entry_side,
                    "price": str(entry),
                    "quantity": str(tranche1_qty),
                    "reduce_only": False,
                    "time_in_force": "GTX",
                    "status": "OPEN",
                }
            )
        if tranche2_qty > ZERO:
            active_orders.append(
                {
                    "client_order_id": _deterministic_order_id("rl", f"{resolved_id}|entry_2"),
                    "label": "Entry Limit Tranche 2 (40%)",
                    "order_type": "LIMIT",
                    "side": entry_side,
                    "price": str(tranche2_px),
                    "quantity": str(tranche2_qty),
                    "reduce_only": False,
                    "time_in_force": "GTX",
                    "status": "OPEN",
                }
            )
        active_orders.append(
            {
                "client_order_id": _deterministic_order_id("rl", f"{resolved_id}|stop"),
                "label": "Exchange Stop-Loss (100% Protection)",
                "order_type": "STOP_MARKET",
                "side": exit_side,
                "price": str(stop_loss),
                "quantity": str(units),
                "reduce_only": True,
                "time_in_force": "GTC",
                "status": "ARMED",
            }
        )
        if tp1_qty > ZERO:
            active_orders.append(
                {
                    "client_order_id": _deterministic_order_id("rl", f"{resolved_id}|tp1"),
                    "label": "Take Profit 1 (50% Scale-Out)",
                    "order_type": "LIMIT",
                    "side": exit_side,
                    "price": str(take_profit_1),
                    "quantity": str(tp1_qty),
                    "reduce_only": True,
                    "time_in_force": "GTX",
                    "status": "OPEN",
                }
            )
        if tp2_qty > ZERO:
            active_orders.append(
                {
                    "client_order_id": _deterministic_order_id("rl", f"{resolved_id}|tp2"),
                    "label": "Take Profit 2 (50% Runner)",
                    "order_type": "LIMIT",
                    "side": exit_side,
                    "price": str(take_profit_2),
                    "quantity": str(tp2_qty),
                    "reduce_only": True,
                    "time_in_force": "GTX",
                    "status": "OPEN",
                }
            )

        return ExchangeTradeTicket(
            ticket_id=resolved_id,
            symbol=symbol,
            side=side,
            playbook=playbook,
            margin_mode="ISOLATED",
            leverage=safe_lev,
            isolated_margin=isolated_margin,
            notional=notional,
            quantity=units,
            entry=entry,
            stop_loss=stop_loss,
            take_profit_1=take_profit_1,
            take_profit_2=take_profit_2,
            estimated_liquidation_price=est_liq,
            estimated_maker_fee_usd=est_maker_fee,
            estimated_taker_fee_usd=est_taker_fee,
            estimated_total_fees_usd=est_total_fees,
            funding_impact_usd=funding_impact,
            active_limit_orders=tuple(active_orders),
            max_loss_usd=max_loss,
            risk_budget_usd=snap.effective_risk_budget_usd,
            reserve_protected_usd=snap.reserve_protected_usd,
            working_capital_usd=snap.working_capital_usd,
            drawdown_brake_factor=snap.drawdown_brake_factor,
            house_money_bonus_usd=snap.house_money_bonus_usd,
            step_up_unlocked=snap.step_up_unlocked,
        )


def simulate_two_bucket_trace() -> dict[str, Any]:
    """Run a deterministic 20-step trace showing reserve isolation, brake, and house-money lock."""
    engine = ProgressiveRiskEngine(
        reserve_floor=Decimal("15000.00"),
        working_capital=Decimal("10000.00"),
    )

    # Proof 1: Floating unrealized profit NEVER changes effective risk budget.
    snap_flat = engine.snapshot()
    engine.update_floating_pnl(Decimal("2400.00"))
    snap_floating = engine.snapshot()
    floating_rejected = (
        snap_flat.effective_risk_budget_usd == snap_floating.effective_risk_budget_usd
        and snap_floating.house_money_bonus_usd == ZERO
    )
    engine.update_floating_pnl(ZERO)

    # 20 deterministic closed synthetic trades:
    # - Trades 1-5: early wins still locked by min_closed_trades_for_step_up (12)
    # - Trades 6-10: losing streak triggers smooth drawdown brake + streak cooldown
    # - Trades 11-16: recovery climbs back to new working-capital peak
    # - Trades 17-20: closed realized profit + >=12 sample unlocks conservative house-money bonus
    sequence: list[tuple[Decimal, Decimal, str]] = [
        (Decimal("180.00"), Decimal("0.00"), "Early win, step-up locked by min sample"),
        (Decimal("140.00"), Decimal("420.00"), "Floating profit ignored for risk sizing"),
        (Decimal("-95.00"), Decimal("0.00"), "Normal stop loss inside working bucket"),
        (Decimal("210.00"), Decimal("0.00"), "Closed win, sample still 4/12"),
        (Decimal("165.00"), Decimal("0.00"), "Closed win, sample 5/12"),
        (Decimal("-105.00"), Decimal("0.00"), "Drawdown starts, smooth brake engages"),
        (Decimal("-110.00"), Decimal("0.00"), "Second consecutive loss, brake tightens"),
        (Decimal("-100.00"), Decimal("0.00"), "Third consecutive loss, streak cooldown active"),
        (Decimal("-85.00"), Decimal("0.00"), "Smaller risk budget absorbs fourth loss"),
        (Decimal("-75.00"), Decimal("0.00"), "Reserve bucket remains 100% untouched"),
        (Decimal("160.00"), Decimal("0.00"), "Recovery trade clears loss streak"),
        (Decimal("195.00"), Decimal("0.00"), "Sample hits 12/12, still under prior peak"),
        (Decimal("220.00"), Decimal("0.00"), "Approaching working-capital peak"),
        (Decimal("245.00"), Decimal("0.00"), "New working peak, house-money step-up unlocks"),
        (Decimal("210.00"), Decimal("0.00"), "Conservative closed-profit step-up active"),
        (Decimal("-115.00"), Decimal("0.00"), "Single loss immediately locks step-up back to zero"),
        (Decimal("235.00"), Decimal("0.00"), "Recovery restores new working-capital high"),
        (Decimal("260.00"), Decimal("0.00"), "House-money bonus active from closed profit only"),
        (Decimal("190.00"), Decimal("650.00"), "Extra floating gain still ignored on top of closed profit"),
        (Decimal("215.00"), Decimal("0.00"), "Final closed state with untouched reserve floor"),
    ]

    trace: list[dict[str, Any]] = []
    for step_idx, (realized, floating, note) in enumerate(sequence, start=1):
        snap = engine.record_closed_trade(realized)
        if floating != ZERO:
            engine.update_floating_pnl(floating)
            snap = engine.snapshot()
        trace.append(
            {
                "step": step_idx,
                "closed_trade_pnl_usd": str(realized),
                "floating_pnl_usd": str(floating),
                "reserve_protected_usd": str(snap.reserve_protected_usd),
                "working_capital_usd": str(snap.working_capital_usd),
                "total_equity_usd": str(snap.total_equity_usd),
                "working_drawdown_pct": str(snap.working_drawdown_pct),
                "drawdown_brake_factor": str(snap.drawdown_brake_factor),
                "house_money_bonus_usd": str(snap.house_money_bonus_usd),
                "effective_risk_budget_usd": str(snap.effective_risk_budget_usd),
                "step_up_unlocked": snap.step_up_unlocked,
                "note": note,
            }
        )
        if floating != ZERO:
            engine.update_floating_pnl(ZERO)

    final_snap = engine.snapshot()
    return {
        "synthetic": True,
        "initial_reserve_usd": "15000.00",
        "initial_working_capital_usd": "10000.00",
        "reserve_never_touched": all(
            row["reserve_protected_usd"] == "15000.00" for row in trace
        ),
        "floating_pnl_rejected_for_scaling": floating_rejected,
        "min_closed_trades_guard": engine.min_closed_trades_for_step_up,
        "final_snapshot": final_snap.to_dict(),
        "trace": trace,
    }


def build_showcase_trade_tickets() -> tuple[ExchangeTradeTicket, ...]:
    """Build 3 realistic synthetic exchange trade tickets across three risk regimes."""
    # Ticket 1: Fresh two-bucket engine, normal base sizing (BTCUSDT-PERP LONG, Wick Sweep)
    eng_normal = ProgressiveRiskEngine(
        reserve_floor=Decimal("15000.00"),
        working_capital=Decimal("10000.00"),
    )
    t1 = eng_normal.build_trade_ticket(
        ticket_id="SYN-BTC-LONG-01",
        symbol="BTCUSDT-PERP",
        side="LONG",
        entry=Decimal("64250.00"),
        stop_loss=Decimal("62640.00"),
        take_profit_1=Decimal("66665.00"),
        take_profit_2=Decimal("68400.00"),
        playbook="wick_sweep",
        qty_step=Decimal("0.001"),
        tick_size=Decimal("0.10"),
        max_leverage=5,
    )

    # Ticket 2: Working bucket in drawdown (~8.2% DD) with smooth brake active (ETHUSDT-PERP SHORT)
    eng_brake = ProgressiveRiskEngine(
        reserve_floor=Decimal("15000.00"),
        working_capital=Decimal("10000.00"),
    )
    for pnl in (Decimal("-280.00"), Decimal("-260.00"), Decimal("-280.00")):
        eng_brake.record_closed_trade(pnl)
    t2 = eng_brake.build_trade_ticket(
        ticket_id="SYN-ETH-SHORT-02",
        symbol="ETHUSDT-PERP",
        side="SHORT",
        entry=Decimal("3240.00"),
        stop_loss=Decimal("3338.00"),
        take_profit_1=Decimal("3095.00"),
        take_profit_2=Decimal("2980.00"),
        playbook="liquidation_cascade_fade",
        qty_step=Decimal("0.01"),
        tick_size=Decimal("0.10"),
        max_leverage=5,
    )

    # Ticket 3: Closed realized profit across 14 closed trades unlocks house-money step-up (SOLUSDT-PERP LONG)
    eng_house = ProgressiveRiskEngine(
        reserve_floor=Decimal("15000.00"),
        working_capital=Decimal("10000.00"),
    )
    closed_history = (
        Decimal("190.00"),
        Decimal("150.00"),
        Decimal("-90.00"),
        Decimal("210.00"),
        Decimal("175.00"),
        Decimal("-85.00"),
        Decimal("225.00"),
        Decimal("180.00"),
        Decimal("160.00"),
        Decimal("-95.00"),
        Decimal("240.00"),
        Decimal("195.00"),
        Decimal("215.00"),
        Decimal("230.00"),
    )
    for pnl in closed_history:
        eng_house.record_closed_trade(pnl)
    # Attach a large floating profit to prove it is ignored on top of closed profit.
    eng_house.update_floating_pnl(Decimal("1500.00"))
    t3 = eng_house.build_trade_ticket(
        ticket_id="SYN-SOL-LONG-03",
        symbol="SOLUSDT-PERP",
        side="LONG",
        entry=Decimal("148.50"),
        stop_loss=Decimal("142.80"),
        take_profit_1=Decimal("157.05"),
        take_profit_2=Decimal("163.50"),
        playbook="wick_sweep",
        qty_step=Decimal("0.1"),
        tick_size=Decimal("0.01"),
        max_leverage=5,
    )

    return (t1, t2, t3)
