"""Exact Decimal risk-first position sizing, transaction friction, and persistent kill-switch.

All money, price, risk, and cost inputs are required to be exact ``Decimal``
values. Floating-point inputs are rejected to prevent silent rounding drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

Side = Literal["LONG", "SHORT"]

BPS_DIVISOR = Decimal("10000")
CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")
ZERO = Decimal("0")


def _require_decimal(name: str, value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal, got {type(value).__name__}")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def floor_to_step(value: Decimal, step: Decimal) -> Decimal:
    """Floor a non-negative Decimal downward to an exact multiple of ``step``."""
    _require_decimal("value", value)
    _require_decimal("step", step)
    if step <= ZERO:
        raise ValueError(f"step must be positive, got {step}")
    if value <= ZERO:
        return ZERO.quantize(step, rounding=ROUND_DOWN)
    multiples = (value / step).to_integral_value(rounding=ROUND_DOWN)
    return (multiples * step).quantize(step, rounding=ROUND_DOWN)


@dataclass(frozen=True)
class ExecutionCostModel:
    """Explicit transaction friction model: commissions + bid-ask half-spread + slippage."""

    commission_bps: Decimal = Decimal("4.0")
    half_spread_bps: Decimal = Decimal("3.0")
    slippage_bps: Decimal = Decimal("5.0")
    stop_slippage_bps: Decimal = Decimal("8.0")

    def __post_init__(self) -> None:
        for field_name in (
            "commission_bps",
            "half_spread_bps",
            "slippage_bps",
            "stop_slippage_bps",
        ):
            val = _require_decimal(field_name, getattr(self, field_name))
            if val < ZERO:
                raise ValueError(f"{field_name} cannot be negative, got {val}")

    @classmethod
    def zero(cls) -> "ExecutionCostModel":
        return cls(
            commission_bps=ZERO,
            half_spread_bps=ZERO,
            slippage_bps=ZERO,
            stop_slippage_bps=ZERO,
        )

    @property
    def commission_rate(self) -> Decimal:
        return self.commission_bps / BPS_DIVISOR

    @property
    def half_spread_rate(self) -> Decimal:
        return self.half_spread_bps / BPS_DIVISOR

    @property
    def slippage_rate(self) -> Decimal:
        return self.slippage_bps / BPS_DIVISOR

    @property
    def stop_slippage_rate(self) -> Decimal:
        return self.stop_slippage_bps / BPS_DIVISOR

    def effective_fill_price(
        self,
        reference_price: Decimal,
        order_direction: Literal["BUY", "SELL"],
        is_stop_exit: bool = False,
    ) -> Decimal:
        """Compute adverse fill price after half-spread and slippage."""
        _require_decimal("reference_price", reference_price)
        if reference_price <= ZERO:
            raise ValueError(f"reference_price must be > 0, got {reference_price}")
        slip = self.stop_slippage_rate if is_stop_exit else self.slippage_rate
        adverse = self.half_spread_rate + slip
        if order_direction == "BUY":
            return reference_price * (Decimal("1") + adverse)
        if order_direction == "SELL":
            return reference_price * (Decimal("1") - adverse)
        raise ValueError(f"Unsupported order_direction: {order_direction!r}")

    def fill_breakdown(
        self,
        reference_price: Decimal,
        units: Decimal,
        order_direction: Literal["BUY", "SELL"],
        is_stop_exit: bool = False,
    ) -> dict[str, Decimal]:
        """Return effective fill price plus itemized commission, spread, and slippage costs."""
        _require_decimal("reference_price", reference_price)
        _require_decimal("units", units)
        if units < ZERO:
            raise ValueError(f"units must be >= 0, got {units}")
        slip_rate = self.stop_slippage_rate if is_stop_exit else self.slippage_rate
        eff_price = self.effective_fill_price(reference_price, order_direction, is_stop_exit=is_stop_exit)
        spread_cost = reference_price * self.half_spread_rate * units
        slippage_cost = reference_price * slip_rate * units
        commission_cost = eff_price * self.commission_rate * units
        total_cost = spread_cost + slippage_cost + commission_cost
        return {
            "effective_price": eff_price,
            "spread_cost": spread_cost,
            "slippage_cost": slippage_cost,
            "commission_cost": commission_cost,
            "total_cost": total_cost,
        }


@dataclass(frozen=True)
class PositionSizingResult:
    """Result of exact Decimal ROUND_DOWN risk-first position sizing."""

    side: Side
    units: Decimal
    risk_budget: Decimal
    unit_loss_at_stop: Decimal
    worst_case_loss_at_stop: Decimal
    effective_entry_price: Decimal
    effective_stop_price: Decimal
    notional_value: Decimal
    capped_by_notional: bool


def size_position_risk_first(
    *,
    equity: Decimal,
    risk_fraction: Decimal,
    entry_price: Decimal,
    stop_price: Decimal,
    side: Side,
    lot_step: Decimal = Decimal("0.01"),
    cost_model: ExecutionCostModel | None = None,
    max_notional_fraction: Decimal = Decimal("1.00"),
) -> PositionSizingResult:
    """Size a position strictly from max loss at stop using Decimal ROUND_DOWN.

    Guarantees two hard invariants whenever valid inputs are supplied:
    1. ``worst_case_loss_at_stop <= risk_budget`` (including entry & stop-exit
       commission, bid-ask half-spread, and stop slippage).
    2. ``units`` is an exact multiple of ``lot_step`` rounded strictly downward.
    """
    _require_decimal("equity", equity)
    _require_decimal("risk_fraction", risk_fraction)
    _require_decimal("entry_price", entry_price)
    _require_decimal("stop_price", stop_price)
    _require_decimal("lot_step", lot_step)
    _require_decimal("max_notional_fraction", max_notional_fraction)

    if equity <= ZERO:
        raise ValueError(f"equity must be > 0, got {equity}")
    if risk_fraction <= ZERO or risk_fraction > Decimal("0.10"):
        raise ValueError(f"risk_fraction must be in (0, 0.10], got {risk_fraction}")
    if entry_price <= ZERO or stop_price <= ZERO:
        raise ValueError("entry_price and stop_price must be > 0")
    if lot_step <= ZERO:
        raise ValueError("lot_step must be > 0")
    if max_notional_fraction <= ZERO:
        raise ValueError("max_notional_fraction must be > 0")

    if side == "LONG":
        if stop_price >= entry_price:
            raise ValueError(f"LONG stop_price ({stop_price}) must be strictly below entry_price ({entry_price})")
        entry_dir: Literal["BUY", "SELL"] = "BUY"
        exit_dir: Literal["BUY", "SELL"] = "SELL"
    elif side == "SHORT":
        if stop_price <= entry_price:
            raise ValueError(f"SHORT stop_price ({stop_price}) must be strictly above entry_price ({entry_price})")
        entry_dir = "SELL"
        exit_dir = "BUY"
    else:
        raise ValueError(f"Unsupported side: {side!r}")

    costs = cost_model if cost_model is not None else ExecutionCostModel.zero()
    risk_budget = (equity * risk_fraction).quantize(CENT, rounding=ROUND_DOWN)

    eff_entry = costs.effective_fill_price(entry_price, entry_dir, is_stop_exit=False)
    eff_stop = costs.effective_fill_price(stop_price, exit_dir, is_stop_exit=True)
    entry_fee_per_unit = eff_entry * costs.commission_rate
    exit_fee_per_unit = eff_stop * costs.commission_rate

    if side == "LONG":
        price_loss_per_unit = eff_entry - eff_stop
    else:
        price_loss_per_unit = eff_stop - eff_entry

    unit_loss_at_stop = price_loss_per_unit + entry_fee_per_unit + exit_fee_per_unit
    if unit_loss_at_stop <= ZERO:
        raise ValueError("Computed unit_loss_at_stop must be strictly positive")

    raw_risk_units = risk_budget / unit_loss_at_stop
    max_notional = equity * max_notional_fraction
    notional_cap_units = max_notional / eff_entry

    capped_by_notional = notional_cap_units < raw_risk_units
    raw_units = notional_cap_units if capped_by_notional else raw_risk_units
    units = floor_to_step(raw_units, lot_step)

    worst_case_loss = units * unit_loss_at_stop
    # Hard mathematical safety check: if any quantization edge ever exceeded budget, step down once.
    while units > ZERO and worst_case_loss > risk_budget:
        units = (units - lot_step).quantize(lot_step, rounding=ROUND_DOWN)
        worst_case_loss = units * unit_loss_at_stop

    notional_value = (units * eff_entry).quantize(CENT, rounding=ROUND_HALF_UP)

    return PositionSizingResult(
        side=side,
        units=units,
        risk_budget=risk_budget,
        unit_loss_at_stop=unit_loss_at_stop,
        worst_case_loss_at_stop=worst_case_loss,
        effective_entry_price=eff_entry,
        effective_stop_price=eff_stop,
        notional_value=notional_value,
        capped_by_notional=capped_by_notional,
    )


class KillSwitchIntegrityError(RuntimeError):
    """Raised when persistent kill-switch state is corrupted or tampered with."""


def _state_hash(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "state_sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class PersistentKillSwitch:
    """File-backed drawdown kill-switch that survives process restarts.

    Once tripped, new positions remain blocked across reloads and restarts
    until an explicit ``acknowledge_and_reset`` call records an operator audit
    entry. Any JSON corruption or SHA-256 mismatch fails closed.
    """

    def __init__(
        self,
        state_path: str | Path,
        max_drawdown_limit: Decimal,
        initial_equity: Decimal | None = None,
        persist_on_tick: bool = True,
    ) -> None:
        _require_decimal("max_drawdown_limit", max_drawdown_limit)
        if max_drawdown_limit <= ZERO or max_drawdown_limit >= Decimal("1"):
            raise ValueError(f"max_drawdown_limit must be in (0, 1), got {max_drawdown_limit}")

        self.state_path = Path(state_path)
        self.max_drawdown_limit = max_drawdown_limit
        self.persist_on_tick = persist_on_tick
        self.peak_equity: Decimal = ZERO
        self.current_equity: Decimal = ZERO
        self.drawdown_pct: Decimal = ZERO
        self.tripped: bool = False
        self.tripped_at_bar: int | None = None
        self.tripped_at_ts: str | None = None
        self.trip_reason: str | None = None
        self.reset_history: list[dict[str, Any]] = []

        if self.state_path.exists():
            self._load_and_verify()
        else:
            if initial_equity is None:
                raise ValueError("initial_equity is required when initializing a new kill-switch state")
            _require_decimal("initial_equity", initial_equity)
            if initial_equity <= ZERO:
                raise ValueError(f"initial_equity must be > 0, got {initial_equity}")
            self.peak_equity = initial_equity
            self.current_equity = initial_equity
            self._persist_atomic(sync=True)

    def _serialize(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "current_equity": str(self.current_equity),
            "drawdown_pct": str(self.drawdown_pct),
            "max_drawdown_limit": str(self.max_drawdown_limit),
            "peak_equity": str(self.peak_equity),
            "reset_history": self.reset_history,
            "synthetic": True,
            "trip_reason": self.trip_reason,
            "tripped": self.tripped,
            "tripped_at_bar": self.tripped_at_bar,
            "tripped_at_ts": self.tripped_at_ts,
        }
        payload["state_sha256"] = _state_hash(payload)
        return payload

    def _persist_atomic(self, *, sync: bool = False) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._serialize()
        encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        with open(tmp_path, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
        os.replace(tmp_path, self.state_path)

    def _load_and_verify(self) -> None:
        try:
            raw = self.state_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except Exception as exc:
            self.tripped = True
            raise KillSwitchIntegrityError(
                f"Kill-switch state file corrupted; failing closed: {self.state_path}"
            ) from exc

        if not isinstance(data, dict) or "state_sha256" not in data:
            self.tripped = True
            raise KillSwitchIntegrityError("Kill-switch state missing integrity hash; failing closed")

        expected = _state_hash(data)
        if data["state_sha256"] != expected:
            self.tripped = True
            raise KillSwitchIntegrityError(
                "Kill-switch state SHA-256 mismatch (tampered state); failing closed"
            )

        self.peak_equity = Decimal(str(data["peak_equity"]))
        self.current_equity = Decimal(str(data["current_equity"]))
        self.drawdown_pct = Decimal(str(data["drawdown_pct"]))
        self.max_drawdown_limit = Decimal(str(data["max_drawdown_limit"]))
        self.tripped = bool(data["tripped"])
        self.tripped_at_bar = data["tripped_at_bar"]
        self.tripped_at_ts = data["tripped_at_ts"]
        self.trip_reason = data["trip_reason"]
        self.reset_history = list(data.get("reset_history", []))

    def can_open_new_position(self) -> bool:
        return not self.tripped

    def update_equity(
        self,
        equity: Decimal,
        *,
        bar_index: int,
        ts: str,
    ) -> bool:
        """Update equity watermark and trip persistently if drawdown reaches limit.

        Returns True if the kill-switch is tripped after this update.
        """
        _require_decimal("equity", equity)
        self.current_equity = equity
        if not self.tripped and equity > self.peak_equity:
            self.peak_equity = equity

        breached = False
        if self.peak_equity > ZERO:
            loss_from_peak = max(ZERO, self.peak_equity - equity)
            raw_dd = loss_from_peak / self.peak_equity
            self.drawdown_pct = raw_dd.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
            # Exact cross-multiplication avoids division-rounding false trips at the boundary.
            breached = loss_from_peak >= (self.peak_equity * self.max_drawdown_limit)

        just_tripped = False
        if not self.tripped and breached:
            self.tripped = True
            just_tripped = True
            self.tripped_at_bar = bar_index
            self.tripped_at_ts = ts
            dd_pct_display = (self.drawdown_pct * Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
            lim_pct_display = (self.max_drawdown_limit * Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
            self.trip_reason = (
                f"Drawdown {dd_pct_display}% reached hard kill-switch limit {lim_pct_display}% "
                f"at bar {bar_index} ({ts})"
            )

        if just_tripped:
            self._persist_atomic(sync=True)
        elif self.persist_on_tick:
            self._persist_atomic(sync=False)
        return self.tripped

    def acknowledge_and_reset(
        self,
        *,
        operator: str,
        reason: str,
        new_equity: Decimal,
        ts: str,
    ) -> None:
        """Explicit operator acknowledgement required to re-arm after a kill-switch trip."""
        if not operator.strip():
            raise ValueError("operator identifier is required to reset kill-switch")
        if not reason.strip():
            raise ValueError("audit reason is required to reset kill-switch")
        _require_decimal("new_equity", new_equity)
        if new_equity <= ZERO:
            raise ValueError("new_equity must be > 0")

        self.reset_history.append(
            {
                "acknowledged_at_ts": ts,
                "operator": operator.strip(),
                "previous_trip_bar": self.tripped_at_bar,
                "previous_trip_reason": self.trip_reason,
                "reason": reason.strip(),
                "reset_equity": str(new_equity),
            }
        )
        self.tripped = False
        self.tripped_at_bar = None
        self.tripped_at_ts = None
        self.trip_reason = None
        self.peak_equity = new_equity
        self.current_equity = new_equity
        self.drawdown_pct = ZERO
        self._persist_atomic(sync=True)

    def snapshot(self) -> dict[str, Any]:
        return self._serialize()
