"""Universal exchange-agnostic VenueAdapter interface and synthetic derivatives reference venue.

All market streams, orders, and positions produced by ``SyntheticDerivativesVenue``
are 100% synthetic (``synthetic: True``) and deterministic by seed. Strategy and
safety code talk strictly to the abstract ``VenueAdapter`` interface so strategies
can port across exchanges without rewriting signal or risk logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import random
from typing import Any, Literal

from risklab.risk_engine import CENT, FOUR_DP, ZERO, _require_decimal

OrderSide = Literal["BUY", "SELL"]
PositionSide = Literal["LONG", "SHORT", "BOTH"]
OrderType = Literal["LIMIT", "MARKET", "STOP_MARKET"]
OrderStatus = Literal["OPEN", "FILLED", "CANCELLED", "REJECTED"]


def _q2(val: Decimal | float) -> Decimal:
    return Decimal(str(val)).quantize(CENT, rounding=ROUND_HALF_UP)


def _q4(val: Decimal | float) -> Decimal:
    return Decimal(str(val)).quantize(FOUR_DP, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class VenueCandle:
    seq: int
    ts: str
    symbol: str
    timeframe: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    synthetic: bool = True


@dataclass(frozen=True)
class LiquidationEvent:
    seq: int
    ts: str
    symbol: str
    side: Literal["LONG_LIQ", "SHORT_LIQ", "NONE"]
    notional_usd: Decimal
    price: Decimal
    cascade_intensity: Decimal
    synthetic: bool = True


@dataclass(frozen=True)
class CrossExchangeBasisTick:
    seq: int
    ts: str
    symbol: str
    venue_a: str
    venue_b: str
    venue_a_price: Decimal
    venue_b_price: Decimal
    basis_bps: Decimal
    clock_skew_ms: int
    synthetic: bool = True


@dataclass(frozen=True)
class FundingOIState:
    seq: int
    ts: str
    symbol: str
    funding_rate_8h_bps: Decimal
    open_interest_usd: Decimal
    oi_change_pct: Decimal
    crowding_zscore: Decimal
    synthetic: bool = True


@dataclass(frozen=True)
class PreEntryCheckResult:
    symbol: str
    passed: bool
    margin_mode: str
    position_mode: str
    required_margin_mode: str
    required_position_mode: str
    reasons: tuple[str, ...]
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "passed": self.passed,
            "margin_mode": self.margin_mode,
            "position_mode": self.position_mode,
            "required_margin_mode": self.required_margin_mode,
            "required_position_mode": self.required_position_mode,
            "reasons": list(self.reasons),
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    side: OrderSide
    position_side: PositionSide
    order_type: OrderType
    quantity: Decimal
    price: Decimal | None
    reduce_only: bool
    client_order_id: str


@dataclass(frozen=True)
class VenueOrder:
    order_id: str
    client_order_id: str
    symbol: str
    side: OrderSide
    position_side: PositionSide
    order_type: OrderType
    quantity: Decimal
    price: Decimal | None
    reduce_only: bool
    status: OrderStatus
    duplicate_suppressed: bool = False
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "side": self.side,
            "position_side": self.position_side,
            "order_type": self.order_type,
            "quantity": str(self.quantity),
            "price": str(self.price) if self.price is not None else None,
            "reduce_only": self.reduce_only,
            "status": self.status,
            "duplicate_suppressed": self.duplicate_suppressed,
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class VenuePosition:
    symbol: str
    position_side: PositionSide
    quantity: Decimal
    entry_price: Decimal
    margin_mode: str
    leverage: int
    synthetic: bool = True


@dataclass(frozen=True)
class StopReplacementResult:
    success: bool
    old_stop_order_id: str
    new_stop_order_id: str | None
    old_stop_cancelled: bool
    new_stop_confirmed_before_cancel: bool
    min_active_stops_during_swap: int
    error: str | None = None
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "old_stop_order_id": self.old_stop_order_id,
            "new_stop_order_id": self.new_stop_order_id,
            "old_stop_cancelled": self.old_stop_cancelled,
            "new_stop_confirmed_before_cancel": self.new_stop_confirmed_before_cancel,
            "min_active_stops_during_swap": self.min_active_stops_during_swap,
            "error": self.error,
            "synthetic": self.synthetic,
        }


class VenueAdapter(ABC):
    """Abstract exchange-agnostic venue adapter for derivatives data and safe execution."""

    @property
    @abstractmethod
    def venue_name(self) -> str:
        """Human-readable adapter name."""

    @staticmethod
    def make_idempotent_client_order_id(
        *,
        strategy_id: str,
        symbol: str,
        side: str,
        intent: str,
        event_seq: int,
    ) -> str:
        """Build a deterministic 24-char exchange-safe idempotent client order ID."""
        canonical = f"{strategy_id}|{symbol}|{side}|{intent}|{event_seq}"
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]
        return f"rl_{digest}"

    @abstractmethod
    def fetch_candles(
        self, symbol: str, timeframe: str = "15m", limit: int = 360
    ) -> tuple[VenueCandle, ...]:
        """Return recent OHLCV candles in chronological order."""

    @abstractmethod
    def fetch_liquidations(
        self, symbol: str, limit: int = 360
    ) -> tuple[LiquidationEvent, ...]:
        """Return synchronized forced-liquidation feed events."""

    @abstractmethod
    def fetch_cross_exchange_basis(
        self, symbol: str, limit: int = 360
    ) -> tuple[CrossExchangeBasisTick, ...]:
        """Return synchronized cross-exchange basis ticks with clock skew metadata."""

    @abstractmethod
    def fetch_funding_oi_state(
        self, symbol: str, limit: int = 360
    ) -> tuple[FundingOIState, ...]:
        """Return synchronized funding rate and open-interest state records."""

    @abstractmethod
    def verify_pre_entry_margin_mode(
        self,
        symbol: str,
        *,
        required_margin_mode: str = "ISOLATED",
        required_position_mode: str = "HEDGE",
    ) -> PreEntryCheckResult:
        """Verify isolated margin and hedge-mode state before opening any position."""

    @abstractmethod
    def place_order(self, request: OrderRequest) -> VenueOrder:
        """Submit an order idempotently using request.client_order_id."""

    @abstractmethod
    def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel an open order by venue order_id."""

    @abstractmethod
    def replace_stop_order_safe(
        self,
        *,
        symbol: str,
        position_side: PositionSide,
        old_stop_order_id: str,
        new_stop_price: Decimal,
        quantity: Decimal,
        client_order_id: str,
    ) -> StopReplacementResult:
        """Place and confirm the replacement stop BEFORE cancelling the old stop."""

    @abstractmethod
    def cleanup_orphan_orders(self, symbol: str) -> tuple[str, ...]:
        """Cancel any reduce-only orders whose underlying position is flat."""

    @abstractmethod
    def get_open_orders(self, symbol: str | None = None) -> tuple[VenueOrder, ...]:
        """Return all currently open orders."""

    @abstractmethod
    def get_position(
        self, symbol: str, position_side: PositionSide = "BOTH"
    ) -> VenuePosition | None:
        """Return open position for (symbol, position_side), or None if flat."""

    @abstractmethod
    def emergency_close_position(
        self, symbol: str, position_side: PositionSide, reason: str
    ) -> VenueOrder | None:
        """Immediately flatten an open position using a reduce-only market exit."""


class SyntheticDerivativesVenue(VenueAdapter):
    """Deterministic in-memory synthetic derivatives venue for offline testing and drills."""

    def __init__(
        self,
        *,
        seed: int = 20261214,
        total_steps: int = 360,
        symbol: str = "BTCUSDT-PERP",
        initial_price: Decimal = Decimal("64000.00"),
        margin_mode: str = "ISOLATED",
        position_mode: str = "HEDGE",
    ) -> None:
        self._venue_name = "synthetic_derivatives_venue"
        self.seed = seed
        self.total_steps = total_steps
        self.default_symbol = symbol
        self.margin_mode = margin_mode
        self.position_mode = position_mode

        self._orders: dict[str, VenueOrder] = {}
        self._client_id_to_order_id: dict[str, str] = {}
        self._positions: dict[tuple[str, str], VenuePosition] = {}
        self._order_seq = 0
        self.duplicate_orders_suppressed = 0
        self.fail_next_stop_placement = False

        (
            self._candles,
            self._liquidations,
            self._basis_ticks,
            self._funding_oi,
        ) = self._generate_streams(seed=seed, total_steps=total_steps, symbol=symbol, initial_price=initial_price)

    @property
    def venue_name(self) -> str:
        return self._venue_name

    def _generate_streams(
        self,
        *,
        seed: int,
        total_steps: int,
        symbol: str,
        initial_price: Decimal,
    ) -> tuple[
        tuple[VenueCandle, ...],
        tuple[LiquidationEvent, ...],
        tuple[CrossExchangeBasisTick, ...],
        tuple[FundingOIState, ...],
    ]:
        rng = random.Random(seed)
        start_dt = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

        # Schedule deterministic synthetic derivatives episodes:
        # 1. Liquidation cascades (mostly forced flush snapbacks, some honest continuations)
        # 2. Cross-exchange basis dislocations (thin 12-16 bps basis spreads that look good gross
        #    and collapse under 2x friction stress)
        # 3. Funding + OI crowding squeezes (crowded funding that keeps trending against faders)
        episodes: dict[int, tuple[str, int]] = {}
        cursor = 14
        pattern = (
            "liq_long_flush_rebound",
            "basis_dislocation_up",
            "funding_squeeze_up",
            "basis_dislocation_down",
            "liq_short_squeeze_rebound",
            "funding_reversion_up",
            "basis_dislocation_up",
            "liq_long_flush_continue",
            "funding_squeeze_down",
            "basis_dislocation_down",
            "liq_long_flush_rebound",
            "basis_dislocation_up",
            "funding_squeeze_up",
            "liq_short_squeeze_rebound",
            "basis_dislocation_down",
            "liq_short_squeeze_continue",
            "basis_dislocation_up",
        )
        p_idx = 0
        while cursor < total_steps - 10:
            kind = pattern[p_idx % len(pattern)]
            length = 7 if kind.startswith("liq_") else (5 if kind.startswith("basis_") else 8)
            episodes[cursor] = (kind, length)
            cursor += length + rng.randint(1, 2)
            p_idx += 1

        candles: list[VenueCandle] = []
        liqs: list[LiquidationEvent] = []
        basis_ticks: list[CrossExchangeBasisTick] = []
        funding_states: list[FundingOIState] = []

        prev_close = float(initial_price)
        oi_usd = 1_250_000_000.0
        funding_bps = 1.0

        active_kind: str | None = None
        active_start = 0
        active_len = 0

        for seq in range(total_steps):
            ts = (start_dt + timedelta(minutes=15 * seq)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if seq in episodes:
                active_kind, active_len = episodes[seq]
                active_start = seq
            offset = seq - active_start if active_kind is not None else -1
            if active_kind is not None and offset >= active_len:
                active_kind = None
                offset = -1

            open_px = prev_close * (1.0 + rng.gauss(0.0, 0.0005))
            close_px = open_px
            vol = 420.0 + rng.uniform(0.0, 120.0)
            liq_side: Literal["LONG_LIQ", "SHORT_LIQ", "NONE"] = "NONE"
            liq_notional = rng.uniform(80_000.0, 420_000.0)
            cascade_intensity = rng.uniform(0.15, 0.65)
            basis_bps = rng.gauss(0.0, 2.2)
            oi_chg_pct = rng.gauss(0.0, 0.35)
            funding_bps = max(-8.0, min(12.0, 0.70 * funding_bps + rng.gauss(0.3, 0.6)))
            crowding_z = rng.gauss(0.0, 0.55)

            if active_kind in ("liq_long_flush_rebound", "liq_long_flush_continue"):
                rebounds = active_kind.endswith("_rebound")
                if offset == 0:
                    close_px = prev_close * (1.0 - rng.uniform(0.011, 0.015))
                    vol = 1850.0 + rng.uniform(100.0, 350.0)
                    liq_side = "LONG_LIQ"
                    liq_notional = rng.uniform(9_500_000.0, 16_500_000.0)
                    cascade_intensity = rng.uniform(2.65, 3.60)
                    oi_chg_pct = -rng.uniform(2.8, 4.5)
                    funding_bps = -rng.uniform(1.8, 3.5)
                    crowding_z = -rng.uniform(1.7, 2.4)
                else:
                    drift = 0.0040 if rebounds and offset <= 4 else (-0.0042 if not rebounds and offset <= 3 else 0.0006)
                    close_px = prev_close * (1.0 + drift + rng.gauss(0.0, 0.0015))
                    vol = 680.0 + rng.uniform(0.0, 140.0)
                    funding_bps = 0.5 + rng.gauss(0.0, 0.4)
                    crowding_z = rng.gauss(0.0, 0.4)

            elif active_kind in ("liq_short_squeeze_rebound", "liq_short_squeeze_continue"):
                rebounds = active_kind.endswith("_rebound")
                if offset == 0:
                    close_px = prev_close * (1.0 + rng.uniform(0.011, 0.015))
                    vol = 1850.0 + rng.uniform(100.0, 350.0)
                    liq_side = "SHORT_LIQ"
                    liq_notional = rng.uniform(9_500_000.0, 16_500_000.0)
                    cascade_intensity = rng.uniform(2.65, 3.60)
                    oi_chg_pct = -rng.uniform(2.8, 4.5)
                    funding_bps = rng.uniform(2.5, 4.5)
                    crowding_z = rng.uniform(1.7, 2.4)
                else:
                    drift = -0.0040 if rebounds and offset <= 4 else (0.0042 if not rebounds and offset <= 3 else -0.0006)
                    close_px = prev_close * (1.0 + drift + rng.gauss(0.0, 0.0015))
                    vol = 680.0 + rng.uniform(0.0, 140.0)
                    funding_bps = 0.5 + rng.gauss(0.0, 0.4)
                    crowding_z = rng.gauss(0.0, 0.4)

            elif active_kind == "basis_dislocation_up":
                # Venue A temporarily trades 13-16 bps above Venue B, then converges by ~13 bps.
                # Thin edge: positive gross, tiny at 1x friction, negative at 2x friction!
                if offset == 0:
                    close_px = prev_close * (1.0 + 0.0015 + rng.gauss(0.0, 0.0005))
                    basis_bps = rng.uniform(13.5, 16.5)
                elif offset == 1:
                    close_px = prev_close * (1.0 - 0.0013 + rng.gauss(0.0, 0.0005))
                    basis_bps = rng.uniform(1.0, 3.0)
                else:
                    close_px = prev_close * (1.0 + rng.gauss(0.0, 0.0018))
                    basis_bps = rng.gauss(0.0, 2.0)

            elif active_kind == "basis_dislocation_down":
                if offset == 0:
                    close_px = prev_close * (1.0 - 0.0015 + rng.gauss(0.0, 0.0005))
                    basis_bps = -rng.uniform(13.5, 16.5)
                elif offset == 1:
                    close_px = prev_close * (1.0 + 0.0013 + rng.gauss(0.0, 0.0005))
                    basis_bps = -rng.uniform(1.0, 3.0)
                else:
                    close_px = prev_close * (1.0 + rng.gauss(0.0, 0.0018))
                    basis_bps = rng.gauss(0.0, 2.0)

            elif active_kind == "funding_squeeze_up":
                # Crowded positive funding + rising OI continues squeezing higher against naive shorts.
                funding_bps = rng.uniform(7.2, 10.5)
                oi_chg_pct = rng.uniform(3.2, 5.8) if offset <= 2 else rng.uniform(0.5, 2.0)
                crowding_z = rng.uniform(2.05, 2.75)
                drift = 0.0022 if offset <= 4 else -0.0010
                close_px = prev_close * (1.0 + drift + rng.gauss(0.0, 0.0022))

            elif active_kind == "funding_reversion_up":
                # Occasional genuine crowded funding fade win so win rate stays realistic.
                funding_bps = rng.uniform(7.0, 9.5)
                oi_chg_pct = rng.uniform(2.8, 4.6) if offset <= 2 else rng.uniform(0.2, 1.5)
                crowding_z = rng.uniform(2.00, 2.55)
                drift = -0.0018 if offset <= 4 else 0.0004
                close_px = prev_close * (1.0 + drift + rng.gauss(0.0, 0.0018))

            elif active_kind == "funding_squeeze_down":
                funding_bps = -rng.uniform(7.2, 10.5)
                oi_chg_pct = rng.uniform(3.2, 5.8) if offset <= 2 else rng.uniform(0.5, 2.0)
                crowding_z = -rng.uniform(2.05, 2.75)
                drift = -0.0022 if offset <= 4 else 0.0010
                close_px = prev_close * (1.0 + drift + rng.gauss(0.0, 0.0022))

            else:
                reversion = (float(initial_price) - prev_close) / float(initial_price) * 0.015
                close_px = max(10000.0, prev_close * (1.0 + reversion + rng.gauss(0.0, 0.0026)))

            high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0014, 0.0005)))
            low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0014, 0.0005)))

            o_dec = _q2(open_px)
            c_dec = _q2(close_px)
            h_dec = max(o_dec, c_dec, _q2(high_px))
            l_dec = min(o_dec, c_dec, _q2(low_px))

            venue_a_px = c_dec
            venue_b_px = _q2(float(c_dec) / (1.0 + basis_bps / 10000.0))
            oi_usd = max(500_000_000.0, oi_usd * (1.0 + oi_chg_pct / 100.0))
            skew_ms = rng.randint(-85, 85)

            candles.append(
                VenueCandle(
                    seq=seq,
                    ts=ts,
                    symbol=symbol,
                    timeframe="15m",
                    open=o_dec,
                    high=h_dec,
                    low=l_dec,
                    close=c_dec,
                    volume=_q2(vol),
                )
            )
            liqs.append(
                LiquidationEvent(
                    seq=seq,
                    ts=ts,
                    symbol=symbol,
                    side=liq_side,
                    notional_usd=_q2(liq_notional),
                    price=c_dec,
                    cascade_intensity=_q4(cascade_intensity),
                )
            )
            basis_ticks.append(
                CrossExchangeBasisTick(
                    seq=seq,
                    ts=ts,
                    symbol=symbol,
                    venue_a="SYN_VENUE_A",
                    venue_b="SYN_VENUE_B",
                    venue_a_price=venue_a_px,
                    venue_b_price=venue_b_px,
                    basis_bps=_q4(basis_bps),
                    clock_skew_ms=skew_ms,
                )
            )
            funding_states.append(
                FundingOIState(
                    seq=seq,
                    ts=ts,
                    symbol=symbol,
                    funding_rate_8h_bps=_q4(funding_bps),
                    open_interest_usd=_q2(oi_usd),
                    oi_change_pct=_q4(oi_chg_pct),
                    crowding_zscore=_q4(crowding_z),
                )
            )
            prev_close = float(c_dec)

        return tuple(candles), tuple(liqs), tuple(basis_ticks), tuple(funding_states)

    def fetch_candles(
        self, symbol: str, timeframe: str = "15m", limit: int = 360
    ) -> tuple[VenueCandle, ...]:
        return self._candles[-limit:]

    def fetch_liquidations(
        self, symbol: str, limit: int = 360
    ) -> tuple[LiquidationEvent, ...]:
        return self._liquidations[-limit:]

    def fetch_cross_exchange_basis(
        self, symbol: str, limit: int = 360
    ) -> tuple[CrossExchangeBasisTick, ...]:
        return self._basis_ticks[-limit:]

    def fetch_funding_oi_state(
        self, symbol: str, limit: int = 360
    ) -> tuple[FundingOIState, ...]:
        return self._funding_oi[-limit:]

    def verify_pre_entry_margin_mode(
        self,
        symbol: str,
        *,
        required_margin_mode: str = "ISOLATED",
        required_position_mode: str = "HEDGE",
    ) -> PreEntryCheckResult:
        reasons: list[str] = []
        if self.margin_mode != required_margin_mode:
            reasons.append(
                f"Margin mode mismatch for {symbol}: got {self.margin_mode}, require {required_margin_mode}"
            )
        if self.position_mode != required_position_mode:
            reasons.append(
                f"Position mode mismatch for {symbol}: got {self.position_mode}, require {required_position_mode}"
            )
        return PreEntryCheckResult(
            symbol=symbol,
            passed=len(reasons) == 0,
            margin_mode=self.margin_mode,
            position_mode=self.position_mode,
            required_margin_mode=required_margin_mode,
            required_position_mode=required_position_mode,
            reasons=tuple(reasons),
        )

    def open_synthetic_position(
        self,
        *,
        symbol: str,
        position_side: PositionSide,
        quantity: Decimal,
        entry_price: Decimal,
        leverage: int = 5,
    ) -> VenuePosition:
        """Helper to seed a synthetic open position after pre-entry margin check."""
        _require_decimal("quantity", quantity)
        _require_decimal("entry_price", entry_price)
        if quantity <= ZERO or entry_price <= ZERO:
            raise ValueError("quantity and entry_price must be positive")
        check = self.verify_pre_entry_margin_mode(symbol)
        if not check.passed:
            raise RuntimeError(", ".join(check.reasons))
        pos = VenuePosition(
            symbol=symbol,
            position_side=position_side,
            quantity=quantity,
            entry_price=entry_price,
            margin_mode=self.margin_mode,
            leverage=leverage,
        )
        self._positions[(symbol, position_side)] = pos
        return pos

    def simulate_manual_position_reduction(
        self,
        *,
        symbol: str,
        position_side: PositionSide,
        new_quantity: Decimal,
    ) -> VenuePosition | None:
        """Simulate an operator manually reducing or closing a position on the exchange UI."""
        _require_decimal("new_quantity", new_quantity)
        key = (symbol, position_side)
        if key not in self._positions:
            return None
        if new_quantity <= ZERO:
            del self._positions[key]
            return None
        old = self._positions[key]
        updated = VenuePosition(
            symbol=old.symbol,
            position_side=old.position_side,
            quantity=new_quantity,
            entry_price=old.entry_price,
            margin_mode=old.margin_mode,
            leverage=old.leverage,
        )
        self._positions[key] = updated
        return updated

    def place_order(self, request: OrderRequest) -> VenueOrder:
        _require_decimal("quantity", request.quantity)
        if request.price is not None:
            _require_decimal("price", request.price)
        if request.quantity <= ZERO:
            raise ValueError("order quantity must be > 0")
        if not request.client_order_id.strip():
            raise ValueError("client_order_id is required for idempotent order submission")

        # Idempotency guard: return existing order without duplicating exchange exposure.
        if request.client_order_id in self._client_id_to_order_id:
            existing_id = self._client_id_to_order_id[request.client_order_id]
            existing = self._orders[existing_id]
            self.duplicate_orders_suppressed += 1
            return VenueOrder(
                order_id=existing.order_id,
                client_order_id=existing.client_order_id,
                symbol=existing.symbol,
                side=existing.side,
                position_side=existing.position_side,
                order_type=existing.order_type,
                quantity=existing.quantity,
                price=existing.price,
                reduce_only=existing.reduce_only,
                status=existing.status,
                duplicate_suppressed=True,
            )

        self._order_seq += 1
        order_id = f"SYNORD-{self._order_seq:06d}"
        status: OrderStatus = "FILLED" if request.order_type == "MARKET" else "OPEN"
        order = VenueOrder(
            order_id=order_id,
            client_order_id=request.client_order_id,
            symbol=request.symbol,
            side=request.side,
            position_side=request.position_side,
            order_type=request.order_type,
            quantity=request.quantity,
            price=request.price,
            reduce_only=request.reduce_only,
            status=status,
            duplicate_suppressed=False,
        )
        self._orders[order_id] = order
        self._client_id_to_order_id[request.client_order_id] = order_id
        return order

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        existing = self._orders.get(order_id)
        if existing is None or existing.symbol != symbol or existing.status != "OPEN":
            return False
        self._orders[order_id] = VenueOrder(
            order_id=existing.order_id,
            client_order_id=existing.client_order_id,
            symbol=existing.symbol,
            side=existing.side,
            position_side=existing.position_side,
            order_type=existing.order_type,
            quantity=existing.quantity,
            price=existing.price,
            reduce_only=existing.reduce_only,
            status="CANCELLED",
            duplicate_suppressed=existing.duplicate_suppressed,
        )
        return True

    def _active_stop_count(self, symbol: str, position_side: PositionSide) -> int:
        return sum(
            1
            for o in self._orders.values()
            if o.symbol == symbol
            and o.position_side == position_side
            and o.order_type == "STOP_MARKET"
            and o.reduce_only
            and o.status == "OPEN"
        )

    def replace_stop_order_safe(
        self,
        *,
        symbol: str,
        position_side: PositionSide,
        old_stop_order_id: str,
        new_stop_price: Decimal,
        quantity: Decimal,
        client_order_id: str,
    ) -> StopReplacementResult:
        """Stop-before-cancel replacement guaranteeing zero unprotected stop window."""
        _require_decimal("new_stop_price", new_stop_price)
        _require_decimal("quantity", quantity)

        old_order = self._orders.get(old_stop_order_id)
        if old_order is None or old_order.status != "OPEN":
            return StopReplacementResult(
                success=False,
                old_stop_order_id=old_stop_order_id,
                new_stop_order_id=None,
                old_stop_cancelled=False,
                new_stop_confirmed_before_cancel=False,
                min_active_stops_during_swap=self._active_stop_count(symbol, position_side),
                error="Old stop order missing or not OPEN",
            )

        min_stops = self._active_stop_count(symbol, position_side)

        # Reject reusing the old stop's client_order_id before touching the order book.
        if not client_order_id.strip() or client_order_id == old_order.client_order_id:
            return StopReplacementResult(
                success=False,
                old_stop_order_id=old_stop_order_id,
                new_stop_order_id=None,
                old_stop_cancelled=False,
                new_stop_confirmed_before_cancel=False,
                min_active_stops_during_swap=min_stops,
                error="Replacement stop must use a fresh client_order_id distinct from old stop",
            )

        # Simulate venue rejection/timeout on new stop placement when fault injection is armed.
        if self.fail_next_stop_placement:
            self.fail_next_stop_placement = False
            min_stops = min(min_stops, self._active_stop_count(symbol, position_side))
            return StopReplacementResult(
                success=False,
                old_stop_order_id=old_stop_order_id,
                new_stop_order_id=None,
                old_stop_cancelled=False,
                new_stop_confirmed_before_cancel=False,
                min_active_stops_during_swap=min_stops,
                error="Injected exchange error placing replacement stop, old stop kept intact",
            )

        stop_side: OrderSide = "SELL" if position_side == "LONG" else "BUY"
        new_order = self.place_order(
            OrderRequest(
                symbol=symbol,
                side=stop_side,
                position_side=position_side,
                order_type="STOP_MARKET",
                quantity=quantity,
                price=new_stop_price,
                reduce_only=True,
                client_order_id=client_order_id,
            )
        )
        # Never cancel old_stop if idempotency returned the same order or a duplicate order.
        if new_order.order_id == old_order.order_id or new_order.duplicate_suppressed:
            min_stops = min(min_stops, self._active_stop_count(symbol, position_side))
            return StopReplacementResult(
                success=False,
                old_stop_order_id=old_stop_order_id,
                new_stop_order_id=new_order.order_id,
                old_stop_cancelled=False,
                new_stop_confirmed_before_cancel=False,
                min_active_stops_during_swap=min_stops,
                error="Replacement stop resolved to an existing order_id, old stop preserved",
            )

        # Confirm new stop is OPEN before touching the old stop.
        confirmed = new_order.status == "OPEN"
        min_stops = min(min_stops, self._active_stop_count(symbol, position_side))
        if not confirmed:
            return StopReplacementResult(
                success=False,
                old_stop_order_id=old_stop_order_id,
                new_stop_order_id=new_order.order_id,
                old_stop_cancelled=False,
                new_stop_confirmed_before_cancel=False,
                min_active_stops_during_swap=min_stops,
                error="Replacement stop was not confirmed OPEN, old stop preserved",
            )

        cancelled = self.cancel_order(symbol, old_stop_order_id)
        min_stops = min(min_stops, self._active_stop_count(symbol, position_side))
        return StopReplacementResult(
            success=cancelled,
            old_stop_order_id=old_stop_order_id,
            new_stop_order_id=new_order.order_id,
            old_stop_cancelled=cancelled,
            new_stop_confirmed_before_cancel=True,
            min_active_stops_during_swap=min_stops,
            error=None if cancelled else "Failed to cancel old stop after new stop confirmed",
        )

    def cleanup_orphan_orders(self, symbol: str) -> tuple[str, ...]:
        """Cancel any open reduce-only orders with no active underlying position."""
        cancelled_ids: list[str] = []
        for order in list(self._orders.values()):
            if order.symbol != symbol or order.status != "OPEN" or not order.reduce_only:
                continue
            pos = self.get_position(symbol, order.position_side)
            if pos is None or pos.quantity <= ZERO:
                if self.cancel_order(symbol, order.order_id):
                    cancelled_ids.append(order.order_id)
        return tuple(cancelled_ids)

    def get_open_orders(self, symbol: str | None = None) -> tuple[VenueOrder, ...]:
        return tuple(
            o
            for o in self._orders.values()
            if o.status == "OPEN" and (symbol is None or o.symbol == symbol)
        )

    def get_position(
        self, symbol: str, position_side: PositionSide = "BOTH"
    ) -> VenuePosition | None:
        return self._positions.get((symbol, position_side))

    def emergency_close_position(
        self, symbol: str, position_side: PositionSide, reason: str
    ) -> VenueOrder | None:
        pos = self.get_position(symbol, position_side)
        if pos is None or pos.quantity <= ZERO:
            return None
        exit_side: OrderSide = "SELL" if position_side == "LONG" else "BUY"
        cid = self.make_idempotent_client_order_id(
            strategy_id="emergency_close",
            symbol=symbol,
            side=exit_side,
            intent=reason,
            event_seq=self._order_seq + 1,
        )
        close_order = self.place_order(
            OrderRequest(
                symbol=symbol,
                side=exit_side,
                position_side=position_side,
                order_type="MARKET",
                quantity=pos.quantity,
                price=None,
                reduce_only=True,
                client_order_id=cid,
            )
        )
        del self._positions[(symbol, position_side)]
        self.cleanup_orphan_orders(symbol)
        return close_order
