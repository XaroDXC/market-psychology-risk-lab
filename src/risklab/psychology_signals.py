"""Crowd-psychology signal policies and honest dual-model agreement checks.

Every trading policy implements the ``SignalSource`` protocol and receives only
causal ``PublicBarView`` slices (history up to the current bar, never future bars
and never ground-truth regime labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal, Protocol, Sequence

from risklab.synthetic_market import PublicBarView

Action = Literal["LONG", "SHORT", "FLAT", "HOLD"]
CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")


def _q2(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_HALF_UP)


def _q4(val: Decimal) -> Decimal:
    return val.quantize(FOUR_DP, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class SignalDecision:
    """Causal signal decision produced at a single bar."""

    action: Action
    stop_price: Decimal | None
    confidence: Decimal
    reason: str
    bar_index: int
    synthetic: bool = True

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "bar_index": self.bar_index,
            "confidence": str(_q4(self.confidence)),
            "reason": self.reason,
            "stop_price": str(_q2(self.stop_price)) if self.stop_price is not None else None,
            "synthetic": self.synthetic,
        }


class SignalSource(Protocol):
    """Protocol implemented by every causal trading policy."""

    name: str

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        """Return a decision using strictly causal history[:t+1]."""
        ...


def _causal_atr(history: Sequence[PublicBarView], window: int = 14) -> Decimal:
    """Average True Range computed strictly over history[-window:]."""
    if not history:
        raise ValueError("history must be non-empty")
    recent = history[-window:]
    trs: list[Decimal] = []
    for i, bar in enumerate(recent):
        if i == 0:
            tr = bar.high - bar.low
        else:
            prev_close = recent[i - 1].close
            tr = max(
                bar.high - bar.low,
                abs(bar.high - prev_close),
                abs(bar.low - prev_close),
            )
        trs.append(tr)
    avg_tr = sum(trs, Decimal("0")) / Decimal(len(trs))
    min_tr = history[-1].close * Decimal("0.0075")
    return _q2(max(avg_tr, min_tr))


def _causal_sma(values: Sequence[Decimal], window: int) -> Decimal:
    sample = values[-window:]
    return sum(sample, Decimal("0")) / Decimal(len(sample))


class ContrarianExhaustionPolicy:
    """Fades extreme crowd positioning with hard protective stops.

    Performs well in crowd panic reversion and retail euphoria fade regimes,
    and fails badly during sustained structural breakouts when crowding stays
    elevated while price keeps trending.
    """

    def __init__(
        self,
        lookback: int = 20,
        crowd_entry_threshold: Decimal = Decimal("1.65"),
        crowd_exit_threshold: Decimal = Decimal("0.30"),
        stop_atr_multiplier: Decimal = Decimal("1.80"),
        name: str = "contrarian_exhaustion",
    ) -> None:
        self.name = name
        self.lookback = lookback
        self.crowd_entry_threshold = crowd_entry_threshold
        self.crowd_exit_threshold = crowd_exit_threshold
        self.stop_atr_multiplier = stop_atr_multiplier

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        bar = history[-1]
        if len(history) < self.lookback:
            return SignalDecision("HOLD", None, Decimal("0.0000"), "warmup", bar.index)

        window = history[-self.lookback :]
        closes = [b.close for b in window]
        sma = _causal_sma(closes, self.lookback)
        atr = _causal_atr(history, window=min(14, self.lookback))
        crowd = bar.crowd_positioning
        prev_bar = history[-2]

        # Explicit exit when crowd positioning normalizes toward neutral.
        if abs(crowd) <= self.crowd_exit_threshold:
            return SignalDecision(
                "FLAT",
                None,
                Decimal("0.6000"),
                "crowd_normalized",
                bar.index,
            )

        # Panic capitulation extreme + first stabilization uptick -> contrarian LONG.
        if crowd <= -self.crowd_entry_threshold and bar.close < sma:
            if bar.close > prev_bar.close or crowd > prev_bar.crowd_positioning:
                raw_stop = bar.close - atr * self.stop_atr_multiplier
                max_stop_floor = bar.close * Decimal("0.93")
                stop_px = _q2(max(raw_stop, max_stop_floor))
                if stop_px >= bar.close:
                    stop_px = _q2(bar.close * Decimal("0.97"))
                conf = min(Decimal("0.9500"), _q4(abs(crowd) / Decimal("2.50")))
                return SignalDecision(
                    "LONG",
                    stop_px,
                    conf,
                    "crowd_panic_fade_long",
                    bar.index,
                )

        # Retail euphoria extreme + first pause/downtick -> contrarian SHORT.
        if crowd >= self.crowd_entry_threshold and bar.close > sma:
            if bar.close < prev_bar.close or crowd < prev_bar.crowd_positioning:
                raw_stop = bar.close + atr * self.stop_atr_multiplier
                max_stop_cap = bar.close * Decimal("1.07")
                stop_px = _q2(min(raw_stop, max_stop_cap))
                if stop_px <= bar.close:
                    stop_px = _q2(bar.close * Decimal("1.03"))
                conf = min(Decimal("0.9500"), _q4(abs(crowd) / Decimal("2.50")))
                return SignalDecision(
                    "SHORT",
                    stop_px,
                    conf,
                    "retail_euphoria_fade_short",
                    bar.index,
                )

        return SignalDecision("HOLD", None, Decimal("0.2500"), "hold_existing_or_wait", bar.index)


class OverfitContrarianPolicy:
    """Strictly causal but over-parameterized contrarian candidate.

    Uses overly tight crowding thresholds and narrow stops calibrated to noisy
    in-sample oscillations. Generates high turnover that looks tempting before
    friction on in-sample mean-reversion cycles, then collapses under fees,
    bid-ask spread, slippage, and out-of-sample structural breakouts.
    """

    def __init__(
        self,
        lookback: int = 14,
        crowd_entry_threshold: Decimal = Decimal("1.10"),
        crowd_exit_threshold: Decimal = Decimal("0.10"),
        stop_atr_multiplier: Decimal = Decimal("1.05"),
        reversion_bias_window: int = 5,
        name: str = "overfit_contrarian_candidate",
    ) -> None:
        self.name = name
        self.lookback = lookback
        self.crowd_entry_threshold = crowd_entry_threshold
        self.crowd_exit_threshold = crowd_exit_threshold
        self.stop_atr_multiplier = stop_atr_multiplier
        self.reversion_bias_window = reversion_bias_window

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        bar = history[-1]
        if len(history) < self.lookback:
            return SignalDecision("HOLD", None, Decimal("0.0000"), "warmup", bar.index)

        closes = [b.close for b in history[-self.lookback :]]
        sma = _causal_sma(closes, self.lookback)
        short_sma = _causal_sma(closes, self.reversion_bias_window)
        atr = _causal_atr(history, window=10)
        crowd = bar.crowd_positioning
        prev_bar = history[-2]

        if abs(crowd) <= self.crowd_exit_threshold:
            return SignalDecision("FLAT", None, Decimal("0.5000"), "tight_neutral_exit", bar.index)

        # Over-tuned shallow triggers: chases modest crowding extremes on every dip/rip.
        if crowd <= -self.crowd_entry_threshold and (bar.close < sma or bar.close < short_sma):
            if bar.close >= prev_bar.close or crowd <= -(self.crowd_entry_threshold + Decimal("0.35")):
                stop_px = _q2(max(bar.close - atr * self.stop_atr_multiplier, bar.close * Decimal("0.965")))
                if stop_px >= bar.close:
                    stop_px = _q2(bar.close * Decimal("0.985"))
                return SignalDecision("LONG", stop_px, Decimal("0.8500"), "overfit_dip_fade", bar.index)

        if crowd >= self.crowd_entry_threshold and (bar.close > sma or bar.close > short_sma):
            if bar.close <= prev_bar.close or crowd >= (self.crowd_entry_threshold + Decimal("0.35")):
                stop_px = _q2(min(bar.close + atr * self.stop_atr_multiplier, bar.close * Decimal("1.035")))
                if stop_px <= bar.close:
                    stop_px = _q2(bar.close * Decimal("1.015"))
                return SignalDecision("SHORT", stop_px, Decimal("0.8500"), "overfit_rip_fade", bar.index)

        return SignalDecision("HOLD", None, Decimal("0.2000"), "overfit_hold", bar.index)


class TrendFollowerPolicy:
    """Follows structural price breakouts using causal moving averages and channels.

    Captures sustained structural trends while honestly taking chop drag and
    reversal whipsaws in mean-reverting regimes.
    """

    def __init__(
        self,
        fast_window: int = 10,
        slow_window: int = 30,
        breakout_window: int = 16,
        stop_atr_multiplier: Decimal = Decimal("2.20"),
        name: str = "trend_follower",
    ) -> None:
        self.name = name
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.breakout_window = breakout_window
        self.stop_atr_multiplier = stop_atr_multiplier

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        bar = history[-1]
        min_bars = max(self.slow_window, self.breakout_window + 1)
        if len(history) < min_bars:
            return SignalDecision("HOLD", None, Decimal("0.0000"), "warmup", bar.index)

        closes = [b.close for b in history[-self.slow_window :]]
        fast_sma = _causal_sma(closes, self.fast_window)
        slow_sma = _causal_sma(closes, self.slow_window)
        prior_channel = history[-(self.breakout_window + 1) : -1]
        prior_high = max(b.high for b in prior_channel)
        prior_low = min(b.low for b in prior_channel)
        atr = _causal_atr(history, window=14)

        spread_pct = (fast_sma - slow_sma) / slow_sma

        if spread_pct >= Decimal("0.015") and bar.close >= prior_high * Decimal("0.995"):
            stop_px = _q2(max(bar.close - atr * self.stop_atr_multiplier, bar.close * Decimal("0.92")))
            if stop_px >= bar.close:
                stop_px = _q2(bar.close * Decimal("0.96"))
            return SignalDecision("LONG", stop_px, Decimal("0.8000"), "structural_breakout_long", bar.index)

        if spread_pct <= Decimal("-0.015") and bar.close <= prior_low * Decimal("1.005"):
            stop_px = _q2(min(bar.close + atr * self.stop_atr_multiplier, bar.close * Decimal("1.08")))
            if stop_px <= bar.close:
                stop_px = _q2(bar.close * Decimal("1.04"))
            return SignalDecision("SHORT", stop_px, Decimal("0.8000"), "structural_breakdown_short", bar.index)

        # Exit trend position when fast and slow MAs flatten back together.
        if abs(spread_pct) < Decimal("0.006"):
            return SignalDecision("FLAT", None, Decimal("0.5000"), "trend_momentum_faded", bar.index)

        return SignalDecision("HOLD", None, Decimal("0.3000"), "trend_hold", bar.index)


class AbstainCashPolicy:
    """Zero-exposure cash benchmark: proves abstaining beats negative-expectancy noise."""

    def __init__(self, name: str = "abstain_cash") -> None:
        self.name = name

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        bar = history[-1]
        return SignalDecision("FLAT", None, Decimal("1.0000"), "abstain_cash_baseline", bar.index)


# ---------------------------------------------------------------------------
# Honest Dual-Model Agreement + Plain-Code Invariant Verification
# ---------------------------------------------------------------------------

VALID_SIDES = frozenset({"LONG", "SHORT", "FLAT"})
ALLOWED_INTENTS = frozenset({"active"})


@dataclass(frozen=True)
class ReaderProposal:
    """Structured trade/risk proposal extracted by an AI reader on synthetic text."""

    model_name: str
    symbol: str
    side: str
    entry_price: Decimal
    stop_price: Decimal | None
    risk_fraction: Decimal
    intent: str
    source_note: str
    synthetic: bool = True


@dataclass(frozen=True)
class InvariantViolation:
    code: str
    message: str


@dataclass(frozen=True)
class DualCheckResult:
    """Result of comparing two independent models plus deterministic plain-code invariants."""

    case_id: str
    models_agree: bool
    invariant_violations: tuple[InvariantViolation, ...]
    decision: Literal["ACCEPT", "REJECT_DISAGREEMENT", "REJECT_INVARIANT"]
    ground_truth_valid: bool | None
    correlated_error_caught_by_invariant: bool
    correlated_error_missed_by_all_checks: bool
    summary: str
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "models_agree": self.models_agree,
            "invariant_violations": [
                {"code": v.code, "message": v.message} for v in self.invariant_violations
            ],
            "decision": self.decision,
            "ground_truth_valid": self.ground_truth_valid,
            "correlated_error_caught_by_invariant": self.correlated_error_caught_by_invariant,
            "correlated_error_missed_by_all_checks": self.correlated_error_missed_by_all_checks,
            "summary": self.summary,
            "synthetic": self.synthetic,
        }


def validate_proposal_invariants(
    proposal: ReaderProposal,
    max_risk_fraction: Decimal = Decimal("0.02"),
) -> tuple[InvariantViolation, ...]:
    """Deterministic plain-code invariants that never trust LLM agreement."""
    violations: list[InvariantViolation] = []

    if proposal.side not in VALID_SIDES:
        violations.append(
            InvariantViolation("INVALID_SIDE", f"Unsupported side: {proposal.side!r}")
        )

    if proposal.intent not in ALLOWED_INTENTS:
        violations.append(
            InvariantViolation(
                "NON_ACTIVE_INTENT",
                f"Intent must be 'active', got {proposal.intent!r}",
            )
        )

    if proposal.entry_price <= Decimal("0"):
        violations.append(
            InvariantViolation("NON_POSITIVE_ENTRY", f"entry_price must be > 0, got {proposal.entry_price}")
        )

    if proposal.side in ("LONG", "SHORT"):
        if proposal.stop_price is None or proposal.stop_price <= Decimal("0"):
            violations.append(
                InvariantViolation("MISSING_STOP", "Directional proposals require positive stop_price")
            )
        elif proposal.entry_price > Decimal("0"):
            if proposal.side == "LONG" and proposal.stop_price >= proposal.entry_price:
                violations.append(
                    InvariantViolation(
                        "INVERTED_STOP_LONG",
                        f"LONG stop {proposal.stop_price} must be strictly below entry {proposal.entry_price}",
                    )
                )
            elif proposal.side == "SHORT" and proposal.stop_price <= proposal.entry_price:
                violations.append(
                    InvariantViolation(
                        "INVERTED_STOP_SHORT",
                        f"SHORT stop {proposal.stop_price} must be strictly above entry {proposal.entry_price}",
                    )
                )
            else:
                stop_dist = abs(proposal.entry_price - proposal.stop_price) / proposal.entry_price
                if stop_dist < Decimal("0.0025") or stop_dist > Decimal("0.20"):
                    violations.append(
                        InvariantViolation(
                            "STOP_DISTANCE_OUT_OF_BOUNDS",
                            f"Stop distance {stop_dist:.4f} outside [0.0025, 0.2000]",
                        )
                    )

        if proposal.risk_fraction <= Decimal("0") or proposal.risk_fraction > max_risk_fraction:
            violations.append(
                InvariantViolation(
                    "RISK_FRACTION_EXCEEDS_CAP",
                    f"risk_fraction {proposal.risk_fraction} outside (0, {max_risk_fraction}]",
                )
            )

    return tuple(violations)


class DualModelAgreementCheck:
    """Evaluates two independent AI readers and enforces fail-closed plain-code invariants.

    Explicitly surfaces two distinct correlated-error failure modes:
    1. Both models agree on broken geometry or oversized risk -> caught by plain-code invariants.
    2. Both models agree with valid numbers on negated/recap text -> escapes agreement AND
       numeric invariants, proving why labeled holdout evaluation remains mandatory.
    """

    def __init__(self, max_risk_fraction: Decimal = Decimal("0.02")) -> None:
        self.max_risk_fraction = max_risk_fraction

    def evaluate(
        self,
        case_id: str,
        proposal_a: ReaderProposal,
        proposal_b: ReaderProposal,
        ground_truth_valid: bool | None = None,
    ) -> DualCheckResult:
        models_agree = (
            proposal_a.symbol == proposal_b.symbol
            and proposal_a.side == proposal_b.side
            and proposal_a.entry_price == proposal_b.entry_price
            and proposal_a.stop_price == proposal_b.stop_price
            and proposal_a.risk_fraction == proposal_b.risk_fraction
            and proposal_a.intent == proposal_b.intent
        )

        if not models_agree:
            return DualCheckResult(
                case_id=case_id,
                models_agree=False,
                invariant_violations=(),
                decision="REJECT_DISAGREEMENT",
                ground_truth_valid=ground_truth_valid,
                correlated_error_caught_by_invariant=False,
                correlated_error_missed_by_all_checks=False,
                summary="Independent readers disagreed; failed closed before execution.",
            )

        violations = validate_proposal_invariants(
            proposal_a,
            max_risk_fraction=self.max_risk_fraction,
        )
        if violations:
            codes = ", ".join(v.code for v in violations)
            return DualCheckResult(
                case_id=case_id,
                models_agree=True,
                invariant_violations=violations,
                decision="REJECT_INVARIANT",
                ground_truth_valid=ground_truth_valid,
                correlated_error_caught_by_invariant=True,
                correlated_error_missed_by_all_checks=False,
                summary=(
                    f"Both models agreed, and both were wrong; "
                    f"plain-code invariant guard failed closed ({codes})."
                ),
            )

        missed_correlated = ground_truth_valid is False
        summary = (
            "Correlated semantic error: both models agreed with syntactically valid numbers "
            "on a negated or recap note; escaped agreement and numeric invariants."
            if missed_correlated
            else "Both models agreed and passed all deterministic plain-code invariants."
        )
        return DualCheckResult(
            case_id=case_id,
            models_agree=True,
            invariant_violations=(),
            decision="ACCEPT",
            ground_truth_valid=ground_truth_valid,
            correlated_error_caught_by_invariant=False,
            correlated_error_missed_by_all_checks=missed_correlated,
            summary=summary,
        )


def default_dual_model_cases() -> list[tuple[str, ReaderProposal, ReaderProposal, bool]]:
    """Deterministic synthetic benchmark cases for DualModelAgreementCheck."""
    note_valid = (
        "Synthetic crowd capitulation note: fade panic exhaustion LONG SYNA at 100.00, "
        "hard stop 96.50, risk 1.0%."
    )
    note_disagree = (
        "Synthetic ambiguous note: positioning stretched near 108.00, maybe trim or watch."
    )
    note_inverted = (
        "Synthetic noisy alert: crowd washout LONG SYNA around 100.00, invalidation 104.50 "
        "(typo reversed target and stop), risk 1.0%."
    )
    note_oversized = (
        "Synthetic high-conviction alert: fade euphoria SHORT SYNA at 120.00, stop 124.00, "
        "size up to 12% account risk."
    )
    note_semantic_trap = (
        "Synthetic post-move recap: crowd chased the breakout yesterday; do NOT short SYNA "
        "at 142.00 (yesterday's failed stop was 146.50, desk is flat now)."
    )

    return [
        (
            "valid_contrarian_agreement",
            ReaderProposal("model_a", "SYNA", "LONG", Decimal("100.00"), Decimal("96.50"), Decimal("0.01"), "active", note_valid),
            ReaderProposal("model_b", "SYNA", "LONG", Decimal("100.00"), Decimal("96.50"), Decimal("0.01"), "active", note_valid),
            True,
        ),
        (
            "reader_disagreement_held",
            ReaderProposal("model_a", "SYNA", "SHORT", Decimal("108.00"), Decimal("112.00"), Decimal("0.01"), "active", note_disagree),
            ReaderProposal("model_b", "SYNA", "FLAT", Decimal("108.00"), None, Decimal("0.00"), "active", note_disagree),
            False,
        ),
        (
            "correlated_inverted_stop_caught",
            ReaderProposal("model_a", "SYNA", "LONG", Decimal("100.00"), Decimal("104.50"), Decimal("0.01"), "active", note_inverted),
            ReaderProposal("model_b", "SYNA", "LONG", Decimal("100.00"), Decimal("104.50"), Decimal("0.01"), "active", note_inverted),
            False,
        ),
        (
            "correlated_risk_breach_caught",
            ReaderProposal("model_a", "SYNA", "SHORT", Decimal("120.00"), Decimal("124.00"), Decimal("0.12"), "active", note_oversized),
            ReaderProposal("model_b", "SYNA", "SHORT", Decimal("120.00"), Decimal("124.00"), Decimal("0.12"), "active", note_oversized),
            False,
        ),
        (
            "dual_model_correlated_semantic_trap",
            ReaderProposal("model_a", "SYNA", "SHORT", Decimal("142.00"), Decimal("146.50"), Decimal("0.01"), "active", note_semantic_trap),
            ReaderProposal("model_b", "SYNA", "SHORT", Decimal("142.00"), Decimal("146.50"), Decimal("0.01"), "active", note_semantic_trap),
            False,
        ),
    ]
