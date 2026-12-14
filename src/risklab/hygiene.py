"""Backtest hygiene: OOS Vault SHA-256 verification, TrialRegistry quarantine,
append-only causality byte-match proofs, and 1-bar look-ahead leakage canary.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

from risklab.psychology_signals import SignalDecision, SignalSource
from risklab.synthetic_market import MarketBar, PublicBarView

CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")
ZERO = Decimal("0")


class OOSVaultTamperError(RuntimeError):
    """Raised when preregistration.yaml fails SHA-256 or structural integrity checks."""


def canonical_lf_sha256(path: str | Path) -> str:
    """Compute SHA-256 with LF normalization so Git CRLF does not cause false alerts."""
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _parse_yaml_scalar(token: str) -> Any:
    val = token.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Zero-dependency parser for indentation-structured YAML mappings."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Strip inline comment when outside quotes.
        in_quote: str | None = None
        cleaned_chars: list[str] = []
        for ch in raw_line:
            if ch in ('"', "'"):
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
            if ch == "#" and in_quote is None:
                break
            cleaned_chars.append(ch)
        cleaned = "".join(cleaned_chars).rstrip()
        if not cleaned.strip():
            continue

        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if ":" not in cleaned:
            raise ValueError(f"Invalid YAML mapping syntax on line {line_no}: {raw_line!r}")

        key_part, _, value_part = cleaned.lstrip(" ").partition(":")
        key = key_part.strip()
        value_str = value_part.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if value_str == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(value_str)

    return root


@dataclass(frozen=True)
class VerifiedPreregistration:
    config: dict[str, Any]
    sha256: str
    path: Path


class OOSVaultVerifier:
    """Enforces sealed SHA-256 verification of preregistration.yaml before OOS access."""

    def __init__(
        self,
        prereg_path: str | Path,
        sha256_path: str | Path | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        self.prereg_path = Path(prereg_path)
        self.sha256_path = (
            Path(sha256_path)
            if sha256_path is not None
            else self.prereg_path.with_name("preregistration.sha256")
        )
        self.expected_sha256 = expected_sha256
        self._verified: VerifiedPreregistration | None = None

    def _load_expected_hash(self) -> str:
        if self.expected_sha256 is not None:
            return self.expected_sha256.strip().lower()
        if not self.sha256_path.exists():
            raise OOSVaultTamperError(
                f"Missing sealed SHA-256 manifest: {self.sha256_path}"
            )
        line = self.sha256_path.read_text(encoding="utf-8").strip().splitlines()[0]
        return line.split()[0].strip().lower()

    def verify(self) -> VerifiedPreregistration:
        if not self.prereg_path.exists():
            raise OOSVaultTamperError(f"Missing preregistration file: {self.prereg_path}")

        actual_hash = canonical_lf_sha256(self.prereg_path)
        expected_hash = self._load_expected_hash()
        if actual_hash != expected_hash:
            raise OOSVaultTamperError(
                f"preregistration.yaml SHA-256 tamper detected: "
                f"expected {expected_hash}, got {actual_hash}"
            )

        config = parse_simple_yaml(self.prereg_path.read_text(encoding="utf-8"))
        if config.get("synthetic") is not True:
            raise OOSVaultTamperError("preregistration.yaml must explicitly declare synthetic: true")

        splits = config.get("splits", {})
        try:
            is_s = int(splits["in_sample_start"])
            is_e = int(splits["in_sample_end"])
            wf_s = int(splits["walk_forward_start"])
            wf_e = int(splits["walk_forward_end"])
            oos_s = int(splits["locked_oos_start"])
            oos_e = int(splits["locked_oos_end"])
            total = int(config["total_bars"])
        except (KeyError, TypeError, ValueError) as exc:
            raise OOSVaultTamperError("Invalid split bounds in preregistration.yaml") from exc

        if not (0 <= is_s < is_e < wf_s < wf_e < oos_s < oos_e < total):
            raise OOSVaultTamperError(
                "Split indices must be strictly monotonic and disjoint within total_bars"
            )

        self._verified = VerifiedPreregistration(
            config=config,
            sha256=actual_hash,
            path=self.prereg_path,
        )
        return self._verified

    def unlock_oos_slice(self, bars: Sequence[MarketBar]) -> tuple[list[MarketBar], str]:
        """Return locked out-of-sample bars only after SHA-256 verification succeeds."""
        verified = self.verify()
        splits = verified.config["splits"]
        oos_start = int(splits["locked_oos_start"])
        oos_end = int(splits["locked_oos_end"])
        if len(bars) <= oos_end:
            raise OOSVaultTamperError(
                f"Dataset has {len(bars)} bars; locked OOS requires index {oos_end}"
            )
        return list(bars[oos_start : oos_end + 1]), verified.sha256


# ---------------------------------------------------------------------------
# TrialRegistry & Multiple-Testing / Overfit Quarantine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialRecord:
    trial_number: int
    trial_id: str
    policy_name: str
    params_hash: str
    is_return_pct: Decimal
    wf_return_pct: Decimal
    oos_return_pct: Decimal
    gross_total_return_pct: Decimal
    net_total_return_pct: Decimal
    friction_drag_pct: Decimal
    max_drawdown_pct: Decimal
    kill_switch_tripped: bool
    trade_count: int
    is_sharpe_proxy: Decimal
    oos_sharpe_proxy: Decimal
    multiple_testing_haircut: Decimal
    adjusted_oos_sharpe: Decimal
    status: str
    reasons: tuple[str, ...]
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_number": self.trial_number,
            "trial_id": self.trial_id,
            "policy_name": self.policy_name,
            "params_hash": self.params_hash,
            "is_return_pct": str(self.is_return_pct),
            "wf_return_pct": str(self.wf_return_pct),
            "oos_return_pct": str(self.oos_return_pct),
            "gross_total_return_pct": str(self.gross_total_return_pct),
            "net_total_return_pct": str(self.net_total_return_pct),
            "friction_drag_pct": str(self.friction_drag_pct),
            "max_drawdown_pct": str(self.max_drawdown_pct),
            "kill_switch_tripped": self.kill_switch_tripped,
            "trade_count": self.trade_count,
            "is_sharpe_proxy": str(self.is_sharpe_proxy),
            "oos_sharpe_proxy": str(self.oos_sharpe_proxy),
            "multiple_testing_haircut": str(self.multiple_testing_haircut),
            "adjusted_oos_sharpe": str(self.adjusted_oos_sharpe),
            "status": self.status,
            "reasons": list(self.reasons),
            "synthetic": self.synthetic,
        }


class TrialRegistry:
    """Tracks every research trial and quarantines overfit, fragile, or risk-breaching runs."""

    def __init__(
        self,
        *,
        min_is_return_for_overfit_check_pct: Decimal = Decimal("4.00"),
        min_oos_to_is_retention: Decimal = Decimal("0.35"),
        min_oos_return_pct: Decimal = Decimal("0.00"),
        multiple_testing_base_haircut: Decimal = Decimal("0.25"),
        min_active_trades: int = 5,
    ) -> None:
        self.min_is_return_for_overfit_check_pct = min_is_return_for_overfit_check_pct
        self.min_oos_to_is_retention = min_oos_to_is_retention
        self.min_oos_return_pct = min_oos_return_pct
        self.multiple_testing_base_haircut = multiple_testing_base_haircut
        self.min_active_trades = min_active_trades
        self._records: list[TrialRecord] = []

    @property
    def records(self) -> tuple[TrialRecord, ...]:
        return tuple(self._records)

    def _hash_params(self, policy_name: str, params: dict[str, Any]) -> str:
        raw = json.dumps(
            {"policy_name": policy_name, "params": params},
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def register_trial(
        self,
        *,
        trial_id: str,
        policy_name: str,
        params: dict[str, Any],
        is_return_pct: Decimal,
        wf_return_pct: Decimal,
        oos_return_pct: Decimal,
        gross_total_return_pct: Decimal,
        net_total_return_pct: Decimal,
        friction_drag_pct: Decimal,
        max_drawdown_pct: Decimal,
        kill_switch_tripped: bool,
        trade_count: int,
        is_sharpe_proxy: Decimal,
        oos_sharpe_proxy: Decimal,
        is_baseline: bool = False,
    ) -> TrialRecord:
        trial_num = len(self._records) + 1
        # Multiple-testing penalty grows logarithmically with total evaluated trials.
        log_factor = Decimal(str(round(math.log(max(2, trial_num + 1)), 4)))
        haircut = (self.multiple_testing_base_haircut * log_factor).quantize(
            FOUR_DP, rounding=ROUND_HALF_UP
        )
        adjusted_oos_sharpe = (oos_sharpe_proxy - haircut).quantize(
            FOUR_DP, rounding=ROUND_HALF_UP
        )

        reasons: list[str] = []
        status = "ACCEPTED"

        if is_baseline:
            status = "BASELINE_BENCHMARK"
            reasons.append("Zero-exposure cash benchmark preserved 100% capital with zero friction.")
        else:
            # Check 1: Overfit decay (strong IS, weak or negative OOS / WF collapse).
            is_strong = is_return_pct >= self.min_is_return_for_overfit_check_pct
            retention = (oos_return_pct / is_return_pct) if is_return_pct > ZERO else Decimal("0")
            overfit_decay = is_strong and (
                oos_return_pct < self.min_oos_return_pct
                or retention < self.min_oos_to_is_retention
            )
            if overfit_decay:
                reasons.append(
                    f"Overfit decay: IS return {is_return_pct}% decayed to OOS {oos_return_pct}% "
                    f"(retention {retention.quantize(CENT, rounding=ROUND_HALF_UP)} < {self.min_oos_to_is_retention})."
                )

            # Check 2: Friction fragility (gross winner turns net loser after fees/spread/slippage).
            friction_fragile = gross_total_return_pct > ZERO and net_total_return_pct <= ZERO
            if friction_fragile:
                reasons.append(
                    f"Friction fragility: gross return {gross_total_return_pct}% flipped to net "
                    f"{net_total_return_pct}% after {friction_drag_pct}% fees, spread, and slippage."
                )

            # Check 3: Risk limit breach.
            if kill_switch_tripped:
                reasons.append(
                    f"Hard drawdown kill-switch tripped (max drawdown {max_drawdown_pct}%)."
                )

            # Check 4: Negative OOS or failed multiple-testing haircut.
            if oos_return_pct < self.min_oos_return_pct:
                reasons.append(
                    f"Negative locked OOS net return ({oos_return_pct}% < {self.min_oos_return_pct}%)."
                )
            if adjusted_oos_sharpe <= ZERO:
                reasons.append(
                    f"Failed multiple-testing hurdle: OOS Sharpe proxy {oos_sharpe_proxy} "
                    f"minus trial haircut {haircut} = {adjusted_oos_sharpe} <= 0."
                )
            if trade_count < self.min_active_trades:
                reasons.append(
                    f"Insufficient sample: {trade_count} trades < {self.min_active_trades} minimum."
                )

            if kill_switch_tripped:
                status = "QUARANTINED_RISK_BREACH"
            elif overfit_decay:
                status = "QUARANTINED_OVERFIT"
            elif friction_fragile:
                status = "QUARANTINED_FRICTION_FRAGILE"
            elif reasons:
                status = "QUARANTINED_MULTIPLE_TESTING"
            else:
                reasons.append(
                    f"Cleared OOS net return ({oos_return_pct}%), drawdown cap, and "
                    f"multiple-testing haircut ({adjusted_oos_sharpe})."
                )

        record = TrialRecord(
            trial_number=trial_num,
            trial_id=trial_id,
            policy_name=policy_name,
            params_hash=self._hash_params(policy_name, params),
            is_return_pct=is_return_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            wf_return_pct=wf_return_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            oos_return_pct=oos_return_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            gross_total_return_pct=gross_total_return_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            net_total_return_pct=net_total_return_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            friction_drag_pct=friction_drag_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            max_drawdown_pct=max_drawdown_pct.quantize(CENT, rounding=ROUND_HALF_UP),
            kill_switch_tripped=kill_switch_tripped,
            trade_count=trade_count,
            is_sharpe_proxy=is_sharpe_proxy.quantize(FOUR_DP, rounding=ROUND_HALF_UP),
            oos_sharpe_proxy=oos_sharpe_proxy.quantize(FOUR_DP, rounding=ROUND_HALF_UP),
            multiple_testing_haircut=haircut,
            adjusted_oos_sharpe=adjusted_oos_sharpe,
            status=status,
            reasons=tuple(reasons),
        )
        self._records.append(record)
        return record


# ---------------------------------------------------------------------------
# Zero Look-Ahead Bias: Append-Only Byte-Match Proof & Mutation Leakage Canary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalityProofResult:
    policy_name: str
    prefix_len: int
    total_len: int
    passed: bool
    prefix_sha256: str
    extended_prefix_sha256: str
    mutated_future_prefix_sha256: str
    first_divergent_bar: int | None
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "prefix_len": self.prefix_len,
            "total_len": self.total_len,
            "passed": self.passed,
            "prefix_sha256": self.prefix_sha256,
            "extended_prefix_sha256": self.extended_prefix_sha256,
            "mutated_future_prefix_sha256": self.mutated_future_prefix_sha256,
            "first_divergent_bar": self.first_divergent_bar,
            "synthetic": self.synthetic,
        }


def _hash_decisions(decisions: Sequence[SignalDecision]) -> str:
    canonical = [d.to_canonical_dict() for d in decisions]
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_adversarial_future_stream(
    bars: Sequence[MarketBar],
    prefix_len: int,
) -> list[PublicBarView]:
    """Keep bars[:prefix_len] byte-identical while mutating bars[prefix_len:] drastically."""
    public = [b.to_public() for b in bars]
    prefix = list(public[:prefix_len])
    mutated_tail: list[PublicBarView] = []
    anchor = prefix[-1].close
    for offset, bar in enumerate(public[prefix_len:]):
        # Alternate violent synthetic shocks (+400% then -80%) to expose any look-ahead.
        factor = Decimal("5.00") if offset % 2 == 0 else Decimal("0.20")
        shocked = (anchor * factor).quantize(CENT, rounding=ROUND_HALF_UP)
        high_px = (shocked * Decimal("1.10")).quantize(CENT, rounding=ROUND_HALF_UP)
        low_px = max(Decimal("0.01"), (shocked * Decimal("0.90")).quantize(CENT, rounding=ROUND_HALF_UP))
        mutated_tail.append(
            PublicBarView(
                index=bar.index,
                ts=bar.ts,
                open=shocked,
                high=high_px,
                low=low_px,
                close=shocked,
                volume=Decimal("999999.00"),
                crowd_positioning=Decimal("2.9900") if offset % 2 == 0 else Decimal("-2.9900"),
                sentiment_score=Decimal("1.0000") if offset % 2 == 0 else Decimal("-1.0000"),
                headline_ts=bar.headline_ts,
                headline_text="Synthetic adversarial shock bar",
                synthetic=True,
            )
        )
    return prefix + mutated_tail


def _first_divergence(
    left: Sequence[SignalDecision],
    right: Sequence[SignalDecision],
) -> int | None:
    for i, (a, b) in enumerate(zip(left, right)):
        if a.to_canonical_dict() != b.to_canonical_dict():
            return i
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def verify_causal_append_only(
    policy_factory: Callable[[], SignalSource],
    bars: Sequence[MarketBar],
    prefix_len: int = 504,
) -> CausalityProofResult:
    """Prove appending or mutating future bars produces byte-identical historical decisions."""
    if not (2 <= prefix_len < len(bars)):
        raise ValueError(f"prefix_len ({prefix_len}) must satisfy 2 <= prefix_len < len(bars) ({len(bars)})")

    public_full = [b.to_public() for b in bars]
    public_prefix = public_full[:prefix_len]
    public_mutated = _build_adversarial_future_stream(bars, prefix_len)

    # Run 1: strictly prefix-only stream.
    p1 = policy_factory()
    decisions_prefix = [p1.decide(public_prefix[: t + 1]) for t in range(prefix_len)]

    # Run 2: full extended stream with future bars appended.
    p2 = policy_factory()
    decisions_full = [p2.decide(public_full[: t + 1]) for t in range(len(public_full))]
    decisions_ext_prefix = decisions_full[:prefix_len]

    # Run 3: adversarial mutated future appended after prefix_len.
    p3 = policy_factory()
    decisions_mut = [p3.decide(public_mutated[: t + 1]) for t in range(len(public_mutated))]
    decisions_mut_prefix = decisions_mut[:prefix_len]

    sha_prefix = _hash_decisions(decisions_prefix)
    sha_ext = _hash_decisions(decisions_ext_prefix)
    sha_mut = _hash_decisions(decisions_mut_prefix)

    div_ext = _first_divergence(decisions_prefix, decisions_ext_prefix)
    div_mut = _first_divergence(decisions_prefix, decisions_mut_prefix)
    first_div = div_ext if div_ext is not None else div_mut
    passed = (sha_prefix == sha_ext == sha_mut) and first_div is None

    return CausalityProofResult(
        policy_name=p1.name,
        prefix_len=prefix_len,
        total_len=len(bars),
        passed=passed,
        prefix_sha256=sha_prefix,
        extended_prefix_sha256=sha_ext,
        mutated_future_prefix_sha256=sha_mut,
        first_divergent_bar=first_div,
    )


class LeakyOneBarPeekPolicy:
    """Deliberate mutation canary that cheats by peeking 1 bar into the future."""

    name = "leaky_one_bar_peek_canary"

    def decide_with_full_tape(
        self,
        full_tape: Sequence[PublicBarView],
        current_index: int,
    ) -> SignalDecision:
        bar = full_tape[current_index]
        # Intentional 1-bar look-ahead bug: reads full_tape[current_index + 1]!
        if current_index + 1 < len(full_tape):
            next_bar = full_tape[current_index + 1]
            if next_bar.close > bar.close:
                stop_px = (bar.close * Decimal("0.98")).quantize(CENT, rounding=ROUND_HALF_UP)
                return SignalDecision("LONG", stop_px, Decimal("0.9900"), "leaky_peek_up", bar.index)
            if next_bar.close < bar.close:
                stop_px = (bar.close * Decimal("1.02")).quantize(CENT, rounding=ROUND_HALF_UP)
                return SignalDecision("SHORT", stop_px, Decimal("0.9900"), "leaky_peek_down", bar.index)
        return SignalDecision("FLAT", None, Decimal("0.0000"), "end_of_tape_no_peek", bar.index)


@dataclass(frozen=True)
class LeakageCanaryResult:
    canary_name: str
    canary_caught_leak: bool
    prefix_len: int
    prefix_sha256: str
    extended_prefix_sha256: str
    mutated_future_prefix_sha256: str
    first_divergent_bar: int | None
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "canary_name": self.canary_name,
            "canary_caught_leak": self.canary_caught_leak,
            "prefix_len": self.prefix_len,
            "prefix_sha256": self.prefix_sha256,
            "extended_prefix_sha256": self.extended_prefix_sha256,
            "mutated_future_prefix_sha256": self.mutated_future_prefix_sha256,
            "first_divergent_bar": self.first_divergent_bar,
            "synthetic": self.synthetic,
        }


def verify_leakage_canary(
    bars: Sequence[MarketBar],
    prefix_len: int = 504,
) -> LeakageCanaryResult:
    """Mutation test proving the append-only guard catches a 1-bar look-ahead leak."""
    if not (2 <= prefix_len < len(bars)):
        raise ValueError(f"prefix_len ({prefix_len}) must satisfy 2 <= prefix_len < len(bars)")

    public_full = [b.to_public() for b in bars]
    public_prefix = public_full[:prefix_len]
    public_mutated = _build_adversarial_future_stream(bars, prefix_len)

    mutant = LeakyOneBarPeekPolicy()
    decisions_prefix = [mutant.decide_with_full_tape(public_prefix, t) for t in range(prefix_len)]
    decisions_ext = [mutant.decide_with_full_tape(public_full, t) for t in range(len(public_full))][:prefix_len]
    decisions_mut = [mutant.decide_with_full_tape(public_mutated, t) for t in range(len(public_mutated))][:prefix_len]

    sha_prefix = _hash_decisions(decisions_prefix)
    sha_ext = _hash_decisions(decisions_ext)
    sha_mut = _hash_decisions(decisions_mut)

    div_ext = _first_divergence(decisions_prefix, decisions_ext)
    div_mut = _first_divergence(decisions_prefix, decisions_mut)
    first_div = div_ext if div_ext is not None else div_mut

    # The guard succeeds as a canary ONLY when it detects divergence at prefix_len - 1!
    caught = (sha_prefix != sha_ext or sha_prefix != sha_mut) and first_div == prefix_len - 1

    return LeakageCanaryResult(
        canary_name=mutant.name,
        canary_caught_leak=caught,
        prefix_len=prefix_len,
        prefix_sha256=sha_prefix,
        extended_prefix_sha256=sha_ext,
        mutated_future_prefix_sha256=sha_mut,
        first_divergent_bar=first_div,
    )
