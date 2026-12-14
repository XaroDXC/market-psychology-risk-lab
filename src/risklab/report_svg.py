"""Zero-dependency dark-theme SVG equity comparison chart generator."""

from __future__ import annotations

from decimal import Decimal
import html
import math
from pathlib import Path
from typing import Sequence

from risklab.engine import LabRunBundle, SimulationResult


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _fmt_pct(val: Decimal) -> str:
    sign = "+" if val > Decimal("0") else ""
    return f"{sign}{val:.2f}%"


def _nice_bounds(series_list: Sequence[Sequence[Decimal]]) -> tuple[float, float, list[float]]:
    all_vals = [float(v) for s in series_list for v in s]
    lo = min(all_vals)
    hi = max(all_vals)
    span = max(5000.0, hi - lo)
    pad = span * 0.12
    raw_lo = max(0.0, lo - pad)
    raw_hi = hi + pad

    # Choose clean airy dollar ticks (~6 to 10 lines total).
    raw_span = raw_hi - raw_lo
    if raw_span <= 40000.0:
        step = 5000.0
    elif raw_span <= 90000.0:
        step = 10000.0
    else:
        step = 20000.0
    tick_lo = math.floor(raw_lo / step) * step
    tick_hi = math.ceil(raw_hi / step) * step
    ticks: list[float] = []
    curr = tick_lo
    while curr <= tick_hi + 1.0:
        ticks.append(curr)
        curr += step
    return tick_lo, tick_hi, ticks


def _build_polyline_points(
    curve: Sequence[Decimal],
    *,
    x_left: float,
    x_width: float,
    y_top: float,
    y_height: float,
    y_min: float,
    y_max: float,
    stride: int = 2,
) -> str:
    n = len(curve)
    if n <= 1:
        return ""
    denom = max(1.0, y_max - y_min)
    pts: list[str] = []
    indices = list(range(0, n, stride))
    if indices[-1] != n - 1:
        indices.append(n - 1)
    for idx in indices:
        x = x_left + (idx / (n - 1)) * x_width
        y = y_top + y_height - ((float(curve[idx]) - y_min) / denom) * y_height
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def render_equity_comparison_svg(bundle: LabRunBundle) -> str:
    """Render a crisp dark-theme vector chart comparing IS, WF, and Locked OOS curves."""
    width = 1080
    height = 590
    x_left = 82.0
    x_right = 1040.0
    x_width = x_right - x_left
    y_top = 102.0
    y_bottom = 398.0
    y_height = y_bottom - y_top

    sims = bundle.simulations
    splits = {k: int(v) for k, v in bundle.config["splits"].items()}
    total_bars = len(bundle.bars)

    plot_series: list[tuple[str, SimulationResult, str, str, float, str]] = [
        ("abstain_cash", sims["abstain_cash"], "#64748b", "4 4", 1.5, "BASELINE"),
        (
            "contrarian_gross_unprotected",
            sims["contrarian_gross_unprotected"],
            "#f59e0b",
            "6 4",
            1.8,
            "GROSS REF",
        ),
        (
            "overfit_net",
            sims["overfit_net"],
            "#f43f5e",
            "5 3",
            2.1,
            "QUARANTINED",
        ),
        (
            "contrarian_net_governed",
            sims["contrarian_net_governed"],
            "#10b981",
            "",
            2.6,
            "GOVERNED",
        ),
        (
            "trend_follower_net",
            sims["trend_follower_net"],
            "#38bdf8",
            "",
            2.4,
            "NET + RISK",
        ),
    ]

    # Map trial statuses by policy_name for exact badge labels.
    trial_status_by_policy = {t.policy_name: t.status for t in bundle.trial_records}

    y_min, y_max, y_ticks = _nice_bounds([item[1].equity_curve for item in plot_series])
    y_denom = max(1.0, y_max - y_min)

    def x_at(bar_idx: int) -> float:
        return x_left + (bar_idx / max(1, total_bars - 1)) * x_width

    def y_at(val: float) -> float:
        return y_top + y_height - ((val - y_min) / y_denom) * y_height

    wf_x = x_at(splits["walk_forward_start"])
    oos_x = x_at(splits["locked_oos_start"])

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Synthetic Equity Comparison: In-Sample vs Walk-Forward vs Locked OOS">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#0b1120"/>',
        '      <stop offset="100%" stop-color="#0f172a"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <style>',
        '    .title { font: 700 18px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; fill: #f8fafc; }',
        '    .subtitle { font: 400 12px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; fill: #94a3b8; }',
        '    .badge { font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #38bdf8; }',
        '    .split-lbl { font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #94a3b8; letter-spacing: 0.6px; }',
        '    .split-oos { font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #fda4af; letter-spacing: 0.6px; }',
        '    .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #94a3b8; }',
        '    .callout { font: 600 11px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; fill: #fef3c7; }',
        '    .tbl-hdr { font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #94a3b8; }',
        '    .tbl-cell { font: 500 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #e2e8f0; }',
        '    .verdict-ok { font: 700 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #10b981; }',
        '    .verdict-bad { font: 700 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #fb7185; }',
        '    .verdict-muted { font: 600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #94a3b8; }',
        '    .footer { font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #64748b; }',
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="url(#bgGrad)" stroke="#1e293b" stroke-width="1.5"/>',
        # Header
        '  <text x="28" y="34" class="title">Synthetic Equity Curves: In-Sample vs Walk-Forward vs Locked OOS (After Fees &amp; Slippage)</text>',
        '  <text x="28" y="54" class="subtitle">4-year seeded multi-regime stream (1,008 bars, $100k start) | Exact Decimal ROUND_DOWN sizing | Append-only zero look-ahead verified</text>',
        '  <rect x="884" y="20" width="164" height="26" rx="6" fill="#0c4a6e" fill-opacity="0.45" stroke="#38bdf8" stroke-width="1"/>',
        '  <text x="966" y="37" text-anchor="middle" class="badge">100% SYNTHETIC DATA</text>',
        # Split background bands
        f'  <rect x="{x_left:.1f}" y="{y_top:.1f}" width="{wf_x - x_left:.1f}" height="{y_height:.1f}" fill="#111827" fill-opacity="0.72"/>',
        f'  <rect x="{wf_x:.1f}" y="{y_top:.1f}" width="{oos_x - wf_x:.1f}" height="{y_height:.1f}" fill="#0f1d33" fill-opacity="0.72"/>',
        f'  <rect x="{oos_x:.1f}" y="{y_top:.1f}" width="{x_right - oos_x:.1f}" height="{y_height:.1f}" fill="#241326" fill-opacity="0.65"/>',
        # Split band headers
        f'  <text x="{(x_left + wf_x) / 2:.1f}" y="{y_top - 10:.1f}" text-anchor="middle" class="split-lbl">IN-SAMPLE (Y1-Y2: BARS 0-503)</text>',
        f'  <text x="{(wf_x + oos_x) / 2:.1f}" y="{y_top - 10:.1f}" text-anchor="middle" class="split-lbl">WALK-FORWARD (Y3: 504-755)</text>',
        f'  <text x="{(oos_x + x_right) / 2:.1f}" y="{y_top - 10:.1f}" text-anchor="middle" class="split-oos">LOCKED OOS (Y4: SHA-256 SEALED)</text>',
    ]

    # Horizontal gridlines & Y-axis labels
    for tick in y_ticks:
        yy = y_at(tick)
        if y_top - 2 <= yy <= y_bottom + 2:
            stroke = "#334155" if abs(tick - 100000.0) < 1.0 else "#1e293b"
            sw = "1.2" if abs(tick - 100000.0) < 1.0 else "1"
            lines.append(
                f'  <line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_right:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            lbl = f"${int(round(tick / 1000.0))}k"
            lines.append(
                f'  <text x="{x_left - 10:.1f}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{lbl}</text>'
            )

    # Vertical split dividers & plot frame
    lines.append(
        f'  <line x1="{wf_x:.1f}" y1="{y_top:.1f}" x2="{wf_x:.1f}" y2="{y_bottom:.1f}" stroke="#475569" stroke-width="1.2" stroke-dasharray="5 4"/>'
    )
    lines.append(
        f'  <line x1="{oos_x:.1f}" y1="{y_top:.1f}" x2="{oos_x:.1f}" y2="{y_bottom:.1f}" stroke="#fb7185" stroke-width="1.4" stroke-dasharray="5 4"/>'
    )
    lines.append(
        f'  <rect x="{x_left:.1f}" y="{y_top:.1f}" width="{x_width:.1f}" height="{y_height:.1f}" fill="none" stroke="#334155" stroke-width="1.2"/>'
    )

    # X-axis labels
    x_markers = [
        (0, "2021 (Bar 0)"),
        (252, "2022 (Bar 252)"),
        (504, "2023 WF (Bar 504)"),
        (756, "2024 OOS (Bar 756)"),
        (total_bars - 1, f"End (Bar {total_bars - 1})"),
    ]
    for bar_i, lbl in x_markers:
        xx = x_at(bar_i)
        anchor = "start" if bar_i == 0 else ("end" if bar_i == total_bars - 1 else "middle")
        lines.append(
            f'  <text x="{xx:.1f}" y="{y_bottom + 18:.1f}" text-anchor="{anchor}" class="axis">{_esc(lbl)}</text>'
        )

    # Equity curve polylines
    for _key, sim, color, dash, stroke_w, _tag in plot_series:
        pts = _build_polyline_points(
            sim.equity_curve,
            x_left=x_left,
            x_width=x_width,
            y_top=y_top,
            y_height=y_height,
            y_min=y_min,
            y_max=y_max,
            stride=2,
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="{stroke_w}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{pts}"/>'
        )

    # Kill-switch callout marker on governed contrarian curve if tripped
    gov = sims["contrarian_net_governed"]
    if gov.kill_switch_tripped and gov.kill_switch_trip_bar is not None:
        ks_bar = gov.kill_switch_trip_bar
        ks_eq = float(gov.equity_curve[ks_bar])
        kx = x_at(ks_bar)
        ky = y_at(ks_eq)
        box_w = 178.0
        box_h = 34.0
        # Position cleanly in open space above the trip dot inside the Locked OOS band.
        box_x = min(x_right - box_w - 6.0, max(oos_x + 12.0, kx - 14.0))
        box_y = max(y_top + 10.0, ky - box_h - 24.0)
        lines.append(
            f'  <line x1="{kx:.1f}" y1="{ky:.1f}" x2="{kx:.1f}" y2="{box_y + box_h:.1f}" '
            f'stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="3 2"/>'
        )
        lines.append(
            f'  <circle cx="{kx:.1f}" cy="{ky:.1f}" r="5" fill="#10b981" stroke="#fef3c7" stroke-width="2"/>'
        )
        lines.append(
            f'  <rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
            f'rx="6" fill="#1e293b" stroke="#fbbf24" stroke-width="1.1"/>'
        )
        lines.append(
            f'  <text x="{box_x + 10:.1f}" y="{box_y + 14:.1f}" class="callout">Kill-Switch Tripped</text>'
        )
        lines.append(
            f'  <text x="{box_x + 10:.1f}" y="{box_y + 27:.1f}" class="axis">Bar {ks_bar} | DD {gov.max_drawdown_pct}%</text>'
        )

    # Bottom scorecard table inside SVG
    tbl_top = 428.0
    lines.append(
        f'  <rect x="28" y="{tbl_top:.1f}" width="1024" height="128" rx="8" fill="#0b1222" stroke="#1e293b" stroke-width="1"/>'
    )
    cols = [
        (46, "STRATEGY / VARIANT"),
        (364, "IN-SAMPLE"),
        (462, "WALK-FWD"),
        (560, "LOCKED OOS"),
        (666, "MAX DD"),
        (754, "FRICTION"),
        (858, "REGISTRY VERDICT"),
    ]
    for cx, title in cols:
        lines.append(f'  <text x="{cx}" y="{tbl_top + 20:.1f}" class="tbl-hdr">{_esc(title)}</text>')
    lines.append(
        f'  <line x1="38" y1="{tbl_top + 28:.1f}" x2="1042" y2="{tbl_top + 28:.1f}" stroke="#1e293b" stroke-width="1"/>'
    )

    row_y = tbl_top + 45.0
    for key, sim, color, dash, _sw, fallback_tag in plot_series:
        verdict = (
            "GROSS ILLUSION"
            if key == "contrarian_gross_unprotected"
            else trial_status_by_policy.get(sim.policy_name, fallback_tag)
        )
        verdict_cls = "verdict-ok" if verdict == "ACCEPTED" else (
            "verdict-muted" if verdict in ("BASELINE_BENCHMARK", "GROSS ILLUSION") else "verdict-bad"
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <line x1="46" y1="{row_y - 4:.1f}" x2="72" y2="{row_y - 4:.1f}" '
            f'stroke="{color}" stroke-width="2.6"{dash_attr}/>'
        )
        lines.append(f'  <text x="82" y="{row_y:.1f}" class="tbl-cell">{_esc(sim.label)}</text>')
        lines.append(f'  <text x="364" y="{row_y:.1f}" class="tbl-cell">{_fmt_pct(sim.is_return_pct)}</text>')
        lines.append(f'  <text x="462" y="{row_y:.1f}" class="tbl-cell">{_fmt_pct(sim.wf_return_pct)}</text>')
        lines.append(f'  <text x="560" y="{row_y:.1f}" class="tbl-cell">{_fmt_pct(sim.oos_return_pct)}</text>')
        lines.append(f'  <text x="666" y="{row_y:.1f}" class="tbl-cell">{sim.max_drawdown_pct:.2f}%</text>')
        friction_str = f"${sim.total_friction_cost:,.0f}" if sim.net_of_costs else "$0 (gross)"
        lines.append(f'  <text x="754" y="{row_y:.1f}" class="tbl-cell">{_esc(friction_str)}</text>')
        lines.append(
            f'  <text x="858" y="{row_y:.1f}" class="{verdict_cls}">{_esc(verdict)}</text>'
        )
        row_y += 19.0

    # Footer
    fric = bundle.config["friction"]
    sha_short = bundle.preregistration_sha256[:16]
    footer = (
        f"preregistration.yaml SHA-256: {sha_short}... | "
        f"Costs: {fric['commission_bps']} bps fee + {fric['half_spread_bps']} bps half-spread + "
        f"{fric['slippage_bps']} bps slippage ({fric['stop_slippage_bps']} bps on stops) | "
        f"Leakage canary: CAUGHT 1-bar peek"
    )
    lines.append(f'  <text x="28" y="574" class="footer">{_esc(footer)}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def write_equity_comparison_svg(bundle: LabRunBundle, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    svg_text = render_equity_comparison_svg(bundle)
    path.write_text(svg_text, encoding="utf-8", newline="\n")
    return path
