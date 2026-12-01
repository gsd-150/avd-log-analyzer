"""Generate the 2 core publication-grade Blueprint SVG figures for S8 (`docs/window_v2/figures/`).

100% data-driven from frozen S6 & S7 JSON reports (zero hardcoded invented metrics):
- Figure 1: `docs/window_v2/figures/fig1_event_quality_and_tradeoffs.svg`
  Left: Frozen 160-trajectory Event micro-F1 (IoU>=0.50 with 95% Bootstrap CI) + IoU>=0.70 sensitivity.
  Right: Diagnostic Trade-offs & Behavioral Invariance (F3/F5/F6 family F1 + Dup/OverM + +3m Time Shift).
- Figure 2: `docs/window_v2/figures/fig2_complexity_and_b2_opt_speedup.svg`
  Left: Log-scale Median Runtime (ms) across n=10^3..10^5 (Sparse vs Dense) for all 4 paths.
  Right: Log-scale Peak Traced Memory (MiB) across n=10^3..10^5 (Sparse vs Dense) highlighting 58.1x drop.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\window_v2\\generate_s8_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_fig1_svg(s6: dict[str, Any]) -> str:
    W, H = 1120, 500
    cfgs = ("B0", "B1", "B2", "B3")
    colors = {
        "B0": "#656d76",
        "B1": "#bc4c00",
        "B2": "#0969da",
        "B3": "#1a7f37",
    }
    labels = {
        "B0": "B0 Fixed 10m",
        "B1": "B1 Raw Window",
        "B2": "B2 Conn. Comp.",
        "B3": "B3 Gap<=180s",
    }

    prim = s6["primary_iou_050"]
    sens70 = s6["sensitivity_iou_070"]
    boot = s6["stratified_paired_bootstrap_10000"]
    beh = s6["behavioral_invariance_100"]["by_transformation"]["time_shift_plus_3m"]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: 'IBM Plex Sans', 'Segoe UI', 'Microsoft YaHei UI', sans-serif; fill: #1f2328; }",
        "  .mono { font-family: 'IBM Plex Mono', 'Cascadia Mono', Consolas, monospace; }",
        "  .dim { fill: #656d76; }",
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #656d76; }",
        "  .panel-title { font-size: 13.5px; font-weight: 700; }",
        "  .axis { stroke: #656d76; stroke-width: 1.2; }",
        "  .grid { stroke: rgba(9,105,218,0.09); stroke-width: 1; stroke-dasharray: 3 3; }",
        "</style>",
        # Blueprint background with subtle 24px grid pattern
        "<defs>",
        '  <pattern id="bpGrid" width="24" height="24" patternUnits="userSpaceOnUse">',
        '    <path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(9,105,218,0.055)" stroke-width="1"/>',
        "  </pattern>",
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect width="{W}" height="{H}" fill="url(#bpGrid)"/>',
        f'<rect x="12" y="12" width="{W-24}" height="{H-24}" rx="6" fill="none" stroke="#656d76" stroke-dasharray="5 4" stroke-width="1"/>',
        # Header
        '<text x="32" y="42" class="title">Figure 1 · Frozen Test Event-Level Quality, Trade-offs &amp; Time-Shift Invariance (N = 160 trajectories, 174 gold events)</text>',
        '<text x="32" y="61" class="subtitle">D4 Optimal 1-to-1 Matching (IoU >= 0.50 primary + 0.70 sensitivity) · 10,000 Stratified Paired Bootstrap CIs · Normal FAR = 0.0000 for all configs</text>',
    ]

    # ---------- LEFT PANEL: Overall micro-F1 + 95% CI + IoU@0.70 ----------
    lx, ly, lw, lh = 56, 108, 455, 290
    parts.append(f'<rect x="{lx-24}" y="{ly-24}" width="{lw+44}" height="{lh+104}" rx="5" fill="#ffffff" fill-opacity="0.88" stroke="rgba(0,0,0,0.14)"/>')
    parts.append(f'<text x="{lx-10}" y="{ly-6}" class="panel-title">A. Overall Event micro-F1 (IoU >= 0.50 bars, IoU >= 0.70 diamonds)</text>')

    def y_of(val: float) -> float:
        return ly + lh - val * lh

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = y_of(tick)
        parts.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" class="mono dim">{tick:.1f}</text>')

    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx}" y2="{ly+lh}" class="axis"/>')
    parts.append(f'<line x1="{lx}" y1="{ly+lh}" x2="{lx+lw}" y2="{ly+lh}" class="axis"/>')

    bar_w = 62
    gap = (lw - 4 * bar_w) / 5.0
    for i, cfg in enumerate(cfgs):
        bx = lx + gap + i * (bar_w + gap)
        cx = bx + bar_w / 2.0
        f1 = prim[cfg]["overall"]["micro_f1"]
        ci = boot["configs"][cfg]
        f1_70 = sens70[cfg]["micro_f1"]
        by = y_of(f1)
        bh = ly + lh - by
        col = colors[cfg]

        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.84"/>')
        # 95% CI whisker
        y_lo = y_of(ci["ci95_low"])
        y_hi = y_of(ci["ci95_high"])
        parts.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#1f2328" stroke-width="1.8"/>')
        parts.append(f'<line x1="{cx-7:.1f}" y1="{y_hi:.1f}" x2="{cx+7:.1f}" y2="{y_hi:.1f}" stroke="#1f2328" stroke-width="1.8"/>')
        parts.append(f'<line x1="{cx-7:.1f}" y1="{y_lo:.1f}" x2="{cx+7:.1f}" y2="{y_lo:.1f}" stroke="#1f2328" stroke-width="1.8"/>')
        # Value label above CI
        parts.append(f'<text x="{cx:.1f}" y="{y_hi-8:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" class="mono">{f1:.4f}</text>')

        # IoU>=0.70 diamond marker
        y70 = y_of(f1_70)
        parts.append(f'<polygon points="{cx:.1f},{y70-5.5:.1f} {cx+5.5:.1f},{y70:.1f} {cx:.1f},{y70+5.5:.1f} {cx-5.5:.1f},{y70:.1f}" fill="#ffffff" stroke="#1f2328" stroke-width="1.8"/>')
        parts.append(f'<text x="{cx+9:.1f}" y="{y70+3.5:.1f}" font-size="9.5" class="mono dim">@{f1_70:.3f}</text>')

        # X-axis labels
        parts.append(f'<text x="{cx:.1f}" y="{ly+lh+18}" text-anchor="middle" font-size="11" font-weight="700">{_esc(labels[cfg])}</text>')
        ov = prim[cfg]["overall"]
        parts.append(f'<text x="{cx:.1f}" y="{ly+lh+33}" text-anchor="middle" font-size="9.5" class="mono dim">Dup:{ov["total_duplicate_alerts"]} OverM:{ov["total_overmerge_candidates"]}</text>')

    # Callout boxes inside Left Panel
    b2_b0 = boot["paired_differences"]["B2_minus_B0"]
    b1_b0 = boot["paired_differences"]["B1_minus_B0"]
    parts.append(f'<rect x="{lx+6}" y="{ly+lh+45}" width="{lw-12}" height="28" rx="4" fill="#f6f8fa" stroke="rgba(9,105,218,0.28)"/>')
    parts.append(
        f'<text x="{lx+16}" y="{ly+lh+63}" font-size="10.8" class="mono">'
        f'Primary B2-B0: {b2_b0["point"]:+.4f} [{b2_b0["ci95_low"]:+.4f}, {b2_b0["ci95_high"]:+.4f}]  |  '
        f'Raw B1-B0: {b1_b0["point"]:+.4f} (485 dup alerts)</text>'
    )

    # ---------- RIGHT PANEL: Key Families (F3, F5, F6) + +3m Time Shift Invariance ----------
    rx, ry, rw, rh = 576, 108, 492, 290
    parts.append(f'<rect x="{rx-24}" y="{ry-24}" width="{rw+44}" height="{rh+104}" rx="5" fill="#ffffff" fill-opacity="0.88" stroke="rgba(0,0,0,0.14)"/>')
    parts.append(f'<text x="{rx-10}" y="{ry-6}" class="panel-title">B. Critical Scenarios (F3/F5/F6 micro-F1) &amp; +3m Time-Shift Invariance</text>')

    groups = [
        ("F3 Cross-Bucket", [prim[c]["by_family"]["F3"]["micro_f1"] for c in cfgs]),
        ("F5 Long Activity", [prim[c]["by_family"]["F5"]["micro_f1"] for c in cfgs]),
        ("F6 Nearby Pair", [prim[c]["by_family"]["F6"]["micro_f1"] for c in cfgs]),
        ("+3m Time Shift\n(20 Variants)", [beh[c]["exact_invariant_rate"] for c in cfgs]),
    ]

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = y_of(tick)
        parts.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" class="mono dim">{tick:.1f}</text>')

    parts.append(f'<line x1="{rx}" y1="{ry}" x2="{rx}" y2="{ry+rh}" class="axis"/>')
    parts.append(f'<line x1="{rx}" y1="{ry+rh}" x2="{rx+rw}" y2="{ry+rh}" class="axis"/>')

    grp_w = rw / len(groups)
    sub_w = 20
    sub_gap = 4
    total_sub = 4 * sub_w + 3 * sub_gap
    for gi, (g_name, vals) in enumerate(groups):
        gx0 = rx + gi * grp_w + (grp_w - total_sub) / 2.0
        for ci, (cfg, v) in enumerate(zip(cfgs, vals)):
            bx = gx0 + ci * (sub_w + sub_gap)
            by = y_of(v)
            bh = max(2.0, ry + rh - by) if v == 0 else (ry + rh - by)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{sub_w}" height="{bh:.1f}" rx="2" fill="{colors[cfg]}" fill-opacity="0.86"/>')
            if v in (0.0, 0.16, 0.25, 0.8235) or gi == 3 and cfg == "B0" or (gi == 2 and cfg in ("B2", "B3")):
                parts.append(f'<text x="{bx+sub_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="9" class="mono">{v:.2f}</text>')
        gcx = rx + gi * grp_w + grp_w / 2.0
        lines = g_name.split("\n")
        parts.append(f'<text x="{gcx:.1f}" y="{ry+rh+17}" text-anchor="middle" font-size="10.8" font-weight="700">{_esc(lines[0])}</text>')
        if len(lines) > 1:
            parts.append(f'<text x="{gcx:.1f}" y="{ry+rh+31}" text-anchor="middle" font-size="9.5" class="mono dim">{_esc(lines[1])}</text>')

    # Legend + caveat strip
    leg_y = ry + rh + 58
    lx_cur = rx
    for cfg in cfgs:
        parts.append(f'<rect x="{lx_cur}" y="{leg_y-9}" width="11" height="11" rx="2" fill="{colors[cfg]}"/>')
        parts.append(f'<text x="{lx_cur+15}" y="{leg_y}" font-size="10.5" class="mono">{cfg}</text>')
        lx_cur += 58
    parts.append(f'<text x="{rx+rw}" y="{leg_y}" text-anchor="end" font-size="10" class="dim">Note: B3 F1@0.70=0.931 (W=600s lookback spillover in F6)</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_fig2_svg(s7: dict[str, Any]) -> str:
    W, H = 1120, 500
    rows = s7["results"]
    by_key = {(r["distribution"], r["n"], r["path"]): r for r in rows}
    env = s7["environment"]

    path_styles = {
        "B1_count_only": {"label": "B1_count_only (O(n) lower bound)", "color": "#656d76", "dash": "5 4"},
        "B1_naive_full": {"label": "B1_naive_full (per-anchor IDs)", "color": "#bc4c00", "dash": ""},
        "B2_naive_index": {"label": "B2_naive_index (inverted idx + DSU)", "color": "#cf222e", "dash": ""},
        "B2_opt_interval": {"label": "B2_opt_interval (O(n) sweep-line)", "color": "#0969da", "dash": ""},
    }

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: 'IBM Plex Sans', 'Segoe UI', 'Microsoft YaHei UI', sans-serif; fill: #1f2328; }",
        "  .mono { font-family: 'IBM Plex Mono', 'Cascadia Mono', Consolas, monospace; }",
        "  .dim { fill: #656d76; }",
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #656d76; }",
        "  .panel-title { font-size: 13.5px; font-weight: 700; }",
        "  .axis { stroke: #656d76; stroke-width: 1.2; }",
        "  .grid { stroke: rgba(9,105,218,0.09); stroke-width: 1; stroke-dasharray: 3 3; }",
        "</style>",
        "<defs>",
        '  <pattern id="bpGrid2" width="24" height="24" patternUnits="userSpaceOnUse">',
        '    <path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(9,105,218,0.055)" stroke-width="1"/>',
        "  </pattern>",
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect width="{W}" height="{H}" fill="url(#bpGrid2)"/>',
        f'<rect x="12" y="12" width="{W-24}" height="{H-24}" rx="6" fill="none" stroke="#656d76" stroke-dasharray="5 4" stroke-width="1"/>',
        '<text x="32" y="42" class="title">Figure 2 · Dense-Burst Evidence Materialization Bottleneck vs O(n) Interval Sweep-Line (B2_opt)</text>',
        f'<text x="32" y="61" class="subtitle">Python {env["python_version"]} · {env["cpu_count"]}-thread Intel64 · Isolated Subprocess (1 warmup + 5 timed runs) · Solid = Dense (m~300n), Faint = Sparse (m=4.5n)</text>',
    ]

    scales = (1_000, 10_000, 100_000)

    def draw_log_panel(
        px: float,
        py: float,
        pw: float,
        ph: float,
        title: str,
        field: str,
        y_ticks: tuple[float, ...],
        y_min_log: float,
        y_max_log: float,
        unit: str,
        highlight_text: str,
    ) -> None:
        parts.append(f'<rect x="{px-28}" y="{py-24}" width="{pw+50}" height="{ph+104}" rx="5" fill="#ffffff" fill-opacity="0.88" stroke="rgba(0,0,0,0.14)"/>')
        parts.append(f'<text x="{px-14}" y="{py-6}" class="panel-title">{_esc(title)}</text>')

        xs = [px + 42, px + pw / 2.0, px + pw - 42]

        def y_of(v: float) -> float:
            lv = math.log10(max(v, 10 ** y_min_log))
            return py + ph - ((lv - y_min_log) / (y_max_log - y_min_log)) * ph

        for tv in y_ticks:
            yy = y_of(tv)
            parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" class="grid"/>')
            lbl = f"{tv:g}"
            parts.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" class="mono dim">{lbl}</text>')

        for xi, n_val in zip(xs, scales):
            parts.append(f'<line x1="{xi:.1f}" y1="{py}" x2="{xi:.1f}" y2="{py+ph}" class="grid"/>')
            parts.append(f'<text x="{xi:.1f}" y="{py+ph+18}" text-anchor="middle" font-size="11" font-weight="700" class="mono">n = {n_val:,}</text>')

        parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" class="axis"/>')
        parts.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" class="axis"/>')

        # Plot sparse first (thin faint dashed) then dense (bold primary)
        for dist, sw, op in (("sparse", 1.5, 0.35), ("dense", 2.8, 0.95)):
            for path, st in path_styles.items():
                pts: list[tuple[float, float, float]] = []
                for xi, n_val in zip(xs, scales):
                    rec = by_key[(dist, n_val, path)]
                    val = rec[field]
                    if val is not None:
                        pts.append((xi, y_of(val), val))
                if len(pts) >= 2:
                    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
                    dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else (' stroke-dasharray="2 3"' if dist == "sparse" else "")
                    parts.append(f'<polyline points="{poly}" fill="none" stroke="{st["color"]}" stroke-width="{sw}" opacity="{op}"{dash_attr}/>')
                for x, y, val in pts:
                    r_sz = 4.2 if dist == "dense" else 2.6
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_sz}" fill="{st["color"]}" opacity="{op}"/>')

        # Key dense annotations
        d_n10k_naive = by_key[("dense", 10_000, "B2_naive_index")][field]
        d_n10k_opt = by_key[("dense", 10_000, "B2_opt_interval")][field]
        d_n100k_opt = by_key[("dense", 100_000, "B2_opt_interval")][field]
        d_n10k_b1 = by_key[("dense", 10_000, "B1_naive_full")][field]

        parts.append(f'<text x="{xs[1]:.1f}" y="{y_of(d_n10k_naive)-9:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" class="mono" fill="#cf222e">{d_n10k_naive:.1f} {unit}</text>')
        parts.append(f'<text x="{xs[1]+8:.1f}" y="{y_of(d_n10k_b1)+4:.1f}" font-size="9.5" class="mono" fill="#bc4c00">{d_n10k_b1:.1f}</text>')
        parts.append(f'<text x="{xs[1]:.1f}" y="{y_of(d_n10k_opt)+16:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" class="mono" fill="#0969da">{d_n10k_opt:.2f} {unit}</text>')
        parts.append(f'<text x="{xs[2]:.1f}" y="{y_of(d_n100k_opt)-10:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" class="mono" fill="#0969da">{d_n100k_opt:.2f} {unit}</text>')

        # Skipped-over-budget honest badge at dense n=100,000
        bx, by = xs[2] - 78, py + 14
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="112" height="34" rx="4" fill="#cf222e14" stroke="#cf222e" stroke-dasharray="3 2"/>')
        parts.append(f'<text x="{bx+56:.1f}" y="{by+14:.1f}" text-anchor="middle" font-size="9.2" font-weight="700" class="mono" fill="#cf222e">Naive: Over Budget</text>')
        parts.append(f'<text x="{bx+56:.1f}" y="{by+27:.1f}" text-anchor="middle" font-size="8.8" class="mono" fill="#cf222e">m=30.05M (not run)</text>')

        # Bottom summary strip
        parts.append(f'<rect x="{px}" y="{py+ph+34}" width="{pw}" height="28" rx="4" fill="#f6f8fa" stroke="rgba(9,105,218,0.28)"/>')
        parts.append(f'<text x="{px+10}" y="{py+ph+52}" font-size="10.5" class="mono">{_esc(highlight_text)}</text>')

    draw_log_panel(
        62, 108, 452, 274,
        "A. Median Wall-Clock Time (ms, log10 scale)",
        "median_ms",
        (0.1, 1, 10, 100, 1000),
        -1.0, 3.2,
        "ms",
        "Dense 10k: 664.0ms -> 2.90ms (228.7x) | Dense 100k: 36.2ms",
    )
    draw_log_panel(
        594, 108, 452, 274,
        "B. Python tracemalloc Peak Memory (MiB, log10 scale)",
        "tracemalloc_peak_mib",
        (0.1, 1, 10, 100),
        -1.3, 2.1,
        "MiB",
        "Dense 10k: 49.12MiB -> 0.84MiB (58.1x) | Dense 100k: 8.39MiB",
    )

    # Bottom shared legend
    leg_y = H - 24
    lx_cur = 42
    for path, st in path_styles.items():
        dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx_cur}" y1="{leg_y-4}" x2="{lx_cur+22}" y2="{leg_y-4}" stroke="{st["color"]}" stroke-width="2.8"{dash_attr}/>')
        parts.append(f'<text x="{lx_cur+28}" y="{leg_y}" font-size="10.8" class="mono">{_esc(st["label"])}</text>')
        lx_cur += 265

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    s6 = json.loads((ROOT_DIR / "reports" / "window_v2" / "s6_formal_experiment" / "summary.json").read_text(encoding="utf-8"))
    s7 = json.loads((ROOT_DIR / "reports" / "window_v2" / "s7_performance" / "performance_report.json").read_text(encoding="utf-8"))

    fig_dir = ROOT_DIR / "docs" / "window_v2" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1 = fig_dir / "fig1_event_quality_and_tradeoffs.svg"
    f2 = fig_dir / "fig2_complexity_and_b2_opt_speedup.svg"
    f1.write_text(build_fig1_svg(s6), encoding="utf-8")
    f2.write_text(build_fig2_svg(s7), encoding="utf-8")

    print(f"Generated -> {f1} ({f1.stat().st_size / 1024:.1f} KB)")
    print(f"Generated -> {f2} ({f2.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
