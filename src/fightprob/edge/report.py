"""A self-contained HTML report of one run: no network, no external scripts."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from decimal import Decimal
from html import escape
from typing import Any

from fightprob.edge.domain import SIMULATION_LABEL, Decision
from fightprob.edge.experiment import Run, candidate_rows
from fightprob.edge.metrics import DEFINITIONS

LIMITATIONS = (
    "Fills are modelled from displayed quotes. Queue position, hidden liquidity and other "
    "traders reacting to the same quote are not modelled.",
    "A candidate is a theoretical discrepancy under one configuration, not an order or a trade.",
    "The two legs are assumed to arrive together after one fixed delay.",
    "A residual position is held and valued at the average of the venues' latest fresh mids; "
    "it is never unwound.",
    "Ground-truth labels on synthetic data assume the default costs.",
    "Simulated results on past or generated data say nothing certain about future results.",
)

_CSS = """
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--surface-2:#f0efec;--text-primary:#0b0b0b;
--text-secondary:#52514e;--grid:#e3e2de;--series-1:#2a78d6;--warn:#8a5a00}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface-1:#1a1a19;--surface-2:#262624;--text-primary:#fff;
--text-secondary:#c3c2b7;--grid:#383835;--series-1:#3987e5;--warn:#fab219}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#1a1a19;--surface-2:#262624;
--text-primary:#fff;--text-secondary:#c3c2b7;--grid:#383835;--series-1:#3987e5;--warn:#fab219}
body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);padding:24px 16px 48px;
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:920px;margin:0 auto}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 8px}
p,li{max-width:72ch}.muted{color:var(--text-secondary)}
.banner{border:1px solid var(--warn);border-left-width:6px;padding:8px 12px;margin:0 0 20px;
font-weight:600}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
.tile{background:var(--surface-2);border-radius:8px;padding:12px}
.tile b{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.tile span{color:var(--text-secondary);font-size:13px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;margin:8px 0}
th,td{text-align:left;padding:4px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}td.n,th.n{text-align:right}
figure{margin:16px 0;position:relative}figcaption{font-weight:600;margin-bottom:4px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--text-secondary);font-size:11px}
.axis{stroke:var(--grid);stroke-width:1}.zero{stroke:var(--text-secondary);stroke-width:1}
.line{fill:none;stroke:var(--series-1);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.hair{stroke:var(--text-secondary);stroke-width:1;visibility:hidden}
.dot{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2;visibility:hidden}
.tip{position:absolute;top:22px;right:0;background:var(--surface-2);border-radius:6px;
padding:6px 10px;font-size:13px;visibility:hidden;font-variant-numeric:tabular-nums}
.tip b{display:block;font-size:15px}svg:focus{outline:2px solid var(--series-1);outline-offset:2px}
details{margin:6px 0}summary{cursor:pointer;color:var(--text-secondary)}
"""

_JS = """
for (const svg of document.querySelectorAll('svg[data-points]')) {
  const pts = JSON.parse(svg.dataset.points), fig = svg.closest('figure');
  const hair = svg.querySelector('.hair'), dot = svg.querySelector('.dot');
  const tip = fig.querySelector('.tip');
  const strong = tip.querySelector('b'), sub = tip.querySelector('span');
  let at = pts.length - 1;
  const show = (i) => {
    at = Math.max(0, Math.min(pts.length - 1, i));
    const p = pts[at];
    hair.setAttribute('x1', p.px); hair.setAttribute('x2', p.px);
    dot.setAttribute('cx', p.px); dot.setAttribute('cy', p.py);
    strong.textContent = p.v + ' ' + svg.dataset.unit;
    sub.textContent = 't = ' + p.t + ' s';
    for (const el of [hair, dot, tip]) el.style.visibility = 'visible';
  };
  const hide = () => { for (const el of [hair, dot, tip]) el.style.visibility = 'hidden'; };
  svg.addEventListener('pointermove', (event) => {
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * svg.viewBox.baseVal.width;
    let best = 0;
    for (let i = 0; i < pts.length; i++) if (pts[i].px <= x) best = i;
    show(best);
  });
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('focus', () => show(at));
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft') show(at - 1);
    if (event.key === 'ArrowRight') show(at + 1);
  });
}
"""


def _number(value: Any, places: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool | int):
        return f"{value:,}"
    if isinstance(value, Decimal | float):
        return f"{float(value):,.{places}f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]], numeric: int = 0) -> str:
    """An HTML table; the last `numeric` columns are right-aligned numbers."""
    first_number = len(headers) - numeric

    def cell(tag: str, index: int, value: Any) -> str:
        style = ' class="n"' if index >= first_number else ""
        text = value if isinstance(value, str) else _number(value)
        return f"<{tag}{style}>{escape(text)}</{tag}>"

    head = "".join(cell("th", index, header) for index, header in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(cell("td", index, value) for index, value in enumerate(row)) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def _ticks(low: float, high: float, target: int = 4) -> list[float]:
    """Round tick values covering [low, high]."""
    span = (high - low) or 1.0
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    first = math.floor(low / step) * step
    ticks = [first + index * step for index in range(int((high - first) / step) + 2)]
    return [0.0 if abs(tick) < step / 1e6 else tick for tick in ticks]


def _step_chart(points: Sequence[tuple[float, float]], title: str, unit: str) -> str:
    """A step line of a value against seconds since the start of the dataset."""
    width, height, left, right, top, bottom = 720, 240, 64, 16, 12, 34
    xs, ys = [x for x, _ in points], [y for _, y in points]
    ticks = _ticks(min(*ys, 0.0), max(*ys, 0.0))
    low, high = ticks[0], ticks[-1]
    x_span = (xs[-1] - xs[0]) or 1.0

    def px(x: float) -> float:
        return left + (x - xs[0]) / x_span * (width - left - right)

    def py(y: float) -> float:
        return top + (high - y) / ((high - low) or 1.0) * (height - top - bottom)

    path = f"M{px(xs[0]):.1f},{py(ys[0]):.1f}"
    for (x, y), previous in zip(points[1:], ys, strict=False):
        path += f"H{px(x):.1f}" if y == previous else f"H{px(x):.1f}V{py(y):.1f}"
    grid = "".join(
        f'<line class="{"zero" if tick == 0 else "axis"}" x1="{left}" x2="{width - right}" '
        f'y1="{py(tick):.1f}" y2="{py(tick):.1f}"/>'
        f'<text x="{left - 8}" y="{py(tick) + 4:.1f}" text-anchor="end">{_number(tick)}</text>'
        for tick in ticks
    )
    x_labels = "".join(
        f'<text x="{px(x):.1f}" y="{height - 14}" text-anchor="middle">{_number(x, 1)}</text>'
        for x in (xs[0], xs[0] + x_span / 2, xs[-1])
    )
    data = [
        {"px": round(px(x), 1), "py": round(py(y), 1), "t": _number(x, 3), "v": _number(y)}
        for x, y in points
    ]
    rows = [(_number(x, 3), y) for x, y in points]
    return (
        f"<figure><figcaption>{escape(title)}</figcaption>"
        f'<div class="tip" role="status"><b></b><span></span></div>'
        f'<svg viewBox="0 0 {width} {height}" role="img" tabindex="0" '
        f'aria-label="{escape(title)}. Use the left and right arrow keys to read values." '
        f'data-unit="{escape(unit)}" data-points="{escape(json.dumps(data))}">'
        f"{grid}{x_labels}"
        f'<text x="{width - right}" y="{height - 2}" text-anchor="end">'
        f"seconds since the start of the dataset</text>"
        f'<text x="4" y="10">{escape(unit)}</text>'
        f'<path class="line" d="{path}"/>'
        f'<line class="hair" y1="{top}" y2="{height - bottom}"/><circle class="dot" r="4"/>'
        f"</svg><details><summary>Show these values as a table</summary>"
        f"{_table(['seconds', unit], rows, numeric=2)}</details></figure>"
    )


def _curves(run: Run) -> str:
    equity = run.result.equity
    start, end = run.dataset.time_start, run.dataset.time_end
    if not equity or start is None or end is None:
        return (
            "<p><strong>No simulated fills.</strong> Nothing was bought or sold in this run, "
            "so there is no equity curve to draw.</p>"
        )
    currency = run.result.currency or "currency"
    points = [(0.0, 0.0)] + [
        ((when - start).total_seconds(), float(value)) for when, value in equity
    ]
    points.append((max((end - start).total_seconds(), points[-1][0]), points[-1][1]))
    peak, drawdown = 0.0, []
    for seconds, value in points:
        peak = max(peak, value)
        drawdown.append((seconds, peak - value))
    return _step_chart(points, "Net simulated P&L, marked to market", currency) + _step_chart(
        drawdown, "Drawdown from the running peak", currency
    )


def _examples(run: Run) -> str:
    rows = candidate_rows(run)
    columns = [
        "event_time", "buy_venue_id", "sell_venue_id", "buy_ask", "sell_bid", "quantity",
        "gross_pnl", "buy_fee", "sell_fee", "buy_slippage", "sell_slippage", "net_pnl",
        "reason_codes", "order_status",
    ]  # fmt: skip
    parts = []
    for heading, wanted in (
        ("Candidate examples", {Decision.COST_ADJUSTED_CANDIDATE.value}),
        (
            "Rejection examples",
            {Decision.REJECTED_DATA_QUALITY.value, Decision.COST_ERASED_EDGE.value},
        ),
    ):
        chosen = [row for row in rows if row["decision"] in wanted][:5]
        parts.append(f"<h2>{heading}</h2>")
        if not chosen:
            parts.append('<p class="muted">None in this run.</p>')
            continue
        body = [
            [str(row[name] if row[name] is not None else "") for name in columns] for row in chosen
        ]
        parts.append(_table([name.replace("_", " ") for name in columns], body))
    return "".join(parts)


def _sensitivity(run: Run) -> str:
    if run.sensitivity is None:
        return ""
    cost = [
        (str(r["fee_scale"]), str(r["slippage_bps_per_leg"]), r["candidate_observations"],
         r["orders"], r["net_simulated_pnl"], r["max_drawdown"])
        for r in run.sensitivity["cost"]
    ]  # fmt: skip
    latency = [
        (str(r["latency_ms"]), r["candidate_observations"], r["orders"], r["fill_rate"],
         r["net_simulated_pnl"], r["max_drawdown"])
        for r in run.sensitivity["latency"]
    ]  # fmt: skip
    return (
        "<h2>Sensitivity</h2>"
        f'<p class="muted">{run.sensitivity["combinations_run"]} parameter combinations were '
        "run; all are shown and none was selected. Fee scale multiplies every modelled fee.</p>"
        + _table(
            [
                "fee scale",
                "slippage bps per leg",
                "candidates",
                "orders",
                "net simulated P&L",
                "max drawdown",
            ],
            cost,
            numeric=4,
        )  # fmt: skip
        + _table(
            [
                "latency ms",
                "candidates",
                "orders",
                "fill rate",
                "net simulated P&L",
                "max drawdown",
            ],
            latency,
            numeric=5,
        )  # fmt: skip
    )


def _holdout(run: Run) -> str:
    if run.holdout is None:
        return ""
    names = ("candidate_observations", "candidate_episodes", "orders", "fill_rate",
             "net_simulated_pnl", "max_drawdown")  # fmt: skip
    rows = [
        (name.replace("_", " "), run.holdout["development"][name], run.holdout["holdout"][name])
        for name in names
    ]
    return (
        "<h2>Chronological hold-out</h2>"
        f'<p class="muted">{escape(run.holdout["note"])}. Split at '
        f"{escape(run.holdout['split_at'].isoformat())}.</p>"
        + _table(["metric", "development (earlier)", "hold-out (later)"], rows, numeric=2)
    )


def render(run: Run) -> str:
    """The run as one HTML document."""
    metrics, dataset = run.metrics, run.dataset
    currency = run.result.currency or ""
    tiles = [
        (
            "Net simulated P&L" + (f" ({currency})" if currency else ""),
            metrics["net_simulated_pnl"],
        ),
        ("Max drawdown", metrics["max_drawdown"]),
        ("Candidate observations", metrics["candidate_observations"]),
        ("Candidate episodes", metrics["candidate_episodes"]),
        ("Simulated orders", metrics["orders"]),
        ("Fill rate", metrics["fill_rate"]),
    ]
    found = metrics["candidate_observations"]
    summary = (
        f"The detector made {metrics['pair_evaluations']:,} comparisons over "
        f"{metrics['quotes_replayed']:,} quotes and classified {found:,} as cost-adjusted "
        f"candidates, in {metrics['candidate_episodes']:,} episodes. "
        if found
        else f"<strong>No cost-adjusted candidates were found</strong> in "
        f"{metrics['pair_evaluations']:,} comparisons over {metrics['quotes_replayed']:,} quotes. "
    )
    detection = metrics.get("detection")
    quality = ""
    if detection and detection["truth_intervals"]:
        quality = (
            f"Against the {detection['truth_intervals']} injected opportunity interval(s): "
            f"precision {_number(detection['precision'], 3)} "
            f"({detection['flagged_inside_truth']} of {detection['flagged_observations']} flagged "
            f"observations inside an interval), recall {_number(detection['recall'], 3)}."
        )
    headline = [(k.replace("_", " "), v) for k, v in metrics.items() if k in DEFINITIONS]
    config = [(key, json.dumps(value)) for key, value in run.config.to_json().items()]
    provenance = [
        ("dataset id", dataset.dataset_id),
        ("source type", dataset.source_type.value),
        ("accepted quotes", f"{dataset.row_count:,}"),
        ("rejected records", f"{dataset.rejected_count:,} {dataset.rejected_counts or ''}"),
        ("time range", f"{dataset.time_start} to {dataset.time_end}"),
        ("sha256", dataset.sha256),
        ("seed", str(dataset.seed)),
        ("provenance", json.dumps(dataset.provenance)),
        ("run id", run.run_id),
        ("code version", run.code_version),
        ("created / completed", f"{run.created_at.isoformat()} / {run.completed_at.isoformat()}"),
    ]
    counts = [(name, count) for name, count in metrics["decision_counts"].items()]
    reasons = [(name, count) for name, count in metrics["reason_counts"].items()]
    definitions = [
        (name.replace("_", " "), unit, text) for name, (unit, text) in DEFINITIONS.items()
    ]
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(run.name)}</title><style>{_CSS}</style></head>"
        '<body><div class="viz-root"><main>'
        f'<p class="banner" role="note">{escape(SIMULATION_LABEL)}</p>'
        f"<h1>{escape(run.name)}</h1>"
        f'<p class="muted">{escape(dataset.name)} · {escape(dataset.source_type.value)} data</p>'
        f"<h2>Summary</h2><p>{summary}{quality}</p>"
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><b>{_number(v)}</b><span>{escape(k)}</span></div>' for k, v in tiles
        )
        + "</div>"
        + _curves(run)
        + "<h2>Performance</h2>"
        + _table(["metric", "value"], headline, numeric=1)
        + "<h2>Decisions</h2>"
        + _table(["decision", "evaluations"], counts, numeric=1)
        + (_table(["data-quality reason", "evaluations"], reasons, numeric=1) if reasons else "")
        + _examples(run)
        + _sensitivity(run)
        + _holdout(run)
        + "<h2>Dataset and run provenance</h2>"
        + _table(["field", "value"], provenance)
        + "<h2>Configuration</h2>"
        + _table(["parameter", "value"], config)
        + "<h2>Methodology</h2>"
        "<p>Quotes are replayed in order of event time, source sequence and id. Each new quote "
        "is compared with every other venue's latest quote for the same instrument, in both "
        "directions: buy at one ask, sell at the other bid. A pair must share a currency, be "
        "within the age and time-skew limits, have the needed side with a displayed size, and "
        "not be a crossed book. Quantity is the smallest of the two displayed sizes and the "
        "configured maximum. Net is gross minus the fee and slippage of each leg. A candidate "
        "becomes a two-leg simulated order that arrives after the configured delay and fills "
        "against what each venue displays then, never against a later quote.</p>"
        + _table(["metric", "unit", "definition"], definitions)
        + "<h2>Known limitations</h2><ul>"
        + "".join(f"<li>{escape(item)}</li>" for item in LIMITATIONS)
        + "</ul>"
        '<p class="muted">Machine-readable copy: <a href="summary.json">summary.json</a>, '
        '<a href="candidates.csv">candidates.csv</a>, <a href="fills.csv">fills.csv</a>.</p>'
        f"</main></div><script>{_JS}</script></body></html>"
    )
