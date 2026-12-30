"""reference-comparison.html: the reported flows against joint MCMC, from the summary numbers in paper/numbers/results.tex.

Stdlib only; run from the repo root:
    uv run --frozen --no-sync python reports/posterior-eval/reference-comparison/scripts/build_page.py
"""

import json
import re
from pathlib import Path

REPORT = Path(__file__).parents[1]
NUMBERS = Path(__file__).parents[4] / "paper/numbers/results.tex"
COUNTS = {"narrow": (2, 4, 8), "full": (4, 8, 16)}
WORD = {2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen"}
PARAMETERS = ("f0", "fdot", "amp", "ra", "dec", "inc")

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flow against joint MCMC</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --snr1: #86b6ef; --snr2: #2a78d6; --snr3: #0d366b; --c1: #2a78d6; --c2: #eb6834; --ref: #898781;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --snr1: #256abf; --snr2: #5598e7; --snr3: #cde2fb; --c1: #3987e5; --c2: #d95926; --ref: #898781;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 2px; }
h3 { font-size: 13px; font-weight: 600; margin: 0 0 4px; }
.sub { color: var(--ink-2); margin: 0 0 20px; max-width: 76ch; }
.note { color: var(--ink-2); font-size: 13px; margin: 4px 0 12px; max-width: 95ch; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; min-width: 0; }
.seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin-bottom: 12px; }
.seg button { font: inherit; font-size: 13px; padding: 5px 12px; border: 0; background: transparent; color: var(--ink-2); cursor: pointer; }
.seg button + button { border-left: 1px solid var(--border); }
.seg button[aria-pressed="true"] { background: var(--ink); color: var(--page); }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 10px; height: 10px; border-radius: 50%; border: 2px solid; }
.halves { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr)); gap: 24px; }
.halves > div { min-width: 0; }
svg { display: block; width: 100%; overflow: visible; }
svg text { font-size: 12px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg text.lbl { fill: var(--ink-2); }
svg text.head { fill: var(--ink); font-weight: 600; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; width: 100%; }
th, td { padding: 3px 8px; text-align: right; white-space: nowrap; border-bottom: 1px solid var(--grid); }
th { color: var(--ink-2); font-weight: 500; }
td:first-child, th:first-child { text-align: left; }
summary { cursor: pointer; font-weight: 600; }
.means ul { margin: 6px 0 0; padding-left: 20px; max-width: 88ch; }
.means li { margin: 6px 0; }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--page); font-size: 12px; padding: 5px 9px; border-radius: 6px; display: none; z-index: 10; max-width: 300px; }
#err { display: none; background: #c62828; color: #fff; padding: 8px 16px; font-size: 13px; }
</style>
</head>
<body>
<div id="err"></div><div id="tip"></div>
<main>
<h1>How close does the flow get to MCMC?</h1>
<p class="sub">Six trained flows, one per frequency band and number of sources S, against joint MCMC chains on the same 128 simulated windows each. __HEADLINE__</p>

<div class="card">
  <h2>How much wider than MCMC is the flow?</h2>
  <p class="note">Flow posterior width over MCMC width, median over the sources in each SNR range. 1 is a perfect match. Hollow points rest on fewer than 10 sources.</p>
  <div class="seg" id="param"></div>
  <div class="legend snr"></div>
  <div id="p-width"></div>
</div>

<div class="card">
  <h2>Does the flow pin down each source?</h2>
  <div class="halves">
    <div><h3>Sources found</h3>
      <p class="note">Share of sources whose f₀ posterior is narrower than one frequency bin.</p>
      <div class="legend snr"></div><div id="p-found"></div></div>
    <div><h3>Draws in the wrong place</h3>
      <p class="note">Share of f₀ draws at SNR ≥ 15 farther from the MCMC median than 5 MCMC widths (and at least half a bin).</p>
      <div class="legend" id="lg-off"></div><div id="p-off"></div></div>
  </div>
</div>

<div class="card">
  <h2>Where does the full band fail?</h2>
  <p class="note">Loud sources only (SNR ≥ 40), f₀ width over MCMC width. The network first reads a rough Gaussian frame off the data (hollow), then the flow narrows it (filled). Above __SPLIT__ mHz the frame starts wider and the flow narrows it far less. On the right, the share of sources found (f₀ narrower than one bin).</p>
  <div class="legend" id="lg-frame"></div>
  <div id="p-frame"></div>
</div>

<div class="card">
  <h2>What makes the narrow band harder?</h2>
  <p class="note">f₀ width over MCMC width at SNR ≥ 7, by distance to the nearest other source in the window. Neighbours within a few bins overlap.</p>
  <div class="legend" id="lg-sep"></div>
  <div id="p-sep"></div>
</div>

<div class="card">
  <h2>Would a calibration check have caught this?</h2>
  <p class="note">Each point is one model and SNR range: how often the truth lands in the flow's 68% interval, against how much too wide the flow is in f₀. Coverage averages all eight coordinates, after matching sources to the truth. Hollow points rest on fewer than 10 sources.</p>
  <div class="legend" id="lg-cover"></div>
  <div id="p-cover"></div>
</div>

<div class="card means">
  <h2>What this means</h2>
  __MEANS__
</div>

<details class="card"><summary>All numbers</summary><div class="scroll" id="table"></div></details>
</main>
<script>
window.onerror = (msg, src, line) => { const e = document.getElementById("err"); e.style.display = "block"; e.textContent = `Page error: ${msg} (line ${line})`; };
const D = __DATA__;
const NAMES = {f0: "f₀", fdot: "log ḟ", amp: "log A", ra: "right ascension", dec: "declination", inc: "sin ι"};
const SNR = [["SNR 7–15", "var(--snr1)"], ["SNR 15–40", "var(--snr2)"], ["SNR ≥ 40", "var(--snr3)"]];
const BANDS = [["narrow", "Narrow band, 1–3 mHz"], ["full", "Full band, 0.1–16 mHz"]];
const FEW = 10;
let param = "f0";
const $ = id => document.getElementById(id);
const times = v => (v >= 10 ? v.toFixed(0) : v >= 2 ? v.toFixed(1) : v.toFixed(2)) + "×";
const percent = v => Math.round(100 * v) + "%";
const models = band => D.models.filter(m => m.band === band);
const legend = (items) => items.map(([name, color, hollow]) => `<span><i style="border-color:${color};background:${hollow ? "transparent" : color}"></i>${name}</span>`).join("");
const text = (x, y, s, anchor = "middle", cls = "") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${s}</text>`;
const line = (x1, y1, x2, y2, color, width = 1, dash = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" stroke-dasharray="${dash}"/>`;
const dot = (x, y, color, hollow, tip) =>
  `<circle cx="${x}" cy="${y}" r="5" fill="${hollow ? "var(--surface)" : color}" stroke="${hollow ? color : "var(--surface)"}" stroke-width="2"/>` +
  `<circle cx="${x}" cy="${y}" r="11" fill="transparent" data-tip="${tip}"/>`;
const scale = (lo, hi, a, b, log) => { const f = log ? Math.log : v => v; return v => a + (b - a) * (f(v) - f(lo)) / (f(hi) - f(lo)); };

// facets: [{title, xs, series: [{name, color, points: [{v, few, tip}]}]}], one shared y axis
function lines(id, facets, axis) {
  const box = $(id), W = Math.max(300, box.clientWidth), H = 290, left = 44, right = axis.endLabels ? 78 : 12, top = 26, bottom = 44, gap = 28;
  const w = (W - left - right - gap * (facets.length - 1)) / facets.length, y = scale(axis.lo, axis.hi, H - bottom, top, axis.log);
  let s = "";
  facets.forEach((facet, k) => {
    const x0 = left + k * (w + gap), x = i => x0 + w * (i + 0.5) / facet.xs.length;
    axis.ticks.forEach(t => { s += line(x0, y(t), x0 + w, y(t), "var(--grid)"); if (!k) s += text(left - 8, y(t) + 4, axis.format(t), "end"); });
    if (axis.reference) s += line(x0, y(axis.reference[0]), x0 + w, y(axis.reference[0]), "var(--ref)", 2, "5 4") + (k ? "" : text(x0 + 4, y(axis.reference[0]) + 15, axis.reference[1], "start", "lbl"));
    s += text(x0 + w / 2, 14, facet.title, "middle", "head") + text(x0 + w / 2, H - 6, axis.xTitle, "middle", "lbl");
    facet.xs.forEach((label, i) => s += text(x(i), H - bottom + 18, label));
    facet.series.forEach(q => s += `<polyline fill="none" stroke="${q.color}" stroke-width="2" points="${q.points.map((p, i) => x(i) + "," + y(p.v)).join(" ")}"/>`);
    facet.series.forEach(q => q.points.forEach((p, i) => s += dot(x(i), y(p.v), q.color, p.few, p.tip)));
    if (axis.endLabels && k === facets.length - 1) {
      const ends = facet.series.map(q => ({name: q.name, y: y(q.points.at(-1).v)})).sort((a, b) => a.y - b.y);
      ends.forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1].y + 14); s += text(x(facet.xs.length - 1) + 12, e.y + 4, e.name, "start", "lbl"); });
    }
  });
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${s}</svg>`;
}

const bySnr = (value, format) => BANDS.map(([band, title]) => ({
  title: innerWidth < 640 ? title.split(",")[0] : title, xs: models(band).map(m => m.S),
  series: SNR.map(([name, color], b) => ({name, color, points: models(band).map(m => {
    const r = m.rows[b], v = value(r);
    return {v, few: r.n < FEW, tip: `${band} band, S = ${m.S}, ${name}<br><b>${format(v)}</b> (${r.n} source${r.n > 1 ? "s" : ""})`};
  })})),
}));

function drawWidth() {
  $("param").innerHTML = Object.keys(NAMES).map(p => `<button aria-pressed="${p === param}" data-p="${p}">${NAMES[p]}</button>`).join("");
  lines("p-width", bySnr(r => r.width[param], v => times(v) + " the MCMC width"),
    {lo: 0.65, hi: 30, log: true, ticks: [1, 2, 5, 10, 20], format: v => v + "×", reference: [1, "MCMC"], xTitle: "sources, S", endLabels: true});
}
$("param").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { param = b.dataset.p; drawWidth(); } });

function drawFound() {
  const share = {lo: 0, hi: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: percent, xTitle: "sources, S"};
  const facets = bySnr(r => r.found, v => percent(v) + " found");
  facets.forEach((f, k) => f.title = ["Narrow band", "Full band"][k]);
  lines("p-found", facets, share);
  $("lg-off").innerHTML = legend([["flow", "var(--c1)"], ["MCMC itself", "var(--ref)"]]);
  lines("p-off", BANDS.map(([band], k) => ({title: ["Narrow band", "Full band"][k], xs: models(band).map(m => m.S),
    series: [["flow", "var(--c1)", "off"], ["MCMC", "var(--ref)", "offMcmc"]].map(([name, color, key]) => ({name, color,
      points: models(band).map(m => ({v: m[key], tip: `${name}, ${band} band, S = ${m.S}<br><b>${percent(m[key])}</b> of draws`}))}))})),
    {...share, hi: 0.6, ticks: [0, 0.2, 0.4, 0.6]});
}

function drawFrame() {
  $("lg-frame").innerHTML = legend([["frame", "var(--c1)", true], ["flow", "var(--c1)"]]);
  const box = $("p-frame"), W = Math.max(300, box.clientWidth), left = 50, right = 74, row = 30, top = 24;
  const x = scale(0.9, 300, left, W - right, true), groups = [["low", `Below ${D.split} mHz`], ["high", `Above ${D.split} mHz`]];
  const H = top + 2 * (3 * row + 30) + 40, bottom = H - 40;
  let s = [1, 3, 10, 30, 100, 300].map(t => line(x(t), top, x(t), bottom, "var(--grid)") + text(x(t), bottom + 16, t + "×")).join("");
  s += line(x(1), top, x(1), bottom, "var(--ref)", 2, "5 4") + text(x(1), top - 8, "MCMC", "middle", "lbl") + text(W - 4, top - 8, "found", "end", "lbl");
  s += text((left + W - right) / 2, H - 6, "f₀ width over MCMC width", "middle", "lbl");
  groups.forEach(([key, title], g) => {
    const y0 = top + g * (3 * row + 30);
    s += text(x(1) + 8, y0 + 18, title, "start", "head");
    models("full").forEach((m, i) => {
      const q = m[key], y = y0 + 42 + i * row, where = `${title}, S = ${m.S}<br>`;
      s += text(0, y + 4, "S = " + m.S, "start", "lbl") + line(x(q.flow), y, x(q.frame), y, "var(--c1)", 2);
      s += dot(x(q.frame), y, "var(--c1)", true, `${where}frame <b>${times(q.frame)}</b>`) + dot(x(q.flow), y, "var(--c1)", false, `${where}flow <b>${times(q.flow)}</b>, narrowed ${q.narrowed}-fold (median per source)`);
      s += text(W - 4, y + 4, percent(q.found), "end", "lbl");
    });
  });
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${s}</svg>`;
}

function drawSeparation() {
  const series = [["S = 4", "var(--c1)"], ["S = 8", "var(--c2)"]];
  $("lg-sep").innerHTML = legend(series);
  lines("p-sep", [{title: "", xs: ["under 3 bins", "3–10 bins", "over 10 bins"], series: series.map(([name, color], k) => ({name, color,
    points: D.separation[k].map(q => ({v: q.ratio, tip: `${name}<br><b>${times(q.ratio)}</b> the MCMC width (${q.n} sources)`}))}))}],
    {lo: 0.5, hi: 4, ticks: [1, 2, 3, 4], format: v => v + "×", reference: [1, "MCMC"], xTitle: "distance to the nearest other source"});
}

function drawCoverage() {
  const color = {narrow: "var(--c1)", full: "var(--c2)"};
  $("lg-cover").innerHTML = legend([["narrow band", color.narrow], ["full band", color.full]]);
  const box = $("p-cover"), W = Math.max(300, box.clientWidth), H = 270, left = 44, right = 12, top = 12, bottom = 226;
  const x = scale(0.9, 30, left, W - right, true), y = scale(0, 1, bottom, top);
  let s = [0, 0.25, 0.5, 0.75, 1].map(t => line(left, y(t), W - right, y(t), "var(--grid)") + text(left - 8, y(t) + 4, percent(t), "end")).join("");
  s += [1, 2, 5, 10, 20].map(t => text(x(t), bottom + 18, t + "×")).join("") + text((left + W - right) / 2, H - 4, "f₀ width over MCMC width", "middle", "lbl");
  s += line(left, y(0.68), W - right, y(0.68), "var(--ref)", 2, "5 4") + text(W - right, y(0.68) + 20, "calibrated: 68%", "end", "lbl");
  D.models.forEach(m => m.rows.forEach((r, b) => s += dot(x(r.width.f0), y(r.in68), color[m.band], r.n < FEW,
    `${m.band} band, S = ${m.S}, ${SNR[b][0]}<br>covers <b>${percent(r.in68)}</b>, f₀ <b>${times(r.width.f0)}</b> (${r.n} source${r.n > 1 ? "s" : ""})`)));
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${s}</svg>`;
}

function drawTable() {
  const head = ["model", "SNR", "sources", ...Object.values(NAMES), "found", "68% covers", "95% covers"];
  $("table").innerHTML = `<table><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr>` + D.models.map(m => m.rows.map((r, b) =>
    `<tr><td>${b ? "" : `${m.band}, S = ${m.S} (${m.model})`}</td><td>${SNR[b][0].slice(4)}</td><td>${r.n}</td>` +
    Object.keys(NAMES).map(p => `<td>${times(r.width[p])}</td>`).join("") + `<td>${percent(r.found)}</td><td>${percent(r.in68)}</td><td>${percent(r.in95)}</td></tr>`).join("")).join("") + `</table>`;
}

function draw() { drawWidth(); drawFound(); drawFrame(); drawSeparation(); drawCoverage(); }
document.querySelectorAll(".legend.snr").forEach(e => e.innerHTML = legend(SNR));
document.addEventListener("pointermove", e => {
  const el = e.target.closest("[data-tip]"), tip = $("tip");
  if (!el) { tip.style.display = "none"; return; }
  tip.innerHTML = el.dataset.tip; tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
});
addEventListener("resize", draw);
draw();
drawTable();
</script>
</body>
</html>
"""


def read_macros() -> dict[str, str]:
    """Every \\Results macro of the paper's generated numbers file, prefix dropped."""
    return dict(re.findall(r"\\newcommand\{\\Results(\w+)\}\{(.*?)\}$", NUMBERS.read_text(), re.M | re.S))


def read_width_rows(table: str) -> dict[tuple[str, int], dict]:
    """The width table: per model its label and one row per SNR band."""
    models = {}
    for block in table.split("\\addlinespace"):
        rows = [[cell.strip() for cell in line.split("&")] for line in block.replace("\\\\", "").strip().splitlines()]
        band, count = rows[0][0].split("-")
        assert [row[1] for row in rows] == ["7--15", "15--40", r"$\ge40$"], rows
        models[band, int(count)] = {
            "model": rows[1][0].removeprefix("\\footnotesize "),
            "rows": [
                {
                    "n": int(n),
                    "width": dict(zip(PARAMETERS, map(float, values[:6]), strict=True)),
                    "found": float(values[6]),
                    "in68": float(values[7]),
                    "in95": float(values[8]),
                }
                for _, _, n, *values in rows
            ],
        }
    return models


def build_data(macros: dict[str, str]) -> dict:
    widths = read_width_rows(macros["WidthRows"])
    models = []
    for band, counts in COUNTS.items():
        for count in counts:
            name = f"{band.title()}{WORD[count]}"
            model = {
                "band": band,
                "S": count,
                **widths[band, count],
                "off": float(macros[f"{name}Off"]) / 100,
                "offMcmc": float(macros[f"{name}McmcOff"]) / 100,
            }
            if band == "full":
                for key, side, suffix in (("low", "Low", "LowBand"), ("high", "High", "High")):
                    model[key] = {
                        "frame": float(macros[f"{name}Frame{side}"]),
                        "narrowed": int(macros[f"{name}Contract{side}"]),
                        "flow": float(macros[f"{name}Fzero{suffix}"]),
                        "found": float(macros[f"{name}Found{suffix}"]) / 100,
                    }
            models.append(model)
    separation = [
        [
            {"ratio": float(macros[f"Narrow{word}Sep{tag}"]), "n": int(macros[f"Narrow{word}Sep{tag}N"])}
            for tag in ("Close", "Mid", "Far")
        ]
        for word in ("Four", "Eight")
    ]
    return {"models": models, "separation": separation, "split": macros["FullSplitMhz"]}


def headline(m: dict[str, str]) -> str:
    return (
        f"With two sources in the narrow band it matches MCMC. In the full band its f₀ posteriors for loud sources are typically "
        f"{m['FullFourFzeroLoud']} to {m['FullSixteenFzeroLoud']} times too wide."
    )


def means(m: dict[str, str]) -> str:
    items = [
        f"<b>The method works when the problem is small.</b> Narrow band, S = 2: every parameter is within "
        f"{m['NarrowTwoWidthLo']}–{m['NarrowTwoWidthHi']}× of MCMC at SNR 7–40.",
        f"<b>More sources cost precision, mostly where they overlap.</b> In the narrow band with S = 8, f₀ is "
        f"{m['NarrowEightSepClose']}× too wide when a neighbour sits within {m['SepCloseBins']} bins and "
        f"{m['NarrowEightSepFar']}× beyond {m['SepFarBins']} bins.",
        f"<b>The full band's problem is loud, high-frequency sources.</b> Above {m['FullSplitMhz']} mHz the share found drops from "
        f"{m['FullFourFoundHigh']}% at S = 4 to {m['FullSixteenFoundHigh']}% at S = 16; below it, from "
        f"{m['FullFourFoundLowBand']}% to {m['FullSixteenFoundLowBand']}%. The flow narrows its frame "
        f"{m['FullSixteenContractLow']}-fold below and only {m['FullSixteenContractHigh']}-fold above at S = 16.",
        f"<b>Good coverage is not evidence of a good posterior.</b> Pooled 68% coverage is "
        f"{m['CoverSixtyEightLo']}–{m['CoverSixtyEightHi']} for all six models, including the full-band ones with loud sources "
        f"far too wide in f₀. A calibrated posterior can still ignore information in the data, so width has to be checked against MCMC.",
        "<b>Read these with care.</b> Full band, S = 16: the MCMC reference is probably too narrow at SNR 7–20, so those ratios are upper "
        "bounds. Full band, S = 4 was finished with a different (Student-t) loss, so its step to S = 8 is not only the source count. "
        "Each model is one training seed. Sources below SNR 7 are left out: they are barely constrained, and two of the "
        "references (narrow S = 8, full S = 16) are not reliable there.",
    ]
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def main() -> None:
    macros = read_macros()
    page = (
        PAGE.replace("__HEADLINE__", headline(macros))
        .replace("__MEANS__", means(macros))
        .replace("__SPLIT__", macros["FullSplitMhz"])
        .replace("__DATA__", json.dumps(build_data(macros), separators=(",", ":")))
    )
    out = REPORT / "reference-comparison.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
