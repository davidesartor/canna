"""Write f0-fdot-amplitude.html from data/: the (f0, fdot, A) of the sources each subband infers, which of them the data see, and what the flow is given.

Run from the repo root (numpy only, the login node is fine):
    uv run --frozen python reports/prior/f0-fdot-amplitude/scripts/build_page.py [data folder, which then gets the page]
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER / "data"
OUT = (DATA if len(sys.argv) > 1 else FOLDER) / "f0-fdot-amplitude.html"
BANDS = [f"band{i}" for i in range(1, 6)]
VISIBLE_SNR = 7.0
# the corner's 2-D cells per axis, its 1-D bins, and the visible sources it shows at most
CELLS = 64
BINS = 80
VISIBLE_POINTS = 2000
CENTRE_BINS = 16
# the galaxy's (fdot, A) quadrature: f0 bins and points per cell
F0_COARSE, SUB = 160, 4
# the flow's z per chart coordinate, shown over ±Z_RANGE
Z_NAMES = ("z f₀", "z ḟ", "z l", "z b", "z Re z₊", "z Im z₊", "z Re z₋", "z Im z₋")
Z_RANGE = 5.0
# the contours: the 2-D masses of 1σ and 2σ, as in the eval corners
MASSES = (0.393, 0.865)
SMOOTH = np.array([0.054, 0.242, 0.399, 0.242, 0.054])
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prior: f₀, ḟ, A</title>
<script>
window.onerror = (msg, src, line) => {
  const b = document.getElementById("err");
  if (b) { b.hidden = false; b.textContent = `This page hit an error and may show stale views: ${msg} (line ${line}).`; }
};
</script>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --c1: #2a78d6; --c2: #eb6834; --c3: #1baf7a; --c4: #eda100; --bar: #c3c2b7;
  --ramp: #86b6ef,#6da7ec,#5598e7,#3987e5,#2a78d6,#256abf,#1c5cab,#184f95,#104281,#0d366b;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --c1: #3987e5; --c2: #d95926; --c3: #199e70; --c4: #c98500; --bar: #52514e;
    --ramp: #184f95,#1c5cab,#256abf,#2a78d6,#3987e5,#5598e7,#6da7ec,#86b6ef,#9ec5f4,#cde2fb;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding-block: 32px 64px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
main > .card + .card { margin-top: 16px; }
code { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 0.92em; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 2px; }
.nav { font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.nav a { color: var(--c1); text-decoration: none; }
.nav a:hover { text-decoration: underline; }
.sub { color: var(--ink-2); margin: 0 0 24px; max-width: 80ch; }
.note { color: var(--ink-2); font-size: 13px; margin: 4px 0 12px; max-width: 90ch; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; min-width: 0; position: relative; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 0 0 16px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; }
.tile .k { color: var(--ink-2); font-size: 13px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .d { color: var(--muted); font-size: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { width: 22px; flex: none; }
.row { display: flex; align-items: center; justify-content: flex-start; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
.sticky { position: sticky; top: 0; z-index: 3; background: var(--page); padding: 10px 0; border-bottom: 1px solid var(--border); }
input[type=range] { touch-action: none; }
.row .k { color: var(--ink-2); font-size: 13px; }
.seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; vertical-align: middle; }
.seg button { font: inherit; font-size: 13px; color: var(--ink-2); background: transparent; border: 0; padding: 4px 10px; cursor: pointer; }
.seg button + button { border-left: 1px solid var(--border); }
.seg button[aria-pressed="true"] { background: var(--ink); color: var(--surface); }
#k-label { font-size: 13px; font-variant-numeric: tabular-nums; min-width: 14ch; }
tr[data-i] { cursor: pointer; }
tr[data-i]:hover td { background: var(--grid); }
tr.on td { color: var(--ink); font-weight: 600; }
.duo { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 8px; }
.corner { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px 12px; }
.quad { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 900px) { .quad { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 700px) { .corner, .duo { grid-template-columns: minmax(0, 1fr); } .corner .blank { display: none; } }
.fit { grid-column: 2 / 4; align-self: start; font-size: 13px; color: var(--ink-2); }
@media (max-width: 700px) { .fit { grid-column: auto; } }
svg { width: 100%; height: auto; display: block; overflow: visible; }
svg text { font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg text.lab { fill: var(--ink-2); paint-order: stroke; stroke: var(--surface); stroke-width: 3px; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); display: none; white-space: nowrap; z-index: 2; }
.tip .row { color: var(--ink-2); font-variant-numeric: tabular-nums; margin: 0; gap: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; margin: 4px 0 8px; }
th, td { text-align: right; padding: 3px 8px; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 600; }
.meaning ul { margin: 8px 0 0; padding-left: 20px; }
.meaning li { margin: 0 0 8px; max-width: 80ch; }
#err { position: sticky; top: 0; z-index: 10; background: #c0392b; color: #fff; padding: 10px 16px; font-size: 14px; }
</style>
</head>
<body>
<div id="err" role="alert" hidden></div>
<main>
<p class="nav">The LisaGB prior by parameter group: <b>f₀, ḟ, A</b> · <a data-page="../polarization/polarization.html" href="../polarization/polarization.html">polarization</a> · <a data-page="../sky/sky.html" href="../sky/sky.html">sky</a> · <a data-page="../response-span/response-span.html" href="../response-span/response-span.html">response span</a> · <a href="../source-count/source-count.html">source count</a></p>
<h1>The LisaGB prior: f₀, ḟ and A</h1>
<p class="sub">__SUB__</p>
<div class="row sticky"><span class="k">Subband</span><span class="seg" id="band"></span></div>
<div class="tiles" id="tiles"></div>
<div class="card">
  <h2>The sources the flow infers, against the galaxy</h2>
  <p class="note">__N_CORNER__</p>
  <div class="legend" id="lg-corner"></div>
  <div class="corner">
    <div><div id="k00"></div><div class="tip"></div></div>
    <div class="fit">__FIT__</div>
    <div><div id="k01"></div><div class="tip"></div></div>
    <div><div id="k11"></div><div class="tip"></div></div>
    <div class="blank"></div>
    <div><div id="k02"></div><div class="tip"></div></div>
    <div><div id="k12"></div><div class="tip"></div></div>
    <div><div id="k22"></div><div class="tip"></div></div>
  </div>
</div>
<div class="card">
  <h2>How many of the inferred sources do the data see?</h2>
  <p class="note">__N_VISIBLE__</p>
  <div class="legend" id="lg-visible"></div>
  <div id="p-visible"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>What the flow is given</h2>
  <p class="note">__N_FLOW__</p>
  <div class="legend" id="lg-flow"></div>
  <div class="quad" id="p-z"></div>
</div>
<div class="card">
  <h2>What ranking by SNR selects</h2>
  <p class="note">__N_RANK__</p>
  <div class="legend" id="lg-rank"></div>
  <div class="duo">
    <div><div id="p-rank"></div><div class="tip"></div></div>
    <div><div id="p-iota"></div><div class="tip"></div></div>
  </div>
</div>
<div class="card meaning">
  <h2>What this means</h2>
  <ul>__MEANING__</ul>
</div>
</main>
<script>
const PG = __PAGE__;
const S = {band: "band3"};
const OPTIONS = {band: PG.names};
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const sig = (v, n = 3) => Number.isFinite(v) ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(n - 1) : (+v.toPrecision(n)).toString()) : "–";
const pct = (v, d = 1) => v > 0 && v < 10 ** -(d + 2) ? `${(100 * v).toExponential(1)}%` : `${(100 * v).toFixed(d)}%`;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const nearest = (xs, v) => xs.reduce((best, x, i) => Math.abs(x - v) < Math.abs(xs[best] - v) ? i : best, 0);
const mhz = logf => sig(10 ** logf * 1e3, 3);
const html = (id, text) => document.getElementById(id).innerHTML = text;
const NAMES = ["f₀ [mHz]", "log₁₀ ḟ [Hz/s]", "log₁₀ A"];
const SHORT = ["f₀", "ḟ", "A"];

function tip(host, ev, text) {
  const t = host.nextElementSibling, card = host.closest(".card").getBoundingClientRect();
  t.innerHTML = text; t.style.display = "block";
  t.style.left = Math.max(4, Math.min(ev.clientX - card.left + 14, card.width - t.offsetWidth - 8)) + "px";
  t.style.top = (ev.clientY - card.top + 14) + "px";
}
const untip = host => host.nextElementSibling.style.display = "none";
const trow = (color, text) => `<div class="row">${color ? `<i class="dot" style="background:${color};width:8px;height:8px"></i>` : ""}${text}</div>`;
const legendItem = (color, text, dash) => `<span><svg width="22" height="10"><line x1="1" x2="21" y1="5" y2="5" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""}/></svg>${text}</span>`;
const legendBox = (color, text) => `<span><i class="dot" style="background:${color};border-radius:2px"></i>${text}</span>`;
const legendDot = (color, text) => `<span><i class="dot" style="background:${color}"></i>${text}</span>`;

function niceTicks(lo, hi, n = 4) {
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0)), r = step0 / mag;
  const step = (r >= 5 ? 10 : r >= 2 ? 5 : r >= 1 ? 2 : 1) * mag, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toPrecision(12));
  return out;
}
// f0 axes are log10 Hz, ticked in mHz
const fTicks = ([lo, hi]) => [1e-4, 2e-4, 3e-4, 5e-4, 7.6e-4, 1e-3, 1.2e-3, 1.6e-3, 2e-3, 2.5e-3, 3.1e-3, 4e-3, 5e-3, 7.5e-3, 1e-2, 1.3e-2, 1.6e-2].filter(f => Math.log10(f) >= lo - 1e-9 && Math.log10(f) <= hi + 1e-9).map(f => [Math.log10(f), sig(f * 1e3, 2)]);
const axisTicks = (c, range) => c === 0 ? fTicks(range) : niceTicks(range[0], range[1], 4).map(t => [t, sig(t, 3)]);
// generic plot: layers in data units; ticks as [position, label] pairs
function chart(host, o) {
  const W = Math.max(240, host.clientWidth), H = o.H ?? 280, m = {l: o.ml ?? 54, r: 16, t: 18, b: o.xlabel ? 38 : 8};
  const [x0, x1] = o.x, [y0, y1] = o.y;
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const cx = v => clamp(X(v), m.l, W - m.r), cy = v => clamp(Y(v), m.t, H - m.b);
  const pts = arr => arr.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" ");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.label}">`;
  (o.yticks ?? niceTicks(y0, y1, 4).map(t => [t, sig(t, 3)])).forEach(([t, l]) => s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${l}</text>`);
  (o.xticks ?? niceTicks(x0, x1, 5).map(t => [t, sig(t, 3)])).forEach(([t, l]) => s += `<line x1="${X(t)}" x2="${X(t)}" y1="${H - m.b}" y2="${H - m.b + 4}" stroke="var(--axis)"/>${o.xlabel ? `<text x="${X(t)}" y="${H - m.b + 17}" text-anchor="middle">${l}</text>` : ""}`);
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--axis)"/>`;
  s += `${o.xlabel ? `<text x="${(m.l + W - m.r) / 2}" y="${H - 3}" text-anchor="middle">${o.xlabel}</text>` : ""}<text x="${m.l}" y="${m.t - 6}">${o.ylabel}</text>`;
  s += `<clipPath id="clip-${host.id}"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/></clipPath><g clip-path="url(#clip-${host.id})">`;
  for (const L of o.layers) {
    if (L.image) s += `<image href="${L.image.url}" x="${X(L.image.x[0])}" y="${Y(L.image.y[1])}" width="${X(L.image.x[1]) - X(L.image.x[0])}" height="${Y(L.image.y[0]) - Y(L.image.y[1])}" preserveAspectRatio="none"/>`;
    if (L.span) s += `<rect x="${cx(L.span[0])}" width="${Math.max(1.5, cx(L.span[1]) - cx(L.span[0]))}" y="${m.t}" height="${H - m.t - m.b}" fill="${L.color}" opacity="${L.opacity ?? 0.1}"/>`;
    if (L.area && L.area.length) s += `<polygon points="${pts([[L.area[0][0], L.base ?? y0], ...L.area, [L.area.at(-1)[0], L.base ?? y0]])}" fill="${L.color}" opacity="${L.opacity ?? 1}"/>`;
    if (L.bars) L.bars.forEach(([a, b, v]) => { const base = Y(L.base ?? clamp(0, y0, y1)); s += `<rect x="${X(a).toFixed(1)}" y="${Math.min(Y(v), base).toFixed(1)}" width="${Math.max(X(b) - X(a), 0.5).toFixed(1)}" height="${Math.abs(base - Y(v)).toFixed(1)}" fill="${L.color}" rx="2"/>`; });
    if (L.line && L.line.length) s += `<polyline points="${pts(L.line)}" fill="none" stroke="${L.color}" stroke-width="${L.width ?? 2}" stroke-linejoin="round"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.segs && L.segs.length) s += `<path d="${L.segs.map(([a, b]) => `M${X(a[0]).toFixed(1)},${Y(a[1]).toFixed(1)}L${X(b[0]).toFixed(1)},${Y(b[1]).toFixed(1)}`).join("")}" fill="none" stroke="${L.color}" stroke-width="${L.width ?? 1.4}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.pts) L.pts.forEach(p => s += `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${L.r ?? 2}" fill="${L.color}" opacity="${L.opacity ?? 0.7}"/>`);
    if (L.hline !== undefined) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(L.hline)}" y2="${Y(L.hline)}" stroke="${L.color ?? "var(--ink-2)"}" stroke-width="${L.width ?? 1.2}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.vline !== undefined) s += `<line x1="${X(L.vline)}" x2="${X(L.vline)}" y1="${m.t}" y2="${H - m.b}" stroke="${L.color ?? "var(--ink-2)"}" stroke-width="${L.width ?? 1.2}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
  }
  s += "</g>";
  // labels outside the clip, so text at an edge stays readable
  for (const L of o.layers) {
    if (L.vline !== undefined && L.text) s += `<text class="lab" x="${X(L.vline) + (L.tdx ?? 0)}" y="${m.t + 12 + (L.dy ?? 0)}" text-anchor="${L.anchor ?? "middle"}">${L.text}</text>`;
    if (L.hline !== undefined && L.text) s += `<text class="lab" x="${L.left ? m.l + 4 : W - m.r - 4}" y="${cy(L.hline) - 4}" text-anchor="${L.left ? "start" : "end"}">${L.text}</text>`;
  }
  s += `<line class="cross" y1="${m.t}" y2="${H - m.b}" stroke="var(--axis)" visibility="hidden"/>`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  host.insertAdjacentHTML("beforeend", s + "</svg>");
  const svg = host.lastElementChild, cross = svg.querySelector(".cross"), hit = svg.querySelector(".hit");
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W, py = (ev.clientY - r.top) / r.height * H;
    const out = o.hover({x: x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0), y: y0 + (H - m.b - py) / (H - m.t - m.b) * (y1 - y0)});
    cross.setAttribute("visibility", out?.cross !== undefined ? "visible" : "hidden");
    if (!out) return untip(host);
    if (out.cross !== undefined) { cross.setAttribute("x1", X(out.cross)); cross.setAttribute("x2", X(out.cross)); }
    tip(host, ev, out.html);
  });
  hit.addEventListener("pointerleave", () => { untip(host); cross.setAttribute("visibility", "hidden"); });
}

// a colour on the sequential ramp at t in [0, 1]
function rampAt(t) {
  const ramp = css("--ramp").split(",").map(h => [1, 3, 5].map(j => parseInt(h.trim().slice(j, j + 2), 16)));
  const u = clamp(t, 0, 1) * (ramp.length - 1), i = Math.min(Math.floor(u), ramp.length - 2), f = u - i;
  return `rgb(${ramp[i].map((v, n) => Math.round(v + f * (ramp[i + 1][n] - v))).join(",")})`;
}
// marching squares over the cell centres (corner.html's, on an n × n grid): line segments of one level, in cell units
function contour(grid, n, level) {
  const segs = [], at = (i, j) => grid[j * n + i];
  const lerp = (a, b) => (level - a) / (b - a);
  for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
    const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
    const code = (a >= level) | (b >= level) << 1 | (c >= level) << 2 | (d >= level) << 3;
    if (code === 0 || code === 15) continue;
    const e = [[i + lerp(a, b), j], [i + 1, j + lerp(b, c)], [i + lerp(d, c), j + 1], [i, j + lerp(a, d)]];
    const pairs = {1: [[3, 0]], 2: [[0, 1]], 3: [[3, 1]], 4: [[1, 2]], 5: [[3, 0], [1, 2]], 6: [[0, 2]], 7: [[3, 2]],
      8: [[2, 3]], 9: [[0, 2]], 10: [[0, 1], [2, 3]], 11: [[1, 2]], 12: [[1, 3]], 13: [[0, 1]], 14: [[0, 3]]}[code];
    for (const [p, q] of pairs) segs.push([e[p], e[q]]);
  }
  return segs;
}
// corner.html's 2-D cell fill: one colour, more opaque where denser
const images = {};
function densityImage(grid, n, colour, key) {
  if (images[key + colour]) return images[key + colour];
  const rgb = [1, 3, 5].map(j => parseInt(colour.slice(j, j + 2), 16));
  const cv = document.createElement("canvas"); cv.width = n; cv.height = n;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(n, n);
  for (let r = 0; r < n; r++) for (let i = 0; i < n; i++) {
    const v = grid[(n - 1 - r) * n + i], k = 4 * (r * n + i);
    for (let c = 0; c < 3; c++) img.data[k + c] = rgb[c];
    img.data[k + 3] = v > 0.02 ? Math.round(255 * 0.45 * v) : 0;
  }
  ctx.putImageData(img, 0, 0);
  return images[key + colour] = cv.toDataURL();
}

const B = () => PG.bands[S.band];
const snrTicks = ([lo, hi]) => [-3, -2, -1, 0, 1, 2, 3, 4].filter(t => t >= lo && t <= hi).map(t => [t, sig(10 ** t, 1)]);
const cellH = host => Math.round(0.86 * Math.max(240, host.clientWidth));
// the source's physical values, for the tooltips
const physical = (c, v) => c === 0 ? `${SHORT[0]} ${mhz(v)} mHz` : c === 1 ? `${SHORT[1]} ${sig(10 ** v, 3)} Hz/s` : `${SHORT[2]} ${sig(10 ** v, 3)}`;

function diagonal(c) {
  const b = B(), host = document.getElementById(`k${c}${c}`), M = b.marginal[c]; host.innerHTML = "";
  const line = arr => M.x.map((x, i) => [x, arr[i]]);
  const top = 1.12 * Math.max(...M.drawn, ...M.catalogue, ...(M.visible ?? [0]));
  const layers = [{area: line(M.drawn), color: "var(--c1)", opacity: 0.15, base: 0}, {line: line(M.drawn), color: "var(--c1)", width: 1.6},
    {line: line(M.catalogue), color: "var(--ink-2)", width: 1.3, dash: "5 3"}];
  if (M.visible) layers.push({line: line(M.visible), color: "var(--c2)", width: 1.6});
  chart(host, {x: b.range[c], y: [0, top], H: cellH(host), xlabel: NAMES[c], ylabel: "density", label: `${SHORT[c]} marginal`, yticks: [], ml: 44,
    xticks: axisTicks(c, b.range[c]), layers,
    hover: ({x}) => { const i = nearest(M.x, x); return {cross: M.x[i], html: `<b>${physical(c, M.x[i])}</b>` + trow("var(--c1)", `inferred ${sig(M.drawn[i])} ± ${sig(M.se[i], 2)}`)
      + trow("var(--ink-2)", `galaxy ${sig(M.catalogue[i])}`) + (M.visible ? trow("var(--c2)", `SNR ≥ ${PG.visible_snr} ${sig(M.visible[i])} ± ${sig(M.visible_se[i], 2)}`) : "")}; }});
}

function pair(cx, cy) {
  const b = B(), host = document.getElementById(`k${cx}${cy}`), P = b.pairs[`${cx}${cy}`], n = PG.cells; host.innerHTML = "";
  const [rx, ry] = [b.range[cx], b.range[cy]], dx = (rx[1] - rx[0]) / n, dy = (ry[1] - ry[0]) / n;
  const at = ([a, c]) => [rx[0] + (a + 0.5) * dx, ry[0] + (c + 0.5) * dy];
  const layers = [{image: {url: densityImage(P.drawn, n, css("--c1"), `${S.band}${cx}${cy}`), x: rx, y: ry}}];
  for (const level of P.drawn_levels) layers.push({segs: contour(P.drawn, n, level).map(([p, q]) => [at(p), at(q)]), color: "var(--c1)", width: 1.4});
  for (const level of P.catalogue_levels) layers.push({segs: contour(P.catalogue, n, level).map(([p, q]) => [at(p), at(q)]), color: "var(--ink-2)", width: 1.2, dash: "5 3"});
  const C = b.curves, curve = arr => C.log_f0.map((x, i) => [x, arr[i]]);
  if (cx === 0 && cy === 1) layers.push({line: curve(C.fdot_mean), color: "var(--ink)", width: 1.2, dash: "2 3"});
  if (cx === 0 && cy === 2) layers.push({line: curve(C.amp_mean), color: "var(--ink)", width: 1.2, dash: "2 3"}, {line: curve(C.amp_snr7), color: "var(--c2)", width: 1.8});
  const V = b.visible;
  layers.push({pts: V.map(v => [v[cx], v[cy]]), color: "var(--c2)", r: 1.8, opacity: 0.75});
  chart(host, {x: rx, y: ry, H: cellH(host), xlabel: NAMES[cx], ylabel: NAMES[cy], label: `${SHORT[cx]} against ${SHORT[cy]}`,
    xticks: axisTicks(cx, rx), yticks: axisTicks(cy, ry), layers,
    hover: ({x, y}) => {
      const i = Math.floor((x - rx[0]) / dx), j = Math.floor((y - ry[0]) / dy);
      if (i < 0 || j < 0 || i >= n || j >= n) return null;
      let out = `<b>${physical(cx, x)} · ${physical(cy, y)}</b>` + trow("var(--c1)", `inferred density ${sig(P.drawn[j * n + i], 2)} of its peak`);
      const k = nearest(V.map(v => Math.hypot((v[cx] - x) / dx, (v[cy] - y) / dy)), 0);
      if (V.length && Math.hypot((V[k][cx] - x) / dx, (V[k][cy] - y) / dy) < 1.5) out += trow("var(--c2)", `visible source: SNR ${sig(V[k][3])}, ${physical(0, V[k][0])}`);
      return {html: out};
    }});
}

function cornerCard() {
  [0, 1, 2].forEach(diagonal);
  pair(0, 1); pair(0, 2); pair(1, 2);
  const b = B();
  html("lg-corner", legendBox("color-mix(in srgb, var(--c1) 45%, transparent)", `inferred sources (${b.sources.toLocaleString()})`) + legendItem("var(--c1)", "their 39% and 86% regions")
    + legendItem("var(--ink-2)", "galaxy sources at the same f₀", "5 3") + legendDot("var(--c2)", `SNR ≥ ${PG.visible_snr} (${b.visible_count.toLocaleString()}${b.visible_count > b.visible.length ? `, ${b.visible.length.toLocaleString()} shown` : ""})`)
    + legendItem("var(--ink)", "the galaxy's mean given f₀", "2 3") + legendItem("var(--c2)", "A at SNR 7 for a sky- and orientation-average source"));
}

function visibleCard() {
  const b = B(), V = b.centre, E = b.edges, mid = E.slice(0, -1).map((e, i) => (e + E[i + 1]) / 2), range = [E[0], E.at(-1)];
  const host = document.getElementById("p-visible"); host.innerHTML = "";
  const colour = i => rampAt(V.levels.length > 1 ? 0.1 + 0.85 * i / (V.levels.length - 1) : 0.5), steps = arr => arr.flatMap((v, i) => v === null ? [] : [[E[i], v], [E[i + 1], v]]);
  const name = n => n === b.n_sources ? `all ${n}` : `≥ ${n}`;
  chart(host, {x: range, y: [0, 1.03], H: 300, xlabel: "window centre [mHz]", ylabel: "share of windows", label: "visible inferred sources per window",
    xticks: fTicks(range), yticks: [0, 0.25, 0.5, 0.75, 1].map(t => [t, pct(t, 0)]), layers: V.at_least.map((arr, i) => ({line: steps(arr), color: colour(i), width: 2})),
    hover: ({x}) => { const i = clamp(Math.floor((x - range[0]) / (range[1] - range[0]) * mid.length), 0, mid.length - 1);
      return {cross: mid[i], html: `<b>centre ${mhz(E[i])}–${mhz(E[i + 1])} mHz</b>` + (V.at_least[0][i] === null ? trow(null, "no windows here") : V.at_least.map((arr, k) => trow(colour(k), `${name(V.levels[k])} visible: ${pct(arr[i], 1)} ± ${sig(100 * V.se[k][i], 2)} of windows`)).join(""))}; }});
  html("lg-visible", V.levels.map((n, i) => legendItem(colour(i), `${name(n)} of ${b.n_sources} at SNR ≥ ${PG.visible_snr}`)).join(""));
}

function flowCard() {
  const F = B().flow, grid = document.getElementById("p-z");
  const one = (host, h, o) => {
    host.innerHTML = "";
    const line = arr => h.x.map((x, i) => [x, arr[i]]), top = 1.15 * Math.max(...h.drawn, ...(h.reference ?? [0]));
    const layers = [...(o.spans ?? []), {area: line(h.drawn), color: "var(--c1)", opacity: 0.15, base: 0}, {line: line(h.drawn), color: "var(--c1)", width: 1.6}];
    if (h.reference) layers.push({line: line(h.reference), color: "var(--ink-2)", width: 1.3, dash: "5 3"});
    layers.push(...(o.marks ?? []));
    chart(host, {x: [h.x[0] - h.dx / 2, h.x.at(-1) + h.dx / 2], y: [0, top], H: 180, xlabel: o.xlabel, ylabel: "density", label: o.xlabel, yticks: [], ml: 16, layers,
      hover: ({x}) => { const i = nearest(h.x, x); return {cross: h.x[i], html: `<b>${o.xlabel} ${sig(h.x[i])}</b>` + trow("var(--c1)", `drawn ${sig(h.drawn[i])} ± ${sig(h.se[i], 2)}`) + trow("var(--ink-2)", `N(0, 1) ${sig(h.reference[i])}`)
        + trow("var(--ink)", `std ${sig(h.std)} ± ${sig(h.std_se, 2)}, |z| > ${sig(h.x.at(-1) + h.dx / 2)}: ${pct(h.outside, 2)} ± ${sig(100 * h.outside_se, 2)}`)}; }});
  };
  grid.innerHTML = F.coords.map(() => `<div><div></div><div class="tip"></div></div>`).join("");
  F.coords.forEach((h, c) => one(grid.children[c].firstChild, h, {xlabel: h.name}));
  html("lg-flow", legendItem("var(--c1)", "inferred sources") + legendItem("var(--ink-2)", "N(0, 1), the flow's base", "5 3"));
}

function rankCard() {
  const b = B(), R = b.rank, q = R.snr.map(row => row.map(Math.log10)), ranks = q.map((_, i) => i + 1), at7 = Math.log10(PG.visible_snr);
  let host = document.getElementById("p-rank"); host.innerHTML = "";
  const lo = Math.min(at7, ...q.map(r => r[0])) - 0.1, hi = Math.max(at7, ...q.map(r => r[2])) + 0.1;
  const step = Math.max(1, Math.round(ranks.length / 8));
  chart(host, {x: [0.5, ranks.length + 0.5], y: [lo, hi], H: 240, xlabel: "slot", ylabel: "SNR", label: "SNR per slot",
    xticks: ranks.filter(n => n === 1 || n % step === 0).map(n => [n, `${n}`]), yticks: snrTicks([lo, hi]),
    layers: [{segs: q.map((r, i) => [[i + 1, r[0]], [i + 1, r[2]]]), color: "var(--c1)", width: 3}, {pts: q.map((r, i) => [i + 1, r[1]]), color: "var(--c1)", r: 4, opacity: 1},
      {hline: at7, color: "var(--c2)", width: 1.4, text: `SNR ${PG.visible_snr}`}],
    hover: ({x}) => { const i = clamp(Math.round(x) - 1, 0, ranks.length - 1); return {cross: i + 1, html: `<b>slot ${i + 1}</b>` + trow("var(--c1)", `median SNR ${sig(R.snr[i][1])} ± ${sig(R.snr_se[i][1], 2)}, 10–90% ${sig(R.snr[i][0])}–${sig(R.snr[i][2])}`) + trow("var(--c2)", `${pct(R.visible[i])} ± ${sig(100 * R.visible_se[i], 2)} at SNR ≥ ${PG.visible_snr}`)}; }});
  host = document.getElementById("p-iota"); host.innerHTML = "";
  const h = R.sin_iota, line = h.x.map((x, i) => [x, h.drawn[i]]);
  chart(host, {x: [-1, 1], y: [0, 1.15 * Math.max(0.5, ...h.drawn)], H: 240, xlabel: "sin ι", ylabel: "density", label: "inclination", yticks: [], ml: 16,
    layers: [{area: line, color: "var(--c1)", opacity: 0.15, base: 0}, {line, color: "var(--c1)", width: 1.6}, {hline: 0.5, color: "var(--ink-2)", width: 1.3, dash: "5 3"}],
    hover: ({x}) => { const i = nearest(h.x, x); return {cross: h.x[i], html: `<b>sin ι ${sig(h.x[i], 2)}</b>` + trow("var(--c1)", `inferred ${sig(h.drawn[i])} ± ${sig(h.se[i], 2)}`) + trow("var(--ink-2)", "galaxy 0.5")}; }});
  html("lg-rank", legendDot("var(--c1)", "median SNR per slot, with its 10–90% range") + legendItem("var(--c2)", `SNR ${PG.visible_snr}`) + legendItem("var(--c1)", "sin ι of the inferred sources") + legendItem("var(--ink-2)", "of the galaxy: uniform", "5 3"));
}

function segs() {
  for (const [key, opts] of Object.entries(OPTIONS)) {
    const box = document.getElementById(key);
    box.innerHTML = opts.map(([v, t]) => `<button type="button" data-v="${v}" aria-pressed="${S[key] === v}">${t}</button>`).join("");
    box.onclick = e => { const b = e.target.closest("button"); if (!b) return; S[key] = b.dataset.v; save(); schedule(); };
  }
}
function save() { history.replaceState(null, "", "#" + Object.entries(S).map(([k, v]) => `${k}=${v}`).join("&")); }
function load() {
  for (const part of location.hash.slice(1).split("&")) {
    const [k, v] = part.split("=");
    if (k in OPTIONS && OPTIONS[k].some(o => o[0] === v)) S[k] = v;
  }
}
function navLinks() {
  document.querySelectorAll(".nav a[data-page]").forEach(a => a.href = `${a.dataset.page}#band=${S.band}`);
}

function render() {
  for (const key of Object.keys(OPTIONS)) document.querySelectorAll(`#${key} button`).forEach(b => b.setAttribute("aria-pressed", b.dataset.v === S[key]));
  navLinks();
  html("tiles", B().tiles);
  cornerCard(); visibleCard(); flowCard(); rankCard();
}
let pending = 0;
const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; render(); }); };
addEventListener("resize", schedule);
addEventListener("hashchange", () => { load(); schedule(); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", schedule);
load();
segs();
render();
</script>
</body>
</html>
"""


def sig(v: float | None, n: int = 3) -> str:
    """v to n significant figures, plain at or above 10**n."""
    if v is None or not math.isfinite(v):
        return "–"
    return f"{round(v):,}" if abs(v) >= 10**n else f"{v:.{n}g}"


def pct(v: float, d: int = 1) -> str:
    """A share as a percentage, in exponent form when it would round to zero."""
    if v == 0:
        return "0%"
    return f"{100 * v:.1e}%" if v < 10 ** -(d + 2) else f"{100 * v:.{d}f}%"


def mhz(log_f: float) -> str:
    return sig(10**log_f * 1e3)


def rounded(a, digits: int = 4) -> list:
    """An array as a list of floats to `digits` significant figures, for the page's JSON."""
    return [float(f"{v:.{digits}g}") for v in np.asarray(a, dtype=float).ravel()]


def smooth(a: np.ndarray) -> np.ndarray:
    """corner.html's one-cell Gaussian along a 1-D array, reflected at both ends."""
    return np.convolve(np.pad(a, 2, mode="reflect"), SMOOTH, mode="valid")


def smooth2(h: np.ndarray) -> np.ndarray:
    """corner.html's one-cell Gaussian along both axes of a 2-D histogram, zero beyond it."""
    for axis in (0, 1):
        h = np.apply_along_axis(np.convolve, axis, h, SMOOTH, mode="same")
    return h


def phi(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def density2(h: np.ndarray) -> tuple[np.ndarray, list]:
    """A smoothed CELLS² histogram scaled to its peak, with the density levels holding MASSES of it."""
    h = smooth2(h)
    ordered = np.sort(h.ravel())[::-1]
    held = np.cumsum(ordered) / ordered.sum()
    levels = [ordered[np.searchsorted(held, m)] / ordered[0] for m in MASSES]
    return h / ordered[0], levels


def centres(lo: float, hi: float, bins: int) -> np.ndarray:
    return lo + (hi - lo) * (np.arange(bins) + 0.5) / bins


def density1(counts: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed density of per-batch counts over [lo, hi] and its batch-means standard error."""
    dx = (hi - lo) / counts.shape[1]
    norm = counts.sum(1, keepdims=True).sum(0) * dx
    each = np.stack([smooth(c) for c in counts]) * len(counts) / norm
    return each.mean(0), each.std(0, ddof=1) / math.sqrt(len(counts))


def flow_histogram(counts: np.ndarray, total: float, lo: float, hi: float, reference=None) -> dict:
    """The smoothed density of per-batch counts out of `total` values, with its standard error."""
    x = centres(lo, hi, counts.shape[1])
    dx = float(x[1] - x[0])
    each = np.stack([smooth(c) for c in counts]) * len(counts) / (total * dx)
    out = dict(
        x=rounded(x, 5),
        dx=dx,
        drawn=rounded(each.mean(0), 3),
        se=rounded(each.std(0, ddof=1) / math.sqrt(len(counts)), 2),
    )
    if reference is not None:
        out["reference"] = rounded(reference(x), 3)
    return out


def normal_mass(edges: np.ndarray, mean: np.ndarray, std: float) -> np.ndarray:
    """N(mean, std) mass between consecutive edges, one row per mean."""
    cdf = np.vectorize(phi)((edges[None] - mean[:, None]) / std)
    return np.diff(cdf, axis=1)


def galaxy_reference(prior: dict, f0_counts: np.ndarray, f0_range: list, ranges: list) -> tuple[list, dict]:
    """Galaxy sources at the inferred f0, by quadrature over (fdot, A) given f0: 1-D bin and 2-D cell masses."""
    weight = f0_counts / f0_counts.sum()
    log_f0 = centres(*f0_range, weight.size)
    mean = np.asarray(prior["intercept"]) + np.asarray(prior["slope"]) * log_f0[:, None]
    std, rho = prior["residual_std"], prior["residual_corr"]
    edges = lambda c, n: np.linspace(*ranges[c], n + 1)
    marginal = [weight.reshape(BINS, -1).sum(1)] + [
        weight @ normal_mass(edges(c, BINS), mean[:, c - 1], std[c - 1]) for c in (1, 2)
    ]
    pairs = {
        f"0{c}": (
            weight[:, None] * normal_mass(edges(c, CELLS), mean[:, c - 1], std[c - 1])
        )
        .reshape(CELLS, -1, CELLS)
        .sum(1)
        .T
        for c in (1, 2)
    }
    # (fdot, A): the bivariate density on SUB² points per cell, over f0 in coarser bins
    coarse = weight.reshape(F0_COARSE, -1).sum(1)
    coarse_mean = (weight[:, None] * mean).reshape(F0_COARSE, -1, 2).sum(1) / np.maximum(coarse, 1e-300)[:, None]
    x, y = (centres(*ranges[c], CELLS * SUB) for c in (1, 2))
    joint = np.zeros((y.size, x.size))
    for w, (mx, my) in zip(coarse, coarse_mean):
        if w == 0:
            continue
        u, v = (x - mx) / std[0], (y[:, None] - my) / std[1]
        joint += w * np.exp(-(u**2 - 2 * rho * u * v + v**2) / (2 * (1 - rho**2)))
    joint = joint.reshape(CELLS, SUB, CELLS, SUB).sum((1, 3))
    pairs["12"] = joint / joint.sum()
    return marginal, pairs


def in_subband(prior: dict, lo: float, hi: float) -> float:
    """The share of the galaxy above its f0 cut with log10 f0 in [lo, hi]."""
    cdf = lambda v: phi((v - prior["mean"][0]) / prior["std"][0])
    return (cdf(hi) - cdf(lo)) / (1 - cdf(prior["cut"]))


def pm(value: float, error: float, scale: float = 1.0, unit: str = "") -> str:
    """value ± its standard error, to the error's second digit."""
    value, error = scale * value, scale * error
    if error == 0:
        return f"{sig(value)}{unit}"
    digits = max(0, 1 - math.floor(math.log10(error)))
    return f"{value:.{digits}f} ± {error:.{digits}f}{unit}"


def band_page(rec: dict, c: dict, prior: dict) -> tuple[dict, dict]:
    """The page's data for one subband, and the numbers its text quotes."""
    lo, hi = (math.log10(f) for f in rec["problem"]["f0_range"])
    n_sources = rec["problem"]["n_sources"]
    grids, stats, errors = rec["grids"], rec["stats"], rec["errors"]
    ranges = grids["range"]
    total = {k: v.sum(0, dtype=np.float64) for k, v in c.items() if k != "points"}
    sources = rec["windows"] * n_sources
    visible_count = int(total["slot_visible"].sum())
    galaxy_marginal, galaxy_pairs = galaxy_reference(prior, total["f0"], grids["f0"], ranges)

    # the corner: the inferred sources against galaxy sources at the same f0
    marginal = []
    for i in range(3):
        a, b = ranges[i]
        drawn, se = density1(c[f"marginal{i}"], a, b)
        m = dict(
            x=rounded(centres(a, b, BINS), 5),
            catalogue=rounded(smooth(galaxy_marginal[i] / ((b - a) / BINS)), 3),
            drawn=rounded(drawn, 3),
            se=rounded(se, 2),
        )
        if visible_count >= 30:
            drawn, se = density1(c[f"visible{i}"], a, b)
            m["visible"], m["visible_se"] = rounded(drawn, 3), rounded(se, 2)
        marginal.append(m)
    pairs = {}
    for key in ("01", "02", "12"):
        drawn, drawn_levels = density2(total[f"pair{key}"].reshape(CELLS, CELLS))
        reference, levels = density2(galaxy_pairs[key])
        pairs[key] = dict(
            drawn=np.round(drawn.ravel(), 3).tolist(),
            drawn_levels=rounded(drawn_levels),
            catalogue=np.round(reference.ravel(), 3).tolist(),
            catalogue_levels=rounded(levels),
        )
    points = [rounded(row, 5) for row in c["points"]]

    # per window centre: the share of windows with at least n of their inferred sources visible
    edges = np.linspace(*grids["centre"], CENTRE_BINS + 1)
    levels = sorted({1, n_sources // 4, n_sources // 2, n_sources})

    # the flow's z per coordinate against its N(0, 1) base
    gauss = lambda x: np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)
    flow = dict(
        coords=[
            flow_histogram(c["z"][:, i], sources, -Z_RANGE, Z_RANGE, gauss)
            | dict(
                name=name,
                std=stats["z_std"][i],
                std_se=errors["z_std"][i],
                outside=stats["z_outside"][i],
                outside_se=errors["z_outside"][i],
            )
            for i, name in enumerate(Z_NAMES)
        ]
    )
    rank = dict(
        snr=stats["slot_snr"],
        snr_se=errors["slot_snr"],
        visible=stats["slot_visible"],
        visible_se=errors["slot_visible"],
        sin_iota=flow_histogram(c["sin_iota"], sources, -1.0, 1.0),
    )

    num = stats | dict(
        in_band=in_subband(prior, lo, hi),
        n_sources=n_sources,
        windows=rec["windows"],
        sources=sources,
        visible_count=visible_count,
        response_points=rec["problem"]["response_points"],
        span_max=float(c["span_max"].max()),
        z_max=float(c["z_max"].max()),
        last_slot_median=stats["slot_snr"][-1][1],
        errors=errors,
    )
    tile = (
        lambda key, v, note: f'<div class="tile"><div class="k">{key}</div><div class="v">{v}</div><div class="d">{note}</div></div>'
    )
    share = lambda key: pm(num[key], errors[key], 100, "%")
    tiles = "".join(
        [
            tile(
                "galaxy in the subband",
                pct(num["in_band"], 2),
                f"of the sources above {mhz(prior['cut'])} mHz; {n_sources} inferred per window",
            ),
            tile(
                f"windows with none at SNR ≥ {sig(VISIBLE_SNR)}",
                pct(num["none"], 1),
                f"± {sig(100 * errors['none'], 2)}; all {n_sources} in {share('all')}; {pm(num['mean_count'], errors['mean_count'])} on average",
            ),
            tile(
                f"inferred sources at SNR ≥ {sig(VISIBLE_SNR)}",
                pct(num["visible"], 1),
                f"± {sig(100 * errors['visible'], 2)}; median SNR {pm(num['snr_median'], errors['snr_median'])}; the last slot's {sig(num['last_slot_median'])}",
            ),
            tile(
                "drift over a bin",
                pct(num["drift_over"], 1),
                f"ḟT² median {sig(num['drift_median'])} bins; 99.9% of full responses within {sig(num['span_q999'])} bins, R = {num['response_points']}",
            ),
        ]
    )
    C = rec["curves"]
    page = dict(
        range=ranges,
        n_sources=n_sources,
        sources=sources,
        marginal=marginal,
        pairs=pairs,
        curves={
            k: rounded(C[k], 6) for k in ("log_f0", "fdot_mean", "amp_mean", "amp_snr7")
        },
        edges=rounded(edges, 6),
        visible=points,
        visible_count=visible_count,
        centre=dict(levels=levels, at_least=stats["at_least"], se=errors["at_least"]),
        flow=flow,
        rank=rank,
        tiles=tiles,
    )
    return page, num


def fit_table(prior: dict) -> str:
    """The catalogue fit: the Gaussian's mean, std and correlations, and (fdot, A) given f0."""
    rows = "".join(
        f"<tr><td>log₁₀ {name}</td><td>{prior['mean'][i]:.3f}</td><td>{prior['std'][i]:.3f}</td>"
        + "".join(f"<td>{prior['corr'][i][j]:.3f}</td>" for j in range(3))
        + "</tr>"
        for i, name in enumerate(("f₀", "ḟ", "A"))
    )
    given = "".join(
        f"<tr><td>log₁₀ {name}</td><td>{prior['slope'][i]:.3f}</td><td>{prior['intercept'][i]:.2f}</td><td>{prior['residual_std'][i]:.3f}</td></tr>"
        for i, name in enumerate(("ḟ", "A"))
    )
    return (
        "<b>The catalogue's Gaussian</b> (parent, before the cut)"
        f"<table><tr><th></th><th>mean</th><th>std</th><th>corr f₀</th><th>corr ḟ</th><th>corr A</th></tr>{rows}</table>"
        "<b>Given log₁₀ f₀</b>"
        f"<table><tr><th></th><th>slope</th><th>intercept</th><th>residual std</th></tr>{given}</table>"
        f"The residuals correlate at r = {prior['residual_corr']:.3f}."
    )


def main() -> None:
    d = json.loads((DATA / "f0-fdot-amplitude.json").read_text())
    prior = d["prior"]
    bands, nums = {}, {}
    for band in BANDS:
        bands[band], nums[band] = band_page(
            d["bands"][band], dict(np.load(DATA / f"{band}-counts.npz")), prior
        )
    span = lambda b: "{:g}–{:g}".format(
        *(1e3 * f for f in d["bands"][b]["problem"]["f0_range"])
    )
    page = dict(
        bands=bands,
        names=[[b, f"{b[4:]}: {span(b)} mHz"] for b in BANDS],
        cells=CELLS,
        visible_snr=VISIBLE_SNR,
    )
    per_band = lambda key, fmt: ", ".join(f"{fmt(nums[b][key])} ({b[4:]})" for b in BANDS)
    signed = lambda v: f"{v:+.2f}".replace("-", "−")
    windows = ", ".join(f"{nums[b]['windows']:,} ({b[4:]})" for b in BANDS)
    share = lambda key: ", ".join(f"{pm(nums[b][key], nums[b]['errors'][key], 100, '%')} ({b[4:]})" for b in BANDS)

    sub = (
        f"The galaxy holds {prior['sources']:,} double white dwarfs whose (log₁₀ f₀, log₁₀ ḟ, log₁₀ A) follow one Gaussian, fitted to a catalogue. "
        f"Window centres follow one broken power law in f₀ (peak at {sig(1e3 * d['window_f0'][0])} mHz, e-folding widths {sig(d['window_f0'][1])} below and {sig(d['window_f0'][2])} above in ln f), shared linearly between neighbours over each overlap; "
        f"the five subbands hold {', '.join(pct(d['bands'][b]['window_share'], 1) for b in BANDS)} of the windows. "
        "Each window is filled with the galaxy's sources, and the flow is asked for the S loudest, by falling ρ̃, their SNR over the instrument and the unresolved sources. SNR on this page is over the instrument alone. "
        "This page shows those inferred sources, which of them the data see, and what the flow is given. "
        f"Measured on stratified windows, {windows}; ± is one standard error over {d['bands']['band1']['batches']} independent batches. "
        f"Built {date.today().isoformat()} from <code>data/</code> (commit <code>{d['commit'][:7]}</code>{', src dirty' if d['src_dirty'] else ''})."
    )
    corner_note = (
        "The corner of the three log parameters over the subband's inferred sources. The diagonal holds each one's density; the cells below it hold each pair's, smoothed by a one-cell Gaussian "
        f"on a {CELLS} × {CELLS} grid, filled more opaque where denser and outlined where it holds 39% and 86% of the sources (1σ and 2σ in 2-D). "
        "The dashed contours are galaxy sources at the same f₀, (ḟ, A) integrated over the Gaussian given f₀: the gap between the two is what picking the loudest does. Where a window holds fewer than S loud sources, faint ones fill the last slots, with A below the amplitude unit (about SNR 1): they are the second cloud under the galaxy's. "
        f"The orange dots are a uniform sample of the inferred sources at SNR ≥ {sig(VISIBLE_SNR)}, with their own density on the diagonal; "
        "the orange line in (f₀, A) is the amplitude a source needs for SNR 7, averaged over sky and orientation."
    )
    visible_note = (
        f"Per bin of window centre ({CENTRE_BINS} log bins, overlaps included), the share of windows with at least n of their S inferred sources at SNR ≥ {sig(VISIBLE_SNR)}. "
        "This counts inferred slots, so it stops at S; the source-count report counts every visible source in the window."
    )
    flow_note = (
        "Per inferred source, what the flow learns: z = (x − μ) / σ of each chart coordinate in the prior's frame (<code>chart.prior_moments</code>), "
        "the frame the network starts from before the data shift it. The moments are the galaxy's, not those of its loudest sources, so z need not have unit width. "
        "The flow transports its N(0, 1) base (dashed) to z. z± are the two circular polarization amplitudes; hover for each z's std and its share beyond the axis."
    )
    rank_note = (
        "Left: the SNR of each slot's source over the instrument alone; the slots fall in ρ̃, which also counts the unresolved sources as noise. Right: sin ι over all slots. The galaxy's orientations are isotropic, so its sin ι is uniform; "
        "a source seen near a pole is louder at the same amplitude, so the ranking favours sin ι = ±1."
    )
    stds = {b: np.array(nums[b]["z_std"]) for b in BANDS}
    meaning = [
        "<b>What the flow must infer changes from subband to subband.</b> "
        f"The share of inferred sources at SNR ≥ {sig(VISIBLE_SNR)} is {share('visible')}; "
        f"windows with none are {share('none')}. Where a window has none, the best answer is the prior over its loudest sources.",
        "<b>The inferred sources are not a fair draw of the galaxy.</b> "
        f"At fixed f₀ their mean log₁₀ A sits {per_band('amp_excess', signed)} scatters from the galaxy's, and log₁₀ ḟ, correlated with A, {per_band('fdot_excess', signed)}. "
        "Up is what picking the loudest of many does. In subbands 4 and 5 the galaxy runs out of loud sources and faint ones fill the slots left: "
        f"{pct(nums['band4']['faint'])} and {pct(nums['band5']['faint'])} of slots hold a source with A below the amplitude unit, about SNR 1.",
        "<b>Ranking by SNR picks poles.</b> "
        f"{share('face_on')} of inferred sources have |sin ι| > 0.75, against 25% of the galaxy.",
        "<b>z is not a unit normal in the prior's frame.</b> "
        "The std of z± runs "
        + ", ".join(f"{stds[b][4:].min():.2f}–{stds[b][4:].max():.2f} ({b[4:]})" for b in BANDS)
        + "; of the other four coordinates, "
        + ", ".join(f"{stds[b][:4].min():.2f}–{stds[b][:4].max():.2f} ({b[4:]})" for b in BANDS)
        + ". The 99.99% quantile of |z| is "
        + per_band("z_q9999", sig)
        + ".",
        "<b>ḟ starts to matter in the upper subbands.</b> "
        f"{per_band('drift_over', pct)} of inferred sources drift by more than a bin over the observation. "
        "99.9% of full responses lie within "
        + ", ".join(f"{sig(nums[b]['span_q999'])} bins at R = {nums[b]['response_points']}" for b in BANDS)
        + ", by subband: R cuts its faint edges, and the response-span report measures the SNR² that costs.",
    ]

    out_html = PAGE
    for key, value in dict(
        SUB=sub,
        N_CORNER=corner_note,
        FIT=fit_table(prior),
        N_VISIBLE=visible_note,
        N_FLOW=flow_note,
        N_RANK=rank_note,
        MEANING="".join(f"<li>{t}</li>" for t in meaning),
        PAGE=json.dumps(page, separators=(",", ":")),
    ).items():
        out_html = out_html.replace(f"__{key}__", value)
    OUT.write_text(out_html)
    for band, num in nums.items():
        errors = num["errors"]
        print(band, f"windows={num['windows']:,}", f"in_band={num['in_band']:.6g}")
        for k in errors:
            if k not in ("slot_snr", "slot_visible", "at_least"):
                print(f"  {k} = {np.round(num[k], 7).tolist()} ± {np.array(errors[k], dtype=float).round(8).tolist()}")
        print(f"  span_max={num['span_max']:.0f} z_max={num['z_max']:.1f} visible_count={num['visible_count']}")
        for slot in (0, num["n_sources"] - 1):
            print(f"  slot {slot + 1} snr 10/50/90 = {np.round(num['slot_snr'][slot], 4).tolist()} ± {np.round(errors['slot_snr'][slot], 5).tolist()}")
    print("\n".join(f"- {t}" for t in meaning))
    print(f"wrote {OUT} ({len(out_html) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
