"""Write source-count.html from data/: how many visible sources a window holds, by its centre, its length and its subband.

Run from the repo root:
    uv run --frozen python reports/prior/source-count/scripts/build_page.py
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
from einops import reduce
from jaxtyping import Float
from scipy.stats import poisson

import rates
from rates import SNR_STEP, SNR_STEPS
from canna.lisa.config import Config
from canna.lisa.physics import SKY_CATALOGUE_SOURCES
from canna.lisa.problem import OVERLAP, SUBBANDS, WINDOW_RESPONSES, WINDOW_F0, LisaGB, subband_problems
from canna.lisa.simulator import subband_shares, window_density

FOLDER = Path(__file__).parents[1]
# what counts as noise: its button, and how a visible source is described
NOISES = {
    "instrument": ("the instrument", "alone against the instrument's noise"),
    "everything": ("+ all other sources", "over the instrument's noise and every other source"),
    "resolved": ("+ other sources, resolved ones excluded", "over the instrument's noise and the unresolved sources"),
}
DEFAULT_NOISE = "resolved"
NOISE_NOTES = {
    "instrument": "Each source is taken alone, as if no other existed.",
    "resolved": "From drawn galaxies: a source is resolved when it reaches the threshold over the instrument's noise and every source that is not resolved. "
    "The split is found by iteration, starting with nothing resolved and adding every source that passes, until none is left to add.",
    "everything": "From drawn galaxies: nothing is removed, so a loud source hides its neighbours.",
}
NOISE_MEANING = {
    "instrument": "<b>This count ignores the other sources.</b> Below about 3 mHz the galaxy itself is louder than the instrument, so fewer sources can be told "
    "apart there than are counted here.",
    "resolved": "<b>This count assumes a perfect subtraction.</b> Resolved sources leave the noise without a trace, even where several overlap, "
    "so a real analysis resolves somewhat fewer. The split is also not unique: started with everything resolved and dropping what fails, the iteration "
    "stops at __SHRUNK__ sources instead of __GROWN__. The larger set holds together only once it is known.",
    "everything": "<b>This is what a search for one source at a time would find</b>, with every neighbour left in the data.",
}
WIDTHS = tuple(2**k for k in range(5, 12))
# src's cells of window centres, merged this many at a time
MERGED_CELLS = 4

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prior: visible sources per window</title>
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
  --c1: #2a78d6; --c2: #eb6834; --c3: #1baf7a; --c4: #eda100; --b1: #1baf7a; --b2: #1b97b4; --b3: #2a78d6; --b4: #5a5fdc; --b5: #8d4bc4;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --c1: #3987e5; --c2: #d95926; --c3: #199e70; --c4: #c98500; --b1: #25c48a; --b2: #2fb0ce; --b3: #4a92ec; --b4: #8488f2; --b5: #b27be0;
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
.row { display: flex; align-items: center; justify-content: flex-start; gap: 8px; margin-bottom: 10px; }
.controls { position: sticky; top: 0; z-index: 3; display: flex; flex-wrap: wrap; align-items: center; gap: 8px 24px; margin: 0 0 16px; padding: 8px 0; font-size: 13px; color: var(--ink-2); background: var(--page); }
.controls b { color: var(--ink); font-variant-numeric: tabular-nums; }
.controls b.val { display: inline-block; min-width: 4.5ch; }
.controls label { display: inline-flex; align-items: center; gap: 6px; }
.controls input[type=range] { width: 160px; accent-color: var(--c1); }
.seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; vertical-align: middle; }
.seg button { font: inherit; color: var(--ink-2); background: transparent; border: 0; padding: 4px 10px; cursor: pointer; }
.seg button + button { border-left: 1px solid var(--border); }
.seg button[aria-pressed="true"] { background: var(--ink); color: var(--surface); }
svg { width: 100%; height: auto; display: block; overflow: visible; }
svg text { font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg text.lab { fill: var(--ink-2); paint-order: stroke; stroke: var(--surface); stroke-width: 3px; }
table { border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
th { color: var(--ink-2); font-weight: 500; vertical-align: bottom; }
th:first-child, td:first-child { text-align: left; white-space: nowrap; }
.scroll { overflow-x: auto; }
.box { width: 14px; height: 10px; border: 1px solid var(--border); display: inline-block; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); display: none; white-space: nowrap; z-index: 2; }
.tip .row { color: var(--ink-2); font-variant-numeric: tabular-nums; margin: 0; gap: 6px; }
.meaning ul { margin: 8px 0 0; padding-left: 20px; }
.meaning li { margin: 0 0 8px; max-width: 80ch; }
#err { position: sticky; top: 0; z-index: 10; background: #c0392b; color: #fff; padding: 10px 16px; font-size: 14px; }
</style>
</head>
<body>
<div id="err" role="alert" hidden></div>
<main>
<p class="nav">The LisaGB prior by parameter group: <a data-page="../f0-fdot-amplitude/f0-fdot-amplitude.html" href="../f0-fdot-amplitude/f0-fdot-amplitude.html">f₀, ḟ, A</a> · <a data-page="../polarization/polarization.html" href="../polarization/polarization.html">polarization</a> · <a data-page="../sky/sky.html" href="../sky/sky.html">sky</a> · <a data-page="../response-span/response-span.html" href="../response-span/response-span.html">response span</a> · <b>source count</b></p>
<h1>The LisaGB prior: visible sources per window</h1>
<p class="sub">__SUB__</p>
<div class="controls">
  <span>noise is <span class="seg" id="ctl-noise"></span></span>
  <label>count sources at SNR ≥ <b id="v-snr" class="val"></b> <input type="range" id="ctl-snr" min="0" step="__SNR_STEP__" max="__SNR_MAX__" aria-label="SNR threshold"></label>
  <span>window <span class="seg" id="ctl-w"></span> bins</span>
</div>
<div class="tiles" id="tiles"></div>
<p class="note" id="noise-note"></p>
<div class="card">
  <h2>Which subband a training window comes from</h2>
  <p class="note">A training window's subband sets its response width R, window length K and inferred sources S. Window centres follow one broken power law in f₀ (peak at __WINDOW_MHZ__ mHz, e-folding widths __WINDOW_BELOW__ below and __WINDOW_ABOVE__ above in ln f), and each batch takes a subband as often as it holds windows. Neighbours blend from the edge ÷ __OVERLAP__ to the edge × __OVERLAP__ (dashed: the edges). Top: of the windows centred at a frequency, each subband's share. Bottom: where the windows are. The controls above do not change these plots.</p>
  <div class="legend" id="lg-share"></div>
  <div id="p-share"></div><div class="tip"></div>
  <div id="p-density"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>By centre frequency</h2>
  <p class="note">Sources in the window's interior, the middle half, where f₀ is inferred, against the window's centre. The spread at one centre is the chance of the draw (Poisson). Dashed lines divide the subbands; the orange steps are the sources each subband infers, S.</p>
  <div class="legend" id="lg-centre"></div>
  <div id="p-centre"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>By centre frequency and window length</h2>
  <p class="note">The mean count over every pair of centre and length. The black steps are the subbands' windows, each labelled with its S: a subband infers all it holds, on average, where its step lies on a colour below that S.</p>
  <div class="legend" id="lg-map"></div>
  <div id="p-map"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>By subband</h2>
  <p class="note">The share of a subband's training windows that hold more than k sources, their centres drawn as training draws them (overlaps included). The dot marks k = S: its height is the share of windows with more sources than the subband infers.</p>
  <div class="legend" id="lg-tail"></div>
  <div id="p-tail"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>The subbands at their own windows</h2>
  <p class="note">Counts are per window interior. The medians, percentiles and shares of windows are over the subband's training windows; the means' ranges are over the centres between its edges. “Inferred” is the share of the subband's sources at this SNR that fall among the S loudest of their window, when the interiors tile the subband. The last column counts the subband's sources in __GALAXIES__ drawn galaxies (the lowest subband with those below it): its ± is the scatter between galaxies, the error of their mean is __ROOT__ times smaller.</p>
  <div class="scroll"><table id="table"></table></div>
</div>
<div class="card meaning">
  <h2>What this means</h2>
  <ul id="meaning"></ul>
</div>
</main>
<script>
const PG = __PAGE__;
const S = {noise: PG.default_noise, snr: PG.default_snr, w: 0};
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const sig = (v, n = 3) => Number.isFinite(v) ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(n - 1) : (+v.toPrecision(n)).toString()) : "–";
const pct = (v, d = 1) => Number.isNaN(v) ? "–" : v > 0 && v < 10 ** -(d + 2) ? `${(100 * v).toExponential(1)}%` : `${(100 * v).toFixed(d)}%`;
const nearest = (xs, v) => xs.reduce((best, x, i) => Math.abs(x - v) < Math.abs(xs[best] - v) ? i : best, 0);
const mhz = f => sig(f * 1e3, 3);
const count = k => k >= 1e6 ? `${+(k / 1e6).toPrecision(3)}M` : k >= 1e4 ? `${+(k / 1e3).toPrecision(3)}k` : k.toLocaleString();

// state in the address bar: #noise=resolved&snr=7&w=512, w = 0 for each subband's own window
function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  if (q.get("noise") in PG.noises) S.noise = q.get("noise");
  if (q.has("snr") && +q.get("snr") >= 0 && +q.get("snr") <= PG.snr_max) S.snr = Math.round(+q.get("snr") / PG.snr_step) * PG.snr_step;
  if ([0, ...PG.widths].includes(+q.get("w"))) S.w = +q.get("w");
}
function writeHash() {
  history.replaceState(null, "", "#" + new URLSearchParams(Object.entries(S)).toString());
}

function tip(host, ev, html) {
  const t = host.nextElementSibling, card = host.closest(".card").getBoundingClientRect();
  t.innerHTML = html; t.style.display = "block";
  const x = ev.clientX - card.left + 14, y = ev.clientY - card.top + 14;
  t.style.left = `${Math.min(x, card.width - t.offsetWidth - 8)}px`; t.style.top = `${y}px`;
}
const untip = host => host.nextElementSibling.style.display = "none";
const trow = (color, text) => `<div class="row">${color ? `<i class="dot" style="background:${color};width:8px;height:8px"></i>` : ""}${text}</div>`;
const legendItem = (color, text, dash) => `<span><svg width="22" height="10"><line x1="1" x2="21" y1="5" y2="5" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""}/></svg>${text}</span>`;
const html = (id, text) => document.getElementById(id).innerHTML = text;

function niceTicks(lo, hi, n = 4) {
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0)), r = step0 / mag;
  const step = (r >= 5 ? 10 : r >= 2 ? 5 : r >= 1 ? 2 : 1) * mag, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toPrecision(12));
  return out;
}
// generic plot: layers in data units; ticks as [position, label] pairs
function chart(host, o) {
  const W = Math.max(300, host.clientWidth), H = o.H ?? 280, m = {l: 54, r: 16, t: 18, b: o.xlabel ? 38 : 8};
  const [x0, x1] = o.x, [y0, y1] = o.y;
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const cx = v => clamp(X(v), m.l, W - m.r), cy = v => clamp(Y(v), m.t, H - m.b);
  const pts = arr => arr.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" ");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.label}">`;
  (o.yticks ?? niceTicks(y0, y1, 4).map(t => [t, sig(t, 3)])).forEach(([t, l]) => s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${l}</text>`);
  (o.xticks ?? niceTicks(x0, x1, 5).map(t => [t, sig(t, 3)])).forEach(([t, l]) => s += `${o.xgrid ? `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--grid)"/>` : ""}<line x1="${X(t)}" x2="${X(t)}" y1="${H - m.b}" y2="${H - m.b + 4}" stroke="var(--axis)"/>${o.xlabel ? `<text x="${X(t)}" y="${H - m.b + 17}" text-anchor="middle">${l}</text>` : ""}`);
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--axis)"/>`;
  s += `${o.xlabel ? `<text x="${(m.l + W - m.r) / 2}" y="${H - 3}" text-anchor="middle">${o.xlabel}</text>` : ""}<text x="${m.l}" y="${m.t - 6}">${o.ylabel}</text>`;
  s += `<clipPath id="clip-${host.id}"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/></clipPath><g clip-path="url(#clip-${host.id})">`;
  for (const L of o.layers) {
    if (L.ribbon) s += `<polygon points="${pts([...L.ribbon.map(([x, lo]) => [x, lo]), ...L.ribbon.map(([x, , hi]) => [x, hi]).reverse()])}" fill="${L.color}" opacity="${L.opacity}"/>`;
    if (L.cell) s += `<rect x="${X(L.cell[0]).toFixed(1)}" y="${Y(L.cell[3]).toFixed(1)}" width="${(X(L.cell[1]) - X(L.cell[0]) + 0.3).toFixed(1)}" height="${(Y(L.cell[2]) - Y(L.cell[3]) + 0.3).toFixed(1)}" fill="${L.color}"/>`;
    if (L.line && L.line.length) s += `<polyline points="${pts(L.line)}" fill="none" stroke="${L.color}" stroke-width="${L.width ?? 2}" stroke-linejoin="round"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.pts) L.pts.forEach(p => s += `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${L.r ?? 2}" fill="${L.color}" opacity="${L.opacity ?? 0.7}"/>`);
    if (L.hline !== undefined) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(L.hline)}" y2="${Y(L.hline)}" stroke="${L.color ?? "var(--ink-2)"}" stroke-width="${L.width ?? 1.2}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.vline !== undefined) s += `<line x1="${X(L.vline)}" x2="${X(L.vline)}" y1="${m.t}" y2="${H - m.b}" stroke="${L.color ?? "var(--ink-2)"}" stroke-width="${L.width ?? 1.2}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
  }
  s += "</g>";
  // labels outside the clip, so text at an edge stays readable
  for (const L of o.layers) {
    if (L.vline !== undefined && L.text) s += `<text class="lab" x="${cx(L.vline) + (L.tdx ?? 0)}" y="${m.t + 12 + (L.dy ?? 0)}" text-anchor="${L.anchor ?? "middle"}">${L.text}</text>`;
    if (L.mark) s += `<text class="lab" x="${X(L.mark[0])}" y="${Y(L.mark[1]) - 7}" text-anchor="middle">${L.text}</text>`;
    if (L.hline !== undefined && L.text) s += `<text class="lab" x="${L.left ? m.l + 4 : W - m.r - 4}" y="${cy(L.hline) - 4}" text-anchor="${L.left ? "start" : "end"}">${L.text}</text>`;
  }
  s += `<line class="cross" y1="${m.t}" y2="${H - m.b}" stroke="var(--axis)" visibility="hidden"/>`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  host.insertAdjacentHTML("beforeend", s + "</svg>");
  const svg = host.lastElementChild, cross = svg.querySelector(".cross"), hit = svg.querySelector(".hit");
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W, py = (ev.clientY - r.top) / r.height * H;
    const out = o.hover({x: x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0), y: y0 + (H - m.b - py) / (H - m.t - m.b) * (y1 - y0)});
    cross.setAttribute("visibility", out ? "visible" : "hidden");
    if (!out) return untip(host);
    cross.setAttribute("x1", X(out.cross)); cross.setAttribute("x2", X(out.cross));
    tip(host, ev, out.html);
  });
  hit.addEventListener("pointerleave", () => { untip(host); cross.setAttribute("visibility", "hidden"); });
}

// Numerical Recipes' erfc, fractional error below 1.2e-7 everywhere, so tails stay accurate
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
    + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
const normCdf = z => 0.5 * erfc(-z / Math.SQRT2);

const HALF = PG.interior / (2 * PG.t_obs);
const shareAt = (row, x) => { const u = clamp((x - PG.x[0]) / (PG.x[1] - PG.x[0]), 0, PG.x.length - 1), i = Math.min(Math.floor(u), PG.x.length - 2); return row[i] + (u - i) * (row[i + 1] - row[i]); };
// mean number of sources in the interior of a K-bin window centred at 10**x Hz: rates.mean_count
function meanCount(x, K, row) {
  const f = 10 ** x, lo = Math.log10(f - K * HALF), hi = Math.log10(f + K * HALF), n = PG.simpson.length;
  let s = 0;
  for (let i = 0; i < n; i++) { const u = lo + i / (n - 1) * (hi - lo); s += PG.simpson[i] * Math.exp(-0.5 * ((u - PG.mean) / PG.std) ** 2) * shareAt(row, u); }
  return PG.peak * s * (hi - lo);
}

// a Poisson cdf over integers k: exact by recurrence up to a mean of 500, normal past it
function poisson(mean) {
  const sd = Math.sqrt(mean), top = Math.ceil(mean + 8 * sd + 10);
  if (mean > 500) return {mean, top, cdf: k => k < 0 ? 0 : normCdf((Math.floor(k) + 0.5 - mean) / sd)};
  const end = Math.ceil(mean + 12 * sd + 20), cum = new Float64Array(end + 1);
  let pmf = Math.exp(-mean), s = 0;
  for (let k = 0; k <= end; k++) { s += pmf; cum[k] = Math.min(s, 1); pmf *= mean / (k + 1); }
  return {mean, top, cdf: k => k < 0 ? 0 : k > end ? 1 : cum[Math.floor(k)]};
}
// the smallest integer k with cdf(k) >= y, by bisection on [0, hi]
function quantile(cdf, y, hi) {
  if (cdf(0) >= y) return 0;
  let lo = 0;
  while (hi - lo > 1) { const m = Math.floor((lo + hi) / 2); if (cdf(m) >= y) hi = m; else lo = m; }
  return hi;
}

const LEVELS = [0.01, 0.1, 0.5, 0.9, 0.99], PER_BAND = 120;
const bandColor = b => `var(--b${b.band})`;
const row = () => PG.noises[S.noise].reaching[Math.round(S.snr / PG.snr_step)];
const lengthIn = b => S.w || b.K;
const noun = () => S.snr ? `sources at SNR ≥ ${sig(S.snr)}` : "sources";
// per subband the count over centres between its edges, and its cdf over the windows training draws
function windows(K) {
  return PG.bands.map((b, j) => {
    const lo = Math.log10(b.lo), hi = Math.log10(b.hi);
    const x = Array.from({length: PER_BAND}, (_, i) => lo + i / (PER_BAND - 1) * (hi - lo));
    const P = x.map(v => poisson(meanCount(v, K(b), row())));
    const trained = b.windows.map(([v, weight]) => ({weight, p: poisson(meanCount(v, K(b), row()))}));
    // summed as tails and over the weights' total, which their rounding leaves off 1
    const total = trained.reduce((s, t) => s + t.weight, 0);
    const cdf = k => 1 - trained.reduce((s, t) => s + t.weight * (1 - t.p.cdf(k)), 0) / total, top = Math.max(...P.concat(trained.map(t => t.p)).map(p => p.top));
    return {b, x, P, cdf, top, q: P.map(p => LEVELS.map(y => quantile(p.cdf, y, p.top)))};
  });
}

const at = k => Math.log10(k + 1);
function kTicks(top) {
  const out = [[0, "0"]];
  for (let e = 0; 10 ** e <= top; e++) for (const m of top > 1e3 ? [1] : [1, 3]) if (m * 10 ** e <= top) out.push([at(m * 10 ** e), count(m * 10 ** e)]);
  return out;
}
const xRange = [Math.log10(PG.bands[0].lo), Math.log10(PG.bands.at(-1).hi)];
const fTicks = PG.f_ticks.map(f => [Math.log10(f), sig(f * 1e3, 2)]);
const dividers = () => PG.bands.slice(1).map(b => ({vline: Math.log10(b.lo), color: "var(--axis)", width: 1, dash: "3 3"}))
  .concat(PG.bands.map(b => ({vline: (Math.log10(b.lo) + Math.log10(b.hi)) / 2, width: 0, text: `${b.band}`, dy: -8})));
const bandAt = x => PG.bands.findIndex((b, i) => x < Math.log10(b.hi) || i === PG.bands.length - 1);

function controls() {
  html("ctl-noise", Object.entries(PG.noises).map(([k, n]) => `<button data-v="${k}" aria-pressed="${S.noise === k}">${n.button}</button>`).join(""));
  document.querySelectorAll("#ctl-noise button").forEach(b => b.onclick = () => { S.noise = b.dataset.v; schedule(); });
  html("tiles", PG.noises[S.noise].tiles); html("noise-note", PG.noises[S.noise].note); html("meaning", PG.noises[S.noise].meaning);
  html("ctl-w", [0, ...PG.widths].map(w => `<button data-v="${w}" aria-pressed="${S.w === w}">${w || "each subband's own"}</button>`).join(""));
  document.querySelectorAll("#ctl-w button").forEach(b => b.onclick = () => { S.w = +b.dataset.v; schedule(); });
  html("v-snr", S.snr === 0 ? "0 (all)" : sig(S.snr));
}

// a subband's part of the windows at a centre: 1 inside, a linear ramp across each overlap
function ramp(b, x) {
  const [a, c, d, e] = b.ramps;
  return x < a || x > e ? 0 : x < c ? (x - a) / (c - a) : x > d ? (e - x) / (e - d) : 1;
}
function subbandShares(x) {
  const height = PG.bands.map(b => ramp(b, x)), total = height.reduce((s, v) => s + v, 0);
  return height.map(v => total ? v / total : 0);
}
// share of all training windows per dex of centre: the power law times the subband's ramp
const windowDensity = (b, x) => ramp(b, x) * Math.exp(-Math.abs(x - PG.window.peak) / (x < PG.window.peak ? PG.window.below : PG.window.above)) / PG.window.norm;
function shareCard() {
  const host = document.getElementById("p-share"); host.innerHTML = "";
  const xs = [...Array.from({length: 1200}, (_, i) => xRange[0] + i / 1199 * (xRange[1] - xRange[0])), ...PG.bands.flatMap(b => b.ramps)].sort((a, b) => a - b);
  const shares = xs.map(subbandShares);
  const layers = dividers().concat(PG.bands.map((b, j) => ({color: bandColor(b), line: xs.map((x, i) => [x, shares[i][j]]).filter(([x]) => x >= b.ramps[0] && x <= b.ramps[3])})));
  chart(host, {x: xRange, y: [0, 1.04], H: 220, xlabel: "window centre [mHz]", ylabel: "share of the training windows at this centre", label: "share of each subband's window shape against window centre",
    xticks: fTicks, yticks: [0, 0.25, 0.5, 0.75, 1].map(v => [v, `${100 * v}%`]), layers,
    hover: ({x}) => {
      const at = clamp(x, ...xRange), share = subbandShares(at);
      return {cross: at, html: `<b>${mhz(10 ** at)} mHz</b>` + PG.bands.map((b, j) => share[j] > 0 ? trow(bandColor(b), `subband ${b.band}: ${pct(share[j], 0)}, R = ${b.R}, K = ${b.K}, S = ${b.S}`) : "").join("")};
    }});
  const density = document.getElementById("p-density"); density.innerHTML = "";
  const curves = PG.bands.map(b => xs.filter(x => x >= b.ramps[0] && x <= b.ramps[3]).map(x => [x, windowDensity(b, x)]));
  const top = 1.08 * Math.max(...curves.flat().map(p => p[1]));
  chart(density, {x: xRange, y: [0, top], H: 220, xlabel: "window centre [mHz]", ylabel: "training windows per dex", label: "density of the training windows' centres, by subband",
    xticks: fTicks, yticks: Array.from({length: Math.floor(top / 0.5) + 1}, (_, i) => [i * 0.5, `${50 * i}%`]),
    layers: dividers().concat(PG.bands.map((b, j) => ({color: bandColor(b), line: curves[j]}))),
    hover: ({x}) => {
      const at = clamp(x, ...xRange);
      return {cross: at, html: `<b>${mhz(10 ** at)} mHz</b>` + PG.bands.map(b => windowDensity(b, at) > 0 ? trow(bandColor(b), `subband ${b.band}: ${pct(windowDensity(b, at), 1)} of all windows per dex`) : "").join("")};
    }});
  html("lg-share", PG.bands.map(b => legendItem(bandColor(b), `subband ${b.band} (R = ${b.R}, K = ${b.K}, S = ${b.S}): ${pct(b.share, 1)} of all windows`)).join(""));
}

function centreCard(D) {
  const host = document.getElementById("p-centre"); host.innerHTML = "";
  const top = Math.max(at(40), ...D.flatMap(d => d.q.map(q => at(q[4]))));
  const layers = dividers();
  for (const [lo, hi, opacity] of [[0, 4, 0.16], [1, 3, 0.3]]) for (const d of D)
    layers.push({ribbon: d.x.map((x, i) => [x, at(d.q[i][lo]), at(d.q[i][hi])]), color: "var(--c1)", opacity});
  for (const d of D) layers.push({line: d.x.map((x, i) => [x, at(d.q[i][2])]), color: "var(--c1)", width: 2});
  for (const {b} of D) layers.push({line: [[Math.log10(b.lo), at(b.S)], [Math.log10(b.hi), at(b.S)]], color: "var(--c2)", width: 2.4});
  chart(host, {x: xRange, y: [0, top * 1.03], H: 340, xlabel: "window centre [mHz]", ylabel: `${noun()} per window`, label: "count quantiles against window centre",
    xticks: fTicks, yticks: kTicks(10 ** top - 1), layers,
    hover: ({x}) => {
      const d = D[bandAt(x)], i = nearest(d.x, x), q = d.q[i];
      return {cross: d.x[i], html: `<b>${mhz(10 ** d.x[i])} mHz, subband ${d.b.band}, ${lengthIn(d.b)} bins</b>`
        + trow("var(--c1)", `median ${q[2].toLocaleString()}, mean ${sig(d.P[i].mean)}`)
        + trow("", `10–90%: ${q[1].toLocaleString()} to ${q[3].toLocaleString()}`) + trow("", `1–99%: ${q[0].toLocaleString()} to ${q[4].toLocaleString()}`)
        + trow("var(--c2)", `infers ${d.b.S}; ${pct(1 - d.P[i].cdf(d.b.S))} of windows here hold more`)};
    }});
  const swatch = (o, t) => `<span><i class="box" style="background:var(--c1);opacity:${o}"></i>${t}</span>`;
  html("lg-centre", legendItem("var(--c1)", "median") + swatch(0.45, "10–90%") + swatch(0.16, "1–99%") + legendItem("var(--c2)", "inferred, S"));
}

const STEPS = [1, 4, 16, 32, 64, 128], K_LOG = [4, 11];
const mapShade = j => `color-mix(in srgb, var(--c1) ${[4, 16, 30, 46, 64, 82, 100][j]}%, var(--surface))`;
function mapCard() {
  const host = document.getElementById("p-map"); host.innerHTML = "";
  const nx = 240, ny = 84, dx = (xRange[1] - xRange[0]) / nx, dy = (K_LOG[1] - K_LOG[0]) / ny, r = row(), layers = [];
  const level = m => STEPS.filter(s => m >= s).length;
  // runs of one level along each row, drawn as cells
  for (let j = 0; j < ny; j++) {
    const y = K_LOG[0] + (j + 0.5) * dy, L = Array.from({length: nx}, (_, i) => level(meanCount(xRange[0] + (i + 0.5) * dx, 2 ** y, r)));
    for (let i = 0, start = 0; i < nx; i++) if (i + 1 === nx || L[i + 1] !== L[start]) {
      layers.push({cell: [xRange[0] + start * dx, xRange[0] + (i + 1) * dx, y - dy / 2, y + dy / 2], color: mapShade(L[start])}); start = i + 1;
    }
  }
  const steps = PG.bands.flatMap(b => [[Math.log10(b.lo), Math.log2(b.K)], [Math.log10(b.hi), Math.log2(b.K)]]);
  layers.push({line: steps, color: "var(--surface)", width: 5}, {line: steps, color: "var(--ink)", width: 2});
  for (const b of PG.bands) layers.push({mark: [(Math.log10(b.lo) + Math.log10(b.hi)) / 2, Math.log2(b.K)], text: `S = ${b.S}`});
  chart(host, {x: xRange, y: K_LOG, H: 340, xlabel: "window centre [mHz]", ylabel: "window length [bins]", label: "mean count over window centre and length",
    xticks: fTicks, yticks: [4, 5, 6, 7, 8, 9, 10, 11].map(k => [k, `${2 ** k}`]), layers,
    hover: ({x, y}) => {
      const K = 2 ** clamp(Math.round(y), ...K_LOG), P = poisson(meanCount(clamp(x, ...xRange), K, r)), b = PG.bands[bandAt(x)];
      return {cross: x, html: `<b>${mhz(10 ** x)} mHz, ${K} bins</b>` + trow("var(--c1)", `mean ${sig(P.mean)}, 1–99%: ${quantile(P.cdf, 0.01, P.top).toLocaleString()} to ${quantile(P.cdf, 0.99, P.top).toLocaleString()}`)
        + trow("var(--ink)", `subband ${b.band} uses ${b.K} bins, infers ${b.S}`)};
    }});
  html("lg-map", `<span>mean ${noun()} per window:</span>` + [...STEPS, 0].map((s, j) => `<span><i class="box" style="background:${mapShade(j)}"></i>${j === 0 ? `below ${s}` : j === STEPS.length ? `${STEPS.at(-1)} or more` : `${STEPS[j - 1]}–${s}`}</span>`).join(""));
}

const FLOOR = -4;
function tailCard(D) {
  const host = document.getElementById("p-tail"); host.innerHTML = "";
  const top = Math.max(...D.map(d => d.top));
  const ks = [...new Set([...Array(Math.min(top, 127) + 1).keys(), ...Array.from({length: 300}, (_, i) => Math.round(128 * (top / 128) ** (i / 299))).filter(k => k >= 128 && k <= top)])];
  const tails = D.map(d => ks.map(k => 1 - d.cdf(k))), y = v => Math.log10(Math.max(v, 10 ** (FLOOR - 1)));
  const end = ks[ks.findLastIndex((_, i) => tails.some(t => t[i] > 10 ** FLOOR))] ?? 10;
  const layers = D.map((d, j) => ({color: bandColor(d.b), line: ks.map((k, i) => [at(k), y(tails[j][i])])}));
  D.forEach(d => { const v = 1 - d.cdf(d.b.S); layers.push({pts: [[at(d.b.S), Math.max(y(v), FLOOR)]], color: bandColor(d.b), r: 5, opacity: 1}); });
  chart(host, {x: [0, Math.max(at(40), at(end) * 1.02)], y: [FLOOR, 0], H: 340, xlabel: `${noun()} in the window, k`, ylabel: "share of windows holding more than k", label: "tail of the count, by subband",
    xticks: kTicks(Math.max(40, end)), yticks: [0, 1, 2, 3, 4].map(i => [-i, `${+(100 * 10 ** -i).toPrecision(1)}%`]), xgrid: true, layers,
    hover: ({x}) => {
      const i = nearest(ks.map(at), x);
      return {cross: at(ks[i]), html: `<b>more than ${ks[i].toLocaleString()}</b>` + D.map((d, j) => trow(bandColor(d.b), `subband ${d.b.band}: ${pct(tails[j][i], 2)} of windows`)).join("")};
    }});
  html("lg-tail", D.map(d => legendItem(bandColor(d.b), `subband ${d.b.band} (${lengthIn(d.b)} bins, S = ${d.b.S})`)).join(""));
}

function perGalaxy(j) {
  const n = PG.noises[S.noise], step = Math.round(S.snr / PG.snr_step);
  return `${count(+n.galaxies[step][j].toPrecision(n.galaxies[step][j] < 100 ? 2 : 4))} ± ${sig(n.scatter[step][j], 2)}`;
}
function tableCard() {
  const D = windows(b => b.K);
  const all = PG.bands.map(b => [b.lo, b.hi].map(f => meanCount(Math.log10(f), b.K, PG.noises[S.noise].reaching[0])).sort((a, b) => a - b));
  const cells = D.map((d, j) => {
    const means = d.P.map(p => p.mean), fits = d.P.map(p => { let s = 0; for (let k = 0; k < d.b.S; k++) s += 1 - p.cdf(k); return s; });
    // windows tile the subband evenly in f, so a centre on the log grid weighs f
    const w = d.x.map((x, i) => 10 ** x * (i === 0 || i === d.x.length - 1 ? 0.5 : 1)), sum = v => v.reduce((s, m, i) => s + w[i] * m, 0);
    return [`<i class="dot" style="background:${bandColor(d.b)}"></i> ${d.b.band}`, `${sig(d.b.lo * 1e3)}–${sig(d.b.hi * 1e3)}`, d.b.K, d.b.S,
      `${sig(all[j][0], 2)}–${sig(all[j][1], 2)}`, `${sig(Math.min(...means), 2)}–${sig(Math.max(...means), 2)}`, quantile(d.cdf, 0.5, d.top).toLocaleString(), quantile(d.cdf, 0.99, d.top).toLocaleString(),
      pct(1 - d.cdf(d.b.S)), pct(sum(fits) / sum(means)), perGalaxy(j)];
  });
  const head = ["subband", "centres [mHz]", "window [bins]", "S", "all sources, mean over centres", `${noun()}, mean over centres`, "median", "99th percentile", "windows with more than S", "inferred", "per drawn galaxy, mean ± scatter"];
  html("table", `<thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${cells.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`);
}

function render() { const D = windows(lengthIn); controls(); shareCard(); centreCard(D); mapCard(); tailCard(D); tableCard(); writeHash(); }
let pending = 0;
const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; render(); }); };
addEventListener("resize", schedule);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", schedule);
readHash();
const snrInput = document.getElementById("ctl-snr");
snrInput.value = S.snr;
snrInput.oninput = () => { S.snr = +snrInput.value; schedule(); };
render();
</script>
</body>
</html>
"""


def sig(v: float, n: int = 2) -> str:
    """v to n significant figures, plain at or above 10**n."""
    return f"{round(v):,}" if abs(v) >= 10**n else f"{v:.{n}g}"


def rounded(a: np.ndarray, digits: int = 5) -> list[float]:
    """The array to `digits` significant figures, for the page's JSON."""
    return [float(f"{v:.{digits}g}") for v in np.asarray(a, dtype=float)]


def join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def trained_windows() -> dict[int, tuple[Float[np.ndarray, "C"], Float[np.ndarray, "C"]]]:
    """Per subband, the centres [Hz] training draws, overlaps included, and each one's share of its windows."""
    windows = {}
    for band, problem in subband_problems(Config().n_sources).items():
        edges, density = window_density(problem)
        middle = reduce((edges[1:] + edges[:-1]) / 2, "(c m) -> c", "mean", m=MERGED_CELLS)
        mass = reduce(density * np.diff(edges), "(c m) -> c", "sum", m=MERGED_CELLS)
        windows[band] = np.exp(middle), mass / mass.sum()
    return windows


def quoted(visible: np.ndarray, windows: dict[int, tuple]) -> dict[str, float]:
    """The numbers the page and README quote under one share of visible sources."""
    out, mean, totals, fitted = {}, {}, {}, {}
    k = np.arange(200)
    for band, slots in Config().n_sources.items():
        # over the windows the subband trains on, overlaps included
        centres, weight = windows[band]
        trained = rates.mean_count(centres, rates.interior(band), visible)
        cdf = weight @ poisson.cdf(k, trained[:, None])
        out[f"{band} median"], out[f"{band} p99"] = (np.argmax(cdf >= q) for q in (0.5, 0.99))
        out[f"{band} windows over S"] = weight @ poisson.sf(slots, trained)
        out[f"{band} with a slot"] = weight @ rates.inferred(trained, slots) / max(weight @ trained, 1e-300)
        # over the windows whose interiors tile the subband
        mean[band] = rates.mean_count(rates.centres(band), rates.interior(band), visible)
        out[f"{band} mean lowest"], out[f"{band} mean highest"] = mean[band].min(), mean[band].max()
        totals[band] = out[f"{band} total"] = rates.subband_total(band, mean[band])
        fitted[band] = rates.subband_total(band, rates.inferred(mean[band], slots))
    shares = subband_shares(subband_problems(Config().n_sources))
    out["all windows over S"] = sum(share * out[f"{band} windows over S"] for share, band in zip(shares, SUBBANDS))
    out["total"] = sum(totals.values())
    out["inferred"] = sum(fitted.values()) / out["total"]
    busiest = max(mean, key=lambda band: mean[band].max())
    out["peak"] = mean[busiest].max()
    out["peak mHz"] = 1e3 * rates.centres(busiest)[np.argmax(mean[busiest])]
    at_peak = poisson.ppf([0.1, 0.9], out["peak"])
    out["peak p10"], out["peak p90"] = at_peak
    out["below"] = rates.below_subbands(visible)
    return {name: float(value) for name, value in out.items()}


def jackknife(replicates: list[dict[str, float]]) -> dict[str, float]:
    """The standard error from leaving out one independent block at a time."""
    n = len(replicates)
    return {name: float(np.std([r[name] for r in replicates]) * np.sqrt(n - 1)) for name in replicates[0]}


def errors(noise: str, windows: dict[int, tuple]) -> dict[str, list[float]]:
    """Each quoted number with its standard error, from the draw blocks and, under other sources, the galaxies."""
    seven = round(rates.VISIBLE_SNR / SNR_STEP)
    paths = rates.galaxies()
    with np.load(rates.DATA / "source-count.npz") as draws:
        blocks = len(draws["reach_sum"])
    kept = 1 if noise == "instrument" else rates.surviving(noise, paths)[seven]
    full = quoted(rates.reaching(rates.VISIBLE_SNR) * kept, windows)
    of_draws = jackknife([quoted(rates.reaching(rates.VISIBLE_SNR, drop) * kept, windows) for drop in range(blocks)])
    groups = min(16, len(paths))
    of_galaxies = dict.fromkeys(full, 0.0)
    if noise != "instrument" and groups > 1:
        alone = rates.reaching(rates.VISIBLE_SNR)
        of_galaxies = jackknife([
            quoted(alone * rates.surviving(noise, [path for i, path in enumerate(paths) if i % groups != g])[seven], windows)
            for g in range(groups)
        ])
    return {name: [full[name], float(np.hypot(of_draws[name], of_galaxies[name]))] for name in full}


def binning_error(windows: dict[int, tuple]) -> dict:
    """How the instrument-only counts change when the draws' f0 bins are four times finer: relative, fine over coarse."""
    with np.load(rates.DATA / "source-count.npz") as draws:
        fine = draws["fine_reach_sum"].sum(0) / draws["fine_weight_sum"].sum(0)
    edges = np.linspace(*np.log10(rates.F0_BAND), len(fine) + 1)
    shares = (rates.reaching(rates.VISIBLE_SNR), rates.LOG_F0), (fine, (edges[1:] + edges[:-1]) / 2)
    out = {}
    for band in SUBBANDS:
        at_windows, at_centres = (
            [rates.mean_count(f, rates.interior(band), share, log_f0) for share, log_f0 in shares]
            for f in (windows[band][0], rates.centres(band))
        )
        total = [rates.subband_total(band, mean) for mean in at_centres]
        out[band] = {
            "total": float(total[1] / total[0] - 1),
            "mean highest": float(at_centres[1].max() / at_centres[0].max() - 1),
            # where windows hold under 0.1 sources the change is taken against 0.1
            "largest at a centre": float(np.max(np.abs(at_windows[1] - at_windows[0]) / np.maximum(at_windows[0], 0.1))),
        }
    return out


def drawn_galaxies(noise: str) -> np.ndarray:
    """Galaxies x thresholds x (below the subbands, then each subband): the sources visible under this noise."""
    name = "grown" if noise == "resolved" else noise
    return np.stack([np.load(path)[f"subband_{name}"] for path in rates.galaxies()])


def mean_and_error(values: np.ndarray) -> tuple[float, float, float]:
    """The mean over independent galaxies, their scatter and the error of the mean."""
    scatter = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    return float(np.mean(values)), scatter, scatter / np.sqrt(len(values))


def waveform_check() -> tuple[str, dict]:
    """The resolved sources with the waveforms summed (resolve_galaxy.py), against fixed_point.py's."""
    records = [json.loads(path.read_text()) for path in sorted(rates.DATA.glob("waveform-*.json"))]
    records = [r for r in records if r["sources"] == SKY_CATALOGUE_SOURCES and r["smoothing"] == 1 and r["subbands"] == list(SUBBANDS)]
    if len(records) < 2:
        return "", {}
    # both leave out nothing below the subbands: the lowest subband's count holds it
    wave = np.array([r["counts"]["resolved"] for r in records])
    split = drawn_galaxies("resolved")[:, round(rates.VISIBLE_SNR / SNR_STEP)]
    split = np.concatenate([split[:, :1] + split[:, 1:2], split[:, 2:]], axis=1)
    numbers = {
        name: dict(galaxies=len(v), per_subband=[mean_and_error(c) for c in v.T], total=mean_and_error(v.sum(1)))
        for name, v in (("waveforms", wave), ("split", split))
    }
    (w, _, we), (f, _, fe) = numbers["waveforms"]["total"], numbers["split"]["total"]
    text = f" Summing the waveforms instead resolves {w:,.0f} ± {we:.0f} sources per galaxy ({len(wave)} galaxies), against {f:,.0f} ± {fe:.0f} here."
    return text, numbers


def summary(noise: str, visible: np.ndarray, error: dict[str, list[float]], windows: dict[int, tuple]) -> tuple[str, str]:
    """The page's tiles and its closing list under one definition of noise."""
    slots = Config().n_sources

    # per subband the visible count of its windows, the share it infers and the windows that overflow
    mean, totals, fitted, overflow = {}, {}, {}, {}
    for band in SUBBANDS:
        mean[band] = rates.mean_count(rates.centres(band), rates.interior(band), visible)
        totals[band] = rates.subband_total(band, mean[band])
        fitted[band] = rates.subband_total(band, rates.inferred(mean[band], slots[band]))
        centres, weight = windows[band]
        overflow[band] = float(weight @ poisson.sf(slots[band], rates.mean_count(centres, rates.interior(band), visible)))
        print(
            f"{noise}, subband {band}: visible {mean[band].min():.3g}-{mean[band].max():.3g} per window, {totals[band]:.0f} in all, "
            f"{fitted[band] / max(totals[band], 1e-9):.2%} inferred, {overflow[band]:.2%} of windows hold more than {slots[band]}"
        )
    total = sum(totals.values())
    busiest = max(mean, key=lambda band: mean[band].max())
    busiest_mhz = 1e3 * rates.centres(busiest)[np.argmax(mean[busiest])]
    lowest = min(SUBBANDS)
    everything = rates.mean_count(rates.centres(lowest), rates.interior(lowest), np.ones(rates.F0_BINS))
    below = rates.below_subbands(visible)
    print(f"{noise}, below the subbands: {below:.3g} visible")

    tiles = [
        ("visible sources in the subbands", f"{sig(total, 3)} ± {sig(error['total'][1], 2)}", f"SNR ≥ 7 {NOISES[noise][1]}, of {SKY_CATALOGUE_SOURCES / 1e6:g} million"),
        ("busiest window", f"{sig(mean[busiest].max(), 3)} ± {sig(error['peak'][1], 1)}", f"visible on average, {busiest_mhz:.2f} mHz, subband {busiest}"),
        ("inferred", f"{sum(fitted.values()) / total:.0%}", f"of the visible sources, ± {100 * error['inferred'][1]:.1g}%"),
    ]
    crowded = [b for b in SUBBANDS if overflow[b] > 0.5]
    roomy = [b for b in SUBBANDS if overflow[b] < 0.05]
    meaning = [
        f"<b>The visible count peaks in the middle of the band.</b> Windows hold up to {sig(mean[busiest].max())} visible sources on average "
        f"near {busiest_mhz:.1f} mHz. Below, there are more sources but few are loud enough: a subband {lowest} window holds up to "
        f"{sig(everything.max())} sources and at most {sig(mean[lowest].max())} visible ones on average. Above, nearly all are loud but few exist.",
        f"<b>The subbands start at {1e3 * SUBBANDS[lowest][0][0]:g} mHz because almost nothing is visible below.</b> The whole Galaxy has "
        f"{sig(below) if below >= 0.01 else 'fewer than 0.01'} visible sources there on average.",
        "<b>It grows in proportion to the window's length</b>, away from the band's ends. A subband's window is as long as its sources' "
        "responses need, so its count follows from its R.",
        f"<b>Subband{'s' if len(crowded) > 1 else ''} {join([str(b) for b in crowded])} "
        f"overflow{'' if len(crowded) > 1 else 's'} most often.</b> "
        + " ".join(f"In subband {b}, {overflow[b]:.0%} of windows hold more than its S = {slots[b]}, and it infers {fitted[b] / totals[b]:.0%} of its visible sources." for b in crowded)
        + " The visible sources left over are part of what the flow marginalises over."
        if crowded
        else "",
        f"<b>Subband{'s' if len(roomy) > 1 else ''} {join([str(b) for b in roomy])} "
        f"rarely hold{'' if len(roomy) > 1 else 's'} more visible sources than slots</b>: "
        + f"at most {max(overflow[b] for b in roomy):.2%} of a subband's windows do"
        + "."
        if roomy
        else "",
        NOISE_MEANING[noise],
    ]
    return (
        "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="d">{d}</div></div>' for k, v, d in tiles),
        "".join(f"<li>{m}</li>" for m in meaning if m),
    )


def centre_ramps(problem: LisaGB) -> list[float]:
    """The log10 f where the subband's density of training centres starts rising, is full, starts falling and ends."""
    (low, high), (below, above) = np.log10(problem.f0_range), np.log10(problem.overlap)
    return [float(v) for v in (low - below, low + below, high - above, high + above)]


def main() -> None:
    slots = Config().n_sources
    problems = subband_problems(slots)
    windows = trained_windows()
    shares = subband_shares(problems)
    held = sum(np.sum(density * np.diff(edges)) for edges, density in map(window_density, problems.values()))
    noises, numbers = {}, {}
    check, check_numbers = waveform_check()
    for noise, (button, _) in NOISES.items():
        reaching = np.stack([rates.reaching(snr) for snr in SNR_STEPS]) if noise == "instrument" else rates.reaching_among_sources(noise)
        visible = reaching[round(rates.VISIBLE_SNR / SNR_STEP)]
        numbers[noise] = errors(noise, windows)
        for name, (value, error) in numbers[noise].items():
            print(f"{noise}, {name}: {value:.5g} ± {error:.2g}")
        counts = drawn_galaxies(noise)
        # per threshold and subband, the galaxies' mean and scatter; the lowest subband holds what lies below it
        counts = np.concatenate([counts[..., :1] + counts[..., 1:2], counts[..., 2:]], axis=-1)
        numbers[noise]["per galaxy"] = [mean_and_error(c) for c in counts[:, round(rates.VISIBLE_SNR / SNR_STEP)].T]
        numbers[noise]["per galaxy total"] = mean_and_error(counts[:, round(rates.VISIBLE_SNR / SNR_STEP)].sum(-1))
        tiles, meaning = summary(noise, visible, numbers[noise], windows)
        note = NOISE_NOTES[noise] + (check if noise == "resolved" else "")
        noises[noise] = dict(
            button=button, note=note, tiles=tiles, meaning=meaning, reaching=[rounded(row) for row in reaching],
            galaxies=[rounded(row, 4) for row in counts.mean(0)], scatter=[rounded(row, 3) for row in counts.std(0, ddof=min(1, len(counts) - 1))],
        )
    page = dict(
        x=rounded(rates.LOG_F0, 8),
        noises=noises,
        default_noise=DEFAULT_NOISE,
        snr_step=SNR_STEP,
        snr_max=float(SNR_STEPS[-1]),
        default_snr=rates.VISIBLE_SNR,
        widths=WIDTHS,
        interior=(WINDOW_RESPONSES - 1) / WINDOW_RESPONSES,
        t_obs=rates.T_OBS,
        peak=rates.PEAK_PER_DEX,
        mean=float(rates.LOG_F0_MEAN),
        std=rates.LOG_F0_STD,
        simpson=rates.SIMPSON.tolist(),
        f_ticks=[4e-4, 1e-3, 2e-3, 5e-3, 1e-2],
        bands=[
            dict(
                band=band, lo=lo, hi=hi, R=r, K=WINDOW_RESPONSES * r, S=slots[band], ramps=centre_ramps(problems[band]), share=float(share),
                windows=[[round(float(np.log10(f)), 6), float(f"{w:.5g}")] for f, w in zip(*windows[band])],
            )
            for share, (band, ((lo, hi), r)) in zip(shares, SUBBANDS.items())
        ],
        # the power law of the window centres in log10 f, and its mass over all the subbands per dex
        window=dict(peak=float(np.log10(WINDOW_F0[0])), below=WINDOW_F0[1] / np.log(10), above=WINDOW_F0[2] / np.log(10), norm=float(held / np.log(10))),
    )
    sub = (
        f"The simulated Galaxy has {SKY_CATALOGUE_SOURCES / 1e6:g} million sources. How many does one window hold, and how many of those can be seen? "
        f"A source is visible when it reaches SNR 7; the first control sets what counts as noise. {rates.record['sources'] / 1e6:,.0f} million sources drawn, "
        f"{len(rates.galaxies())} galaxies drawn, built {date.today()}. ± is one standard error."
    )
    at_visible = round(rates.VISIBLE_SNR / SNR_STEP)
    split = {name: mean_and_error(np.array([np.load(path)[name][at_visible].sum() for path in rates.galaxies()])) for name in ("grown", "shrunk")}
    record = dict(
        galaxies=len(rates.galaxies()), draws=rates.record["sources"], binning=binning_error(windows), window_shares=dict(zip(SUBBANDS, shares.tolist())), split=split, waveform=check_numbers, noises=numbers
    )
    (rates.DATA / "errors.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"share of the windows by subband: {dict(zip(SUBBANDS, shares.round(5).tolist()))}")
    print(f"grown, shrunk per galaxy (mean, scatter, error): {split}")
    print(f"four times finer f0 bins: {record['binning']}")
    print(f"waveform check {check_numbers}")
    replace = {
        "__PAGE__": json.dumps(page, separators=(",", ":")),
        "__SUB__": sub,
        "__OVERLAP__": f"{OVERLAP:g}",
        "__WINDOW_MHZ__": f"{1e3 * WINDOW_F0[0]:g}",
        "__WINDOW_BELOW__": f"{WINDOW_F0[1]:g}",
        "__WINDOW_ABOVE__": f"{WINDOW_F0[2]:g}",
        "__GALAXIES__": f"{len(rates.galaxies())}",
        "__ROOT__": f"{np.sqrt(len(rates.galaxies())):.0f}",
        "__SNR_STEP__": f"{SNR_STEP}",
        "__SNR_MAX__": f"{SNR_STEPS[-1]}",
        "__GROWN__": f"{split['grown'][0]:,.0f} ± {split['grown'][2]:,.0f}",
        "__SHRUNK__": f"{split['shrunk'][0]:,.0f} ± {split['shrunk'][2]:,.0f}",
    }
    html = PAGE
    for key, text in replace.items():
        html = html.replace(key, text)
    out = FOLDER / "source-count.html"
    out.write_text(html)
    print(f"{out}: {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
