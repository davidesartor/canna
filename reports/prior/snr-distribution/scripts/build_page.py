"""Write snr-distribution.html: the SNRs of a window's sources, by the window's centre and width.

Run from the repo root (numpy, 1 GB, under a minute; needs the source-count report's data/):
    PYTHONPATH=src JAX_PLATFORMS=cpu uv run --frozen python reports/prior/snr-distribution/scripts/build_page.py
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
from jaxtyping import Float

import shares
from shares import LOG_SNR, rates
from canna.lisa.config import Config
from canna.lisa.physics import SKY_CATALOGUE_SOURCES
from canna.lisa.problem import SUBBANDS, WINDOW_RESPONSES

FOLDER = Path(__file__).parents[1]
# window lengths the slider spans, in powers of two, and where it starts
LOG2_WIDTHS = (4, 12)
DEFAULT_CENTRE = 3.4e-3

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prior: SNR distribution in a window</title>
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
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 0 0 16px; }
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
.own { font: inherit; color: var(--ink-2); background: transparent; border: 1px solid var(--border); border-radius: 8px; padding: 4px 10px; cursor: pointer; }
.own[aria-pressed="true"] { background: var(--ink); color: var(--surface); }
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
<p class="nav">The LisaGB prior by parameter group: <a data-page="../f0-fdot-amplitude/f0-fdot-amplitude.html" href="../f0-fdot-amplitude/f0-fdot-amplitude.html">f₀, ḟ, A</a> · <a data-page="../polarization/polarization.html" href="../polarization/polarization.html">polarization</a> · <a data-page="../sky/sky.html" href="../sky/sky.html">sky</a> · <a data-page="../response-span/response-span.html" href="../response-span/response-span.html">response span</a> · <a data-page="../source-count/source-count.html" href="../source-count/source-count.html">source count</a> · <b>SNR distribution</b></p>
<h1>The LisaGB prior: SNRs of a window's sources</h1>
<p class="sub">__SUB__</p>
<div class="controls">
  <label>window centre <b id="v-f" class="val" style="min-width:8.5ch"></b> <input type="range" id="ctl-f" step="0.002" aria-label="window centre"></label>
  <label>width <b id="v-k" class="val" style="min-width:16ch"></b> <input type="range" id="ctl-k" step="0.125" aria-label="window width"></label>
  <button id="own" class="own"></button>
  <span>count sources in the <span class="seg" id="ctl-part"></span></span>
</div>
<div class="tiles" id="tiles"></div>
<div class="card">
  <h2>SNR distribution</h2>
  <p class="note">The mean number of sources per 0.1 dex of SNR, averaged over windows at this centre and width. Blue: each source alone against the instrument's noise, the SNR that ranks the sources in training. Orange: with every other source of the galaxy added to the noise. It is measured from SNR 0.5 up; the dashed part below assumes that the other sources lower an SNR by the same factor as at 0.5. The vertical line is SNR 7.</p>
  <div class="row"><span class="seg" id="ctl-y"></span></div>
  <div class="legend" id="lg-hist"></div>
  <div id="p-hist"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>Sources louder than an SNR</h2>
  <p class="note">The same distribution summed from the right. The band is the chance of the draw at this centre (10–90%, Poisson). Green counts the sources that would be resolvable if the threshold were at that SNR: loud enough over the instrument and every source that is not itself resolvable. It is known from SNR 0.5 to 30. The horizontal line is S, the sources inferred in the subband of this centre.</p>
  <div class="legend" id="lg-tail"></div>
  <div id="p-tail"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>Along the band, at this width</h2>
  <p class="note">SNR percentiles of the sources in a window against its centre, and the median SNR of the loudest source, which is the one that depends on the width. Click to move the window there. Dotted lines divide the subbands, numbered at the top.</p>
  <div class="legend" id="lg-band"></div>
  <div id="p-band"></div><div class="tip"></div>
</div>
<div class="card meaning">
  <h2>What this means</h2>
  <ul>__MEANING__</ul>
</div>
</main>
<script>
const PG = __PAGE__;
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const sig = (v, n = 3) => Number.isFinite(v) ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(n - 1) : (+v.toPrecision(n)).toString()) : "–";
const pct = (v, d = 1) => Number.isNaN(v) ? "–" : v > 0 && v < 10 ** -(d + 2) ? `${(100 * v).toExponential(1)}%` : `${(100 * v).toFixed(d)}%`;
const nearest = (xs, v) => xs.reduce((best, x, i) => Math.abs(x - v) < Math.abs(xs[best] - v) ? i : best, 0);
const mhz = f => sig(f * 1e3, 3);
const count = k => k >= 1e6 ? `${+(k / 1e6).toPrecision(3)}M` : k >= 1e4 ? `${+(k / 1e3).toPrecision(3)}k` : k.toLocaleString();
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
  if (o.click) { hit.style.cursor = "pointer"; hit.addEventListener("click", ev => { const r = hit.getBoundingClientRect(); o.click(x0 + (ev.clientX - r.left) / r.width * (x1 - x0)); }); }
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

const F_RANGE = [Math.log10(PG.bands[0].lo), Math.log10(PG.bands.at(-1).hi)];
const S = {x: Math.log10(PG.default_centre), k: PG.default_log2, part: "middle", y: "linear"};
const PARTS = {middle: ["middle half, where f₀ is inferred", PG.interior], whole: ["whole window", 1]};
const YS = {linear: "linear", log: "log"};
const bins = () => 2 * Math.round(2 ** S.k / 2);
const bandAt = x => PG.bands.find((b, i) => x < Math.log10(b.hi) || i === PG.bands.length - 1);

// state in the address bar: #f=3.4&w=256&part=middle&y=linear, f in mHz
function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  if (+q.get("f") > 0) S.x = clamp(Math.log10(+q.get("f") * 1e-3), ...F_RANGE);
  if (+q.get("w") > 0) S.k = clamp(Math.log2(+q.get("w")), ...PG.log2_widths);
  if (q.get("part") in PARTS) S.part = q.get("part");
  if (q.get("y") in YS) S.y = q.get("y");
}
const writeHash = () => history.replaceState(null, "", "#" + new URLSearchParams({f: +(10 ** S.x * 1e3).toPrecision(4), w: bins(), part: S.part, y: S.y}));

// the mean number of sources a window takes from each log-f0 bin of the draws: rates.mean_count, its shares left out
function binWeights(x) {
  const f = 10 ** x, half = PARTS[S.part][1] * bins() / (2 * PG.t_obs), lo = Math.log10(f - half), hi = Math.log10(f + half), n = PG.simpson.length, out = new Map();
  for (let i = 0; i < n; i++) {
    const u = lo + i / (n - 1) * (hi - lo), w = PG.peak * (hi - lo) * PG.simpson[i] * Math.exp(-0.5 * ((u - PG.mean) / PG.std) ** 2);
    const c = clamp((u - PG.x[0]) / (PG.x[1] - PG.x[0]), 0, PG.x.length - 1), j = Math.min(Math.floor(c), PG.x.length - 2);
    out.set(j, (out.get(j) ?? 0) + w * (1 - c + j)); out.set(j + 1, (out.get(j + 1) ?? 0) + w * (c - j));
  }
  return out;
}
// the mean number of sources louder than each SNR of the grid
function louder(x, shares) {
  const out = new Float64Array(shares[0].length);
  for (const [j, w] of binWeights(x)) for (let i = 0; i < out.length; i++) out[i] += w * shares[j][i];
  return out;
}
const T0 = PG.log_snr[0], DT = PG.log_snr[1] - PG.log_snr[0];
// log10 of the SNR that `n` sources exceed on average
function snrOf(tail, n) {
  if (!(tail[0] > n)) return NaN;
  let i = 1;
  while (i < tail.length - 1 && tail[i] > n) i++;
  return T0 + DT * (i - 1 + clamp((tail[i - 1] - n) / (tail[i - 1] - tail[i] || 1), 0, 1));
}
const tailAt = (tail, t) => { const u = clamp((t - T0) / DT, 0, tail.length - 1), i = Math.min(Math.floor(u), tail.length - 2); return tail[i] + (u - i) * (tail[i + 1] - tail[i]); };
// the k-th loudest source's median SNR: as many louder ones on average as make k or more an even chance
const kthLoudest = (tail, k) => snrOf(tail, k - 1 / 3 + 0.02 / k);
// the drawn galaxies hold too few sources to tell smaller counts apart
const few = n => n < 0.01 ? "&lt; 0.01" : sig(n);
const snrText = t => Number.isNaN(t) ? "–" : sig(10 ** t, 2);

const TICKS = [-2, -1, 0, 1, 2, 3].map(e => [e, sig(10 ** e)]), SPAN = [-2, 3], SEVEN = Math.log10(7);
const seven = {vline: SEVEN, dash: "4 3", text: "SNR 7", anchor: "start", tdx: 4};
const BLUE = "var(--c1)", ORANGE = "var(--c2)", GREEN = "var(--c3)";
// the confused SNRs are counted from the first threshold up and extrapolated below it, dashed
const measured = line => [{line: line.filter(([x]) => x <= PG.log_steps[0] + DT / 2), color: ORANGE, dash: "3 4"}, {line: line.filter(([x]) => x >= PG.log_steps[0] - DT / 2), color: ORANGE}];
const box = (o, t) => `<span><i class="box" style="background:${BLUE};opacity:${o}"></i>${t}</span>`;

function tiles(alone, over, resolvable, band) {
  const total = alone[0], seen = tailAt(alone, SEVEN), P = poisson(seen);
  const cells = [
    ["sources in the window", sig(total), `${sig(PARTS[S.part][1] * bins())} bins, on average`],
    ["median SNR", snrText(snrOf(alone, total / 2)), `${snrText(snrOf(over, total / 2))} with every other source as noise`],
    ["at SNR ≥ 7, alone", sig(seen), `10–90% of windows: ${quantile(P.cdf, 0.1, P.top)} to ${quantile(P.cdf, 0.9, P.top)}`],
    ["resolvable at SNR 7", few(resolvable[PG.seven]), `${few(tailAt(over, SEVEN))} with every other source as noise`],
    ["loudest source, median SNR", snrText(kthLoudest(alone, 1)), "alone"],
    [`loudest source no. ${band.S}, median SNR`, snrText(kthLoudest(alone, band.S)), total > band.S - 1 / 3 ? `the last inferred, S = ${band.S}` : `usually fewer than S = ${band.S} sources`],
  ];
  html("tiles", cells.map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join(""));
}

const LOG_Y = [-3, 3];
function histCard(alone, over) {
  const host = document.getElementById("p-hist"); host.innerHTML = "";
  const start = Math.round((SPAN[0] - T0) / DT), n = Math.round((SPAN[1] - SPAN[0]) / (2 * DT));
  const heights = tail => Array.from({length: n}, (_, i) => Math.max(tail[start + 2 * i] - tail[start + 2 * i + 2], 0));
  const edge = i => SPAN[0] + 2 * DT * i, A = heights(alone), O = heights(over), log = S.y === "log";
  const Y = v => log ? Math.log10(Math.max(v, 1e-9)) : v, floor = log ? LOG_Y[0] : 0;
  const steps = h => h.flatMap((v, i) => [[edge(i), Y(v)], [edge(i + 1), Y(v)]]);
  chart(host, {x: SPAN, y: log ? LOG_Y : [0, 1.08 * Math.max(...A, ...O)], H: 340, xlabel: "SNR of a source", ylabel: "sources per 0.1 dex of SNR", label: "distribution of the SNRs of the window's sources",
    xticks: TICKS, yticks: log ? [-3, -2, -1, 0, 1, 2, 3].map(e => [e, sig(10 ** e)]) : undefined,
    layers: [{ribbon: steps(A).map(([x, y]) => [x, floor, Math.max(y, floor)]), color: BLUE, opacity: 0.25}, {line: steps(A), color: BLUE}, ...measured(steps(O)), seven],
    hover: ({x}) => {
      const i = clamp(Math.floor((x - SPAN[0]) / (2 * DT)), 0, n - 1);
      return {cross: edge(i + 0.5), html: `<b>SNR ${sig(10 ** edge(i), 2)} to ${sig(10 ** edge(i + 1), 2)}</b>` + trow(BLUE, `alone: ${sig(A[i])} sources, ${pct(A[i] / alone[0])}`) + trow(ORANGE, `every other source as noise: ${sig(O[i])}, ${pct(O[i] / over[0])}`)};
    }});
  html("lg-hist", legendItem(BLUE, "alone, over the instrument's noise") + legendItem(ORANGE, "over the instrument's noise and every other source"));
}

const at = k => Math.log10(k + 1);
function tailCard(alone, over, resolvable, band) {
  const host = document.getElementById("p-tail"); host.innerHTML = "";
  const grid = PG.log_snr.map((t, i) => [t, i]).filter(([t]) => t >= SPAN[0] - 1e-9), P = grid.map(([, i]) => poisson(alone[i]));
  const q = P.map(p => [quantile(p.cdf, 0.1, p.top), quantile(p.cdf, 0.9, p.top)]);
  const top = 1.05 * at(Math.max(band.S, q[0][1])), ticks = [[0, "0"]];
  for (let e = 0; e < 7; e++) for (const m of [1, 3]) if (at(m * 10 ** e) <= top) ticks.push([at(m * 10 ** e), count(m * 10 ** e)]);
  chart(host, {x: SPAN, y: [0, top], H: 340, xlabel: "SNR", ylabel: "sources louder than this SNR", label: "number of the window's sources above an SNR", xticks: TICKS, yticks: ticks,
    layers: [{ribbon: grid.map(([t], j) => [t, at(q[j][0]), at(q[j][1])]), color: BLUE, opacity: 0.2}, {line: grid.map(([t, i]) => [t, at(alone[i])]), color: BLUE},
      ...measured(grid.map(([t, i]) => [t, at(over[i])])), {line: PG.log_steps.map((t, i) => [t, at(resolvable[i])]), color: GREEN},
      {hline: at(band.S), dash: "2 3", text: `S = ${band.S}`}, seven],
    hover: ({x}) => {
      const j = nearest(grid.map(g => g[0]), x), [t, i] = grid[j], r = nearest(PG.log_steps, t);
      return {cross: t, html: `<b>louder than SNR ${sig(10 ** t, 3)}</b>` + trow(BLUE, `alone: ${sig(alone[i])} on average, 10–90%: ${q[j][0].toLocaleString()} to ${q[j][1].toLocaleString()}`) + trow(ORANGE, `every other source as noise: ${sig(over[i])}`)
        + (t >= PG.log_steps[0] - DT && t <= PG.log_steps.at(-1) + DT ? trow(GREEN, `resolvable, at threshold ${sig(10 ** PG.log_steps[r], 3)}: ${sig(resolvable[r])}`) : "")};
    }});
  html("lg-tail", legendItem(BLUE, "alone, mean") + box(0.3, "10–90% of windows") + legendItem(ORANGE, "every other source as noise") + legendItem(GREEN, "resolvable with the threshold there"));
}

function bandCard() {
  const host = document.getElementById("p-band"); host.innerHTML = "";
  const xs = Array.from({length: 160}, (_, i) => F_RANGE[0] + i / 159 * (F_RANGE[1] - F_RANGE[0]));
  const rows = xs.map(x => {
    const alone = louder(x, PG.alone), over = louder(x, PG.over);
    return {q: [0.99, 0.9, 0.5, 0.1, 0.01].map(p => snrOf(alone, p * alone[0])), over: snrOf(over, over[0] / 2), loudest: kthLoudest(alone, 1)};
  });
  const line = pick => xs.map((x, i) => [x, pick(rows[i])]).filter(p => !Number.isNaN(p[1]));
  const layers = PG.bands.slice(1).map(b => ({vline: Math.log10(b.lo), color: "var(--axis)", width: 1, dash: "3 3"}))
    .concat(PG.bands.map(b => ({vline: (Math.log10(b.lo) + Math.log10(b.hi)) / 2, width: 0, text: `${b.band}`, dy: -8})));
  for (const [lo, hi, opacity] of [[0, 4, 0.14], [1, 3, 0.26]]) layers.push({ribbon: xs.map((x, i) => [x, rows[i].q[lo], rows[i].q[hi]]), color: BLUE, opacity});
  layers.push({line: line(r => r.q[2]), color: BLUE}, {line: line(r => r.over), color: ORANGE}, {line: line(r => r.loudest), color: "var(--ink)", width: 1.6, dash: "6 3"},
    {hline: SEVEN, dash: "4 3", text: "SNR 7", left: true}, {vline: S.x, color: "var(--ink)", width: 1.6});
  chart(host, {x: F_RANGE, y: SPAN, H: 340, xlabel: "window centre [mHz]", ylabel: "SNR of a source", label: "SNR percentiles against window centre", yticks: TICKS,
    xticks: PG.f_ticks.map(f => [Math.log10(f), sig(f * 1e3, 2)]), layers, click: x => { setSlider(sliderF, x); },
    hover: ({x}) => {
      const i = nearest(xs, x), r = rows[i];
      return {cross: xs[i], html: `<b>${mhz(10 ** xs[i])} mHz, subband ${bandAt(xs[i]).band}</b>` + trow(BLUE, `median ${snrText(r.q[2])}, 10–90%: ${snrText(r.q[1])} to ${snrText(r.q[3])}`) + trow("", `1–99%: ${snrText(r.q[0])} to ${snrText(r.q[4])}`)
        + trow(ORANGE, `median with every other source as noise: ${snrText(r.over)}`) + trow("var(--ink)", `loudest, median: ${snrText(r.loudest)}`)};
    }});
  html("lg-band", legendItem(BLUE, "median, alone") + box(0.4, "10–90% of sources") + box(0.14, "1–99%") + legendItem(ORANGE, "median, every other source as noise") + legendItem("var(--ink)", "loudest source, median (none where most windows are empty)", "6 3"));
}

function seg(id, options, key) {
  html(id, Object.entries(options).map(([k, text]) => `<button data-v="${k}" aria-pressed="${S[key] === k}">${text}</button>`).join(""));
  document.querySelectorAll(`#${id} button`).forEach(b => b.onclick = () => { S[key] = b.dataset.v; schedule(); });
}
function render() {
  const band = bandAt(S.x), alone = louder(S.x, PG.alone), over = louder(S.x, PG.over), resolvable = louder(S.x, PG.resolvable);
  html("v-f", `${(10 ** S.x * 1e3).toPrecision(3)} mHz`); html("v-k", `${bins()} bins, ${sig(bins() / PG.t_obs * 1e6, 2)} µHz`);
  const own = document.getElementById("own");
  own.textContent = `subband ${band.band}'s own: ${band.K} bins`; own.setAttribute("aria-pressed", bins() === band.K);
  own.onclick = () => setSlider(sliderK, Math.log2(band.K));
  seg("ctl-part", Object.fromEntries(Object.entries(PARTS).map(([k, v]) => [k, v[0]])), "part"); seg("ctl-y", YS, "y");
  tiles(alone, over, resolvable, band); histCard(alone, over); tailCard(alone, over, resolvable, band); bandCard(); writeHash();
}
let pending = 0;
const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; render(); }); };

// drag by pointer capture: VS Code's webview drops the native range drag (clicks and keys still go native)
function setSlider(slider, v) { slider.value = v; slider.dispatchEvent(new Event("input")); }
function dragSlider(slider) {
  slider.addEventListener("pointerdown", ev => {
    if (ev.button !== 0) return;
    ev.preventDefault(); slider.focus(); slider.setPointerCapture(ev.pointerId);
    const move = e => { const r = slider.getBoundingClientRect(); setSlider(slider, +slider.min + clamp((e.clientX - r.left) / r.width, 0, 1) * (slider.max - slider.min)); };
    const up = () => { for (const [t, f] of [["pointermove", move], ["pointerup", up], ["pointercancel", up]]) slider.removeEventListener(t, f); };
    for (const [t, f] of [["pointermove", move], ["pointerup", up], ["pointercancel", up]]) slider.addEventListener(t, f);
    move(ev);
  });
}
readHash();
const sliderF = document.getElementById("ctl-f"), sliderK = document.getElementById("ctl-k");
for (const [slider, key, range] of [[sliderF, "x", F_RANGE], [sliderK, "k", PG.log2_widths]]) {
  [slider.min, slider.max] = range; slider.value = S[key];
  slider.addEventListener("input", () => { S[key] = +slider.value; schedule(); });
  dragSlider(slider);
}
addEventListener("resize", schedule);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", schedule);
render();
</script>
</body>
</html>
"""


def rounded(rows: Float[np.ndarray, "B T"]) -> list[list[float]]:
    return [[float(f"{v:.4g}") if v > 1e-9 else 0 for v in row] for row in rows]


def louder(f: float, bins: float, share: Float[np.ndarray, "B T"]) -> Float[np.ndarray, "T"]:
    """The mean number of a window's sources louder than each SNR of the grid."""
    return np.array([rates.mean_count(f, bins, column) for column in share.T])


def percentile(tail: Float[np.ndarray, "T"], above: float) -> float:
    """The SNR that this share of the sources exceeds."""
    return float(10 ** np.interp(-above * tail[0], -tail, LOG_SNR))


def meaning(alone: Float[np.ndarray, "B T"], over: Float[np.ndarray, "B T"]) -> list[str]:
    """The closing list, from the same windows the page draws."""
    band = lambda f: next(b for b, ((_, high), _) in SUBBANDS.items() if f < high)
    at = {f: [louder(f, rates.interior(band(f)), share) for share in (alone, over)] for f in (1e-3, 3.4e-3, 10e-3)}
    median = {f: [percentile(tail, 0.5) for tail in tails] for f, tails in at.items()}
    low, middle, high = at
    spread = [percentile(at[middle][0], p) for p in (0.9, 0.1)]

    # the median snr at each centre as the width goes from the narrowest to the widest
    shifts = {}
    for f in np.geomspace(SUBBANDS[1][0][0], SUBBANDS[5][0][1], 40):
        narrow, wide = (percentile(louder(f, 2**k * (1 - 1 / WINDOW_RESPONSES), alone), 0.5) for k in LOG2_WIDTHS)
        shifts[f] = abs(wide / narrow - 1)
    print(f"largest change of the median snr with the width: {max(shifts.values()):.2%} at {1e3 * max(shifts, key=shifts.get):.2f} mHz")
    return [
        f"<b>The centre sets the shape.</b> The median SNR over the instrument alone is {median[low][0]:.2g} at 1 mHz, {median[middle][0]:.2g} at 3.4 mHz and {median[high][0]:.2g} at 10 mHz.",
        f"<b>The width sets the number.</b> From {2 ** LOG2_WIDTHS[0]} to {2 ** LOG2_WIDTHS[1]} bins the count grows with the width, and the median SNR moves by at most {max(shifts.values()):.1%}. "
        "The loudest source gets louder, because it is picked from more.",
        f"<b>At one centre the SNRs spread over less than a decade</b>: 80% lie between {spread[0]:.2g} and {spread[1]:.2g} at 3.4 mHz.",
        f"<b>The other sources lower the SNRs several times over at 1 to 4 mHz, and little at 10 mHz.</b> With all of them as noise the median falls {median[low][0] / median[low][1]:.1f}× to {median[low][1]:.2g} at 1 mHz (extrapolated, below SNR 0.5), {median[middle][0] / median[middle][1]:.1f}× to {median[middle][1]:.2g} at 3.4 mHz and {median[high][0] / median[high][1]:.1f}× to {median[high][1]:.2g} at 10 mHz.",
    ]


def main() -> None:
    fine = shares.alone_fine()
    alone = np.stack([np.interp(LOG_SNR, shares.FINE_LOG_SNR, row) for row in fine])
    over = shares.over_everything(fine)
    resolvable = rates.reaching_among_sources("resolved")[1:].T
    seven = round(rates.VISIBLE_SNR / rates.SNR_STEP) - 1

    # against the source-count report's totals: 62,188, 4,612 and 12,113 per Galaxy
    at_seven = [np.array([np.interp(np.log10(7), LOG_SNR, row) for row in share]) for share in (alone, over)] + [resolvable[:, seven]]
    for name, share in zip(("alone", "over every other source", "resolvable"), at_seven):
        total = sum(rates.subband_total(b, rates.mean_count(rates.centres(b), rates.interior(b), share)) for b in SUBBANDS)
        print(f"{name}: {total:,.0f} sources at SNR >= 7 in the subbands")
    lines = meaning(alone, over)
    print("\n".join(lines))

    slots = Config().n_sources
    centre_band = next(r for (low, high), r in SUBBANDS.values() if low <= DEFAULT_CENTRE < high)
    page = dict(
        x=[float(f"{v:.8g}") for v in rates.LOG_F0],
        log_snr=LOG_SNR.tolist(),
        log_steps=np.log10(rates.SNR_STEPS[1:]).round(5).tolist(),
        seven=seven,
        alone=rounded(alone),
        over=rounded(over),
        resolvable=rounded(resolvable),
        log2_widths=LOG2_WIDTHS,
        default_centre=DEFAULT_CENTRE,
        default_log2=int(np.log2(WINDOW_RESPONSES * centre_band)),
        interior=(WINDOW_RESPONSES - 1) / WINDOW_RESPONSES,
        t_obs=rates.T_OBS,
        peak=rates.PEAK_PER_DEX,
        mean=float(rates.LOG_F0_MEAN),
        std=rates.LOG_F0_STD,
        simpson=rates.SIMPSON.tolist(),
        f_ticks=[4e-4, 1e-3, 2e-3, 5e-3, 1e-2],
        bands=[dict(band=b, lo=low, hi=high, K=WINDOW_RESPONSES * r, S=slots[b]) for b, ((low, high), r) in SUBBANDS.items()],
    )
    sub = (
        f"How loud are the sources of one frequency window? Move its centre and width. The simulated Galaxy has {SKY_CATALOGUE_SOURCES / 1e6:g} million sources, "
        f"seen for {rates.T_OBS / (365.25 * 86400):g} years. {rates.record['stored'] / 1e6:.1f} million sources and {len(rates.galaxies())} galaxies drawn, built {date.today()}."
    )
    html = PAGE.replace("__PAGE__", json.dumps(page, separators=(",", ":"))).replace("__SUB__", sub).replace("__MEANING__", "".join(f"<li>{line}</li>" for line in lines))
    out = FOLDER / "snr-distribution.html"
    out.write_text(html)
    print(f"{out}: {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
