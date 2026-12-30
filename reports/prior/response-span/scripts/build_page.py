"""Write response-span.html from data/: the snr² a source loses outside its R response bins, by subband and f0.

Run from the repo root:
    uv run --frozen python reports/prior/response-span/scripts/build_page.py
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

FOLDER = Path(__file__).parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER / "data"
# log10 of the smallest share of sources shown
FLOOR = -3.0
F_TICKS = [1e-4, 2e-4, 4e-4, 7.6e-4, 1.6e-3, 3.1e-3, 7.5e-3, 1.6e-2]
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prior: response span</title>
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
h1 { font-size: 24px; margin: 0 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 16px; margin: 0 0 2px; }
.nav { font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.nav a { color: var(--c1); text-decoration: none; }
.nav a:hover { text-decoration: underline; }
.sub { color: var(--ink-2); margin: 0 0 20px; max-width: 80ch; }
.note { color: var(--ink-2); font-size: 13px; margin: 2px 0 12px; max-width: 80ch; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; min-width: 0; position: relative; }
.sticky { position: sticky; top: 0; z-index: 3; background: var(--page); padding: 10px 0; border-bottom: 1px solid var(--border); }
input[type=range] { touch-action: none; }
.controls { flex-wrap: wrap; margin-bottom: 16px; font-size: 13px; color: var(--ink-2); }
.controls input[type=range] { width: min(320px, 60vw); accent-color: var(--c1); margin: 0; }
.controls b { color: var(--ink); font-variant-numeric: tabular-nums; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 0 0 16px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; }
.tile .k { color: var(--ink-2); font-size: 13px; }
.tile .v { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .d { color: var(--muted); font-size: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 13px; color: var(--ink-2); margin: 0 0 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { width: 22px; flex: none; }
.seg { display: flex; flex-wrap: wrap; gap: 4px; }
.seg button { font: inherit; font-size: 13px; color: var(--ink-2); background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 4px 10px; cursor: pointer; }
.seg button[aria-pressed=true] { color: var(--ink); border-color: var(--c1); font-weight: 600; }
.row { display: flex; align-items: center; justify-content: flex-start; gap: 8px; margin-bottom: 10px; }
svg { width: 100%; height: auto; display: block; overflow: visible; }
svg text { font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg text.lab { fill: var(--ink-2); paint-order: stroke; stroke: var(--surface); stroke-width: 3px; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); display: none; white-space: nowrap; z-index: 2; }
.tip .row { color: var(--ink-2); font-variant-numeric: tabular-nums; margin: 0; gap: 6px; }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 4px 10px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink-2); font-weight: 500; }
.meaning ul { margin: 8px 0 0; padding-left: 20px; }
.meaning li { margin: 0 0 8px; max-width: 80ch; }
details { margin-top: 16px; color: var(--ink-2); font-size: 13px; }
details summary { cursor: pointer; color: var(--ink); font-size: 14px; font-weight: 600; }
details p { max-width: 80ch; margin: 8px 0; }
#err { position: sticky; top: 0; z-index: 10; background: #c0392b; color: #fff; padding: 10px 16px; font-size: 14px; }
</style>
</head>
<body>
<div id="err" role="alert" hidden></div>
<main>
<p class="nav">The LisaGB prior by parameter group: <a data-page="../f0-fdot-amplitude/f0-fdot-amplitude.html" href="../f0-fdot-amplitude/f0-fdot-amplitude.html">f₀, ḟ, A</a> · <a data-page="../polarization/polarization.html" href="../polarization/polarization.html">polarization</a> · <a data-page="../sky/sky.html" href="../sky/sky.html">sky</a> · <b>response span</b> · <a data-page="../source-count/source-count.html" href="../source-count/source-count.html">source count</a></p>
<h1>The LisaGB prior: response span</h1>
<p class="sub">__SUB__</p>
<div class="row controls sticky"><span>subband</span><div class="seg" id="seg"></div></div>
<div class="tiles" id="tiles"></div>
<div class="card">
  <h2>How much SNR² does each R lose?</h2>
  <p class="note">__N_LOST__</p>
  <div class="legend" id="lg-lost"></div>
  <div id="p-lost"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>Which R does each f₀ need?</h2>
  <p class="note">__N_F0__</p>
  <div class="legend" id="lg-f0"></div>
  <div id="p-f0"></div><div class="tip"></div>
  <div class="legend" id="lg-share" style="margin-top:12px"></div>
  <div id="p-share"></div><div class="tip"></div>
</div>
<div class="card">
  <h2>The five subbands</h2>
  <p class="note">SNR² lost by the visible sources of each subband, at its R and at half of it.</p>
  __TABLE__
</div>
<div class="card meaning">
  <h2>What this means</h2>
  <ul>__MEANING__</ul>
  <details><summary>How it is measured</summary>__METHOD__</details>
</div>
</main>
<script>
const PG = __PAGE__;
const S = {band: "all"};
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const sig = (v, n = 3) => Number.isFinite(v) ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(n - 1) : (+v.toPrecision(n)).toString()) : "–";
const pct = (v, d = 1) => v > 0 && v < 10 ** -(d + 2) ? `${(100 * v).toExponential(1)}%` : `${(100 * v).toFixed(d)}%`;
const pm = (v, e, d = 2) => {
  if (!(e > 0)) return pct(v, d);
  if (v < 1e-4) return `${(100 * v).toExponential(1)}% ± ${(100 * e).toExponential(1)}%`;
  const k = clamp(1 - Math.floor(Math.log10(100 * e)), 0, 6);
  return `${(100 * v).toFixed(k)} ± ${(100 * e).toFixed(k)}%`;
};
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const nearest = (xs, v) => xs.reduce((best, x, i) => Math.abs(x - v) < Math.abs(xs[best] - v) ? i : best, 0);
const mhz = f => sig(f * 1e3, 3);

// state in the address bar: #band=band3
function readHash() {
  const band = new URLSearchParams(location.hash.slice(1)).get("band");
  if (PG.views.some(v => v.id === band)) S.band = band;
}
addEventListener("hashchange", () => { readHash(); schedule(); });
function tip(host, ev, html) {
  const t = host.nextElementSibling, card = host.closest(".card").getBoundingClientRect();
  t.innerHTML = html; t.style.display = "block";
  t.style.left = Math.max(4, Math.min(ev.clientX - card.left + 14, card.width - t.offsetWidth - 8)) + "px";
  t.style.top = (ev.clientY - card.top + 14) + "px";
}
const untip = host => host.nextElementSibling.style.display = "none";
const trow = (color, text) => `<div class="row">${color ? `<i class="dot" style="background:${color};width:8px;height:8px"></i>` : ""}${text}</div>`;
const legendItem = (color, text, dash, width = 2) => `<span><svg width="22" height="10"><line x1="1" x2="21" y1="5" y2="5" stroke="${color}" stroke-width="${width}"${dash ? ` stroke-dasharray="${dash}"` : ""}/></svg>${text}</span>`;
const legendBox = (color, text) => `<span><svg width="22" height="10"><rect x="1" y="1" width="20" height="8" rx="2" fill="${color}" opacity="0.35" stroke="${color}"/></svg>${text}</span>`;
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
    if (L.image) s += `<image href="${L.image.url}" x="${X(L.image.x[0])}" y="${Y(L.image.y[1])}" width="${X(L.image.x[1]) - X(L.image.x[0])}" height="${Y(L.image.y[0]) - Y(L.image.y[1])}" preserveAspectRatio="none"/>`;
    if (L.span) s += `<rect x="${cx(L.span[0])}" width="${Math.max(1.5, cx(L.span[1]) - cx(L.span[0]))}" y="${m.t}" height="${H - m.t - m.b}" fill="${L.color}" opacity="${L.opacity ?? 0.1}"/>`;
    if (L.area && L.area.length) s += `<polygon points="${pts([[L.area[0][0], L.base ?? y0], ...L.area, [L.area.at(-1)[0], L.base ?? y0]])}" fill="${L.color}" opacity="${L.opacity ?? 1}"/>`;
    if (L.line && L.line.length) s += `<polyline points="${pts(L.line)}" fill="none" stroke="${L.color}" stroke-width="${L.width ?? 2}" stroke-linejoin="round"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.segs) s += `<path d="${L.segs.map(([a, b]) => `M${X(a[0]).toFixed(1)},${Y(a[1]).toFixed(1)}L${X(b[0]).toFixed(1)},${Y(b[1]).toFixed(1)}`).join("")}" fill="none" stroke="${L.color}" stroke-width="${L.width ?? 1.4}" stroke-linecap="round"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.hline !== undefined) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(L.hline)}" y2="${Y(L.hline)}" stroke="${L.color ?? "var(--ink-2)"}" stroke-width="${L.width ?? 1.2}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
    if (L.vline !== undefined) s += `<line x1="${X(L.vline)}" x2="${X(L.vline)}" y1="${m.t}" y2="${H - m.b}" stroke="${L.color ?? "var(--ink-2)"}" stroke-width="${L.width ?? 1.2}"${L.dash ? ` stroke-dasharray="${L.dash}"` : ""}/>`;
  }
  s += "</g>";
  // labels outside the clip, so text at an edge stays readable
  for (const L of o.layers) {
    if (L.vline !== undefined && L.text) s += `<text class="lab" x="${X(L.vline) + (L.tdx ?? 0)}" y="${m.t + 12 + (L.dy ?? 0)}" text-anchor="${L.anchor ?? "middle"}">${L.text}</text>`;
    if (L.hline !== undefined && L.text) s += `<text class="lab" x="${L.left ? m.l + 4 : W - m.r - 4}" y="${cy(L.hline) - 4}" text-anchor="${L.left ? "start" : "end"}">${L.text}</text>`;
    if (L.line && L.text && L.line.length) { const p = L.line[L.textAt ?? L.line.length - 1]; s += `<text class="lab" x="${cx(p[0]) + (L.tdx ?? 4)}" y="${cy(p[1]) + (L.tdy ?? 4)}" text-anchor="${L.anchor ?? "start"}">${L.text}</text>`; }
    if (L.note) s += `<text class="lab" x="${cx(L.note[0])}" y="${cy(L.note[1]) - 5}" text-anchor="middle">${L.note[2]}</text>`;
  }
  s += `<line class="cross" y1="${m.t}" y2="${H - m.b}" stroke="var(--axis)" visibility="hidden"/>`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  // swap the svg in one go: an emptied host would collapse the page for a layout and jump its scroll mid-drag
  host.innerHTML = s + "</svg>";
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
const view = () => PG.views.find(v => v.id === S.band);
const powerColour = p => rampAt((Math.log2(p) - 2) / 9);
const fTicks = () => { const n = document.getElementById("p-f0").clientWidth < 600 ? 2 : 1; return PG.f_ticks.filter((f, i) => i % n === 0).map(f => [Math.log10(f), sig(f * 1e3, 2)]); };
const lossTicks = [[-4, "0.01%"], [-3, "0.1%"], [-2, "1%"], [-1, "10%"], [0, "100%"]];

function controls() {
  document.getElementById("seg").innerHTML = PG.views.map(v => `<button aria-pressed="${v.id === S.band}" data-id="${v.id}">${v.name}</button>`).join("");
  document.querySelectorAll("#seg button").forEach(b => b.onclick = () => { S.band = b.dataset.id; history.replaceState(null, "", `#band=${S.band}`); schedule(); });
  const V = view(), tile = (k, v, d) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`;
  html("tiles", tile("visible sources here", pm(V.share, V.share_se), `of all with SNR ≥ ${PG.visible}; ${pm(V.visible, V.visible_se)} of the catalogue sources in ${V.range} mHz`)
    + tile("smallest R that keeps 98% for 99%", V.smallest ? `R = ${V.smallest}` : `over ${PG.powers.at(-1)}`, V.R ? `in use: R = ${V.R}` : "one R for the whole band")
    + (V.R ? tile("lost at the R in use", pm(V.q99, V.q99_se), `of SNR², by 99% of them; ${pm(V.q50, V.q50_se, 3)} at the median`) : ""));
}

// one line per R: the share of the visible sources that lose more than x of their snr²
function lostCard() {
  const V = view(), X = PG.lost_x, layers = [{span: [Math.log10(PG.lost), 0], color: "var(--muted)", opacity: 0.08},
    {hline: Math.log10(1 - PG.share), color: "var(--ink-2)", dash: "4 3", text: `${pct(1 - PG.share, 0)} of the sources`}];
  PG.powers.forEach((p, r) => {
    const line = X.map((x, i) => [x, V.over[r][i]]).filter(q => q[1] > PG.floor);
    if (line.length) layers.push({line, color: p === V.R ? "var(--c2)" : powerColour(p), width: p === V.R ? 3 : 1.6, text: String(p), textAt: Math.max(0, line.findLastIndex(q => q[1] > -1.2)), tdx: 5});
  });
  chart(document.getElementById("p-lost"), {x: [X[0], 0], y: [PG.floor, 0], H: 360, xlabel: "share of its SNR² a source loses outside R", ylabel: "share of the visible sources that lose more", label: "snr squared lost outside R, one line per R",
    xticks: lossTicks, yticks: [[-3, "0.1%"], [-2, "1%"], [-1, "10%"], [0, "100%"]], xgrid: true, layers,
    hover: ({x}) => { const i = nearest(X, x); return {cross: X[i], html: `<b>lose more than ${pct(10 ** X[i], 2)} of SNR²</b>` + PG.powers.map((p, r) => trow(p === V.R ? "var(--c2)" : powerColour(p), `R = ${p}: ${V.over[r][i] > PG.floor ? pm(10 ** V.over[r][i], V.over_se[r][i]) : "under 0.1%"} of the visible sources`)).join("")}; }});
  html("lg-lost", (V.R ? legendItem("var(--c2)", `R = ${V.R}, in use`, null, 3) : "") + legendItem(powerColour(64), "one line per R, labelled; darker is wider") + legendBox("var(--muted)", `loses more than ${pct(PG.lost, 0)}`));
}

// per f0 bin the snr² the worst 1% of visible sources lose, per R, with each subband's R in use
function f0Card() {
  const F = PG.f0, V = view(), mid = b => (F.edges[b] + F.edges[b + 1]) / 2, x = [F.edges[0], F.edges.at(-1)];
  const layers = V.R ? [{span: V.log_f0, color: "var(--c1)", opacity: 0.08}] : [];
  PG.subbands.slice(1).forEach(b => layers.push({vline: Math.log10(b.f0_range[0]), color: "var(--muted)", dash: "3 3", width: 1}));
  layers.push({hline: Math.log10(PG.lost), color: "var(--ink-2)", dash: "4 3", text: `${pct(PG.lost, 0)} lost`, left: true});
  PG.powers.forEach((p, r) => {
    const line = F.q99[r].flatMap((q, b) => q === null ? [] : [[mid(b), Math.log10(Math.max(q, 1e-5))]]);
    layers.push({line, color: powerColour(p), width: 1.4, text: String(p), textAt: line.length - 1, tdx: -4, tdy: -4, anchor: "end"});
  });
  PG.subbands.forEach(b => {
    const r = PG.powers.indexOf(b.response_points), inside = F.q99[r].flatMap((q, i) => q !== null && mid(i) >= Math.log10(b.f0_range[0]) && mid(i) < Math.log10(b.f0_range[1]) ? [[mid(i), Math.log10(Math.max(q, 1e-5))]] : []);
    layers.push({line: inside, color: "var(--c2)", width: 3.2});
  });
  const bin = v => clamp(F.edges.findIndex(e => e > v) - 1, 0, F.edges.length - 2), range = b => `f₀ ${mhz(10 ** F.edges[b])}–${mhz(10 ** F.edges[b + 1])} mHz`;
  chart(document.getElementById("p-f0"), {x, y: [-4, 0], H: 380, xlabel: "f₀ [mHz]", ylabel: "SNR² lost, 99% of the visible sources lose less", label: "snr squared lost at each f0, one line per R", xticks: fTicks(), yticks: lossTicks, layers,
    hover: ({x: v}) => { const b = bin(v); return {cross: v, html: `<b>${range(b)}</b>` + trow(null, `smallest R that keeps 98% for 99%: ${F.smallest[b] ?? "none here"} (${F.agree[b]} of ${PG.blocks} independent blocks agree)`) + PG.powers.map((p, r) => trow(powerColour(p), `R = ${p}: ${F.q99[r][b] === null ? "too few draws" : pm(F.q99[r][b], F.q99_se[r][b])}`)).join("")}; }});
  html("lg-f0", legendItem("var(--c2)", "each subband's R in use", null, 3) + legendItem(powerColour(64), "one line per R") + legendItem("var(--muted)", "subband edges", "3 3"));
  const steps = a => a.flatMap((v, b) => [[F.edges[b], v], [F.edges[b + 1], v]]);
  chart(document.getElementById("p-share"), {x, y: [0, 1.15 * Math.max(...F.prior, ...F.visible)], H: 170, xlabel: "f₀ [mHz]", ylabel: "share of sources per f₀ bin", label: "f0 of the catalogue and of its visible sources", xticks: fTicks(), yticks: [],
    layers: [{area: steps(F.visible), color: "var(--c2)", opacity: 0.18, base: 0}, {line: steps(F.visible), color: "var(--c2)", width: 1.8}, {line: steps(F.prior), color: "var(--ink-2)", width: 1.4, dash: "5 3"}],
    hover: ({x: v}) => { const b = bin(v); return {cross: v, html: `<b>${range(b)}</b>` + trow("var(--ink-2)", `${pct(F.prior[b], 2)} of the catalogue`) + trow("var(--c2)", `${pm(F.visible[b], F.visible_se[b])} of the visible sources`)}; }});
  html("lg-share", legendBox("var(--c2)", `sources with SNR ≥ ${PG.visible}`) + legendItem("var(--ink-2)", "the catalogue", "5 3", 1.4));
}

function render() { controls(); lostCard(); f0Card(); }
let pending = 0;
const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; render(); }); };
addEventListener("resize", schedule);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", schedule);
readHash();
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


def share(v: float) -> str:
    return f"{100 * v:.4g}%"


def mhz(f: float) -> str:
    return sig(f * 1e3)


def pm(v: float, e: float, d: int = 2) -> str:
    """A share as a percentage with its standard error, to the error's two leading digits."""
    if not e > 0:
        return pct(v, d)
    if v < 1e-4:
        return f"{100 * v:.1e}% ± {100 * e:.1e}%"
    k = min(max(1 - math.floor(math.log10(100 * e)), 0), 6)
    return f"{100 * v:.{k}f} ± {100 * e:.{k}f}%"


def rounded(a: list, digits: int = 4) -> list:
    """Floats to `digits` significant figures, for the page's JSON."""
    return [float(f"{v:.{digits}g}") for v in a]


def main() -> None:
    d = json.loads((DATA / "response-span.json").read_text())
    cut = json.loads((DATA / "cut-snr.json").read_text())
    powers, target, share_kept, visible_snr = d["powers"], cut["lost"], cut["share"], cut["visible_snr"]
    median, at_share = cut["quantiles"].index(0.5), cut["quantiles"].index(share_kept)

    views = []
    for v in cut["views"]:
        lo, hi = v["f0_range"]
        r_used = v["response_points"]
        at = {}
        if r_used:
            r = powers.index(r_used)
            at = dict(
                q50=v["quantiles"][r][median], q50_se=v["quantiles_se"][r][median],
                q99=v["quantiles"][r][at_share], q99_se=v["quantiles_se"][r][at_share],
            )
        views.append(dict(
            id=v["id"],
            name="all" if v["id"] == "all" else f"{v['id'][4:]}: {mhz(lo)}–{mhz(hi)} mHz",
            range=f"{mhz(lo)}–{mhz(hi)}",
            log_f0=[math.log10(lo), math.log10(hi)],
            R=r_used,
            share=v["share"], share_se=v["share_se"], visible=v["visible"], visible_se=v["visible_se"],
            smallest=v["smallest"],
            effective=v["effective"],
            over=[rounded([math.log10(max(x, 1e-9)) for x in row]) for row in v["curve"]],
            over_se=[rounded(row, 2) for row in v["curve_se"]],
            **at,
        ))

    edges = [math.log10(f) for f in cut["f0_edges"]]
    per_bin = lambda key: [[None if b[key] is None else float(f"{b[key][r]:.4g}") for b in cut["f0_bins"]] for r in range(len(powers))]
    page = dict(
        powers=powers,
        subbands=[{k: b[k] for k in ("band", "f0_range", "response_points")} for b in cut["subbands"]],
        visible=visible_snr,
        lost=target,
        share=share_kept,
        lost_x=rounded(cut["curve_x"]),
        floor=FLOOR,
        blocks=d["stream_blocks"],
        views=views,
        f_ticks=F_TICKS,
        f0=dict(
            edges=rounded(edges, 6), q99=per_bin("q99"), q99_se=per_bin("q99_se"),
            smallest=cut["response_points"], agree=[b["agreeing_blocks"] for b in cut["f0_bins"]],
            prior=rounded(cut["f0_prior"], 5), visible=rounded(cut["f0_visible"], 5), visible_se=rounded(cut["f0_visible_se"], 2),
        ),
    )

    rows, by_band = [], {}
    for b, v in zip(cut["subbands"], views[1:]):
        r = b["response_points"]
        full, half = b["lost"][str(r)], b["lost"][str(r // 2)]
        full_se, half_se = b["lost_se"][str(r)], b["lost_se"][str(r // 2)]
        reach, reach_se = b["reach"]["lost"][str(r)], b["reach"]["lost_se"][str(r)]
        by_band[b["band"]] = (v, full, half, full_se, reach, reach_se, b["reach"]["f0_range"])
        rows.append([
            b["band"], v["range"], r, pm(v["share"], v["share_se"]), pm(v["visible"], v["visible_se"]),
            *(pm(x, e) for x, e in zip(full, full_se)), pm(reach[at_share], reach_se[at_share]),
            pm(half[at_share], half_se[at_share], 1), v["smallest"],
        ])
    names = ["subband", "f₀ [mHz]", "R", "of the visible", "visible here", "lost, median", "99%", "99.9%", "99%, blended range", "99% at R/2", "smallest R"]
    cells = lambda tag, row: "".join(f"<{tag}>{c}</{tag}>" for c in row)
    table = f"<div class='tablewrap'><table><tr>{cells('th', names)}</tr>" + "".join(f"<tr>{cells('td', r)}</tr>" for r in rows) + "</table></div>"

    meets = [i for i, v in by_band.items() if v[1][at_share] <= target]
    misses = [i for i in by_band if i not in meets]
    halves = [float(b["lost"][str(b["response_points"] // 2)][at_share]) for b in cut["subbands"]]
    listed = lambda ids: ", ".join(map(str, ids))
    blended_misses = [i for i in meets if by_band[i][4][at_share] > target]
    meaning = [
        f"<b>The R in use keeps {pct(1 - target, 0)} of SNR² for {pct(share_kept, 0)} of the visible sources in subbands {listed(meets)}.</b> "
        + "At that quantile they lose "
        + ", ".join(f"{pm(by_band[i][1][at_share], by_band[i][3][at_share])} ({i})" for i in meets) + ".",
        *(
            f"<b>Subband {i} misses the target.</b> R = {by_band[i][0]['R']} loses {pm(by_band[i][1][at_share], by_band[i][3][at_share])} at the 99% quantile and {pct(by_band[i][1][median], 1)} at the median; "
            f"the target takes R = {by_band[i][0]['smallest'] or f'over {powers[-1]}'}. The subband holds {pct(by_band[i][0]['share'], 3)} of the visible sources."
            for i in misses
        ),
        "<b>Blending reaches past the edges.</b> Neighbouring windows overlap by 10%, so each subband's windows also cover sources just outside it. Over that wider f₀ range the 99% loss is "
        + ", ".join(f"{pm(v[4][at_share], v[5][at_share])} ({i})" for i, v in by_band.items()) + "."
        + (f" Subband {listed(blended_misses)} passes on its own range and not on the wider one." if blended_misses else ""),
        f"<b>Half the R would not do.</b> It loses {pct(min(halves), 0)} to {pct(max(halves), 0)} of SNR² at the 99% quantile.",
        f"<b>One R for the whole band is set by its crowded middle.</b> R = {views[0]['smallest']} meets the target over all visible sources together, yet the top subband's own sources need {views[-1]['smallest']}.",
        f"<b>Visible sources are rare.</b> {pm(views[0]['visible'], views[0]['visible_se'])} of the catalogue reaches SNR {visible_snr:g}: "
        + ", ".join(f"{pm(v['visible'], v['visible_se'])} ({v['id'][4:]})" for v in views[1:]) + " by subband.",
    ]
    checks = d["checks"]
    widest = str(max(b["response_points"] for b in cut["subbands"]))
    moved = lambda name: checks[name]["lost_relative_median"][widest]
    method = "".join(
        f"<p>{t}</p>"
        for t in [
            "SNR² is summed over a source's A, E and T bins, power below the noise included. The loss is the share of it outside the R bins centred on the source's f₀, as jaxgb centres an R-point response.",
            f"A source is visible when its SNR is at least {visible_snr:g}. The loss does not depend on A, so A is integrated out: a source weighs its catalogue density times its chance to reach SNR {visible_snr:g}.",
            f"R meets the target when at most {pct(1 - share_kept, 0)} of the visible sources lose more than {pct(target, 0)} of SNR², and every wider R does too.",
            "Sources are drawn with f₀ stratified in log f₀, more of them in the subbands, and below 3.1 mHz half of them favour face-on orbits and a high ḟ, where visible sources are; weights undo all of it. "
            f"Errors (±) are standard errors over {d['stream_blocks']} independent blocks.",
            f"Drawn in float32 on a GPU. Against float64 on {checks['float32']['sources']:,} sources the lost share at R = {widest} differs by {pct(moved('float32'))} of its value at the median; "
            f"against a reference four times as long, by {pct(moved('reference'))}. Both are smaller at smaller R.",
            f"An f₀ bin's curve is left out where fewer than {round(1 / (1 - share_kept))} effective draws are visible.",
        ]
    )
    sub = (
        "A source's response fills only some bins around f₀, and the simulator keeps R of them, a different R in each subband. "
        "This page measures the SNR² a source loses outside its R bins. "
        f"{d['stream_sources'] / 1e6:.1f} million sources over {mhz(d['f0_range'][0])}–{mhz(d['f0_range'][1])} mHz, weighted back to the catalogue ({views[0]['effective'] / 1e6:.1f} million effective visible sources), "
        f"each against a {d['reference_points']:,}-bin jaxgb response. "
        f"Built {date.today().isoformat()} from <code>data/</code> (commit <code>{d['commit'][:7]}</code>{', src dirty' if d['src_dirty'] else ''})."
    )
    for v in views:
        print(v["id"], v["range"], {k: v.get(k) for k in ("R", "share", "visible", "smallest", "effective", "q50", "q99")})
    for t in meaning:
        print("-", t)

    out_html = PAGE
    for key, value in dict(
        SUB=sub,
        N_LOST="Each line is one R: the share of the visible sources that lose more than x of their SNR² outside it. An R meets the target when its line passes below the dashed line at the left edge of the shaded area.",
        N_F0="The loss that 99% of the visible sources at each f₀ stay under, one line per R. The thick segments are the R in use in each subband; the target is to stay below the dashed line. Below, where the catalogue's sources and the visible ones lie.",
        TABLE=table,
        MEANING="".join(f"<li>{t}</li>" for t in meaning),
        METHOD=method,
        PAGE=json.dumps(page, separators=(",", ":")),
    ).items():
        out_html = out_html.replace(f"__{key}__", value)
    out = (DATA if len(sys.argv) > 1 else FOLDER) / "response-span.html"
    out.write_text(out_html)
    print(f"wrote {out} ({len(out_html) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
