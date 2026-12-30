"""Write network-anatomy.html from data/anatomy.jsonl: LisaFlow's shapes, parameters and FLOPs per subband and size.

Stdlib only; run from the repo root:
    uv run --frozen python reports/architecture/network-anatomy/scripts/build_page.py
"""

import json
import math
from pathlib import Path

REPORT = Path(__file__).parents[1]
BANDS = (1, 2, 3, 4, 5)
CONFIGS = [f"band{b}-{s}" for b in BANDS for s in ("XS", "S", "B", "L", "XL")]
# parameter groups, in the page's stacking order
GROUPS = [
    ("data_embed", "data and window embedding"),
    ("data", "data stream blocks"),
    ("cond", "time embedding"),
    ("source_embed", "source embedding"),
    ("sources", "source stream blocks"),
    ("sinks", "sink stream"),
    ("registers", "register stream + frame head"),
    ("head", "head"),
]
TOP_GROUP = dict(
    y_embed="data_embed", band_mlp="data_embed", c_mlp="cond",
    x_embed="source_embed", f0_mlp="source_embed",
    sink_slot="sinks", frame_slot="registers", frame_modulation="registers", frame_unembed="registers",
    x_modulation="head", x_unembed="head",
)
STREAMS = ("data", "registers", "sources", "sinks")
# the parts outside the blocks: the data's and the frame's run once per observation, the others once per draw
OBSERVATION_PARTS = ("stft", "y_embed", "band_mlp", "frame_modulation", "frame_unembed")
DRAW_PARTS = ("c_mlp", "x_embed", "f0_mlp", "x_modulation", "x_unembed")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sig(v: float, n: int = 4) -> float:
    return float(f"{v:.{n}g}")


def backbone_part(names: list[str]) -> tuple[str, str]:
    """(stream, kind) of a backbone leaf from its module names; qk_gain scales every stream's queries."""
    if names[2] == "qk_gain":
        return "sources", "qk gain"
    stream, field = names[2:4]
    kind = field if field in ("modulation", "mlp") else "attention"
    return stream, kind


def params(r: dict) -> dict:
    """Parameter counts by group, per block part, by optimizer, and as a module tree."""
    groups = dict.fromkeys((g for g, _ in GROUPS), 0)
    per_block = {}
    optim = {"Muon": 0, "AdamW": 0}
    tree = {}
    unread = 0
    L = r["num_blocks"]
    # what the last block does to the data and the sinks is never read: their queries (one of q, k, v), the attention's
    # gate and the MLP's shift, scale and gate (four of the six maps), the out projection and the MLP
    unread_share = dict(modulation=4 / 6, qkv_proj=1 / 3, out_proj=1, mlp=1)
    for leaf in r["leaves"]:
        names = leaf["path"].lstrip(".").split(".")
        size = math.prod(leaf["shape"])
        optim["Muon" if leaf["muon"] else "AdamW"] += size
        if names[0] == "backbone":
            stream, kind = backbone_part(names)
            groups[stream] += size
            of_stream = per_block.setdefault(stream, {})
            of_stream[kind] = of_stream.get(kind, 0) + size // L
            if stream in ("data", "sinks"):
                unread += round(size / L * unread_share[names[3]])
        else:
            groups[TOP_GROUP[names[0]]] += size
        node = tree
        for name in names[:-1]:
            node = node.setdefault(name, {})
        node[names[-1]] = [leaf["shape"], size, leaf["muon"]]
    return dict(total=sum(groups.values()), groups=groups, per_block=per_block, optim=optim, tree=tree, unread=unread)


def flops(r: dict) -> dict:
    """XLA flops per part summed per observation and per draw, beside the scan-aware matmul walk."""
    f, L = r["flops"], r["num_blocks"]
    e, block, m = f["embed"], f["block"], f["matmul"]
    of_streams = lambda *streams: L * sum(sum(block["parts"][s].values()) for s in streams)
    total = lambda names, *streams: sig(sum(e[n] for n in names) + of_streams(*streams))
    forward_draw = m["forward_2"] - m["forward_1"]
    sampler_draw = m["sampler_2"] - m["sampler_1"]
    n = r["posterior_draws"]
    return dict(
        embed={k: sig(v) for k, v in e.items()},
        block={s: {k: sig(v) for k, v in block["parts"][s].items()} for s in STREAMS},
        block_check=sig(block["xla"] / block["matmul"]),
        observation=sig(m["forward_1"] - forward_draw),
        draw=sig(forward_draw),
        parts=dict(
            observation=total(OBSERVATION_PARTS, "data", "registers"),
            draw=total(DRAW_PARTS, "sources", "sinks"),
        ),
        train_forward=sig(m["train_forward"]),
        train_grad=sig(m["train_grad"]),
        sampler=dict(
            calls=2 * (r["ode_steps"]) + 1,
            total=sig(m["sampler_all"]),
            per_draw=sig(sampler_draw),
            shared_share=sig(1 - n * sampler_draw / m["sampler_all"]),
        ),
    )


def record(r: dict) -> dict:
    keep = ("config", "hidden_dim", "num_heads", "num_blocks", "head_dim", "patch", "window_bins",
            "response_points", "f0_range", "data_tokens", "sources", "slots", "sinks", "draws", "ode_steps", "chunk",
            "posterior_draws", "stages", "commit")
    return {k: r[k] for k in keep} | dict(params=params(r), flops=flops(r))


def report(data: dict) -> None:
    """Print the numbers the README quotes."""
    for c in data["configs"]:
        r = data["records"].get(c)
        if r is None:
            print(f"{c}: missing")
            continue
        p, f, s = r["params"], r["flops"], r["flops"]["sampler"]
        weights = {kind: sum(part.get(kind, 0) for part in p["per_block"].values()) for kind in ("modulation", "mlp", "attention")}
        block = sum(weights.values())
        shares = " ".join(f"{g} {n / p['total']:.1%}" for g, n in p["groups"].items())
        print(
            f"{c:9} params {p['total'] / 1e6:.2f}M: {shares}; Muon {p['optim']['Muon'] / p['total']:.1%}; "
            f"block {block / 1e6:.2f}M, modulation {weights['modulation'] / block:.1%}; unread {p['unread'] / p['total']:.2%}"
        )
        print(
            f"{'':9} GFLOP per observation {f['observation'] / 1e9:.4g}, per draw {f['draw'] / 1e9:.4g}, ratio {f['observation'] / f['draw']:.2f}; "
            f"XLA parts {f['parts']['observation'] / f['observation']:.3f} and {f['parts']['draw'] / f['draw']:.3f} of them, block {f['block_check']:.3f}"
        )
        print(
            f"{'':9} train forward {f['train_forward'] / 1e9:.4g} (data {f['observation'] / f['train_forward']:.1%}), gradient {f['train_grad'] / f['train_forward']:.2f} forwards; "
            f"{r['posterior_draws']} draws {s['total'] / 1e12:.3g} TFLOP, shared {s['shared_share']:.1%}"
        )


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LisaFlow anatomy</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --box: #f1f0ec;
  --c1: #2a78d6; --c2: #eb6834; --c3: #1baf7a; --c4: #eda100; --c5: #e87ba4; --c6: #008300; --c7: #6250d6; --c8: #a0522d;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --box: #242422;
    --c1: #3987e5; --c2: #d95926; --c3: #199e70; --c4: #c98500; --c5: #d55181; --c6: #008300; --c7: #9085e9; --c8: #cd8a5f;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding-block: 32px 64px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
code { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 0.92em; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 2px; }
.sub { color: var(--ink-2); margin: 0 0 20px; max-width: 72ch; }
.note { color: var(--ink-2); font-size: 13px; margin: 4px 0 12px; max-width: 90ch; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; min-width: 0; position: relative; }
.card + .card { margin-top: 16px; }
.bar { display: flex; flex-wrap: wrap; gap: 10px 20px; align-items: center; margin: 0 0 16px; }
.bar .k, .controls .k { color: var(--ink-2); font-size: 13px; margin-right: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; min-width: 0; }
.tile .k { color: var(--ink-2); font-size: 13px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.tile .d { color: var(--muted); font-size: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.controls { display: flex; flex-wrap: wrap; gap: 12px 24px; align-items: center; margin: 0 0 12px; }
.seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: var(--surface); }
.seg button { font: inherit; font-size: 13px; padding: 5px 10px; border: 0; background: transparent; color: var(--ink-2); cursor: pointer; }
.seg button + button { border-left: 1px solid var(--border); }
.seg button[aria-pressed="true"] { background: var(--ink); color: var(--page); }
svg { width: 100%; height: auto; display: block; overflow: visible; }
svg text { font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg .lbl { fill: var(--ink-2); }
svg .ink { fill: var(--ink); }
svg [data-cfg] { cursor: pointer; }
.dia text { font-size: 12px; fill: var(--ink-2); }
.dia .t { fill: var(--ink); font-weight: 600; }
.dia .s { fill: var(--muted); font-size: 11px; font-family: ui-monospace, "SF Mono", Menlo, monospace; }
.dia .box { fill: var(--box); stroke: var(--axis); }
.dia .arrow { stroke: var(--muted); fill: none; stroke-width: 1.5; }
.dia .data { stroke: var(--c1); stroke-width: 2; }
.dia .src { stroke: var(--c2); stroke-width: 2; }
.dia .sink { stroke: var(--c3); stroke-width: 2; }
.dia .reg { stroke: var(--c8); stroke-width: 2; }
.dia .cond { stroke: var(--c4); stroke-width: 2; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 6px 9px; font-size: 12px; color: var(--ink-2); box-shadow: 0 2px 8px rgba(0,0,0,0.12); display: none; z-index: 5; max-width: 320px; }
.tip b { color: var(--ink); font-weight: 600; }
table.t { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
table.t th, table.t td { padding: 4px 6px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
table.t th:first-child, table.t td:first-child { text-align: left; }
table.t td.l, table.t th.l { text-align: left; white-space: normal; }
table.t th { color: var(--ink-2); font-weight: 600; }
table.t tr.sel td { background: var(--box); }
table.t td small { color: var(--muted); }
table.t tr[data-cfg] { cursor: pointer; }
.scroll { overflow-x: auto; }
.wide { min-width: 760px; }
.tree { font-size: 13px; font-variant-numeric: tabular-nums; }
.tree details { margin-left: 14px; }
.tree summary { cursor: pointer; list-style-position: outside; }
.tree .row { display: flex; gap: 10px; justify-content: space-between; border-bottom: 1px dotted var(--grid); padding: 1px 0; }
.tree .leaf { margin-left: 28px; color: var(--ink-2); }
.tree .n { color: var(--ink); white-space: nowrap; }
.tree .sh { color: var(--muted); font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 12px; }
.tree .mu { color: var(--muted); font-size: 11px; }
.means ul { margin: 6px 0; padding-left: 20px; max-width: 80ch; }
.means li { margin: 4px 0; }
#err { display: none; background: #c2362b; color: #fff; padding: 8px 12px; border-radius: 8px; margin-bottom: 12px; font-size: 13px; }
</style>
</head>
<body>
<main>
<div id="err"></div>
<h1>What is inside LisaFlow?</h1>
<p class="sub">The flow network of every subband × size, measured from the code: tensor shapes from <code>jax.eval_shape</code>, parameters from the module's leaves, FLOPs from XLA's cost analysis of each part and from a scan-aware walk of the jaxpr. Pick a config with the bar or by clicking a chart row.</p>
<div class="bar">
  <div><span class="k">Subband</span><span class="seg" id="band"></span></div>
  <div><span class="k">Size</span><span class="seg" id="size"></span></div>
</div>
<div class="tiles" id="tiles"></div>

<div class="card">
  <h2>How is the network wired?</h2>
  <p class="note">Four token streams go through the same <span id="d-L"></span> blocks, each with its own weights, and share one masked attention per block. The data (blue) and the frame registers (brown, one per source slot, by falling SNR) see only the window and its frequency, so they are computed once per observation. The sources (orange) and the attention sinks (green) also read the data and the registers, block by block, and are computed for every draw. The registers' final state becomes the frame (μ, log σ): the centre and half-width of each coordinate's 10–90% interval. The sources never see it; it only sets the scale of the flow's target. Shapes are for the selected config.</p>
  <div class="scroll"><div class="wide" id="p-dia"></div></div>
</div>

<div class="card">
  <h2>What shape is each tensor?</h2>
  <p class="note">Every stage of one example's forward (batching is the caller's <code>vmap</code>). Training runs the blocks in bfloat16; FLOPs on this page are counted in float32.</p>
  <div class="scroll" id="p-shapes"></div>
</div>

<div class="card">
  <h2>Where do the parameters live?</h2>
  <p class="note">Share of the parameters by group, per size (bar length is the share, the label the total). One network serves every subband, with as many slots as the subband with the most sources needs, so the parameters don't depend on the subband. Backbone parameters are split by the stream they act on; <code>qk_gain</code> counts with the sources, and <code>frame_slot</code> and the frame head with the registers.</p>
  <div class="legend" id="lg-par"></div>
  <div id="p-par"></div><div class="tip"></div>
</div>

<div class="card">
  <h2>What is one block made of?</h2>
  <p class="note">Parameters and float32 FLOPs of one block, by stream and part, at one draw. FLOPs are XLA's count of each part lowered alone. The attention core (rotary turns, scores, softmax, weighted sums) of the data and registers is counted the same way; the sources' and sinks' is what the whole block holds beside all other parts, residual adds included. Every block is the same.</p>
  <div class="scroll" id="p-block"></div>
</div>

<div class="card">
  <h2>What does the module tree hold?</h2>
  <p class="note">Every parameter leaf of the selected config, as <code>eqx</code> holds it. The blocks are stacked: their leaves carry a leading axis of <code>num_blocks</code>. <span class="mu">M</span>: Muon takes it; the rest is AdamW.</p>
  <div class="tree" id="p-tree"></div>
</div>

<div class="card">
  <h2>How does the compute of a forward scale?</h2>
  <p class="note">Matmul FLOPs of one forward, from the jaxpr walk at 1 and at 2 draws of the same observation: what the second draw adds is the cost per draw, the rest the cost per observation. The log axis spans all 25 configs. Hover for XLA's count.</p>
  <div class="legend" id="lg-scale"></div>
  <div id="p-scale"></div><div class="tip"></div>
</div>

<div class="card">
  <h2>What does sampling and training cost?</h2>
  <p class="note">Matmul FLOPs from the jaxpr walk of the training objective and its gradient, for one observation and its draws, and of <code>sample_posterior</code> for one observation. The sampler takes Heun steps of 2 network calls after one call for the frame. Every call computes the data and registers again, once for the whole chunk of draws that share it; the draws also share <code>t</code>, so their modulation is computed once per call.</p>
  <div class="scroll" id="p-cost"></div>
</div>

<div class="card means">
  <h2>What this means</h2>
  __MEANS__
</div>
</main>
<script>
window.onerror = (msg, src, line) => { const e = document.getElementById("err"); e.style.display = "block"; e.textContent = `Script error: ${msg} (line ${line})`; };
const D = __DATA__;
const SIZES = ["XS", "S", "B", "L", "XL"];
const GROUPS = D.groups;
const COLORS = ["var(--c1)", "var(--c5)", "var(--c4)", "var(--c7)", "var(--c2)", "var(--c3)", "var(--c8)", "var(--c6)"];
const S = {band: "band3", size: "B"};
const marks = {};
const cfg = () => `${S.band}-${S.size}`;
const R = () => D.records[cfg()];
const esc = s => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
const fmtN = v => v >= 1e9 ? (v / 1e9).toFixed(v >= 1e10 ? 1 : 2) + "G" : v >= 1e6 ? (v / 1e6).toFixed(v >= 1e7 ? 1 : 2) + "M" : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + "k" : String(Math.round(v));
const fmtF = v => v >= 1e12 ? (v / 1e12).toFixed(2) + " TFLOP" : v >= 1e9 ? (v / 1e9).toFixed(v >= 1e10 ? 1 : 2) + " GFLOP" : v >= 1e6 ? (v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + " MFLOP" : (v / 1e3).toFixed(0) + " kFLOP";
const pct = v => (100 * v).toFixed(v >= 0.1 ? 0 : 1) + "%";
const shp = a => "[" + a.join(", ") + "]";
const stage = name => R().stages.find(s => s.name === name);

function seg(id, items, key) {
  const host = document.getElementById(id);
  host.innerHTML = items.map(([v, text]) => `<button type="button" data-v="${v}">${text}</button>`).join("");
  marks[key] = () => host.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === S[key])));
  host.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { S[key] = b.dataset.v; schedule(); }));
}
seg("band", [1, 2, 3, 4, 5].map(b => [`band${b}`, String(b)]), "band");
seg("size", SIZES.map(s => [s, s]), "size");
function pick(c) { const [b, s] = c.split("-"); S.band = b; S.size = s; schedule(); }
document.addEventListener("click", e => { const t = e.target.closest("[data-cfg]"); if (t) pick(t.dataset.cfg); });

function tip(card, html, ev) {
  const t = card.querySelector(".tip");
  if (!html) { t.style.display = "none"; return; }
  t.innerHTML = html; t.style.display = "block";
  const box = card.getBoundingClientRect();
  let x = ev.clientX - box.left + 12, y = ev.clientY - box.top + 12;
  x = Math.min(x, box.width - t.offsetWidth - 8);
  t.style.left = x + "px"; t.style.top = y + "px";
}

function tiles() {
  const r = R(), p = r.params, f = r.flops;
  const items = [
    ["Parameters", fmtN(p.total), `${pct(p.optim.Muon / p.total)} on Muon`],
    ["Tokens", `${r.data_tokens} + ${r.sources} + ${r.sinks}`, `data (${r.window_bins} bins / ${r.patch}) + sources + sinks; ${r.sources} registers`],
    ["Width × blocks", `${r.hidden_dim} × ${r.num_blocks}`, `${r.num_heads} heads of ${r.head_dim}`],
    ["Per observation", fmtF(f.observation), "data and registers, one forward"],
    ["Per draw", fmtF(f.draw), "sources and sinks, one forward"],
    ["Training", fmtF(f.train_grad), `gradient on one observation, ${r.draws} draws`],
  ];
  document.getElementById("tiles").innerHTML = items.map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
}

function diagram() {
  const r = R(), st = n => shp(stage(n).shape);
  const L = r.num_blocks;
  document.getElementById("d-L").textContent = L;
  const box = (x, y, w, h, title, sub, cls = "") => `<rect class="box ${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="7"/>` +
    `<text class="t" x="${x + 10}" y="${y + 18}">${title}</text>` + (sub ? `<text class="s" x="${x + 10}" y="${y + 34}">${esc(sub)}</text>` : "");
  const arr = (x1, y1, x2, y2, cls = "") => `<path class="arrow ${cls}" d="M${x1},${y1} L${x2},${y2}" marker-end="url(#ah)"/>`;
  const svg = `<svg class="dia" viewBox="0 0 960 590" role="img" aria-label="LisaFlow architecture diagram">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker></defs>
<text class="t" x="20" y="20">once per observation</text>
<text class="t" x="500" y="20">once per draw</text>
${box(20, 36, 240, 44, "window y", st("y") + " A, E, T; re, im")}
${arr(140, 80, 140, 100, "data")}
${box(20, 100, 240, 44, "STFT tokens", st("stft") + " asinh|z|, phase")}
${arr(140, 144, 140, 164, "data")}
${box(20, 164, 240, 58, "y_embed + band_mlp(token f)", "→ data " + st("tokens_y"))}
<text class="s" x="30" y="214">lowest and highest f of the token</text>
${box(280, 36, 180, 58, "band_mlp(window f)", st("band") + " → c_f [" + r.hidden_dim + "]")}
${arr(370, 94, 370, 164, "cond")}
${box(280, 164, 180, 58, "registers", st("registers"))}
<text class="s" x="290" y="214">c_f + slot</text>
${arr(140, 222, 140, 262, "data")}
${arr(370, 222, 370, 262, "reg")}
${box(500, 36, 230, 58, "noisy point xt", st("xt") + ", guess x of x1")}
<text class="s" x="510" y="86">+ harmonics of the phases</text>
${arr(615, 94, 615, 164, "src")}
${box(500, 164, 230, 58, "x_embed + f0_mlp + slot", st("features_x") + " → " + st("tokens_x"))}
<text class="s" x="510" y="214">f0 features ${st("f0_x")}</text>
${box(750, 36, 190, 58, "c_mlp(t, log(1−t))", st("time") + " → [" + r.hidden_dim + "]")}
<text class="s" x="760" y="86">c = c_mlp + c_f</text>
${arr(845, 94, 845, 164, "cond")}
${box(750, 164, 190, 58, "sinks", st("sinks"))}
<text class="s" x="760" y="214">c + sink_slot</text>
${arr(615, 222, 615, 262, "src")}
${arr(845, 222, 845, 262, "sink")}
<rect class="box" x="20" y="262" width="920" height="170" rx="7"/>
<text class="t" x="30" y="282">${L} blocks, own weights per stream</text>
<rect class="box data" x="36" y="296" width="424" height="122" rx="7"/>
<text class="t" x="48" y="316">data and registers</text>
<text x="48" y="336">adaLN(c_f) → q, k, v (normalised q, k; gain on q)</text>
<text x="48" y="354">one softmax over ${stage("keys_y").shape[0]} keys: ${r.data_tokens} data + ${r.sources} registers</text>
<text x="48" y="372">RoPE at the tokens' centre f; registers don't turn</text>
<text x="48" y="390">adaLN(c_f) → SwiGLU MLP (2×)</text>
<rect class="box src" x="500" y="296" width="424" height="122" rx="7"/>
<text class="t" x="512" y="316">sources and sinks</text>
<text x="512" y="336">adaLN(c) → q, k, v</text>
<text x="512" y="354">one softmax over ${stage("keys_x").shape[0]} keys: ${r.sources} sources + ${r.sinks} sinks,</text>
<text x="512" y="372">${r.data_tokens} data + ${r.sources} registers of the same block</text>
<text x="512" y="390">RoPE at the guess's f0; sinks don't turn</text>
<text x="512" y="408">adaLN(c) → SwiGLU MLP (2×)</text>
${arr(460, 357, 498, 357, "data")}
${arr(370, 432, 370, 462, "reg")}
${arr(615, 432, 615, 462, "src")}
${box(20, 462, 440, 44, "frame_modulation(c_f) → frame_unembed", "registers " + st("registers") + " → delta " + st("delta"))}
${arr(240, 506, 240, 530, "reg")}
${box(20, 530, 440, 44, "frame (μ, log σ)", st("frame") + "  scales the target, never read by the sources")}
${box(500, 462, 230, 44, "x_modulation(c) → x_unembed", "SwiGLU head, zero at init")}
${arr(615, 506, 615, 530, "src")}
${box(500, 530, 230, 44, "mean m of the target", st("m"))}
</svg>`;
  document.getElementById("p-dia").innerHTML = svg;
}

function shapes() {
  const r = R();
  const rows = r.stages.map(s => `<tr><td><code>${s.name}</code></td><td><code>${shp(s.shape)}</code></td><td>${s.dtype}</td><td class="l">${esc(s.what)}</td></tr>`).join("");
  document.getElementById("p-shapes").innerHTML = `<table class="t"><tr><th>stage</th><th>shape</th><th>dtype</th><th class="l">what</th></tr>${rows}</table>`;
}

function paramChart() {
  const host = document.getElementById("p-par"), card = host.closest(".card");
  document.getElementById("lg-par").innerHTML = GROUPS.map(([g, name], i) => `<span><i style="background:${COLORS[i]}"></i>${name}</span>`).join("");
  const W = Math.max(host.clientWidth, 320), left = 76, right = 64, rowH = 26, top = 4;
  const configs = D.configs.filter(c => D.records[c] && c.startsWith(S.band + "-"));
  const w = W - left - right;
  let s = `<svg viewBox="0 0 ${W} ${top + rowH * configs.length + 22}">`;
  configs.forEach((c, j) => {
    const p = D.records[c].params, y = top + j * rowH;
    let x = left;
    s += `<g data-cfg="${c}"><rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>`;
    s += `<text x="${left - 8}" y="${y + 17}" text-anchor="end" class="${c === cfg() ? "ink" : "lbl"}" style="${c === cfg() ? "font-weight:600" : ""}">${c}</text>`;
    GROUPS.forEach(([g], i) => {
      const share = p.groups[g] / p.total, len = share * w;
      if (len > 0.5) s += `<rect x="${x + 1}" y="${y + 4}" width="${Math.max(len - 2, 0.5)}" height="${rowH - 8}" rx="2" fill="${COLORS[i]}" data-g="${i}"/>`;
      x += len;
    });
    s += `<text x="${W - right + 6}" y="${y + 17}" class="lbl">${fmtN(p.total)}</text></g>`;
  });
  [0, 0.25, 0.5, 0.75, 1].forEach(v => { s += `<text x="${left + v * w}" y="${top + rowH * configs.length + 14}" text-anchor="middle">${pct(v)}</text>`; });
  host.innerHTML = s + "</svg>";
  host.querySelectorAll("[data-cfg]").forEach(g => {
    g.addEventListener("mousemove", ev => {
      const c = g.dataset.cfg, p = D.records[c].params;
      tip(card, `<b>${c}</b> · ${fmtN(p.total)}<br>` + GROUPS.map(([k, name]) => `${name}: ${fmtN(p.groups[k])} (${pct(p.groups[k] / p.total)})`).join("<br>"), ev);
    });
    g.addEventListener("mouseleave", () => tip(card, null));
  });
}

function blockTable() {
  const r = R(), pb = r.params.per_block, fb = r.flops.block;
  const KINDS = [["modulation", "adaLN modulation", "modulation"], ["qkv", "q, k, v projections", "attention"], ["core", "", null], ["out", "out projection", null], ["mlp", "SwiGLU MLP", "mlp"]];
  const CORE = {data: "attention core (data and registers, one softmax)", sources: "attention core (sources and sinks, one softmax) + residuals"};
  let rows = "", params = 0, flops = 0;
  for (const s of ["data", "registers", "sources", "sinks"]) {
    for (const [k, kname, pk] of KINDS) {
      if (k === "core" && !CORE[s]) continue;
      const weights = pk === null ? null : (pb[s][pk] || 0) + (s === "sources" && k === "qkv" ? pb[s]["qk gain"] : 0);
      params += weights || 0; flops += fb[s][k];
      rows += `<tr><td>${s}</td><td class="l">${CORE[s] && k === "core" ? CORE[s] : kname}</td><td>${k === "core" ? "—" : weights === null ? "<small>in q, k, v</small>" : fmtN(weights)}</td><td>${fmtF(fb[s][k])}</td></tr>`;
    }
  }
  rows += `<tr><td><b>block</b></td><td></td><td><b>${fmtN(params)}</b></td><td><b>${fmtF(flops)}</b></td></tr>`;
  const e = r.flops.embed, f = r.flops;
  const NAMES = {stft: "STFT tokens", y_embed: "y_embed", band_mlp: "band_mlp (tokens and window)", frame_modulation: "frame_modulation", frame_unembed: "frame_unembed", c_mlp: "c_mlp", x_embed: "x_embed", f0_mlp: "f0_mlp", x_modulation: "x_modulation", x_unembed: "x_unembed"};
  const outside = Object.entries(NAMES).map(([k, n], i) => `<tr><td class="l">${n}</td><td>${i < 5 ? "observation" : "draw"}</td><td>${fmtF(e[k])}</td></tr>`).join("");
  document.getElementById("p-block").innerHTML =
    `<table class="t"><tr><th>stream</th><th class="l">part</th><th>params / block</th><th>FLOPs</th></tr>${rows}</table>` +
    `<p class="note" style="margin-top:14px">Outside the blocks (XLA FLOPs):</p>` +
    `<table class="t"><tr><th class="l">part</th><th>once per</th><th>FLOPs</th></tr>${outside}</table>` +
    `<p class="note" style="margin-top:12px">Summed over ${r.num_blocks} blocks: ${fmtF(f.parts.observation)} per observation and ${fmtF(f.parts.draw)} per draw. The matmul walk, which leaves out elementwise work, gives ${fmtF(f.observation)} and ${fmtF(f.draw)}. One block: XLA / matmul = ${f.block_check.toFixed(3)}.</p>` +
    `<p class="note">Nothing reads the data and the sinks after the last block, so what it does to them has no gradient: ${fmtN(r.params.unread)} parameters (${pct(r.params.unread / r.params.total)} of the network).</p>`;
}

function treeView() {
  const r = R();
  const count = n => Array.isArray(n) ? n[1] : Object.values(n).reduce((a, b) => a + count(b), 0);
  const total = r.params.total;
  const node = (name, n, depth) => {
    if (Array.isArray(n)) return `<div class="row leaf"><span>${name} <span class="sh">${shp(n[0])}</span> ${n[2] ? '<span class="mu">M</span>' : ""}</span><span class="n">${fmtN(n[1])}</span></div>`;
    const c = count(n);
    const kids = Object.entries(n).sort((a, b) => count(b[1]) - count(a[1])).map(([k, v]) => node(k, v, depth + 1)).join("");
    return `<details${depth < 1 ? " open" : ""}><summary><span class="row" style="display:inline-flex;width:calc(100% - 20px)"><span>${name}</span><span class="n">${fmtN(c)} <small>${pct(c / total)}</small></span></span></summary>${kids}</details>`;
  };
  document.getElementById("p-tree").innerHTML = node(`LisaFlow (${cfg()})`, r.params.tree, 0);
}

function scaleChart() {
  const host = document.getElementById("p-scale"), card = host.closest(".card");
  const series = [["observation", "per observation", "var(--c1)"], ["draw", "per draw", "var(--c2)"]];
  document.getElementById("lg-scale").innerHTML = series.map(([, n, c]) => `<span><i style="background:${c};border-radius:50%"></i>${n}</span>`).join("");
  const configs = D.configs.filter(c => D.records[c]);
  const vals = configs.flatMap(c => series.map(([k]) => D.records[c].flops[k]));
  const lo = Math.floor(Math.log10(Math.min(...vals))), hi = Math.ceil(Math.log10(Math.max(...vals)));
  const W = Math.max(host.clientWidth, 320), left = 76, right = 16, rowH = 26, top = 4;
  const w = W - left - right, X = v => left + (Math.log10(v) - lo) / (hi - lo) * w;
  let s = `<svg viewBox="0 0 ${W} ${top + rowH * configs.length + 22}">`;
  for (let k = lo; k <= hi; k++) {
    s += `<line x1="${X(10 ** k)}" x2="${X(10 ** k)}" y1="${top}" y2="${top + rowH * configs.length}" stroke="var(--grid)"/>`;
    s += `<text x="${X(10 ** k)}" y="${top + rowH * configs.length + 14}" text-anchor="middle">${fmtF(10 ** k).replace(" ", "")}</text>`;
  }
  configs.forEach((c, j) => {
    const m = D.records[c].flops, y = top + j * rowH + rowH / 2;
    s += `<g data-cfg="${c}"><rect x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent"/>`;
    s += `<text x="${left - 8}" y="${y + 4}" text-anchor="end" class="${c === cfg() ? "ink" : "lbl"}" style="${c === cfg() ? "font-weight:600" : ""}">${c}</text>`;
    s += `<line x1="${X(m.draw)}" x2="${X(m.observation)}" y1="${y}" y2="${y}" stroke="var(--axis)" stroke-width="2"/>`;
    series.forEach(([k, , col]) => { s += `<circle cx="${X(m[k])}" cy="${y}" r="5" fill="${col}" stroke="var(--surface)" stroke-width="2"/>`; });
    s += `</g>`;
  });
  host.innerHTML = s + "</svg>";
  host.querySelectorAll("[data-cfg]").forEach(g => {
    g.addEventListener("mousemove", ev => {
      const c = g.dataset.cfg, f = D.records[c].flops;
      tip(card, `<b>${c}</b><br>per observation ${fmtF(f.observation)} matmul · ${fmtF(f.parts.observation)} XLA parts<br>per draw ${fmtF(f.draw)} matmul · ${fmtF(f.parts.draw)} XLA parts<br>one observation = ${(f.observation / f.draw).toFixed(1)} draws`, ev);
    });
    g.addEventListener("mouseleave", () => tip(card, null));
  });
}

function costTable() {
  const configs = D.configs.filter(c => D.records[c]);
  const r = R();
  const head = `<tr><th>config</th><th>observation</th><th>draw</th><th>observation ÷ draw</th><th>train forward</th><th>of it data</th><th>train gradient</th><th>÷ forward</th><th>${r.posterior_draws} posterior draws</th><th>of it shared</th></tr>`;
  const rows = configs.map(c => {
    const f = D.records[c].flops, s = f.sampler;
    return `<tr data-cfg="${c}" class="${c === cfg() ? "sel" : ""}"><td>${c}</td><td>${fmtF(f.observation)}</td><td>${fmtF(f.draw)}</td><td>${(f.observation / f.draw).toFixed(1)}</td><td>${fmtF(f.train_forward)}</td><td>${pct(f.observation / f.train_forward)}</td><td>${fmtF(f.train_grad)}</td><td>${(f.train_grad / f.train_forward).toFixed(1)}</td><td>${fmtF(s.total)}</td><td>${pct(s.shared_share)}</td></tr>`;
  }).join("");
  document.getElementById("p-cost").innerHTML = `<table class="t">${head}${rows}</table><p class="note" style="margin-top:10px">${r.flops.sampler.calls} network calls (${r.ode_steps} ODE steps), ${r.chunk} draws at a time; training takes ${r.draws} draws per observation. The gradient includes recomputing every block's forward pass in the backward pass.</p>`;
}

function render() {
  for (const k of Object.keys(marks)) marks[k]();
  if (!R()) { document.getElementById("tiles").innerHTML = `<div class="tile"><div class="k">${cfg()}</div><div class="v">Not measured</div></div>`; return; }
  history.replaceState(null, "", "#" + new URLSearchParams({cfg: cfg()}).toString());
  tiles(); diagram(); shapes(); paramChart(); blockTable(); treeView(); scaleChart(); costTable();
}
let pending = false;
function schedule() { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; render(); }); }
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  const [b, s] = (h.get("cfg") || "").split("-");
  if (D.records[`${b}-${s}`]) { S.band = b; S.size = s; }
}
addEventListener("resize", schedule);
addEventListener("hashchange", () => { readHash(); schedule(); });
readHash();
render();
</script>
</body>
</html>
"""

def means(data: dict) -> str:
    """The closing card's bullets, with numbers from the records."""
    rec = data["records"]
    at_b = [rec[f"band{band}-B"] for band in BANDS]
    low, top = at_b[0], at_b[-1]
    busiest = max(at_b, key=lambda r: r["sources"])
    g, tot = busiest["params"]["groups"], busiest["params"]["total"]
    span = lambda of, form: " / ".join(form(of(r["flops"])) for r in at_b)
    embed_share = lambda r, *names: sum(r["flops"]["embed"][n] for n in names) / r["flops"]["observation"]
    data_block = top["flops"]["block"]["data"]
    weights = busiest["params"]["per_block"]["data"]
    block_gap = max(abs(1 - r["flops"]["block_check"]) for r in rec.values())
    total = lambda part: sum(part.values())
    items = [
        f"<b>The window sets the cost of an observation, the source count that of a draw.</b> At B, from subband 1 to 5, the data and registers cost {span(lambda f: f['observation'] / 1e9, '{:.2f}'.format)} GFLOP per observation "
        f"and the sources and sinks {span(lambda f: f['draw'] / 1e9, '{:.2f}'.format)} GFLOP per draw. "
        f"With {top['draws']} draws per observation, the data are {span(lambda f: f['observation'] / f['train_forward'], '{:.0%}'.format)} of the training forward.",
        f"<b>The sampler has no cache.</b> Each of its {top['flops']['sampler']['calls']} network calls computes the data again, once for the {top['chunk']} draws that share it: "
        f"{span(lambda f: f['sampler']['shared_share'], '{:.1%}'.format)} of the cost of {top['posterior_draws']:,} posterior draws, together with what else the draws share.",
        f"<b>The data embedding is one linear map.</b> <code>y_embed</code> maps the {top['stages'][1]['shape'][1]:,} STFT numbers of a token to D: "
        f"{embed_share(low, 'y_embed'):.2%} of an observation's cost in subband 1 and {embed_share(top, 'y_embed'):.2%} in subband 5.",
        f"<b>The registers cost what their number does.</b> One per source, they are {busiest['sources']} tokens beside {busiest['data_tokens']} data tokens in {busiest['config'].split('-')[0].replace('band', 'subband ')} "
        f"and {top['sources']} beside {top['data_tokens']} in subband 5. The frame head (<code>frame_modulation</code>, <code>frame_unembed</code>) is at most "
        f"{max(embed_share(r, 'frame_modulation', 'frame_unembed') for r in at_b):.2%} of an observation's cost.",
        f"<b>Parameters split four ways, compute does not.</b> At B the data, register, source and sink streams hold "
        f"{g['data'] / tot:.0%}, {g['registers'] / tot:.0%}, {g['sources'] / tot:.0%} and {g['sinks'] / tot:.0%} of the parameters, "
        f"so the {top['sinks']} sink tokens carry as many weights as the data tokens. "
        f"Modulation is {weights['modulation'] / total(weights):.1%} of every block's weights "
        f"but {data_block['modulation'] / total(data_block):.1%} of the FLOPs of the data stream in subband 5.",
        f"<b>Matmuls are the compute.</b> XLA's count of a lone block is within {block_gap:.1%} of the matmul walk in every config. The attention core (rotary turns, scores, softmax, weighted sums) "
        f"is {data_block['core'] / total(data_block):.0%} of subband 5's data stream; the SwiGLU MLP ({data_block['mlp'] / total(data_block):.0%}) and the projections dominate.",
    ]
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def main() -> None:
    rows = {r["config"]: r for r in jsonl(REPORT / "data/anatomy.jsonl")}
    data = dict(
        configs=CONFIGS,
        groups=GROUPS,
        records={c: record(rows[c]) for c in CONFIGS if c in rows},
    )
    report(data)
    page = PAGE.replace("__MEANS__", means(data)).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = REPORT / "network-anatomy.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
