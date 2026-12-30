# Network anatomy: what LisaFlow is made of and what a forward costs (2026-12-30)

## Takeaways

One network serves all five subbands, so its parameters don't depend on the subband; its cost does.

At B, by subband:

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| data tokens + sources | 2 + 4 | 4 + 32 | 8 + 64 | 16 + 32 | 32 + 4 |
| GFLOP per observation (data, registers) | 0.31 | 1.59 | 3.17 | 2.12 | 1.61 |
| GFLOP per draw (sources, sinks) | 0.40 | 1.66 | 3.17 | 1.67 | 0.40 |
| data's share of the training forward (16 draws) | 4.6% | 5.6% | 5.9% | 7.4% | 20.1% |
| TFLOP for 1024 posterior draws | 22.7 | 106 | 205 | 106 | 23.2 |

- **The sources set most of the cost.** Subband 3, with 64 of them, is the most expensive. A register per source
  makes their number count in the observation's cost too; only in subband 5 do the data tokens dominate it.
- **The sampler has no cache, and doesn't need one.** Each of its 65 network calls computes the data again, once for
  the 256 draws of a chunk. All that the draws share is 0.4–0.5% of the cost of 1024 draws, 1.8% in subband 5.
- **Parameters split four ways.** At B the data, register, source and sink streams hold 24%, 25%, 24% and 24% of
  137.7M (the registers' share includes the frame head), so 4 sink tokens carry as many weights as the data tokens.
- **Modulation is 37.5% of every block's weights** but 1.9% of the FLOPs of B's data stream in subband 5. There the
  SwiGLU MLP is 58% and the attention core 2%.
- **The frame head and the data embedding are nearly free:** at most 0.6% and 0.3% of an observation's cost at B.
- **4.6% of B's parameters have no gradient** (8.8% at XS): what the last block does to the data and the sinks,
  which nothing reads afterwards.

| size | parameters | on Muon |
|---|---|---|
| XS | 17,789,720 | 96.5% |
| S | 58,682,540 | 98.0% |
| B | 137,684,552 | 98.6% |
| L | 460,347,800 | 99.2% |
| XL | 1,086,442,760 | 99.4% |

## What the page shows

[network-anatomy.html](network-anatomy.html). The bar picks a subband and a size (URL hash `#cfg=band3-B`);
clicking a row of a chart or of the cost table selects it too. One question per card:

1. **How is the network wired?** A diagram with the selected config's shapes.
2. **What shape is each tensor?** The stages of one example's forward.
3. **Where do the parameters live?** Share by group, for every size.
4. **What is one block made of?** Parameters and FLOPs per stream and part, and the parts outside the blocks.
5. **What does the module tree hold?** Every leaf with its shape, and whether Muon takes it.
6. **How does the compute of a forward scale?** Per observation and per draw, for all 25 configs.
7. **What does sampling and training cost?** The training forward, its gradient and 1024 posterior draws.
8. **What this means.**

## Method

[`anatomy.py`](scripts/anatomy.py) builds each `LisaFlow` abstractly, so it allocates no weights.
- **Shapes and parameters:** `jax.eval_shape` and the module's leaves; `optim.is_muon` says which optimiser takes one.
- **FLOPs of a part:** XLA's `cost_analysis` of that part lowered alone, in float32. The sources' and sinks' attention
  core is what the whole block holds beside all other parts.
- **FLOPs of a whole forward:** a walk of the jaxpr that sums 2·m·n·k over every matrix product, a scan's body times
  its length. Elementwise work is left out. One forward at 1 and at 2 draws of the same observation separates the
  two costs: what the second draw adds is the cost per draw, the rest the cost per observation.
- **Check:** XLA's count of a lone block is within 0.9% of the walk in every config.

## How to rebuild

The page needs only the standard library and runs on a login node; it also prints the numbers above:

    uv run --frozen python reports/architecture/network-anatomy/scripts/build_page.py

To measure again (CPU, about 2 min for all 25 configs), empty `data/anatomy.jsonl` first, because configs already in
it are skipped:

    sbatch $CANNA_SBATCH_CPU reports/architecture/network-anatomy/scripts/anatomy.sbatch [config ...]

## Data

`data/anatomy.jsonl`, one line per config: its dimensions, `stages` (name, shape, dtype), `leaves` (path, shape,
muon), `flops` (`embed`, `block`, `matmul`) and `commit`. Job 4212639, 2026-12-30, on commit
`d42d2a6`, possibly with the width and depth scaling fix already in the working tree; that fix adds no parameters and no matrix products.
