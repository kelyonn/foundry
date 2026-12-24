# Benchmarks

**Read this before producing a single number.** Methodology decided after the fact is
how you end up with a results table you can't defend.

## Rules

1. **Every number in the README comes from `scripts/bench.sh`.** No numbers typed from
   memory, no numbers from a single run, no numbers from a different machine.
2. **Report median and p95 over n ≥ 10 runs.** A mean over three runs is noise.
3. **Warm up.** Discard the first 3 runs. Page cache and CPU frequency scaling make
   cold runs meaningless.
4. **State the machine.** Model, chip, core count, RAM, OS version. Every time.
5. **Prefill and decode are separate numbers.** They are bound by different resources
   (compute vs. memory bandwidth). A single "tok/s" hides this and an interviewer will
   ask.
6. **The baseline must be fair.** Same model, same quantization, same context length,
   same machine, same thread count. If you can't make it fair, say what's unfair.

## Environment template

Record with every result set:

```
Machine:     <model, chip, cores, RAM>
OS:          <version>
Rust:        <rustc --version>, --release, target-cpu=native
Model:       Qwen2.5-0.5B-Instruct
Precision:   <f32 | int8>
Threads:     <n>
Context:     <prompt tokens> → <generated tokens>
Baseline:    llama.cpp <commit>, <quant>, <threads>
Date:        <date>
```

## What gets measured

### Correctness (week 1, gate for everything else)

| Metric | Target |
|---|---|
| Max abs error vs. HF logits | `< 1e-4` |
| Max abs error, per layer | `< 1e-4`, no step changes |
| Tokenizer ID parity | exact |

Correctness is not a benchmark, it's a gate. If it fails, no other number on this page
means anything.

### Throughput (week 2)

| Metric | Foundry f32 | Foundry int8 | llama.cpp |
|---|---|---|---|
| Prefill (tok/s), 512-token prompt | — | — | — |
| Decode (tok/s), 128 tokens | — | — | — |
| Time to first token (ms) | — | — | — |

### Memory (week 2)

| Metric | f32 | int8 |
|---|---|---|
| Weights on disk | — | — |
| Peak RSS, 512 ctx | — | — |
| Peak RSS, 4096 ctx | — | — |
| KV cache @ 4096 | — | — |

Report the KV cache separately from the weights. At long context it exceeds the int8
weights, which is the whole reason grouped-query attention exists — and it's a good
number to have at your fingertips.

### Quantization quality (week 2, cuttable)

| Metric | f32 | int8 |
|---|---|---|
| Perplexity, wikitext-2 subset | — | — |

If cut for time, say "I measured the memory saving but not the quality cost" rather
than implying the cost is zero.

### Constrained decoding (week 3–4)

| Metric | Constrained | Prompted only |
|---|---|---|
| Valid JSON rate (n=500) | — (must be 100%) | — |
| Schema-valid rate | — | — |
| Decode throughput (tok/s) | — | — |
| Index build, first visit (ms) | — | n/a |
| Index build, cached (ms) | — | n/a |
| States visited / total | — | n/a |

**The prompted-only column is not optional.** Without it, "100% valid JSON" is an
unfalsifiable claim.

## Honesty rules

These exist because the temptation to shade numbers is real and getting caught is fatal.

- **If llama.cpp is faster, report by how much.** It almost certainly will be — it has
  years of hand-tuned kernels and you have four weeks. "Within 3× of llama.cpp with a
  hand-written scalar matmul" is a genuinely good result and an honest one. A fudged
  win is a career-limiting move.
- **Never compare your int8 against their f32**, or your 8 threads against their 1.
- **Report negative results.** If SIMD gave 1.2× where you expected 4×, that's a real
  finding about memory-bandwidth limits and it's more interesting than the win.
- **If a number is from one run, label it.** Better: don't publish it.

## `scripts/bench.sh`

Written in week 4. Must:

- print the environment block above, gathered automatically
- run each configuration n ≥ 13 times, discard the first 3
- emit median and p95
- write a markdown table straight into `docs/BENCHMARKS.md`, so the published numbers
  are literally generated, never typed

## Results

One clean-tree run of `scripts/bench.sh` on 2026-12-25 (git `ba8c834`), Apple M5, 10 cores,
16 GB, Darwin 27.2.0, rustc 1.97.1 `--release`, 10 threads, 512-token prompt → 128 generated,
10 timed runs after 3 warm-ups. Nothing else heavy was running. Raw output is not committed;
rerun the script to regenerate it. The README table is the same data. Differences under ~10%
are not claims.

That run's correctness gate printed nothing: the script never built `parity` and hid the
error. Both are fixed, and `parity` passed when run separately on the same code (f32 logits
1.235e-6 relative, int8 mean KL 5.857e-3, argmax agrees).

### Throughput (medians)

| Metric | Foundry f32 | Foundry int8 | llama.cpp F16 | llama.cpp Q8_0 |
|---|---|---|---|---|
| Prefill (tok/s), 512-token prompt | 329.5 (p95 306.5) | 330.3 (p95 322.9) | 378 ± 12 | 837 ± 22 |
| Decode (tok/s), 128 tokens | 22.5 (p95 22.4) | 48.9 (p95 48.5) | 30.8 ± 1.0 | 94.5 ± 2.9 |
| Time to first token (ms) | 1,566 | 1,550 | — | — |

With `FOUNDRY_ACTQ=1` (D31, off by default; a separate `bench` run, same settings and day), int8 prefill is 484.5 (p95 481.6), decode 48.8
and time to first token 1,058 ms.

llama.cpp: Homebrew build (backend string `BLAS,MTL`), official Qwen2.5-0.5B-Instruct
GGUFs, `-ngl 0 -t 10 -r 10`, mean ± sd as `llama-bench` reports. **Not like-for-like:**
Accelerate BLAS handles its prompt processing; Q8_0 is per-32-block scales vs our
per-row; F16 vs our f32 weights (half the bytes). Foundry is ~1.1× behind (f32/F16) and
~2.5× behind (int8/Q8_0) on prefill, ~1.4× and ~1.9× behind on decode.

### Kernel A/B (same binary, `FOUNDRY_SCALAR=1`)

| | scalar | NEON |
|---|---|---|
| f32 prefill / decode | 45.5 / 19.5 | 329.5 / 22.5 |
| int8 prefill / decode | 56.1 / 23.4 | 330.3 / 48.9 |

The scalar runs were made the same day, straight after a build, and f32 scalar prefill varied
(p95 35.4), so read its 7× as approximate.

Negative result worth keeping: f32 decode barely improved (1.15×). It streams ~2 GB of
weights per token and is bound by that, not by the dot product. int8 decode improved 2.1×
because it moves a quarter of the bytes. Prefill improved most, because the 4×4 microkernels (D29, D30)
only run there. The threaded attention and last-row logits (D26, D27) are in both columns.

### Memory

| Metric | f32 | int8 |
|---|---|---|
| Weights resident | 1,884.6 MB | 473.1 MB (3.98×) |
| Peak RSS (512 prompt + 128 gen) | 2,969 MB | 2,070 MB |
| KV cache @ 4096 (arithmetic) | 96.0 MB | 96.0 MB |

Peak RSS includes the mmapped 988 MB checkpoint and, for int8, the transient f32 tensors
created while quantizing.

### Quantization quality

wikitext-2 test split, 59,941 scored tokens in non-overlapping 1,024-token windows (D28):
f32 perplexity 16.5826, int8 16.5753, **−0.04%** (int8 with `FOUNDRY_ACTQ=1`: 16.6045, +0.13%). Reproduce with
`python scripts/fetch_wikitext2.py --full` then
`./target/release/perplexity --text tests/fixtures/wikitext2_test_full.txt --tokens 60000 --window 1024`.

The committed 767-token slice, one window: f32 9.2710, int8 9.2798, +0.10%
(`cargo run --release -p cli --bin perplexity`). Below roughly 768 tokens the sign is noise.

### Constrained decoding (`json_compare`, 100 generations per mode, temperature 0.7)

| Metric | Constrained | Prompted only |
|---|---|---|
| Parses as JSON (strict), f32 | 100 / 100 | 55 / 100 |
| Parses after stripping a ``` fence | 100 / 100 | 98 / 100 |
| Conforms to schema (strict) | 100 / 100 | 37 / 100 |
| Conforms after stripping a fence | 100 / 100 | 76 / 100 |
| DFA mask + advance (ms/token, median) | 0.19 | 0 (padding mask only) |
| Decode tok/s (median per generation) | 26.3 | 23.7 |
| Vocab-index mask builds / cache hits | 153 / 1,626 | n/a |

int8 run: strict parse 100 vs 53, strict conformance 100 vs 38. The tok/s gap is a
length confound (constrained outputs are shorter), not a speedup. The grammar crate's own
sampler-free test (500 generations over rotating schemas) is separate and also 500 / 500.

**Not measured:** Metal/GPU; longer prompts; multiple machines; the grammar index cold-build
time per state (only the aggregate hit/build counts are reported).
