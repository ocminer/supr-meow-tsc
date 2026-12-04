# supr-meow-tsc v0.7.6

A performance release. Proofs, sampled tokens and logits are unchanged from
v0.7.5 (TensorCash v1.2.6b rules, proof v5 from mainnet height 38,700);
v0.7.6 only gets there faster. On an RTX 5090 it mines about 30 % more
windows per second.

## What changed

- **Sparse sampler state.** For every token of every sequence, the v4/v5
  sampler reset three full-vocabulary arrays (about 600 KB each), built a
  cumulative distribution that the v4+ Gumbel race never reads, and scanned all
  151,936 vocabulary entries to collect the top-k survivors it already held in
  a list. Those arrays differ from their reset values only at the previous
  token's survivors, so undoing just those entries reproduces the reset
  exactly. The CPU work per token drops about five-fold, and the GPU no longer
  waits for the CPU between decode steps (17.6 ms -> 3.6 ms per step at 480
  slots). `MEOW_SPARSE_CHECK=1` verifies the invariant on every token (debug
  only, slow).
- **The chain fusions now run.** The fused norm and SwiGLU chain kernels
  introduced in v0.7.2 never fired in practice: the graph allocator gives the
  chain output a buffer that partially overlaps one of its inputs (in the
  unfused graph their lifetimes do not overlap), and the fusion matchers
  refused any aliasing. The kernels now compute into a scratch buffer and copy
  the result when that happens. Only the last layer's two output casts remain
  unfused. The kernels and the rounding order are unchanged.
- Diagnostics, all off by default: `MEOW_FUSE_DEBUG=1` prints every bf16 cast
  pair that stays unfused and why; `MEOW_PROFILE=1` adds per-sampler-group
  tail timers to the existing profile lines.

## Speed

RTX 5090, default Q8/F16 profile, 480 slots, 12 sampler groups, live pool,
same card and job stream, builds alternating. Windows per second are
end-to-end (`[prof-e2e]`), including window starts and submits.

| Build | windows/s | decode step | GPU waits for CPU per step |
|---|---|---|---|
| v0.7.5 | 21.0 | ~76 ms | 17.6 ms |
| v0.7.6 | 27.4 | ~58 ms | 3.6 ms |

Other cards were not measured. The sampler part of the gain grows with slots
per CPU core, the fusion part with the number of model layers, so every card
should gain, by a different amount.

## Tested

- Logit fingerprint (`tests/bf16_fuse_exact.cpp`, 480 sequences, greedy,
  one hash per step over every full-vocabulary logit row): identical with
  `MEOW_BF16_FUSE=0` (the v0.7.1 kernels) and the default level, with the
  chain fusions confirmed active.
- `MEOW_SPARSE_CHECK=1` over ten batches of 480 windows: no invariant
  violation.
- RTX 5090, live pool, proof v5: 563 shares accepted, 0 rejected.

## Upgrading

Replace the files of v0.7.5 with this package. Flight sheets, wallets and
command lines do not change. The pool identifies the miner as
`supr-meow-tsc/0.7.6`. Use the standard Q8/F16 profile; the model downloads on
first start if it is not cached.
