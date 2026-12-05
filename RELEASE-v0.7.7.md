# supr-meow-tsc v0.7.7

A performance release, with a profile for large-memory and datacenter GPUs.
Proof format and rules are unchanged from v0.7.6 (TensorCash v1.2.6b, proof v5
from mainnet height 38,700).

## What changed

- **Lock-free SHA-256 in the sampler.** The sampler hashes several times for
  every token of every sequence. It did so through OpenSSL's `EVP` interface,
  which in OpenSSL 3 looks the algorithm up for every hash and takes a
  process-wide read lock to do it. With many sampler threads the lock's cache
  line bounces between cores: on a host with 240 cores, 62 % of all miner CPU
  time was spent taking and releasing that lock, and the GPU waited for it at
  every decode step. The sampler now calls the low-level SHA-256 functions,
  which compute the same digest without the lookup. The effect grows with the
  number of CPU cores of the host.
- **Profile for large-memory GPUs, selected automatically.** A card with 64 GB
  or more (RTX PRO 6000, A100/H100 80 GB, H200, B200 class) now mines 512
  slots instead of 480, and uses 24 sampler groups when the host has at least
  32 CPU cores per card. The selection is by memory class, not by product
  name; the miner prints `Platform: large-memory GPU ... -> datacenter profile`
  when it applies. `--slots` and `--groups` still override it.
- **Flash attention skips key/value rows that are not filled yet.** A mining
  sequence has 320 key/value rows, and a window fills them one token at a
  time, but every step read all 320 rows of every sequence. The attention
  kernel now receives a per-sequence row limit in units of its own batch of
  128 rows. The skipped rows are masked, so they contributed exactly zero:
  the attention output is bit-identical (see Tested). `MEOW_FATTN_FINE_KVMAX=0`
  turns the limit off.

- **The shared part of the prompts is computed once.** The windows of a batch
  have different prompts, but they start with the same tokens: of 37 to 42
  prompt tokens, the first 35 to 38 were identical in all sequences of every
  batch measured. The miner decoded them once per window, which was about a
  seventh of a batch's GPU time. It now decodes the common prefix once, copies
  its key/value rows to the other sequences and decodes only the tokens that
  differ. This applies to every card that holds the whole model; a model
  shared across two cards keeps the previous path. `MEOW_PREFIX_PREFILL=0`
  turns it off.

## Speed

Windows per second, end to end (`[prof-e2e]`), live pool, default settings,
one card. The v0.7.7 column is the released Linux package, five minutes per
card; the H100 was measured in a host whose seven other H100 were mining.

| Card | v0.7.6 | v0.7.7 |
|---|---|---|
| RTX PRO 6000 Blackwell 96 GB | 24.7 | 35.4 |
| H100 80 GB | 22.4 | 28.2 |
| RTX 5090 32 GB | 23.3 | 29.1 |

Development builds on the RTX PRO 6000 show how the four changes add up: lock-free
SHA-256 24.7 -> 29.5, 512 slots and 24 groups -> 30.9, attention row limit
-> 32.4, shared prompt prefix -> 35.5. The time the GPU waits for the sampler per decode step fell from
13.4 ms to 0.8 ms there and from 8.7 ms to 1.1 ms on the H100. Eight RTX PRO
6000 in one host held the single-card rate when measured before the prompt
change (8 x 32.3 windows/s).

The RTX 5090 figures are from a host with a 32-core CPU (runs of four to five
minutes, alternating between versions); a consumer card gains from the SHA-256
change, the attention row limit and the shared prompt prefix (26.7 -> 30.2
for the last one), the slot count stays at 480.

Other cards were not measured. A100, H200, B200 and other cards of 64 GB and
more take the same profile but were not run for this release.

## Tested

- Attention row limit: every attention call was computed with and without the
  limit on the same inputs during live mining and the outputs compared
  bitwise: 84,000 calls, 176 billion values, no difference.
- CPU test suite (proof v4 and v5 parity, Gumbel vectors, VDF binding, network
  contract, pre-check vectors): all pass.
- Released Linux package, live pool, five minutes per card: RTX PRO 6000 29
  shares accepted, H100 22, RTX 5090 35; 0 rejected.
- Live pool, proof v5, with the shared prompt prefix: two RTX PRO 6000 and one
  H100 for 17 minutes, 255 shares accepted, 0 rejected; RTX 5090 for ten
  minutes, 50 accepted, 0 rejected.
- Live pool, proof v5, before the prompt change: 8x RTX PRO 6000 for ten
  minutes, 402 accepted, 0 rejected; RTX 5090 for eight minutes, 49 accepted,
  0 rejected.

## Upgrading

Replace the files of v0.7.6 with this package. Flight sheets, wallets and
command lines do not change. The pool identifies the miner as
`supr-meow-tsc/0.7.7`. Use the standard Q8/F16 profile; the model downloads on
first start if it is not cached.
