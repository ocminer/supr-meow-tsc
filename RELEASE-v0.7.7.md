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

## Speed

Windows per second, end to end (`[prof-e2e]`), live pool, default settings,
one card.

| Card | v0.7.6 | v0.7.7 |
|---|---|---|
| RTX PRO 6000 Blackwell 96 GB | 24.7 | 32.4 |
| H100 80 GB | 22.4 | 26.4 |
| RTX 5090 32 GB | 23.3 | 26.7 |

On the RTX PRO 6000 the three changes contribute in this order: lock-free
SHA-256 24.7 -> 29.5, 512 slots and 24 groups -> 30.9, attention row limit
-> 32.4. The time the GPU waits for the sampler per decode step fell from
13.4 ms to 0.8 ms there and from 8.7 ms to 1.1 ms on the H100. Eight RTX PRO
6000 in one host hold the single-card rate (258 windows/s together).

The RTX 5090 figures are from a host with a 32-core CPU (two runs of four
minutes per version, alternating); the gain on a consumer card comes from the
SHA-256 change and the attention row limit, the slot count stays at 480.

Other cards were not measured. A100, H200, B200 and other cards of 64 GB and
more take the same profile but were not run for this release.

## Tested

- Attention row limit: every attention call was computed with and without the
  limit on the same inputs during live mining and the outputs compared
  bitwise: 84,000 calls, 176 billion values, no difference.
- CPU test suite (proof v4 and v5 parity, Gumbel vectors, VDF binding, network
  contract, pre-check vectors): all pass.
- Live pool, proof v5: 8x RTX PRO 6000 for ten minutes, 402 shares accepted,
  0 rejected; H100, 33 accepted, 0 rejected in four minutes;
  RTX 5090 for eight minutes, 49 accepted, 0 rejected.

## Upgrading

Replace the files of v0.7.6 with this package. Flight sheets, wallets and
command lines do not change. The pool identifies the miner as
`supr-meow-tsc/0.7.7`. Use the standard Q8/F16 profile; the model downloads on
first start if it is not cached.
