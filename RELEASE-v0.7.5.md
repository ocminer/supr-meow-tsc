# supr-meow-tsc v0.7.5

The release for **TensorCash v1.2.6b: proof version 5 at mainnet height
38,700**. From that block a `Qwen/Qwen3-8B` proof is valid only as version 5, so
v0.7.4 and older stop producing valid shares and blocks there. **Update before
height 38,700.**

## What changed

- **Proof v5.** The miner mines proof v4 before the fork and proof v5 from it,
  switching per job: the pool says which version a job needs (stratum field 12,
  straight from the node), and without that field the miner decides from the
  height. A v5 window uses the new root tags (`TC_V5_*`), its work value is the
  full final digest, and the proof carries the v5 carrier (no `"v4"` member).
- **Header nonce solved before inference.** A v5 block binds its header nonce to
  the proof: `header.nNonce == LE32(R[0:4])`, where `R` is the admission nonce
  every step hashes. So the miner finds a nonce `n` with
  `SHA256d(header || n) <= target` before a job's first window and starts every
  window's `R` with it. This runs on the GPU (about 0.25 s per job on an RTX
  5090; a CPU fallback exists) and is solved once per job for all GPUs of a rig.
- **New work when a header has no nonce.** At today's targets roughly one job
  header in three has no valid 32-bit nonce. The miner then asks the pool for a
  fresh job with `mining.get_job` instead of mining work that could never become
  a block. Pools that do not support it simply send the next job as usual.
- **Pre-submit check covers v5.** `--precheck` accepts version-5 proofs and
  applies the same window rules (a v5 proof is the same Gumbel-race window under
  another root).
- The job line in the log now shows the proof version (`proof v5`).

## Tested

- Proof v5 roots, header-hash comparison and nonce solving against the upstream
  TensorCash 1.2.6b golden vectors (`tests/v5_parity.cpp`, 57 checks).
- RTX 5090, live pool before the fork: 503 proof-v4 shares accepted, 0 rejected,
  about 22 windows/s — unchanged from v0.7.4.
- Proof-v5 shares from the same card verified by the TensorCash 1.2.6b verifier
  under ruleset 9: every share the pre-check let through was accepted.

## Scope and limits

- Mining kernels, throughput, flight sheets, wallets and command lines are
  unchanged from v0.7.4.
- Pools need TensorCash 1.2.6b on their node and verifier. To send the job's
  proof version (field 12) and to answer `mining.get_job`, a pool implements the
  additions in `docs/STRATUM-TSC.md`; without field 12 the miner switches to v5
  by height (38,700 on mainnet).
- The native Windows/MSVC build still compiles the pre-check out (see v0.7.4).

## Upgrading

Replace the files of v0.7.4 with this package. The pool identifies the miner as
`supr-meow-tsc/0.7.5`. Use the standard Q8/F16 profile; the model downloads on
first start if it is not cached.
