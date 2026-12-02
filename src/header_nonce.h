// header_nonce.h — proof v5 header-nonce solver.
//
// TensorCash 1.2.6b (proof version 5) binds the block header nonce to the
// proof: header.nNonce == LE32(R[0:4]), where R is the 32-byte admission nonce
// every step of the window hashes. R is fixed before inference, so the header
// nonce has to be found first: a 32-bit n with
//
//     LE256( SHA256d( H76 || LE32(n) ) ) <= T0
//
// H76 is the job's 76-byte header prefix and T0 the job's raw model-adjusted
// (block) target. Any passing n is valid. At today's targets this takes about
// 2^32 double hashes — a fraction of a second on a GPU — and roughly one
// header in three has no valid n at all (the miner then asks for new work).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace meow {

struct HeaderNonceResult {
    std::optional<uint32_t> nonce;   // empty: no n in the whole 32-bit space
    uint64_t hashes = 0;             // candidates examined
    double   seconds = 0.0;
    bool     cached = false;         // answered from the per-header cache
    bool     gpu = false;            // solved on the GPU (else the CPU fallback)
};

// The GPU (the calling thread's current CUDA device) scans first when the
// build has CUDA; the CPU scan runs only if the GPU path fails outright.
// An empty nonce means the header has NO valid n: ask the pool for new work.
//
// header_prefix_hex: 152 hex chars (76 bytes, serialized order).
// target_hex: 64 hex chars, big-endian (as mining.notify sends the block target).
// Thread-safe. Concurrent calls for the same header wait for one solve and
// share its answer; recent answers are cached, so every GPU worker of a rig
// pays for one solve per job, not one each.
HeaderNonceResult solve_header_nonce(const std::string& header_prefix_hex,
                                     const std::string& target_hex);

// LE256(digest32) <= T (target_hex big-endian, equality passes): the node's
// comparison for every work value. False on a malformed target.
bool digest_meets_target(const uint8_t* digest32, const std::string& target_hex);

// The reference check, from the 80 bytes (no midstate): true when n passes.
bool header_nonce_meets(const std::string& header_prefix_hex,
                        const std::string& target_hex, uint32_t n);

}  // namespace meow
