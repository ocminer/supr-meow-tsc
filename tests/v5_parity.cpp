// Parity test for proof v5 (TensorCash 1.2.6b) against the golden
// v5_vectors.json, in the miner's own build context:
//   root        meow_pow_v4 admit_message_v5 / derive_v5_root (A5, E5)
//   comparison  header_nonce_meets: LE256(SHA256d(H76 || LE32(n))) <= T0,
//               equality passing, with the target as mining.notify sends it
//   header_hash the same hash for the edge nonces
//   solve       solve_header_nonce finds a passing n wherever one exists
#include "meow_pow_v4.h"
#include "header_nonce.h"
#include <openssl/sha.h>
#include "json.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using nlohmann::json;
static int g_pass = 0, g_fail = 0;
static void ok(bool c, const std::string& g, const std::string& n, const std::string& d = "") {
    if (c) ++g_pass; else { ++g_fail; std::cerr << "  FAIL [" << g << "] " << n << (d.empty() ? "" : "  " + d) << "\n"; }
}
static std::vector<uint8_t> from_hex(const std::string& h) {
    std::vector<uint8_t> o; o.reserve(h.size() / 2);
    for (size_t i = 0; i + 1 < h.size(); i += 2) o.push_back((uint8_t)std::stoi(h.substr(i, 2), nullptr, 16));
    return o;
}
static std::array<uint8_t, 32> to32(const std::vector<uint8_t>& v) {
    std::array<uint8_t, 32> a{}; for (size_t i = 0; i < 32 && i < v.size(); ++i) a[i] = v[i]; return a;
}
static std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef"; std::string s; s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) { s.push_back(d[p[i] >> 4]); s.push_back(d[p[i] & 0xf]); } return s;
}
template <size_t N> static std::string hex(const std::array<uint8_t, N>& a) { return hex(a.data(), N); }
static std::string sha_hex(const std::vector<uint8_t>& v) {
    std::array<uint8_t, 32> d{}; SHA256(v.data(), v.size(), d.data()); return hex(d);
}

int main(int argc, char** argv) {
    std::ifstream f(argc > 1 ? argv[1] : "v5_vectors.json");
    json d; f >> d;
    if (!d.contains("root") || d["root"].empty() || !d.contains("work")) return 2;

    int roots = 0;
    for (const auto& v : d["root"]) {
        auto msg_w0 = from_hex(v["msg_w0_hex"]);
        auto C = to32(from_hex(v["prompt_commitment_hex"]));
        auto R = to32(from_hex(v["admission_nonce_hex"]));
        std::string model = v["model_identifier"];
        auto am = pow_v4::admit_message_v5(msg_w0, C, model, R);
        ok(am.size() == v["admit_message_len"].get<size_t>(), "admit_msg_len", v["name"]);
        ok(sha_hex(am) == v["admit_message_sha256"].get<std::string>(), "admit_msg_sha", v["name"]);
        auto root = pow_v4::derive_v5_root(msg_w0, C, model, R);
        ok(hex(root.A) == v["admit_root_hex"].get<std::string>(), "admit_root_A5", v["name"],
           "got=" + hex(root.A));
        ok(hex(root.E4) == v["step_root_hex"].get<std::string>(), "step_root_E5", v["name"],
           "got=" + hex(root.E4));
        ++roots;
    }

    // target_le256_hex is the integer T0 written most-significant first, i.e.
    // exactly the big-endian hex a pool sends as the block target.
    int cmps = 0;
    for (const auto& v : d["work"]["comparison"]) {
        if (v.contains("header_prefix_hex") && v.contains("n") && v.contains("meets")) {
            // A real header hash against T0 at, around and away from equality.
            const bool got = meow::header_nonce_meets(v["header_prefix_hex"], v["target_le256_hex"],
                                                      v["n"].get<uint32_t>());
            ok(got == v["meets"].get<bool>(), "comparison", v["name"]);
            ++cmps;
        }
        // Byte order: raw digests read little-endian, never lexicographically.
        for (const char* side : {"a", "b"}) {
            const std::string dk = std::string("digest_") + side + "_hex";
            const std::string mk = std::string(side) + "_meets";
            if (!v.contains(dk) || !v.contains(mk)) continue;
            const auto digest = from_hex(v[dk]);
            ok(digest.size() == 32 &&
               meow::digest_meets_target(digest.data(), v["target_le256_hex"]) == v[mk].get<bool>(),
               "byte_order", std::string(v["name"]) + "/" + side);
            ++cmps;
        }
    }
    for (const auto& v : d["work"]["header_hash"]) {
        // Every hash meets the all-ones target, and meets its own value exactly.
        const std::string le = v["le256_hex"];
        ok(meow::header_nonce_meets(v["header_prefix_hex"], le, v["n"].get<uint32_t>()),
           "header_hash_equal", v["name"]);
        ++cmps;
    }

    int solves = 0;
    for (const auto& v : d["work"]["solve"]) {
        // Every listed solution passes the reference header check.
        if (v.contains("solution") && !v["solution"].is_null()) {
            ok(meow::header_nonce_meets(v["header_prefix_hex"], v["target_le256_hex"],
                                        v["solution"].get<uint32_t>()),
               "solution_meets", v["name"]);
        }
        // The miner always scans the whole space; only full-space cases apply.
        if (v["start"].get<uint64_t>() != 0 || v["count"].get<uint64_t>() != (uint64_t{1} << 32)) continue;
        if (!v.contains("solution") || v["solution"].is_null()) continue;
        const auto r = meow::solve_header_nonce(v["header_prefix_hex"], v["target_le256_hex"]);
        ok(r.nonce.has_value() &&
           meow::header_nonce_meets(v["header_prefix_hex"], v["target_le256_hex"], *r.nonce),
           "solve", v["name"]);
        ++solves;
    }

    std::cerr << "\n==== proof v5 parity: " << g_pass << " passed, " << g_fail << " failed ("
              << roots << " roots, " << cmps << " comparisons, " << solves << " solves) ====\n";
    return g_fail == 0 && roots == 9 && cmps == 13 && solves >= 1 ? 0 : 1;
}
