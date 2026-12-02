// header_nonce.cpp — see header_nonce.h.
//
// The first 64 bytes of the 80-byte header are the same for every candidate,
// so their SHA-256 compression runs once per solve (the midstate) and each
// candidate costs the second block of hash 1 plus hash 2. Workers claim
// disjoint batches of the 32-bit space from one atomic counter; the first hit
// stops everyone. A hit is re-derived from the plain 80 bytes before it is
// returned, so a fast-path bug can never hand out a wrong nonce.
#include "header_nonce.h"

#if defined(_MSC_VER)
#pragma warning(disable : 4996)   // SHA256_Init & co. are deprecated in OpenSSL 3, still exact
#elif defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <openssl/sha.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#ifdef MEOW_HEADER_NONCE_GPU
extern "C" bool meow_header_nonce_gpu(const uint32_t midstate[8], const uint8_t tail12[12],
                                      const uint8_t target_be[32], uint32_t* nonce,
                                      unsigned long long* scanned);
#endif

namespace meow {
namespace {

bool parse_hex(const std::string& hex, uint8_t* out, size_t n) {
    if (hex.size() != 2 * n) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < n; ++i) {
        const int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>(hi << 4 | lo);
    }
    return true;
}

// LE256(digest) <= target, with the target given big-endian (target_be[0] is
// the most significant byte) and the digest read little-endian (digest[31] is
// the most significant byte) — the node's raw digest convention.
inline bool meets(const uint8_t* digest, const uint8_t* target_be) {
    for (int i = 0; i < 32; ++i) {
        const uint8_t d = digest[31 - i], t = target_be[i];
        if (d != t) return d < t;
    }
    return true;   // equality passes
}

inline void le32(uint8_t* p, uint32_t n) {
    p[0] = static_cast<uint8_t>(n);
    p[1] = static_cast<uint8_t>(n >> 8);
    p[2] = static_cast<uint8_t>(n >> 16);
    p[3] = static_cast<uint8_t>(n >> 24);
}

bool reference_meets(const uint8_t* h76, const uint8_t* target_be, uint32_t n) {
    uint8_t hdr[80], h1[32], h2[32];
    std::memcpy(hdr, h76, 76);
    le32(hdr + 76, n);
    SHA256(hdr, 80, h1);
    SHA256(h1, 32, h2);
    return meets(h2, target_be);
}

struct CacheEntry {
    std::string key;
    std::optional<uint32_t> nonce;
};

std::mutex g_mu;
std::condition_variable g_cv;
std::deque<CacheEntry> g_cache;              // most recent last, a few entries
std::vector<std::string> g_inflight;         // keys being solved right now
constexpr size_t kCacheEntries = 64;

HeaderNonceResult scan(const uint8_t* h76, const uint8_t* target_be) {
    HeaderNonceResult res;
    const auto t0 = std::chrono::steady_clock::now();

    SHA256_CTX mid;
    SHA256_Init(&mid);
    SHA256_Update(&mid, h76, 64);

#ifdef MEOW_HEADER_NONCE_GPU
    {
        uint32_t ms[8];
        for (int i = 0; i < 8; ++i) ms[i] = mid.h[i];
        uint32_t n = 0;
        unsigned long long scanned = 0;
        const bool hit = meow_header_nonce_gpu(ms, h76 + 64, target_be, &n, &scanned);
        if (scanned != 0) {   // the GPU ran: trust its exhaustion, recheck its hit
            res.gpu = true;
            res.hashes = scanned;
            res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (hit && reference_meets(h76, target_be, n)) res.nonce = n;
            if (!hit || res.nonce) return res;
            // A GPU hit the reference rejects: never trust it, scan on the CPU.
            res = HeaderNonceResult{};
        }
    }
#endif

    constexpr uint64_t kSpace = uint64_t{1} << 32;
    constexpr uint64_t kBatch = uint64_t{1} << 18;
    std::atomic<uint64_t> next{0};
    std::atomic<uint64_t> examined{0};
    std::atomic<bool> found{false};
    std::atomic<uint32_t> hit{0};

    auto worker = [&]() {
        uint8_t tail[16], h1[32], h2[32];
        std::memcpy(tail, h76 + 64, 12);
        uint64_t mine = 0;
        while (!found.load(std::memory_order_relaxed)) {
            const uint64_t start = next.fetch_add(kBatch);
            if (start >= kSpace) break;
            const uint64_t end = std::min(start + kBatch, kSpace);
            for (uint64_t n = start; n < end; ++n) {
                le32(tail + 12, static_cast<uint32_t>(n));
                // Low-level SHA256_* only: OpenSSL 3's one-shot SHA256() goes
                // through EVP with an implicit fetch per call, which serializes
                // the workers on a global lock (measured 3.5 MH/s on 32 threads).
                SHA256_CTX c = mid;
                SHA256_Update(&c, tail, 16);
                SHA256_Final(h1, &c);
                SHA256_Init(&c);
                SHA256_Update(&c, h1, 32);
                SHA256_Final(h2, &c);
                if (meets(h2, target_be)) {
                    if (!found.exchange(true)) hit.store(static_cast<uint32_t>(n));
                    mine += n - start + 1;
                    examined.fetch_add(mine);
                    return;
                }
            }
            mine += end - start;
        }
        examined.fetch_add(mine);
    };

    unsigned threads = std::thread::hardware_concurrency();
    if (threads == 0) threads = 4;
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    res.hashes = examined.load();
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (found.load()) {
        const uint32_t n = hit.load();
        // Never trust the fast path: re-derive from the plain 80 bytes.
        if (reference_meets(h76, target_be, n)) res.nonce = n;
    }
    return res;
}

}  // namespace

bool digest_meets_target(const uint8_t* digest32, const std::string& target_hex) {
    uint8_t target_be[32];
    if (!parse_hex(target_hex, target_be, 32)) return false;
    return meets(digest32, target_be);
}

bool header_nonce_meets(const std::string& header_prefix_hex,
                        const std::string& target_hex, uint32_t n) {
    uint8_t h76[76], target_be[32];
    if (!parse_hex(header_prefix_hex, h76, 76) || !parse_hex(target_hex, target_be, 32)) return false;
    return reference_meets(h76, target_be, n);
}

HeaderNonceResult solve_header_nonce(const std::string& header_prefix_hex,
                                     const std::string& target_hex) {
    HeaderNonceResult res;
    uint8_t h76[76], target_be[32];
    if (!parse_hex(header_prefix_hex, h76, 76) || !parse_hex(target_hex, target_be, 32)) return res;
    std::string key = header_prefix_hex + ":" + target_hex;
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    std::unique_lock<std::mutex> lk(g_mu);
    for (;;) {
        for (auto it = g_cache.rbegin(); it != g_cache.rend(); ++it) {
            if (it->key == key) {
                res.nonce = it->nonce;
                res.cached = true;
                return res;
            }
        }
        if (std::find(g_inflight.begin(), g_inflight.end(), key) == g_inflight.end()) break;
        g_cv.wait(lk);   // another worker is solving this header right now
    }
    g_inflight.push_back(key);
    lk.unlock();

    res = scan(h76, target_be);

    lk.lock();
    g_inflight.erase(std::find(g_inflight.begin(), g_inflight.end(), key));
    g_cache.push_back({key, res.nonce});
    while (g_cache.size() > kCacheEntries) g_cache.pop_front();
    lk.unlock();
    g_cv.notify_all();
    return res;
}

}  // namespace meow
