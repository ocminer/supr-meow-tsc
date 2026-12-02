// header_nonce_gpu.cu — GPU scan for the proof v5 header nonce (see header_nonce.h).
//
// Finds n with LE256(SHA256d(H76 || LE32(n))) <= T0. The host passes the
// SHA-256 midstate of H76[0:64]; every thread finishes hash 1 with the 16-byte
// tail (H76[64:76] || LE32(n)) and computes hash 2. At today's TSC targets a
// header needs ~2^32 candidates, which is a fraction of a second here and tens
// of seconds on a CPU. Any hit is re-checked on the host before it is used.
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__constant__ uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) { return __funnelshift_r(x, x, n); }

__device__ __forceinline__ void compress(uint32_t st[8], uint32_t w[16]) {
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        if (i >= 16) {
            const uint32_t w15 = w[(i + 1) & 15], w2 = w[(i + 14) & 15];
            const uint32_t s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3);
            const uint32_t s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10);
            w[i & 15] += s0 + w[(i + 9) & 15] + s1;
        }
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + S1 + ch + K256[i] + w[i & 15];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

struct Job {
    uint32_t mid[8];      // SHA-256 state after H76[0:64]
    uint32_t tail[3];     // H76[64:76] as big-endian words
    uint32_t target[8];   // T0 as 32-bit limbs, most significant first
};

__global__ void scan(Job job, uint64_t base, unsigned int* found, uint32_t* out) {
    const uint64_t n64 = base + blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (n64 > 0xffffffffull || *reinterpret_cast<volatile unsigned int*>(found)) return;
    const uint32_t n = static_cast<uint32_t>(n64);

    uint32_t st[8], w[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = job.mid[i];
    w[0] = job.tail[0]; w[1] = job.tail[1]; w[2] = job.tail[2];
    w[3] = __byte_perm(n, 0, 0x0123);   // LE32(n) bytes read as a big-endian word
    w[4] = 0x80000000u;
#pragma unroll
    for (int i = 5; i < 15; ++i) w[i] = 0;
    w[15] = 640;                         // 80-byte message
    compress(st, w);

    uint32_t h2[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = st[i];
    w[8] = 0x80000000u;
#pragma unroll
    for (int i = 9; i < 15; ++i) w[i] = 0;
    w[15] = 256;                         // 32-byte message
    compress(h2, w);

    // LE256(digest): limb k (most significant first) = bswap(h2[7 - k]).
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t v = __byte_perm(h2[7 - k], 0, 0x0123);
        if (v != job.target[k]) {
            if (v > job.target[k]) return;
            break;
        }
    }
    if (atomicCAS(found, 0u, 1u) == 0u) *out = n;
}

}  // namespace

// midstate: 8 words of the SHA-256 state after H76[0:64]. tail12: H76[64:76].
// target_be: T0 big-endian. Returns true with *nonce set on a hit; false when
// the space is exhausted (*scanned == 2^32) or on a CUDA error (*scanned == 0,
// the caller falls back to the CPU). Uses its own non-blocking stream on the
// calling thread's current device.
extern "C" bool meow_header_nonce_gpu(const uint32_t midstate[8], const uint8_t tail12[12],
                                      const uint8_t target_be[32], uint32_t* nonce,
                                      unsigned long long* scanned) {
    *scanned = 0;
    Job job;
    for (int i = 0; i < 8; ++i) job.mid[i] = midstate[i];
    for (int i = 0; i < 3; ++i)
        job.tail[i] = (uint32_t(tail12[4 * i]) << 24) | (uint32_t(tail12[4 * i + 1]) << 16) |
                      (uint32_t(tail12[4 * i + 2]) << 8) | uint32_t(tail12[4 * i + 3]);
    for (int i = 0; i < 8; ++i)
        job.target[i] = (uint32_t(target_be[4 * i]) << 24) | (uint32_t(target_be[4 * i + 1]) << 16) |
                        (uint32_t(target_be[4 * i + 2]) << 8) | uint32_t(target_be[4 * i + 3]);

    cudaStream_t s = nullptr;
    unsigned int* d_found = nullptr;
    uint32_t* d_out = nullptr;
    bool ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMalloc(&d_found, sizeof(unsigned int)) == cudaSuccess &&
              cudaMalloc(&d_out, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemsetAsync(d_found, 0, sizeof(unsigned int), s) == cudaSuccess;
    bool hit = false;
    unsigned long long done = 0;
    if (ok) {
        constexpr int kThreads = 256;
        constexpr uint64_t kChunk = uint64_t{1} << 28;   // per launch; checked between launches
        for (uint64_t base = 0; base < (uint64_t{1} << 32) && ok; base += kChunk) {
            scan<<<static_cast<unsigned>(kChunk / kThreads), kThreads, 0, s>>>(job, base, d_found, d_out);
            unsigned int f = 0;
            ok = cudaMemcpyAsync(&f, d_found, sizeof f, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            done = base + kChunk;
            if (ok && f) {
                ok = cudaMemcpy(nonce, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
                hit = ok;
                break;
            }
        }
    }
    if (d_out) cudaFree(d_out);
    if (d_found) cudaFree(d_found);
    if (s) cudaStreamDestroy(s);
    if (!ok) { cudaGetLastError(); return false; }
    *scanned = done;
    return hit;
}
