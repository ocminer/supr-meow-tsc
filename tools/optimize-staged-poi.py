#!/usr/bin/env python3
"""Apply opt-in miner performance changes to staged PoI sources, not vendor."""
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# MEOW lock-free SHA-256 (2026-12-05). Profile on an 8x RTX PRO 6000 host
# (2x 64-core EPYC, OpenSSL 3.0): 62 % of all miner CPU time sat in
# pthread_rwlock_rdlock/unlock under CRYPTO_THREAD_read_lock, reached from
# gumbel::sha256_bytes. OpenSSL 3's EVP_sha256()/EVP_DigestInit_ex() look the
# algorithm up in the provider store for EVERY hash and take a process-wide
# read lock to do it; the sampler hashes several times per token per stream
# from every sampler thread, so the lock's cache line bounces between all
# cores and the per-stream cost rises with the core count instead of falling.
# The low-level SHA256_Init/Update/Final entry points compute the same digest
# (same assembly, SHA-NI included) without touching the provider store. The
# one-shot SHA256() is NOT a substitute: in OpenSSL 3 it routes through EVP.
SHA_HELPER = '''
// MEOW lock-free SHA-256: see tools/optimize-staged-poi.py
#include <openssl/sha.h>
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#ifdef _MSC_VER
#pragma warning(disable : 4996)
#endif
static inline void meow_sha256_raw(const unsigned char* data, std::size_t len, unsigned char* out32) {
    SHA256_CTX c;
    SHA256_Init(&c);
    SHA256_Update(&c, data, len);
    SHA256_Final(out32, &c);
}
'''
SHA_MARK = '// MEOW lock-free SHA-256'

def sha_patch(name, anchor, pairs):
    q = Path(sys.argv[1]) / name
    t = q.read_text(encoding="utf-8")
    if SHA_MARK in t:
        return
    assert t.count(anchor) == 1, name + ': include anchor changed; review the SHA-256 patch'
    t = t.replace(anchor, anchor + SHA_HELPER, 1)
    for old, new in pairs:
        assert t.count(old) == 1, name + ': SHA-256 call site changed; review the patch'
        t = t.replace(old, new, 1)
    q.write_text(t, encoding="utf-8")

sha_patch('gumbel_sampler.cpp', '#include <openssl/evp.h>\n', [(
'''    unsigned int outlen = 32;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    const bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
                    EVP_DigestUpdate(ctx, data, len) == 1 &&
                    EVP_DigestFinal_ex(ctx, out.data(), &outlen) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok) throw std::runtime_error("SHA-256 failed");
    return out;''',
'''    meow_sha256_raw(data, len, out.data());
    return out;''')])

sha_patch('pow_v3.cpp', '#include <openssl/sha.h>\n', [(
'    SHA256(message.data(), message.size(), digest.data());\n    return digest;',
'    meow_sha256_raw(message.data(), message.size(), digest.data());\n    return digest;')])

sha_patch('pow_utils.cpp', '#include <openssl/evp.h>\n', [(
'''        unsigned int len = 32;
        
        EVP_MD_CTX* ctx = EVP_MD_CTX_new();
        if (ctx) {
            if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
                EVP_DigestUpdate(ctx, msg.data(), msg.size()) == 1 &&
                EVP_DigestFinal_ex(ctx, result.data(), &len) == 1) {
                results.push_back(result);
            }
            EVP_MD_CTX_free(ctx);
        }''',
'''        meow_sha256_raw(msg.data(), msg.size(), result.data());
        results.push_back(result);'''), (
'''    unsigned int len = 32;
    
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (ctx) {
        if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
            EVP_DigestUpdate(ctx, msg.data(), msg.size()) == 1 &&
            EVP_DigestFinal_ex(ctx, result.data(), &len) == 1) {
            // Success
        }
        EVP_MD_CTX_free(ctx);
    }
    
    return result;''',
'''    meow_sha256_raw(msg.data(), msg.size(), result.data());
    return result;''')])

# The blocks below return early when their own marker is already present, so
# the SHA-256 patch above has to run first.
p = Path(sys.argv[1]) / 'pow_utils.cpp'
s = p.read_text(encoding="utf-8")
marker = '// MEOW compact distribution experiment'
if marker in s:
    sys.exit(0)
start = '    // ---------- 5) TOP-K (strict exclusive <=) ----------'
end = '    // ---------- 10) Telemetry: pre-temp top-50 + 20 probes ----------'
assert s.count(start) == 1 and s.count(end) == 1, 'PoI sampler changed; review compact patch'
# The dense buffer reset remains on all fallback/check paths. The compact
# branch never reads keep_, so it needs no per-token clear after initial sizing.
old = '        keep_.assign(n_vocab, 0u);\n    }\n\n    const int m_cap'
new = '''        const char* compact = std::getenv("MEOW_COMPACT_CDF");
        if (!(compact && compact[0] == '1' && pow_gpu_peek_presorted_probes()))
            keep_.assign(n_vocab, 0u);
    }

    const int m_cap'''
assert old in s, 'PoI capacity reset changed'
s = s.replace(old,new,1)
s = '#include "compact_cdf.h"\n' + s
s = s.replace(start, '''    // MEOW compact distribution experiment
    static const bool compact_enabled = [] {
        const char* e = std::getenv("MEOW_COMPACT_CDF"); return e && e[0] == '1';
    }();
    static const bool compact_check = [] {
        const char* e = std::getenv("MEOW_COMPACT_CHECK"); return e && e[0] == '1';
    }();
    const bool compact = compact_enabled && proof_version_ < pow_v4::V4_PROOF_VERSION && gpu_probes_valid_ && gpu_stats_valid_ &&
        temperature == 1.0f && top_p == 1.0f && top_k > 0 && top_k < n_vocab &&
        pretemp_desc_.size() >= size_t(top_k);
    SamplingResult compact_result;
    if (compact) {
        meow::CompactCdf distribution(pretemp_desc_,top_k);
        auto [rank,u,digest] = hasher->sample_token(context,step,distribution.cdf,admission_nonce_ptr);
        auto [token,probability] = distribution.map_rank(size_t(rank),u,n_vocab);
        result.token_id = token; result.u_value = u; result.digest = std::move(digest);
        result.token_prob = probability;
        result.softmax_log_z = distribution.log_normalizer;
        if (compact_check) compact_result = result;
    }
    if (!compact || compact_check) {
'''+start,1)
s = s.replace(end, '''    }
    if (compact && compact_check && (result.token_id != compact_result.token_id ||
        result.token_prob != compact_result.token_prob || result.u_value != compact_result.u_value ||
        result.digest != compact_result.digest ||
        result.softmax_log_z != compact_result.softmax_log_z))
        throw std::runtime_error("compact CDF differs from dense reference");

'''+end,1)
p.write_text(s, encoding="utf-8")

# ---------------------------------------------------------------------------
# MEOW sparse survivor state (2026-12-03). Profile on an RTX 5090 at 480 slots:
# the per-token CPU tail was ~0.34 ms/stream and 40 % of all miner CPU time sat
# in sample_token_complete itself plus 10 % in memset — three 600 KB dense
# fills (keep_/logits_/probs_), a CDF build that proof v4+ never reads, and a
# 151,936-entry survivor scan, all per token per stream. The dense arrays only
# ever differ from their reset values at the <=50 survivor ids, so undoing the
# previous call's survivors reproduces the fills exactly. Array contents, the
# support set, its order and every value are unchanged.
s = p.read_text(encoding="utf-8")
h = Path(sys.argv[1]) / 'pow_utils.h'
hs = h.read_text(encoding="utf-8")
if 'prev_surv_ids_' not in hs:
    old = '    std::vector<int32_t> surv_ids_;\n'
    assert hs.count(old) == 1, 'PoI survivor members changed; review sparse patch'
    hs = hs.replace(old, old + '    std::vector<int32_t> prev_surv_ids_;   // survivors of the previous call (sparse undo)\n'
                              '    bool sparse_ready_ = false;             // keep_/logits_/probs_ hold the fast-path invariant\n', 1)
    h.write_text(hs, encoding="utf-8")
if 'prev_surv_ids_' not in s:
    def rep(old, new):
        global s
        assert s.count(old) == 1, 'PoI sampler changed; review sparse patch: ' + old.strip().splitlines()[0]
        s = s.replace(old, new, 1)
    rep('''        surv_valid_ = false;
        surv_ids_.clear();
        surv_iv_.clear();
''', '''        surv_valid_ = false;
        prev_surv_ids_.swap(surv_ids_);   // the last call's survivors: the only dense entries to undo
        surv_ids_.clear();
        surv_iv_.clear();
''')
    rep('''            std::sort(surv_iv_.begin(), surv_iv_.end());
            std::fill(keep_.begin(), keep_.begin() + n_vocab, 0u);
            std::fill(logits_.begin(), logits_.begin() + n_vocab, ninf);
            const bool scaled = (temperature != 1.0f);
''', '''            std::sort(surv_iv_.begin(), surv_iv_.end());
            // keep_/logits_/probs_ differ from (0, -inf, 0) only at the survivor
            // ids. Undoing the LAST call's survivors restores exactly what the
            // three dense fills produced, at O(top_k) instead of 3 x 600 KB.
            if (!sparse_ready_) {
                std::fill(keep_.begin(), keep_.begin() + n_vocab, 0u);
                std::fill(logits_.begin(), logits_.begin() + n_vocab, ninf);
                std::fill(probs_.begin(), probs_.begin() + n_vocab, 0.0f);
                sparse_ready_ = true;
            } else {
                for (int id : prev_surv_ids_) { keep_[id] = 0u; logits_[id] = ninf; probs_[id] = 0.0f; }
                // MEOW_SPARSE_CHECK=1: verify the invariant the sparse undo
                // relies on, every token (debug only, O(n_vocab)).
                static const bool sparse_check = [] {
                    const char* e = std::getenv("MEOW_SPARSE_CHECK"); return e && e[0] == '1';
                }();
                if (sparse_check) {
                    for (int i = 0; i < n_vocab; ++i)
                        if (keep_[i] != 0u || logits_[i] != ninf || probs_[i] != 0.0f)
                            throw std::runtime_error("sparse survivor state violated at id " + std::to_string(i));
                }
            }
            const bool scaled = (temperature != 1.0f);
''')
    rep('''    if (gpu_probes_valid_) { /* device mode: logits_ is filled by the
        survivor fast path; the dense copy would read stale memory */ }
''', '''    if (!gpu_probes_valid_) sparse_ready_ = false;   // a dense logits_ write follows (host path, window step 0)
    if (gpu_probes_valid_) { /* device mode: logits_ is filled by the
        survivor fast path; the dense copy would read stale memory */ }
''')
    rep('''            // Degenerate (ties filled the whole prefix): reference path.
            survivors = 0;
''', '''            // Degenerate (ties filled the whole prefix): reference path.
            survivors = 0;
            sparse_ready_ = false;   // dense state is about to be rewritten
''')
    rep('''    } else {
        std::fill(keep_.begin(), keep_.begin() + n_vocab, 1u);
        survivors = n_vocab;
    }
''', '''    } else {
        std::fill(keep_.begin(), keep_.begin() + n_vocab, 1u);
        survivors = n_vocab;
        sparse_ready_ = false;
    }
''')
    rep('''    if (do_top_p && survivors > 0) {
        cand_.clear(); cand_exp_.clear();
''', '''    if (do_top_p && survivors > 0) {
        sparse_ready_ = false;   // the top-p path edits keep_/logits_/probs_ densely
        cand_.clear(); cand_exp_.clear();
''')
    rep('''        for (int id : surv_ids_) max_masked = std::max(max_masked, logits_[id]);
        std::fill(probs_.begin(), probs_.begin() + n_vocab, 0.0f);
        double Z = 0.0;
''', '''        for (int id : surv_ids_) max_masked = std::max(max_masked, logits_[id]);
        // probs_ is already zero except at this call's survivors (sparse undo above).
        double Z = 0.0;
''')
    rep('''    float cumulative = 0.0f;
    if (surv_valid_) {
        // probs_ is zero except at survivors, and `x + 0.0f == x` exactly, so
''', '''    float cumulative = 0.0f;
    if (surv_valid_ && proof_version_ >= pow_v4::V4_PROOF_VERSION) {
        // v4+: the Gumbel race below never reads cdf_ and token_prob comes
        // from probs_, so the CDF is dead work here.
    } else if (surv_valid_) {
        // probs_ is zero except at survivors, and `x + 0.0f == x` exactly, so
''')
    rep('''        sup_ids.reserve(n_vocab);
        sup_logits.reserve(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            if (logits_[i] != ninf) {
                sup_ids.push_back(i);
                sup_logits.push_back(logits_[i]);
            }
        }
''', '''        if (surv_valid_) {
            // Same support, same ascending-id order: the fast path leaves
            // logits_ at -inf everywhere except surv_ids_ (sorted ascending).
            sup_ids.reserve(surv_ids_.size());
            sup_logits.reserve(surv_ids_.size());
            for (int id : surv_ids_) { sup_ids.push_back(id); sup_logits.push_back(logits_[id]); }
        } else {
            sup_ids.reserve(n_vocab);
            sup_logits.reserve(n_vocab);
            for (int i = 0; i < n_vocab; ++i) {
                if (logits_[i] != ninf) {
                    sup_ids.push_back(i);
                    sup_logits.push_back(logits_[i]);
                }
            }
        }
''')
    p.write_text(s, encoding="utf-8")
