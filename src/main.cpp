// =============================================================================
// supr-meow-tsc — TensorCash (TSC) miner.
//
// STATUS: foundation. Device selection, tuning and telemetry are complete and
// usable today (`--list-devices`, `--dry-run`). The mining pipeline —
// inference, proof-of-inference sampling, VDF, pool client — is being brought
// in from the work in nepl-tsc; see README.md for exactly what is and is not
// wired yet. The binary refuses to pretend it is mining when it is not.
// =============================================================================

#include "device.h"
#include "stratum.h"
#include "engine.h"
#include "vdf.h"
#include "poi.h"
#include "api.h"
#include "canary.h"
#include "tuning.h"
#include "model_profile.h"
#include "precheck.h"
#include "header_nonce.h"
#include <algorithm>
#include "../vendor/nlohmann/json.hpp"
#include <random>
#include <atomic>
#include <thread>
extern "C" bool pow_gpu_bind_device(int cuda_ordinal);
#include <mutex>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include "platform.h"
#include <vector>

namespace {

const char* kVersion = "0.7.7";

#ifndef MEOW_PRECHECK_DEFAULT_MODE
#define MEOW_PRECHECK_DEFAULT_MODE "on"
#endif

// Pre-submit check counters (src/precheck.h). `rejected` counts proofs a gate
// rejected (dropped in mode on, predicted RED in mode shadow); `dropped` only
// proofs actually withheld. Dropped proofs never reach the pool client, so
// they are never counted as submitted, accepted, rejected or stale.
struct PrecheckCounters {
    std::atomic<uint64_t> checked{0}, passed{0}, unavailable{0}, rejected{0};
    std::atomic<uint64_t> dropped{0}, blocks_withheld{0}, us_total{0};
    std::atomic<uint64_t> by_gate[meow::precheck::kGateCount];
    // TensorCash v1.2.3 ruleset-5 measurement (§4 R2/R3). `r5_windows` are
    // proofs judged at a ruleset-5 candidate height; `r5_tier_withheld` are
    // the NEW free-window-with->128-near-pins admission withholds (the shares
    // ruleset 5 costs, saved from a RED); `r5_price_raised` are windows whose
    // ruleset-5 priced target is stricter than ruleset 4 (the yield-drop
    // proxy). All count in shadow mode too, before activation.
    std::atomic<uint64_t> r5_windows{0}, r5_tier_withheld{0}, r5_price_raised{0};
};
PrecheckCounters g_pc;

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

// ---------------------------------------------------------------- colors
// ANSI when stdout is a terminal and --no-color was not given. Rig logs and
// flight sheets get plain text automatically.
bool g_color = false;
const char* C_G() { return g_color ? "\033[32m" : ""; }   // green
const char* C_R() { return g_color ? "\033[31m" : ""; }   // red
const char* C_Y() { return g_color ? "\033[33m" : ""; }   // yellow
const char* C_C() { return g_color ? "\033[36m" : ""; }   // cyan
const char* C_B() { return g_color ? "\033[1m"  : ""; }   // bold
const char* C_0() { return g_color ? "\033[0m"  : ""; }   // reset

std::string timestamp_now() {
    char buf[16];
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::strftime(buf, sizeof(buf), "%H:%M:%S", &tm);
    return buf;
}

// Difficulty from a 64-hex big-endian target: 2^256 / target, approximated
// from the leading 64 bits — display only, per STRATUM-TSC §4.4.
double target_to_difficulty(const std::string& hex) {
    if (hex.size() < 16) return 0.0;
    uint64_t hi = 0;
    for (int i = 0; i < 16; ++i) {
        const char c = hex[i];
        const int v = (c >= '0' && c <= '9') ? c - '0'
                    : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                    : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        if (v < 0) return 0.0;
        hi = (hi << 4) | static_cast<uint64_t>(v);
    }
    if (hi == 0) return 0.0;                       // effectively impossible target
    return 18446744073709551616.0 / static_cast<double>(hi);   // 2^64 / hi64
}

std::string human_difficulty(double d) {
    char buf[32];
    if      (d >= 1e12) std::snprintf(buf, sizeof(buf), "%.2fT", d / 1e12);
    else if (d >= 1e9)  std::snprintf(buf, sizeof(buf), "%.2fG", d / 1e9);
    else if (d >= 1e6)  std::snprintf(buf, sizeof(buf), "%.2fM", d / 1e6);
    else if (d >= 1e3)  std::snprintf(buf, sizeof(buf), "%.2fK", d / 1e3);
    else                std::snprintf(buf, sizeof(buf), "%.2f", d);
    return buf;
}

std::string human_uptime(double secs) {
    char buf[32];
    const int h = int(secs) / 3600, m = (int(secs) % 3600) / 60, s = int(secs) % 60;
    if (h > 0) std::snprintf(buf, sizeof(buf), "%dh %02dm", h, m);
    else       std::snprintf(buf, sizeof(buf), "%dm %02ds", m, s);
    return buf;
}

struct Options {
    std::string pool;            // -o
    std::string user;            // -u
    std::string pass = "x";      // -p
    std::string devices;         // -d   ("" = all)
    std::string model_path;      // --model
    int         log_interval = 30;
    bool        list_devices = false;
    bool        dry_run      = false;
    bool        no_color     = false;
    bool        protocol_test = false;
    bool        benchmark    = false;
    bool        vdf_test     = false;
    // 0 = keep the built-in default. Only used on the SELF-PROVE path; when the
    // pool issues the VDF its tick wins and the miner has no say.
    uint64_t    vdf_tick     = 0;
    std::string vdf_vector;          // --vdf-vector <64-hex parent> -> print exact vdf bytes
    std::string canary_test;         // --canary-test <seed64hex>:<w> -> print step-0 top-10
    std::string canary_ref;          // --canary-ref <seed64hex>:<wmax> -> emit reference table
    std::string canary_out;          // --canary-out <path> (default canary-ref-<seed8>.jsonl)
    int         slots = 8;   bool slots_set = false;
    int         workers = 1;   // independent contexts per GPU (--workers)
    int         groups  = 8;   bool groups_set = false;  // --groups
    bool        double_buffer_set = false;
    bool        q8 = false;
    std::string kv_cache = "f16";
    bool        ctx_set = false;
    bool        split_model = false;   // --split-model: one model across all -d cards
    bool        split_rows  = false;   // --split-rows: tensor-parallel instead of layer
    int         egress_base = 47021;  // base loopback port for proof egress (--egress-base)
    int         ctx_per_slot = 384;   // --ctx: KV per slot. MUST exceed prompt+window.
    std::string api_bind = "127.0.0.1:21550";  // --api-bind ("off" disables)
    std::vector<std::string> pools;   // repeated -o = failover order
    std::string precheck_mode;        // --precheck on|shadow|off ("" = env/default)
    std::string precheck_gates;       // --precheck-gates <list> ("" = env/all)
    meow::DeviceTuning tuning;   // --cclock/--mclock/--pl/--fan/--lock-core
};

void print_usage() {
    std::printf(
"supr-meow-tsc %s — TensorCash (TSC) GPU miner\n"
"\n"
"USAGE\n"
"  supr-meow-tsc -o <pool> -u <wallet>[.<worker>] [-p <pass>] [options]\n"
"\n"
"REQUIRED\n"
"  -o, --pool <url>        stratum+tcp://host:port (or stratum+ssl://).\n"
"                          Repeat -o for failover pools, tried in order.\n"
"                          e.g. stratum+tcp://tsc.suprnova.cc:3310\n"
"  -u, --user <wallet>     TSC payout address, optionally .workername\n"
"                          e.g. tc1qexample....rig01   (testnet: tct1...)\n"
"\n"
"OPTIONAL\n"
"  -p, --pass <x>          Pool password. Unused by TSC pools; accepted so\n"
"                          existing flight sheets do not need editing.\n"
"  -d, --devices <list>    Devices to mine on: -d 0 or -d 0,1. Omit for ALL.\n"
"      --model <path>      Path to the chain-registered model (GGUF).\n"
"      --log-interval <s>  Seconds between status lines (default 30).\n"
"      --list-devices      Print every detected GPU and exit.\n"
"      --dry-run           Set up devices, show telemetry, do not mine.\n"
"      --benchmark         Load the model and measure per-GPU throughput.\n"
"      --vdf-tick <n>      VDF ticks when the miner proves its own VDF\n"
"                          (default 1000). Blocks carrying low ticks are\n"
"                          relayed lazily and can be orphaned; the cost is\n"
"                          paid once per block, not per window. Ignored when\n"
"                          the pool issues the VDF. --vdf-test prints costs.\n"
"      --vdf-test          Self-test the VDF (prove, verify, and confirm a\n"
"                          proof does NOT verify against another challenge).\n"
"      --kv-cache <type>   Q8 profile cache: f16 (default) or q8_0.\n"
"      --q8                Verified Q8 model + optimized native sampler.\n"
"                          Auto-pairs matching cards below 12 GiB.\n"
"      --slots <n>         Concurrent windows per GPU (default 8).\n"
"      --split-model       With --q8, load one model per matching GPU pair.\n"
"                          Automatic below 12 GiB; minimum 8 GiB per card.\n"
"      --split-rows        Legacy experimental mode; disabled for mining.\n"
"      --ctx <n>           KV tokens per slot (default 384). Must exceed\n"
"                          prompt+window (~280); smaller fits more slots.\n"
"      --protocol-test     Connect to the pool and print jobs/targets/model\n"
"                          without mining. Verifies pool reachability and\n"
"                          that both sides speak TSC Stratum.\n"
"      --api-bind <h:p>    Local JSON stats API (default 127.0.0.1:21550);\n"
"                          rig managers (HiveOS h-stats.sh) read this.\n"
"                          --api-bind off disables it.\n"
"      --egress-base <p>   First loopback port for this process's proof\n"
"                          egress (default 47021). Running one miner per GPU\n"
"                          on a host needs a disjoint range each, e.g. 47021\n"
"                          and 48021; a busy port is skipped automatically.\n"
"      --precheck <mode>   Pre-submit consensus check (default %s):\n"
"                          on     - check every proof with the TensorCash\n"
"                                   v1.2.2 window rules and do not submit a\n"
"                                   proof the verifier would reject;\n"
"                          shadow - check and log, but submit everything;\n"
"                          off    - submit every proof unchecked (v0.7.0).\n"
"                          Env: MEOW_PRECHECK. Unavailable in Windows builds.\n"
"      --precheck-gates <list>  Gates to apply (default all): comma list of\n"
"                          strict, near-pin, candidate-band, prompt-scaffold,\n"
"                          flat-region, credit-tier, anti-parrot; 'all',\n"
"                          'none', '-gate' removes one (e.g. all,-credit-tier).\n"
"                          Env: MEOW_PRECHECK_GATES. Check threads:\n"
"                          MEOW_PRECHECK_THREADS (default 1-4 by CPU count).\n"
"      --no-color          Plain output for logs and flight sheets.\n"
"  -h, --help              This text.\n"
"  -V, --version           Version.\n"
"\n"
"TUNING  (applied per selected device; omit to leave the card untouched)\n"
"      --cclock <mhz>      Core clock OFFSET, may be negative (e.g. --cclock -150)\n"
"      --mclock <mhz>      Memory clock OFFSET\n"
"      --lock-core <mhz>   Lock the core clock to an absolute value\n"
"      --pl <watts>        Power limit\n"
"      --fan <percent>     Fixed fan speed; omit to leave the driver's curve\n"
"\n"
"NOTES\n"
"  Tuning needs permission the driver only grants to root or a persistence-mode\n"
"  session. Failures are reported and mining continues — a miner should never\n"
"  refuse to work because a fan could not be set.\n"
"  On exit, fans are handed back to the driver and locked clocks released.\n"
"\n"
"EXAMPLES\n"
"  supr-meow-tsc -o stratum+tcp://tsc.suprnova.cc:3310 -u tc1qexample.rig01 -p x\n"
"  supr-meow-tsc -o stratum+tcp://pool-a:3310 -o stratum+tcp://pool-b:3310 -u tc1q…\n"
"  supr-meow-tsc -o stratum+tcp://tsc.suprnova.cc:3310 -u tc1qexample --protocol-test\n"
"  supr-meow-tsc --list-devices\n"
"\n", kVersion, MEOW_PRECHECK_DEFAULT_MODE);
}

bool need_value(int i, int argc, const char* flag) {
    if (i + 1 >= argc) { std::fprintf(stderr, "error: %s needs a value\n", flag); return false; }
    return true;
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto eq = [&](const char* s, const char* l) { return a == s || a == l; };

        if (eq("-h", "--help"))            { print_usage(); std::exit(0); }
        else if (eq("-V", "--version"))    { std::printf("supr-meow-tsc %s\n", kVersion); std::exit(0); }
        else if (a == "--list-devices")    o.list_devices = true;
        else if (a == "--dry-run")         o.dry_run = true;
        else if (a == "--protocol-test")   o.protocol_test = true;
        else if (a == "--benchmark")       o.benchmark = true;
        else if (a == "--vdf-test")        o.vdf_test = true;
        else if (a == "--vdf-tick")        { if (!need_value(i, argc, "--vdf-tick")) return false; o.vdf_tick = std::strtoull(argv[++i], nullptr, 10); }
        else if (a == "--vdf-vector")      { if (!need_value(i, argc, "--vdf-vector")) return false; o.vdf_vector = argv[++i]; }
        else if (a == "--canary-test")     { if (!need_value(i, argc, "--canary-test")) return false; o.canary_test = argv[++i]; }
        else if (a == "--canary-ref")      { if (!need_value(i, argc, "--canary-ref")) return false; o.canary_ref = argv[++i]; }
        else if (a == "--canary-out")      { if (!need_value(i, argc, "--canary-out")) return false; o.canary_out = argv[++i]; }
        else if (a == "--slots")           { if (!need_value(i, argc, "--slots")) return false; o.slots = std::atoi(argv[++i]); o.slots_set = true; }
        else if (a == "--workers")         { if (!need_value(i, argc, "--workers")) return false; o.workers = std::atoi(argv[++i]); }
        // A non-positive --groups means "auto", not "one group". Shell wrappers
        // can pass 0 by accident: GROUPS is a bash BUILT-IN array (the caller's
        // group ids), so an env var of that name is silently replaced by "0"
        // and `--groups ${GROUPS}` becomes `--groups 0`.
        else if (a == "--groups")          { if (!need_value(i, argc, "--groups")) return false; o.groups = std::atoi(argv[++i]); o.groups_set = o.groups > 0; }
        // Only the verified Q8 profile enables layer splitting.
        else if (a == "--kv-cache") { if (!need_value(i, argc, "--kv-cache")) return false; o.kv_cache = argv[++i]; }
        else if (a == "--q8")              { o.q8 = true; }
        else if (a == "--split-model")     { o.split_model = true; }
        else if (a == "--split-rows")      { o.split_model = true; o.split_rows = true; }
        else if (a == "--egress-base")     { if (!need_value(i, argc, "--egress-base")) return false; o.egress_base = std::atoi(argv[++i]); }
        else if (a == "--ctx")             { if (!need_value(i, argc, "--ctx")) return false; o.ctx_per_slot = std::atoi(argv[++i]); o.ctx_set = true; }
        else if (a == "--api-bind")        { if (!need_value(i, argc, "--api-bind")) return false; o.api_bind = argv[++i]; }
        else if (a == "--no-color")        o.no_color = true;
        else if (a == "--precheck")        { if (!need_value(i, argc, "--precheck")) return false; o.precheck_mode = argv[++i]; }
        else if (a.rfind("--precheck=", 0) == 0) o.precheck_mode = a.substr(11);
        else if (a == "--precheck-gates")  { if (!need_value(i, argc, "--precheck-gates")) return false; o.precheck_gates = argv[++i]; }
        else if (a.rfind("--precheck-gates=", 0) == 0) o.precheck_gates = a.substr(17);
        else if (eq("-o", "--pool"))       { if (!need_value(i, argc, "-o")) return false; o.pool = argv[++i]; o.pools.push_back(o.pool); }
        else if (eq("-u", "--user"))       { if (!need_value(i, argc, "-u")) return false; o.user = argv[++i]; }
        else if (eq("-p", "--pass"))       { if (!need_value(i, argc, "-p")) return false; o.pass = argv[++i]; }
        else if (eq("-d", "--devices"))    { if (!need_value(i, argc, "-d")) return false; o.devices = argv[++i]; }
        else if (a == "--model")           { if (!need_value(i, argc, "--model")) return false; o.model_path = argv[++i]; }
        else if (a == "--log-interval")    { if (!need_value(i, argc, "--log-interval")) return false; o.log_interval = std::atoi(argv[++i]); }
        else if (a == "--cclock")          { if (!need_value(i, argc, "--cclock")) return false; o.tuning.core_offset_mhz = std::atoi(argv[++i]); }
        else if (a == "--mclock")          { if (!need_value(i, argc, "--mclock")) return false; o.tuning.mem_offset_mhz = std::atoi(argv[++i]); }
        else if (a == "--lock-core")       { if (!need_value(i, argc, "--lock-core")) return false; o.tuning.lock_core_mhz = std::atoi(argv[++i]); }
        else if (a == "--pl")              { if (!need_value(i, argc, "--pl")) return false; o.tuning.power_limit_w = std::atoi(argv[++i]); }
        else if (a == "--fan")             { if (!need_value(i, argc, "--fan")) return false; o.tuning.fan_pct = std::atoi(argv[++i]); }
        else {
            std::fprintf(stderr, "error: unknown option '%s' (try --help)\n", a.c_str());
            return false;
        }
    }
    return true;
}

std::string human_bytes(size_t b) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f GB", double(b) / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

// SRBMiner-style launch table: everything a rig operator checks first —
// what was recognized, and what state each card is in RIGHT NOW.
void print_device_table(const meow::DeviceManager& dm) {
    std::printf("%s--------------------------------------------------------------------------------%s\n", C_C(), C_0());
    std::printf("  %-3s %-24s %-18s %8s %6s %5s %6s %10s %10s\n",
                "GPU", "Name", "Architecture", "VRAM", "Temp", "Fan", "Power", "Core", "Memory");
    for (const auto& d : dm.devices()) {
        const auto t = dm.telemetry(d.index);
        char temp[16] = "-", fan[16] = "-", pw[16] = "-", core[16] = "-", mem[16] = "-";
        if (t.valid) {
            if (t.temp_c     >= 0) std::snprintf(temp, sizeof(temp), "%dC",   t.temp_c);
            if (t.fan_pct    >= 0) std::snprintf(fan,  sizeof(fan),  "%d%%",  t.fan_pct);
            if (t.power_w    >= 0) std::snprintf(pw,   sizeof(pw),   "%dW",   t.power_w);
            if (t.clock_core >= 0) std::snprintf(core, sizeof(core), "%dMHz", t.clock_core);
            if (t.clock_mem  >= 0) std::snprintf(mem,  sizeof(mem),  "%dMHz", t.clock_mem);
        }
        std::printf("  %-3d %s%-24s%s %-18s %8s %6s %5s %6s %10s %10s\n",
                    d.index, C_B(), d.name.c_str(), C_0(),
                    meow::DeviceManager::sm_arch_name(d.sm_major, d.sm_minor).c_str(),
                    human_bytes(d.vram_total).c_str(), temp, fan, pw, core, mem);
    }
    std::printf("%s--------------------------------------------------------------------------------%s\n\n", C_C(), C_0());
}

void print_telemetry(const meow::DeviceManager& dm) {
    std::printf("  %-3s %-6s %-6s %-6s %-9s %-9s %-6s %s\n",
                "GPU", "temp", "fan", "power", "core", "mem", "util", "vram");
    for (const auto& d : dm.devices()) {
        const auto t = dm.telemetry(d.index);
        if (!t.valid) {
            std::printf("  %-3d %s\n", d.index, "telemetry unavailable (no NVML)");
            continue;
        }
        char temp[16], fan[16], pw[16], core[16], mem[16], util[16], vram[24];
        std::snprintf(temp, sizeof(temp), t.temp_c >= 0 ? "%dC" : "-", t.temp_c);
        std::snprintf(fan,  sizeof(fan),  t.fan_pct >= 0 ? "%d%%" : "-", t.fan_pct);
        std::snprintf(pw,   sizeof(pw),   t.power_w >= 0 ? "%dW" : "-", t.power_w);
        std::snprintf(core, sizeof(core), t.clock_core >= 0 ? "%dMHz" : "-", t.clock_core);
        std::snprintf(mem,  sizeof(mem),  t.clock_mem >= 0 ? "%dMHz" : "-", t.clock_mem);
        std::snprintf(util, sizeof(util), t.util_gpu >= 0 ? "%d%%" : "-", t.util_gpu);
        std::snprintf(vram, sizeof(vram), "%s", human_bytes(t.vram_used).c_str());
        std::printf("  %-3d %-6s %-6s %-6s %-9s %-9s %-6s %s\n",
                    d.index, temp, fan, pw, core, mem, util, vram);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT,  on_signal);
    std::signal(SIGTERM, on_signal);

    Options o;
    if (!parse_args(argc, argv, o)) return 2;
    g_color = !o.no_color && ::isatty(1);

    // Pre-submit check: --precheck beats MEOW_PRECHECK beats the build default.
    meow::precheck::Mode pc_mode = meow::precheck::Mode::On;
    {
        std::string m = o.precheck_mode;
        if (m.empty()) if (const char* e = std::getenv("MEOW_PRECHECK")) m = e;
        if (m.empty()) m = MEOW_PRECHECK_DEFAULT_MODE;
        if (!meow::precheck::parse_mode(m, pc_mode)) {
            std::fprintf(stderr, "error: --precheck must be on, shadow or off (got '%s')\n", m.c_str());
            return 2;
        }
    }
    uint32_t pc_gates = meow::precheck::implemented_gates();
    {
        std::string g = o.precheck_gates;
        if (g.empty()) if (const char* e = std::getenv("MEOW_PRECHECK_GATES")) g = e;
        std::string gerr;
        if (!g.empty() && !meow::precheck::parse_gates(g, pc_gates, gerr)) {
            std::fprintf(stderr, "error: --precheck-gates: %s\n", gerr.c_str());
            return 2;
        }
    }
    const bool pc_unavailable = pc_mode != meow::precheck::Mode::Off && !meow::precheck::available();
    if (pc_unavailable) pc_mode = meow::precheck::Mode::Off;

    std::printf("%s%s+------------------------------------------------------------+%s\n", C_C(), C_B(), C_0());
    std::printf("%s%s|  supr-meow-tsc %-8s        TensorCash (TSC) GPU miner  |%s\n", C_C(), C_B(), kVersion, C_0());
    std::printf("%s%s|  algorithm: proof-of-inference (LLM transcript + VDF)      |%s\n", C_C(), C_B(), C_0());
    std::printf("%s%s+------------------------------------------------------------+%s\n", C_C(), C_B(), C_0());
    if (pc_unavailable)
        std::printf("precheck: unavailable in this build (compiled out); every proof is submitted unchecked\n");
    else if (pc_mode == meow::precheck::Mode::Off)
        std::printf("precheck: off — every proof is submitted unchecked\n");
    else
        std::printf("precheck: %s, gates %s, rules %s\n", meow::precheck::mode_name(pc_mode),
                    meow::precheck::gates_string(pc_gates).c_str(), meow::precheck::rules_version());

    meow::DeviceManager dm;
    std::string err;
    if (!dm.init(o.devices, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    print_device_table(dm);

    if (o.list_devices) return 0;

    // Tuning before anything else, so the cards are in their intended state
    // before load arrives.
    const bool want_tuning =
        o.tuning.core_offset_mhz != meow::DeviceTuning::UNSET ||
        o.tuning.mem_offset_mhz  != meow::DeviceTuning::UNSET ||
        o.tuning.power_limit_w   != meow::DeviceTuning::UNSET ||
        o.tuning.fan_pct         != meow::DeviceTuning::UNSET ||
        o.tuning.lock_core_mhz   != meow::DeviceTuning::UNSET;
    if (want_tuning) {
        for (const auto& d : dm.devices()) {
            std::string terr;
            if (!dm.apply_tuning(d.index, o.tuning, terr)) {
                // Not fatal: a rig that cannot set a fan must still mine.
                std::fprintf(stderr, "warning: GPU %d tuning: %s\n", d.index, terr.c_str());
            } else {
                std::printf("  GPU %d tuned\n", d.index);
            }
        }
        std::printf("\n");
    }

    if (!o.vdf_vector.empty()) {
        // Cross-implementation pinning vector (canary-jobs stage 2): given a
        // parent hash, print the EXACT serialized VDF bytes this miner folds
        // into every u-value at the normative tick (1000). Another chiavdf
        // build must reproduce this byte-for-byte or transcript precompute
        // is impossible — Wesolowski y is deterministic, but proof
        // serialization is an implementation detail until pinned.
        if (o.vdf_vector.size() != 64) {
            std::fprintf(stderr, "error: --vdf-vector needs a 64-hex parent hash\n");
            return 2;
        }
        std::vector<uint8_t> parent;
        for (size_t i = 0; i + 1 < o.vdf_vector.size(); i += 2)
            parent.push_back((uint8_t)std::stoul(o.vdf_vector.substr(i, 2), nullptr, 16));
        const uint64_t tick = 1000;   // normative (CANARY-JOBS-SPEC §10)
        const auto proof = meow::Vdf::prove(parent, tick);
        if (proof.empty()) { std::fprintf(stderr, "error: VDF prove failed\n"); return 1; }
        std::printf("parent  = %s\ntick    = %llu\nvdf_len = %zu bytes\nvdf     = %s\n",
                    o.vdf_vector.c_str(), (unsigned long long)tick, proof.size(),
                    meow::Vdf::to_hex(proof).c_str());
        return 0;
    }

    if (!o.canary_ref.empty()) {
        // Reference-table generator (CANARY-JOBS-SPEC, pool-side automation):
        // for every w in [0, wmax) derive the prompt, run the prompt pass in
        // BATCHES, and emit one JSONL record per w with the step-0 top-64
        // (ids + bf16-snapped values, §4.1 tie rule). This binary IS the
        // reference implementation — the same engine, snap and sort that
        // mine — so on the same GPU arch the table matches compliant miners
        // bit-for-bit, and the chain's Σ_err envelope covers the rest.
        const auto colon = o.canary_ref.rfind(':');
        if (colon == std::string::npos) {
            std::fprintf(stderr, "error: --canary-ref wants <seed64hex>:<wmax>\n"); return 2;
        }
        std::vector<uint8_t> seed;
        const std::string seed_hex = o.canary_ref.substr(0, colon);
        if (!meow::canary_parse_seed(seed_hex, seed)) {
            std::fprintf(stderr, "error: bad seed hex\n"); return 2;
        }
        const uint32_t wmax = (uint32_t)std::strtoul(o.canary_ref.c_str() + colon + 1, nullptr, 10);
        if (wmax == 0) { std::fprintf(stderr, "error: wmax must be > 0\n"); return 2; }

        meow::EngineConfig ec;
        ec.model_path = o.model_path;
        ec.slots_per_device = std::max(1, o.slots);
        ec.devices.push_back(dm.devices()[0].index);
        meow::InferenceEngine engine;
        std::string eerr;
        if (!engine.load(ec, eerr, nullptr)) { std::fprintf(stderr, "error: %s\n", eerr.c_str()); return 1; }
        const int n_vocab = engine.n_vocab();
        constexpr int kTopK = 64;

        const std::string out_path = !o.canary_out.empty() ? o.canary_out
            : "canary-ref-" + seed_hex.substr(0, 8) + ".jsonl";
        FILE* out = std::fopen(out_path.c_str(), "w");
        if (!out) { std::fprintf(stderr, "error: cannot open %s\n", out_path.c_str()); return 1; }
        {
            nlohmann::json hdr;
            hdr["format"]    = "supr-meow-tsc canary-ref v1";
            hdr["generator"] = std::string("supr-meow-tsc/") + kVersion;
            hdr["model"]     = o.model_path;
            hdr["n_vocab"]   = n_vocab;
            hdr["seed"]      = seed_hex;
            hdr["wmax"]      = wmax;
            hdr["top_k"]     = kTopK;
            hdr["snap"]      = "bf16";
            hdr["tie_rule"]  = "desc value, ties asc token id (spec 4.1)";
            std::fprintf(out, "%s\n", hdr.dump().c_str());
        }

        const int S = ec.slots_per_device;
        uint32_t done = 0;
        const auto tgen0 = std::chrono::steady_clock::now();
        for (uint32_t w0 = 0; w0 < wmax; w0 += (uint32_t)S) {
            const int batch = (int)std::min<uint32_t>((uint32_t)S, wmax - w0);
            std::vector<std::vector<int32_t>> prompts;
            prompts.reserve(batch);
            for (int b = 0; b < batch; ++b)
                prompts.push_back(meow::canary_derive_prompt(seed, w0 + (uint32_t)b, n_vocab));
            bool captured = false;
            engine.generate_windows_stepwise_tok(0, prompts,
                [&](const std::vector<const float*>& all, const float*, int nv,
                    const std::vector<std::vector<int64_t>>&, std::vector<int>&) -> bool {
                    for (int b = 0; b < batch; ++b) {
                        std::vector<std::pair<float,int>> v(nv);
                        for (int i = 0; i < nv; ++i) {
                            uint32_t x; std::memcpy(&x, &all[b][i], 4);
                            x = (x + (0x00007FFFu + ((x >> 16) & 1u))) & 0xFFFF0000u;
                            float sv; std::memcpy(&sv, &x, 4);
                            v[i] = { sv, i };
                        }
                        std::partial_sort(v.begin(), v.begin() + kTopK, v.end(),
                            [](const auto& a, const auto& c){
                                if (a.first != c.first) return a.first > c.first;
                                return a.second < c.second;
                            });
                        nlohmann::json rec;
                        rec["w"]   = w0 + (uint32_t)b;
                        rec["key"] = meow::canary_prompt_key(prompts[b]);
                        nlohmann::json idx = nlohmann::json::array();
                        nlohmann::json val = nlohmann::json::array();
                        for (int k = 0; k < kTopK; ++k) { idx.push_back(v[k].second); val.push_back(v[k].first); }
                        rec["idx"] = std::move(idx);
                        rec["val"] = std::move(val);
                        std::fprintf(out, "%s\n", rec.dump().c_str());
                    }
                    captured = true;
                    return false;   // step 0 is all we need
                }, eerr);
            if (!captured) {
                std::fprintf(stderr, "error at w=%u: %s\n", w0, eerr.c_str());
                std::fclose(out);
                return 1;
            }
            done += (uint32_t)batch;
            if ((w0 / (uint32_t)S) % 50 == 0) {
                const double el = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - tgen0).count();
                std::fprintf(stderr, "  %u/%u (%.0f w/s)\n", done, wmax, el > 0 ? done / el : 0.0);
            }
        }
        std::fclose(out);
        const double el = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tgen0).count();
        std::printf("wrote %u records to %s in %.1fs\n", done, out_path.c_str(), el);
        return 0;
    }

    if (!o.canary_test.empty()) {
        // Validate the canary derivation + model + bf16 snap + tie-rule sort
        // end-to-end against the spec's test vectors (§9 / §9.1): derive the
        // prompt for (seed, w), run the prompt pass, print step-0 top-10.
        const auto colon = o.canary_test.rfind(':');
        if (colon == std::string::npos) {
            std::fprintf(stderr, "error: --canary-test wants <seed64hex>:<w>\n"); return 2;
        }
        std::vector<uint8_t> seed;
        if (!meow::canary_parse_seed(o.canary_test.substr(0, colon), seed)) {
            std::fprintf(stderr, "error: bad seed hex\n"); return 2;
        }
        const uint32_t w = (uint32_t)std::strtoul(o.canary_test.c_str() + colon + 1, nullptr, 10);
        meow::EngineConfig ec;
        ec.model_path = o.model_path;
        ec.slots_per_device = 1;
        ec.devices.push_back(dm.devices()[0].index);
        meow::InferenceEngine engine;
        std::string eerr;
        if (!engine.load(ec, eerr, nullptr)) { std::fprintf(stderr, "error: %s\n", eerr.c_str()); return 1; }
        const auto toks = meow::canary_derive_prompt(seed, w, engine.n_vocab());
        std::printf("w=%u tokens[0:8] = [", w);
        for (int i = 0; i < 8; ++i) std::printf("%s%d", i ? ", " : "", toks[i]);
        std::printf("]\n");
        bool printed = false;
        engine.generate_windows_stepwise_tok(0, {toks},
            [&](const std::vector<const float*>& all, const float*, int n_vocab,
                const std::vector<std::vector<int64_t>>&, std::vector<int>&) -> bool {
                // Snap to bf16 and sort by the NORMATIVE rule (§4.1):
                // descending value, ties by ascending token id.
                std::vector<std::pair<float,int>> v(n_vocab);
                for (int i = 0; i < n_vocab; ++i) {
                    uint32_t x; std::memcpy(&x, &all[0][i], 4);
                    x = (x + (0x00007FFFu + ((x >> 16) & 1u))) & 0xFFFF0000u;
                    float sv; std::memcpy(&sv, &x, 4);
                    v[i] = { sv, i };
                }
                std::partial_sort(v.begin(), v.begin() + 10, v.end(),
                    [](const auto& a, const auto& b){
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                std::printf("step0 idx[0:10] = [");
                for (int i = 0; i < 10; ++i) std::printf("%s%d", i ? ", " : "", v[i].second);
                std::printf("]\nstep0 val[0:10] = [");
                for (int i = 0; i < 10; ++i) std::printf("%s%g", i ? ", " : "", v[i].first);
                std::printf("]\n");
                printed = true;
                return false;   // one step is all we need — abort the window
            }, eerr);
        return printed ? 0 : 1;
    }

    if (o.vdf_test) {
        std::printf("VDF self-test (chiavdf, 1024-bit discriminant)\n");
        const auto t0 = std::chrono::steady_clock::now();
        std::string verr;
        const bool ok = meow::Vdf::self_test(verr, 1000);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!ok) { std::fprintf(stderr, "  FAILED: %s\n", verr.c_str()); return 1; }
        std::printf("  prove+verify of 1000 iterations in %.0f ms\n", ms);
        std::printf("  wrong-challenge rejection: ok\n");
        // The chain relays blocks carrying LOW VDF ticks lazily, and a lazily
        // relayed block can be orphaned. Ticks cost wall clock only once per
        // parent (per block), not per window, so the sensible tick is "as high
        // as propagates promptly". Measure so that choice is informed.
        std::printf("\n  tick cost (paid ONCE per new block, not per window):\n");
        for (const uint64_t t : {1000ull, 10000ull, 100000ull, 315000ull, 1000000ull}) {
            const auto a0 = std::chrono::steady_clock::now();
            const auto proof = meow::Vdf::prove(std::vector<uint8_t>(32, 0x11), t);
            const auto a1 = std::chrono::steady_clock::now();
            const double pms = std::chrono::duration<double, std::milli>(a1 - a0).count();
            std::printf("    %8llu ticks -> %8.0f ms  %s\n",
                        (unsigned long long)t, pms, proof.empty() ? "FAILED" : "ok");
        }
        std::printf("  VDF ready\n");
        return 0;
    }

    if (o.benchmark) {
        meow::EngineConfig ec;
        ec.model_path       = o.model_path;
        ec.slots_per_device = o.slots;
        ec.workers_per_device = std::max(1, o.workers);
        for (const auto& d : dm.devices()) ec.devices.push_back(d.index);

        meow::InferenceEngine engine;
        std::string eerr;
        std::printf("loading %s\n", ec.model_path.c_str());
        if (!engine.load(ec, eerr, [](const std::string& m){ std::printf("  %s\n", m.c_str()); std::fflush(stdout); })) {
            std::fprintf(stderr, "error: %s\n", eerr.c_str());
            return 1;
        }
        std::printf("  vocabulary: %d tokens\n\nrunning %d window(s) per GPU…\n", engine.n_vocab(), 2);
        const auto st = engine.benchmark(2, eerr);
        if (st.empty()) { std::fprintf(stderr, "error: %s\n", eerr.c_str()); return 1; }
        std::printf("\n  %-5s %10s %10s %12s\n", "GPU", "tokens", "seconds", "tok/s");
        double total = 0;
        for (const auto& s2 : st) {
            std::printf("  %-5d %10llu %10.1f %12.1f\n", s2.device,
                        (unsigned long long)s2.tokens, s2.seconds, s2.tokens_per_s);
            total += s2.tokens_per_s;
        }
        std::printf("  %-5s %10s %10s %12.1f  (aggregate)\n\n", "all", "", "", total);
        dm.restore_all();
        return 0;
    }

    if (o.protocol_test || !o.dry_run) {
        if (o.pools.empty() || o.user.empty()) {
            std::fprintf(stderr,
                "error: -o and -u are required (use --list-devices or --dry-run otherwise)\n");
            return 2;
        }
        std::vector<meow::PoolUrl> urls;
        for (const auto& raw : o.pools) {
            meow::PoolUrl u; std::string perr;
            if (!meow::PoolUrl::parse(raw, u, perr)) {
                std::fprintf(stderr, "error: %s\n", perr.c_str());
                return 2;
            }
            urls.push_back(u);
        }

        meow::StratumClient client;
        std::atomic<int> jobs{0};
        // Job state must exist BEFORE the client starts: the pool sends the
        // first job during the handshake, and a callback installed afterwards
        // would miss it — leaving the miner idle until the next block.
        std::mutex jm;
        meow::PoolJob   cur_job;
        meow::PoolModel cur_model;
        std::atomic<bool> job_dirty{false};

        // Per-GPU share/window counters, indexed by position in dm.devices().
        // The stratum `tag` carries the CUDA device index through submit().
        constexpr int kMaxGpus = 16;
        struct GpuCounters {
            std::atomic<uint64_t> windows{0}, accepted{0}, rejected{0}, stale{0};
            std::atomic<uint64_t> rate_milli{0};    // rolling PoI/s * 1000 (reporter-fed)
            std::atomic<uint64_t> acc_pending{0};   // accepts not yet printed
            std::atomic<int64_t>  acc_last_print{0};// steady ms of last accept line
        };
        static GpuCounters gpu_stats[kMaxGpus];
        auto gpu_slot = [&](int cuda_index) -> int {
            const auto& devs = dm.devices();
            for (size_t i = 0; i < devs.size() && i < kMaxGpus; ++i)
                if (devs[i].index == cuda_index) return static_cast<int>(i);
            return 0;
        };

        meow::StratumCallbacks cb;
        cb.on_log = [](const std::string& m) {
            std::printf("[%s] %s\n", timestamp_now().c_str(), m.c_str()); std::fflush(stdout);
        };
        cb.on_model = [&](const meow::PoolModel& m) {
            { std::lock_guard<std::mutex> lk(jm); cur_model = m; }
            std::printf("[%s] %spool model:%s %s@%.12s  difficulty %llu  precision %s\n",
                        timestamp_now().c_str(), C_C(), C_0(),
                        m.name.c_str(), m.commit.c_str(),
                        (unsigned long long)m.difficulty, m.precision.c_str());
            std::fflush(stdout);
        };
        cb.on_target = [](const std::string& t) {
            // The number a human debugs vardiff with, plus the raw target for
            // when the number is not enough.
            const double diff = target_to_difficulty(t);
            std::printf("[%s] %spool sets new difficulty: %s%s (share target %.16s…)\n",
                        timestamp_now().c_str(), C_Y(),
                        human_difficulty(diff).c_str(), C_0(), t.c_str());
            std::fflush(stdout);
        };
        cb.on_job = [&](const meow::PoolJob& j) {
            { std::lock_guard<std::mutex> lk(jm); cur_job = j; job_dirty = true; }
            if (!j.pool_vdf.empty()) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    std::printf("[%s] %spool-issued VDF ACTIVE%s — using the job's proof "
                                "(tick %llu), not proving locally\n",
                                timestamp_now().c_str(), C_C(), C_0(),
                                (unsigned long long)(j.pool_vdf_tick ? j.pool_vdf_tick : 1000));
            }
            const int pv = meow::proof_version_for_job(j.proof_version, j.height);
            std::printf("[%s] new job %s  height %llu  proof v%d%s  %s\n",
                        timestamp_now().c_str(), j.job_id.c_str(),
                        (unsigned long long)j.height, pv,
                        j.proof_version ? "" : " (by height)",
                        j.clean ? "(clean — parent changed)" : "(continue)");
            std::fflush(stdout);
            jobs++;
        };
        cb.on_submit_result = [&](bool ok, int code, const std::string& msg, int tag) {
            auto& gs = gpu_stats[gpu_slot(tag)];
            if (ok) {
                gs.accepted++;
                // Coalesce: at high share rates (easy targets) one line per
                // share floods the log — fold bursts into "x N", max one
                // accept line per GPU per second. Rejections always print.
                const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                const uint64_t pending = gs.acc_pending.fetch_add(1) + 1;
                int64_t last = gs.acc_last_print.load();
                if (now_ms - last >= 1000 &&
                    gs.acc_last_print.compare_exchange_strong(last, now_ms)) {
                    gs.acc_pending.fetch_sub(pending);
                    if (pending > 1)
                        std::printf("[%s] %sshare accepted%s x%llu [GPU %d]\n",
                                    timestamp_now().c_str(), C_G(), C_0(),
                                    (unsigned long long)pending, tag);
                    else
                        std::printf("[%s] %sshare accepted%s [GPU %d]\n",
                                    timestamp_now().c_str(), C_G(), C_0(), tag);
                }
            } else if (code == 21) {
                gs.stale++;
                std::printf("[%s] %sstale share%s [GPU %d] — job not found (normal at block change)\n",
                            timestamp_now().c_str(), C_Y(), C_0(), tag);
            } else {
                gs.rejected++;
                std::printf("[%s] %sshare REJECTED%s [GPU %d] — %s\n",
                            timestamp_now().c_str(), C_R(), C_0(), tag, msg.c_str());
            }
            std::fflush(stdout);
        };

        const std::string user_agent = std::string("supr-meow-tsc/") + kVersion +
            (o.q8 ? (o.kv_cache == "f16" ? "" : "-experimental") : "-legacy");
        client.configure(urls, o.user, o.pass, user_agent, cb);
        std::printf("connecting to %s as %s\n\n", urls[0].raw.c_str(), o.user.c_str());
        if (!client.start()) { std::fprintf(stderr, "error: cannot start pool client\n"); return 1; }

        if (o.protocol_test) {
            std::printf("protocol test — Ctrl-C to stop\n\n");
            while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const auto st = client.stats();
            std::printf("\n%d job(s) received, %llu reconnect(s)\n",
                        jobs.load(), (unsigned long long)st.reconnects);
            client.stop();
            dm.restore_all();
            return 0;
        }

        // The F16-cache profile passed repeated offline and live full replay.
        // The older Q8-cache split and legacy splitting remain restricted.
        if (o.q8) {
            std::string profile_error;
            std::printf("Verifying Q8 model SHA-256...\n"); std::fflush(stdout);
            if (!meow::verify_q8_model(o.model_path, profile_error)) {
                std::fprintf(stderr, "error: %s\n", profile_error.c_str()); return 2;
            }
            if (o.kv_cache != "q8_0" && o.kv_cache != "f16") {
                std::fprintf(stderr,"error: --kv-cache must be q8_0 or f16\n"); return 2;
            }
            const auto& cards = dm.devices();
            const auto min_card = std::min_element(cards.begin(), cards.end(),
                [](const auto& a,const auto& b){ return a.vram_total < b.vram_total; });
            const size_t gib = size_t(1) << 30;
            // Board totals are slightly below the marketed GiB capacity.
            const size_t memory_gib = (min_card->vram_total + gib-1) / gib;
            if (memory_gib < 12) o.split_model = true;
            if (o.split_rows || o.workers != 1) {
                std::fprintf(stderr,"error: --q8 requires layer splitting and one context per device/group\n"); return 2;
            }
            if (o.split_model) {
                const char* testing = std::getenv("MEOW_Q8_SPLIT_TESTING");
                if (o.kv_cache != "f16" && (!testing || std::strcmp(testing,"1") != 0)) {
                    std::fprintf(stderr,"error: Q8-cache splitting failed live full replay; use the default F16 cache or MEOW_Q8_SPLIT_TESTING=1 for diagnostics\n");
                    return 2;
                }
                if (cards.size()%2 || memory_gib < 8) {
                    std::fprintf(stderr,"error: --q8 split requires complete pairs of matching GPUs with at least 8 GiB each\n"); return 2;
                }
                for (size_t i=0;i<cards.size();i+=2) {
                    if (cards[i].name != cards[i+1].name || (cards[i].vram_total + gib-1)/gib != (cards[i+1].vram_total + gib-1)/gib) {
                        std::fprintf(stderr,"error: select matching adjacent GPU pairs with -d\n"); return 2;
                    }
                }
            }
            // Large-memory cards (64 GiB and up: RTX PRO 6000, A100/H100 80 GB,
            // H200, B200, unlocked CMP 170HX) take the build's sequence limit.
            // Selected by memory class, not by product name, so a card of the
            // class that was never measured gets the same profile. Measured on
            // 8x RTX PRO 6000 96 GB, all cards at once, live pool: 384 slots
            // 28.5, 448 29.6, 480 29.5, 512 30.7-30.9 windows/s per card; 512
            // slots use 38 GiB. Above 512 the curve is flat (a 1024-sequence
            // build: 512 30.0, 640 30.8, 768 31.0, 1024 31.6) because the step
            // time grows with the batch: the card is compute-bound there. Two
            // miners on one card gave 2 x 14.5.
            const bool large_memory = !o.split_model && memory_gib >= 64;
            const int default_slots = o.kv_cache == "f16"
                ? (o.split_model ? 128 : large_memory ? 512 : memory_gib >= 32 ? 480 : memory_gib >= 24 ? 288 : memory_gib >= 16 ? 128 : 48)
                : (o.split_model ? 128 : memory_gib >= 24 ? 512 : memory_gib >= 16 ? 256 : 96);
            if (!o.slots_set) o.slots = default_slots;
            // One sampler thread per group. Hosts with many cores per card
            // (datacenter nodes) halve the streams per thread; small hosts
            // keep 12 so the threads of several cards do not outnumber cores.
            const unsigned cores = std::thread::hardware_concurrency();
            const bool many_cores = cores >= 32u * static_cast<unsigned>(cards.size());
            if (!o.groups_set) o.groups = o.split_model ? 4 : (large_memory && many_cores ? 24 : 12);
            if (large_memory)
                std::printf("Platform: large-memory GPU (%zu GiB, %s) -> datacenter profile\n", memory_gib,
                            meow::DeviceManager::sm_arch_name(min_card->sm_major, min_card->sm_minor).c_str());
            if (!o.ctx_set) o.ctx_per_slot = 320;
            if (o.slots < 1 || o.slots > 512 || o.ctx_per_slot < 320) {
                std::fprintf(stderr,"error: --q8 requires 1..512 slots and at least 320 context tokens\n"); return 2;
            }
            o.slots_set = o.groups_set = true;
            for (const char* flag : {"MEOW_BF16_HIST", "MEOW_CENTRAL_HIST", "MEOW_COMPACT_CDF", "MEOW_KV_SINGLE_UBATCH", "MEOW_BF16_GRAPH"})
                ::setenv(flag,"1",1);
            ::setenv("MEOW_BF16_LINEAR_OUTPUTS","0",1);
            ::setenv("MEOW_DOUBLE_BUFFER","0",1);
            ::setenv("MEOW_F16_KV_PAD64",o.kv_cache == "f16" ? "1" : "0",1);
            ::setenv("MEOW_KV_PAD64",o.split_model || memory_gib < 32 ? "1" : "0",1);
            ::setenv("MEOW_SPLIT_DEVICE_LOGITS",o.split_model ? "1" : "0",1);
            std::printf("Q8 profile: %d slots, %d groups, %d context tokens, %s KV%s\n",o.slots,o.groups,o.ctx_per_slot,o.kv_cache.c_str(),
                        o.split_model ? ", independent GPU pairs, fresh context per batch" : "");
        }
        if (o.split_model && !o.q8) {
            std::fprintf(stderr,"error: legacy split inference is disabled after full-replay failures; use --q8 with the verified model\n");
            return 2;
        }
        {
            std::vector<const meow::DeviceInfo*> too_old;
            for (const auto& d : dm.devices())
                if (d.sm_major < 8) too_old.push_back(&d);
            if (!too_old.empty()) {
                std::fprintf(stderr,
                    "\nerror: this GPU cannot mine TensorCash — it has no bf16 support.\n\n");
                for (const auto* d : too_old)
                    std::fprintf(stderr, "         GPU %d  %s  (%s)\n", d->index, d->name.c_str(),
                                 meow::DeviceManager::sm_arch_name(d->sm_major, d->sm_minor).c_str());
                std::fprintf(stderr,
                    "\n       TSC proofs declare bf16 as their compute precision and the network's\n"
                    "       verifier checks it, so a card without bf16 hardware produces shares that\n"
                    "       are always rejected. This is a chain rule: no flag, setting or future\n"
                    "       version changes it.\n\n"
                    "       You need an NVIDIA GPU of the Ampere generation or newer (RTX 30-series,\n"
                    "       A-series, RTX 40/50-series, or datacentre A100/H100/B200).\n"
                    "       See docs/COMPATIBILITY.md.\n\n");
                std::fflush(stderr);
                return 2;
            }
        }

        // ---- real mining -------------------------------------------------
        // Auto-tune per GPU unless the user pinned values. The optimum is
        // hardware-specific in ways that are not guessable — see tuning.cpp
        // for the measured evidence behind each profile. This MUST run before
        // EngineConfig is filled in and before MEOW_DOUBLE_BUFFER is read:
        // the profile sizes the llama contexts, and a profile applied after
        // engine.load() leaves the contexts at the default slot count while
        // the sampler pool expects the tuned one ("bad stream count").
        if (!o.slots_set || !o.groups_set) {
            const auto& d0 = dm.devices().front();
            // In split mode the measured per-card profiles do NOT apply: they
            // assume a full model copy per GPU and size slots from one card's
            // VRAM. Here the model is spread over every card, so the budget is
            // the AGGREGATE minus a single copy. Feed the combined figure to
            // the same sizing logic and let it fall through to the VRAM-derived
            // path rather than matching, say, "RTX A6000 48GB" on a pair of
            // 12 GB cards that jointly have less usable room.
            size_t vram_for_tuning = d0.vram_total;
            if (o.split_model) {
                vram_for_tuning = 0;
                for (const auto& d : dm.devices()) vram_for_tuning += d.vram_total;
                // The sampler scratch (~0.6 GB at these slot counts) lands
                // ENTIRELY on the card holding the output tensor, not spread
                // like the model and KV. Sizing from the raw aggregate fills
                // that card and the scratch allocation then fails — measured:
                // 167 slots died with "scratch allocation failed" while 140
                // ran clean. Reserve 2 GiB so the logits card keeps room.
                const size_t reserve = size_t(2) << 30;
                vram_for_tuning = vram_for_tuning > reserve ? vram_for_tuning - reserve : 0;
            }
            const auto tp = meow::tuning_for(o.split_model ? -1 : (d0.sm_major * 10 + d0.sm_minor),
                                             vram_for_tuning, 0);
            if (!o.slots_set)  o.slots  = tp.slots;
            if (!o.groups_set) o.groups = tp.groups;
            // Make the PROFILE authoritative in both directions. Setting only
            // the "1" case left every profile's measured `false` unenforced,
            // so the bare binary fell through to the old default-on behaviour
            // while docker/entrypoint.sh and hiveos/h-run.sh both pinned it to
            // 0 — the wrappers masked it and only the standalone tarball broke.
            // That is not cosmetic: double-buffering allocates a SECOND KV
            // cache, and every slot count here is sized for one. A 2x 5080
            // split auto-tuned to 138 slots and then died with
            // "failed to allocate buffer for kv cache". overwrite=0 keeps an
            // explicit MEOW_DOUBLE_BUFFER from the environment winning.
            if (!o.double_buffer_set)
                ::setenv("MEOW_DOUBLE_BUFFER", tp.double_buffer ? "1" : "0", 0);
            std::printf("[%s] %sauto-tuned for %s%s: --slots %d --groups %d%s\n",
                        timestamp_now().c_str(), C_C(), tp.name, C_0(),
                        o.slots, o.groups, tp.double_buffer ? " (double-buffered)" : "");
            std::printf("      basis: %s\n", tp.evidence);
            std::fflush(stdout);
        }

        // Double-buffered decode is OPT-IN. The idea is that two window batches
        // alternate so the GPU never drains between sample steps, and it was
        // once the default — but it has since lost on every card measured,
        // because the second context pays the full weight read again to hide a
        // few ms of CPU sampler tail: 5090 19.5 -> 12.8, H200 39.9 -> 36.6,
        // H100 neutral at twice the VRAM. Every profile in tuning.cpp
        // accordingly sets double_buffer=false.
        //
        // Leaving it default-on was also a live bug: it allocates a SECOND KV
        // cache while every auto-tuned slot count is sized for one, so the
        // standalone binary could OOM at startup on a config the miner had just
        // chosen for itself. The wrappers hid it by pinning 0.
        //
        // MEOW_DOUBLE_BUFFER=1 (or a profile that asks for it) turns it on.
        const bool want_double = [](){
            const char* e = std::getenv("MEOW_DOUBLE_BUFFER");
            return e && *e == '1';
        }();
        meow::EngineConfig ec;
        ec.model_path       = o.model_path;
        ec.slots_per_device = o.slots;
        ec.ctx_per_slot     = o.ctx_per_slot;   // smaller KV => more slots fit
        ec.double_buffer    = want_double;
        ec.split_model      = o.split_model;
        ec.split_rows       = o.split_rows;
        if (o.q8) {
            ec.kv_cache_type = o.kv_cache;
            ec.ubatch = o.slots;
            // The windows of a batch share most of their prompt (measured: 35-38
            // of 37-42 tokens are identical in all sequences). Decode that prefix
            // once and copy its KV rows to the other sequences; only the tokens
            // that differ are decoded per sequence. Not for a model split over
            // two cards: with CUDA graphs that combination produced rejected
            // shares (v0.6.0), single cards did not. MEOW_PREFIX_PREFILL=0 turns
            // it off.
            {
                const char* pp = std::getenv("MEOW_PREFIX_PREFILL");
                ec.prefix_prefill = !o.split_model && !(pp && pp[0] == '0');
            }
            ec.gpu_embeddings = true;
            ec.refresh_split_context = o.split_model;
            ec.split_group_size = o.split_model ? 2 : 0;
        }
        for (const auto& d : dm.devices()) ec.devices.push_back(d.index);

        meow::InferenceEngine engine;
        std::string eerr;
        if (!engine.load(ec, eerr, [](const std::string& m){ std::printf("  %s\n", m.c_str()); std::fflush(stdout); })) {
            std::fprintf(stderr, "error: %s\n", eerr.c_str());
            client.stop();
            return 1;
        }
        {
            // The line an operator checks against the pool's announced model.
            const auto slash = o.model_path.rfind('/');
            std::printf("[%s] %smodel loaded:%s %s  (vocabulary %d, precision bf16)\n",
                        timestamp_now().c_str(), C_G(), C_0(),
                        slash == std::string::npos ? o.model_path.c_str()
                                                   : o.model_path.c_str() + slash + 1,
                        engine.n_vocab());
            std::fflush(stdout);
        }

        const int n_streams = std::max(1, o.slots);
        int n_groups = std::max(1, std::min(o.groups, n_streams));
        // The GPU sort takes at most 64 streams per group (flat combined-key
        // limit in pow_gpu_sort_and_stats_device_k). A group slice above that
        // cannot sort, so EVERY window fails — silently, until it was made to
        // report itself. Raise the group count to fit instead of mining at
        // zero: a slower-than-ideal group split beats no shares at all.
        if (const int min_groups = (n_streams + 63) / 64; n_groups < min_groups) {
            std::printf("[%s] %sgroups raised %d -> %d%s (a worker group sorts at most 64 of the %d slots)\n",
                        timestamp_now().c_str(), C_Y(), n_groups, min_groups, C_0(), n_streams);
            std::fflush(stdout);
            n_groups = min_groups;
        }

        // One SamplerPool per worker context (one llama context per device).
        // Each pool runs the per-stream sampler tail across n_groups threads,
        // each its own coordinator — this is what uses the idle cores. Egress
        // ports are partitioned so no two coordinators collide (they also key
        // the nonce partition): worker w, group g -> egress_base + w*64 + g.
        // --egress-base lets a SECOND process (one per GPU) claim a disjoint
        // range, e.g. GPU 0 at 47021 and GPU 1 at 48021, so the two processes'
        // loopback egress and nonce partitions never overlap.
        const int n_workers = engine.worker_count();
        std::vector<std::unique_ptr<meow::SamplerPool>> pools;    // batch A
        std::vector<std::unique_ptr<meow::SamplerPool>> pools_b;  // batch B (double-buffer)
        for (int w = 0; w < n_workers; ++w) {
            auto sp = std::make_unique<meow::SamplerPool>();
            if (!sp->init(n_streams, n_groups, o.egress_base + w * 64, engine.worker_sampler_device(w), eerr)) {
                std::fprintf(stderr, "error: %s\n", eerr.c_str());
                client.stop();
                return 1;
            }
            pools.push_back(std::move(sp));
            if (want_double) {
                // Its own coordinators, egress ports and nonce partition —
                // batch B is a fully independent set of windows.
                auto sb = std::make_unique<meow::SamplerPool>();
                if (!sb->init(n_streams, n_groups, o.egress_base + w * 64 + 32,
                              engine.worker_sampler_device(w), eerr)) {
                    std::fprintf(stderr, "error: %s\n", eerr.c_str());
                    client.stop();
                    return 1;
                }
                pools_b.push_back(std::move(sb));
            }
        }
        std::printf("  proof-of-inference ready — %d context(s) x %d sampler group(s) across %zu device(s)\n\n",
                    n_workers, n_groups, engine.config().devices.size());

        std::atomic<uint64_t> windows{0}, shares{0};
        // Shared across workers: reset by ANY worker completing a window, so it
        // counts "nothing on this box is making progress", not one bad thread.
        // At the 500 ms retry sleep this is a few minutes before giving up —
        // long enough to ride out a transient, short enough not to waste a
        // rental. See the abort in the mining loop.
        std::atomic<int> consecutive_failures{0};
        // MEOW_FAIL_ABORT=0 disables the abort (keep limping instead of exiting);
        // any positive value overrides the threshold.
        const int kFailAbort = [](){
            if (const char* e = std::getenv("MEOW_FAIL_ABORT")) {
                const int v = std::atoi(e);
                if (v >= 0) return v;
            }
            return 300;
        }();
        const auto t_start = std::chrono::steady_clock::now();
        // MEOW_FIXED_SALT pins the prompt salt so two processes generate an
        // identical prompt set — used to compare raw logits single-vs-split
        // deterministically. Random per process otherwise.
        const uint64_t prompt_salt = [](){
            const char* e = std::getenv("MEOW_FIXED_SALT");
            return e ? (uint64_t)std::strtoull(e, nullptr, 10) : (uint64_t)std::random_device{}();
        }();

        // Canary jobs (CANARY-JOBS-SPEC): w is a DENSE counter over
        // (session, seed) — ONE atomic across all streams and workers of this
        // connection, reset when the job's seed changes. Density from 0 is
        // what keeps the pool's precomputed range reachable; the single
        // counter is what prevents (seed, w) reuse across streams.
        std::atomic<uint32_t> canary_w{0};
        std::mutex            canary_mx;
        std::string           canary_seed_hex;   // seed the counter belongs to
        static std::atomic<bool> canary_announced{false};
        static std::atomic<bool> v5_announced{false};
        static std::mutex nonce_req_mx;
        static std::string nonce_req_job;   // last job we asked a replacement for

        // Dedicated submitter: base64/JSON-serializing ~120 KB proofs was
        // eating 0.7 s per window batch ON THE MINING THREAD. Shares are
        // handed off here and the GPU goes straight back to work.
        struct PendingShare { std::unique_ptr<meow::PoiShare> sh; int device; };
        std::mutex submit_mx;
        std::condition_variable submit_cv;
        std::deque<PendingShare> submit_q;
        bool producers_done = false; // guarded by submit_mx
        // With the pre-check on, K submitter threads each check a proof
        // (~0.1-0.3 s of CPU) before submitting it; with it off, one thread
        // submits exactly as v0.7.0 did.
        const int pc_threads = [&]() {
            if (pc_mode == meow::precheck::Mode::Off) return 1;
            if (const char* e = std::getenv("MEOW_PRECHECK_THREADS")) {
                const int v = std::atoi(e);
                if (v >= 1 && v <= 64) return v;
            }
            const int hw = static_cast<int>(std::thread::hardware_concurrency());
            return std::min(4, std::max(1, hw / 8));
        }();
        auto submit_loop = [&]{
            if (pc_mode != meow::precheck::Mode::Off) meow::precheck::ensure_float_environment();
            for (;;) {
                PendingShare ps;
                {
                    std::unique_lock<std::mutex> lk(submit_mx);
                    submit_cv.wait(lk, [&]{ return producers_done || !submit_q.empty(); });
                    if (submit_q.empty()) { if (producers_done) return; else continue; }
                    ps = std::move(submit_q.front());
                    submit_q.pop_front();
                }
                bool submit = true;
                if (pc_mode != meow::precheck::Mode::Off) {
                    meow::precheck::Verdict v;
                    if (ps.sh->proof_raw)
                        v = meow::precheck::evaluate(ps.sh->proof_raw->data(), ps.sh->proof_raw->size(), pc_gates, ps.sh->height);
                    else
                        v.reason = "raw proof bytes missing";
                    g_pc.checked++;
                    g_pc.us_total += static_cast<uint64_t>(v.ms * 1000.0);
                    // Ruleset-5 measurement, independent of the verdict (§4 R2/R3).
                    if (v.ruleset5) {
                        g_pc.r5_windows++;
                        if (v.ruleset5_tier_withheld) g_pc.r5_tier_withheld++;
                        if (v.price_r4_p && v.price_r5_p && v.price_r5_p > v.price_r4_p) g_pc.r5_price_raised++;
                    }
                    if (v.outcome == meow::precheck::Outcome::Reject) {
                        const bool drop = pc_mode == meow::precheck::Mode::On;
                        g_pc.rejected++;
                        g_pc.by_gate[static_cast<int>(v.gate)]++;
                        if (drop) { g_pc.dropped++; submit = false; }
                        std::printf("[%s] %s[precheck] %s%s [GPU %d] gate=%s hash=%s %.0fms: %s\n",
                                    timestamp_now().c_str(), drop ? C_Y() : C_C(),
                                    drop ? "dropped share" : "predicted RED (submitted, shadow)", C_0(),
                                    ps.device, meow::precheck::gate_name(v.gate),
                                    v.hash_hex.c_str(), v.ms, v.reason.c_str());
                        if (v.is_solution) {
                            if (drop) g_pc.blocks_withheld++;
                            std::printf("[%s] %s[precheck] BLOCK candidate %s%s [GPU %d] gate=%s hash=%s: %s\n",
                                        timestamp_now().c_str(), C_R(),
                                        drop ? "WITHHELD (consensus-invalid)" : "predicted invalid (submitted, shadow)",
                                        C_0(), ps.device, meow::precheck::gate_name(v.gate),
                                        v.hash_hex.c_str(), v.reason.c_str());
                            std::fprintf(stderr, "[precheck] BLOCK candidate %s gate=%s hash=%s: %s\n",
                                         drop ? "WITHHELD" : "predicted invalid",
                                         meow::precheck::gate_name(v.gate), v.hash_hex.c_str(), v.reason.c_str());
                        }
                        std::fflush(stdout);
                    } else if (v.outcome == meow::precheck::Outcome::Unavailable) {
                        const uint64_t k = ++g_pc.unavailable;
                        if (k <= 5 || k % 100 == 0) {
                            std::printf("[%s] [precheck] could not check proof (submitted) [GPU %d] hash=%s: %s\n",
                                        timestamp_now().c_str(), ps.device,
                                        v.hash_hex.empty() ? "-" : v.hash_hex.c_str(), v.reason.c_str());
                            std::fflush(stdout);
                        }
                    } else {
                        g_pc.passed++;
                    }
                }
                if (submit) {
                    client.submit(ps.sh->job_id, ps.sh->nonce, ps.sh->proof_b64,
                                  ps.sh->achieved_hex, ps.sh->vdf_tick, ps.device);
                    ++shares;
                }
            }
        };
        std::vector<std::thread> submitters;
        for (int k = 0; k < pc_threads; ++k) submitters.emplace_back(submit_loop);

        auto mine_device = [&](int worker) {
            meow::SamplerPool& pool = *pools[worker];
            meow::SamplerPool* poolB = want_double ? pools_b[worker].get() : nullptr;
            pow_gpu_bind_device(engine.worker_sampler_device(worker));
            uint64_t my_windows = 0;
            bool double_ok = want_double;   // falls false if -2 (no device logits)
            while (!g_stop) {
                meow::PoolJob   j;
                meow::PoolModel m;
                { std::lock_guard<std::mutex> lk(jm); j = cur_job; m = cur_model; }
                if (!j.valid || !m.valid || j.share_target.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    continue;
                }
                if (o.q8 && (m.name + "@" + m.commit != meow::q8_model_identifier || m.precision != "bf16")) {
                    std::fprintf(stderr,"error: pool model does not match the verified Q8 weights; stopping\n");
                    g_stop = true;
                    break;
                }
                if (!pool.ready() || pool.job_id() != j.job_id) {
                    meow::PoiJobParams p;
                    p.header_prefix    = j.header_prefix;
                    p.block_target     = j.block_target;
                    p.share_target     = j.share_target;
                    p.model_identifier = m.name + "@" + m.commit;
                    p.model_difficulty = m.difficulty;
                    p.normalizer       = m.normalizer;
                    p.job_id           = j.job_id;
                    p.request_id       = j.request_id;
                    p.height           = j.height;         // candidate height → precheck ruleset-5 gate
                    p.pool_vdf         = j.pool_vdf;        // §19, empty = prove locally
                    p.pool_vdf_tick    = j.pool_vdf_tick;
                    p.self_vdf_tick    = o.vdf_tick;        // only used if pool_vdf is empty
                    p.proof_version    = meow::proof_version_for_job(j.proof_version, j.height);
                    if (p.proof_version == 5) {
                        // Proof v5: solve the header nonce for this exact header
                        // BEFORE any window (R[0:4] = LE32(n)). Shared across GPU
                        // workers: one solve per job, the rest hit the cache.
                        const auto hn = meow::solve_header_nonce(j.header_prefix, j.block_target);
                        if (!hn.nonce) {
                            // ~1 header in 3 has no valid n at all: ask the pool for a
                            // fresh work unit (new header). Once per job, from one worker.
                            {
                                std::lock_guard<std::mutex> lk(nonce_req_mx);
                                if (nonce_req_job != j.job_id) {
                                    nonce_req_job = j.job_id;
                                    client.request_job();
                                    std::printf("[%s] job %s has no valid header nonce — requested new work\n",
                                                timestamp_now().c_str(), j.job_id.c_str());
                                }
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(250));
                            continue;
                        }
                        p.header_nonce = *hn.nonce;
                        if (!hn.cached && !v5_announced.exchange(true))
                            std::printf("[%s] %sproof v5 ACTIVE%s — header nonce solved on the %s in %.2f s "
                                        "(%.0f MH/s); next solves are silent\n",
                                        timestamp_now().c_str(), C_C(), C_0(), hn.gpu ? "GPU" : "CPU",
                                        hn.seconds, hn.seconds > 0 ? hn.hashes / hn.seconds / 1e6 : 0.0);
                    }
                    p.valid            = true;
                    std::string perr;
                    if (!pool.set_job(p, perr) || (poolB && !poolB->set_job(p, perr))) {
                        std::fprintf(stderr, "  job rejected: %s\n", perr.c_str());
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        continue;
                    }
                }

                // Seed-derived prompts when the job carries field 9; legacy
                // salted strings otherwise (also the automatic behavior
                // against pools that predate the canary spec).
                std::vector<uint8_t> seed;
                const bool seeded = !j.prompt_seed.empty() &&
                                    meow::canary_parse_seed(j.prompt_seed, seed);
                if (seeded) {
                    std::lock_guard<std::mutex> lk(canary_mx);
                    if (canary_seed_hex != j.prompt_seed) {
                        canary_seed_hex = j.prompt_seed;
                        canary_w.store(0);          // dense from 0 per (session, seed)
                    }
                    if (!canary_announced.exchange(true))
                        std::printf("[%s] %sprompt-seed mode ACTIVE%s — prompts derived per CANARY-JOBS-SPEC\n",
                                    timestamp_now().c_str(), C_C(), C_0());
                }
                // POW_PROMPT_STYLE selects the local (non-canary) prompt text.
                // The chain's reuse-entropy guard rejects transcripts whose
                // continuations are too PREDICTABLE, and an 8B model answering
                // a factual "explain X" request is highly confident — low
                // entropy, guard fires. Style 1 asks for open-ended invention,
                // where many continuations are equally plausible.
                //   0 = legacy factual  — DO NOT USE ON MAINNET, see below
                //   1 = open-ended creative (DEFAULT)
                //
                // Default flipped to 1 on 2026-08-06. Style 0 was costing real
                // money: the pool measured 6.09% of shares BELOW B_FLOOR and
                // rejected outright, plus 1.53% stuck in the admission band and
                // a stream of entropy_score_failure — all one bug, low
                // transcript entropy. B_cred is the summed surprisal of the
                // 256 sampled tokens (~= sum of -log2 p(chosen)); consensus
                // needs >=70 bits, healthy shares run ~1.18 bits/step, and the
                // failures came in as low as 0.013 bits/step. An 8B model
                // answering "Explain distributed consensus in detail" is
                // simply too confident to earn credit, exactly as the comment
                // above always said — the default just never followed it.
                // A share below the floor cannot become a block even when it
                // meets the difficulty target, so this was pure waste.
                static const int prompt_style = [](){
                    const char* e = std::getenv("POW_PROMPT_STYLE");
                    return e ? std::atoi(e) : 1;
                }();
                auto make_prompts = [&](const char* tag) {
                    std::vector<std::string> prompts;
                    prompts.reserve(n_streams);
                    for (int st = 0; st < n_streams; ++st) {
                        const std::string salt = std::to_string(prompt_salt) + "-" +
                            std::to_string(worker) + tag + std::to_string(my_windows) +
                            "-" + std::to_string(st);
                        prompts.push_back(prompt_style == 1
                            ? "Invent a strange short tale that has never been told. "
                              "Do not explain it. Begin abruptly. [" + salt + "]"
                            : "Explain distributed consensus in detail. [" + salt + "]");
                    }
                    return prompts;
                };
                auto make_tok_prompts = [&]() {
                    std::vector<std::vector<int32_t>> tp;
                    tp.reserve(n_streams);
                    for (int st = 0; st < n_streams; ++st)
                        tp.push_back(meow::canary_derive_prompt(
                            seed, canary_w.fetch_add(1), engine.n_vocab()));
                    return tp;
                };

                std::string gerr;
                const auto tb0 = std::chrono::steady_clock::now();
                int n = -1;
                auto samp_a = [&](const std::vector<const float*>& all, const float* dev,
                                  int n_vocab, const std::vector<std::vector<int64_t>>& ctx,
                                  std::vector<int>& out) -> bool {
                    return pool.sample_step(all, dev, n_vocab, ctx, out);
                };
                auto samp_b = [&](const std::vector<const float*>& all, const float* dev,
                                  int n_vocab, const std::vector<std::vector<int64_t>>& ctx,
                                  std::vector<int>& out) -> bool {
                    return poolB->sample_step(all, dev, n_vocab, ctx, out);
                };
                if (double_ok) {
                    n = seeded
                        ? engine.generate_windows_double_tok(worker,
                              make_tok_prompts(), make_tok_prompts(), samp_a, samp_b, gerr)
                        : engine.generate_windows_double(worker,
                              make_prompts("A"), make_prompts("B"), samp_a, samp_b, gerr);
                    if (n == -2) {
                        double_ok = false;
                        std::fprintf(stderr, "  device logits unavailable — single-batch fallback\n");
                        continue;
                    }
                } else {
                    n = seeded
                        ? engine.generate_windows_stepwise_tok(worker, make_tok_prompts(), samp_a, gerr)
                        : engine.generate_windows_stepwise(worker, make_prompts("-"), samp_a, gerr);
                }
                const auto tb1 = std::chrono::steady_clock::now();
                if (n < 0) {
                    // Discard this prompt range. Reusing it with the same job
                    // repeats a deterministic sampler failure indefinitely.
                    // Failed attempts must not count as completed windows.
                    my_windows += uint64_t(n_streams) * (double_ok ? 2 : 1);
                    // A rented rig that fails every window is burning money.
                    // Complain loudly and give up rather than logging the same
                    // line for hours at 0.00 PoI/s — a non-zero exit also lets
                    // the container platform restart or flag the instance.
                    const int fails = ++consecutive_failures;
                    if (fails <= 8 || fails % 500 == 0)
                        std::fprintf(stderr, "  window failed (worker %d): %s%s\n", worker, gerr.c_str(),
                                     fails > 8 ? "  [repeating]" : "");
                    if (kFailAbort > 0 && fails == kFailAbort) {
                        std::fprintf(stderr,
                            "\n*** %d consecutive window failures and no shares — aborting. ***\n"
                            "    Last error: %s\n"
                            "    This is a configuration or hardware problem, not a pool problem;\n"
                            "    look for a [pow_gpu] line above for the specific cause.\n\n",
                            kFailAbort, gerr.c_str());
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    continue;
                }
                consecutive_failures = 0;
                my_windows += n;
                windows += n;
                gpu_stats[gpu_slot(engine.worker_device(worker))].windows += n;

                {
                    // Hand shares to the submitter thread; never serialize
                    // 120 KB proofs on the mining thread.
                    std::lock_guard<std::mutex> lk(submit_mx);
                    while (auto sh = pool.take_share())
                        submit_q.push_back({std::move(sh), engine.worker_device(worker)});
                    if (poolB)
                        while (auto sh = poolB->take_share())
                            submit_q.push_back({std::move(sh), engine.worker_device(worker)});
                }
                submit_cv.notify_one();
                // End-to-end batch accounting — [prof] times only the
                // generation loop and once hid 2 s/batch of dead time.
                const auto tb2 = std::chrono::steady_clock::now();
                const double gen_s = std::chrono::duration<double>(tb1 - tb0).count();
                const double sub_s = std::chrono::duration<double>(tb2 - tb1).count();
                std::fprintf(stderr, "[prof-e2e] gen=%.2fs submit=%.2fs -> %.1f windows/s end-to-end\n",
                             gen_s, sub_s,
                             (gen_s + sub_s) > 0 ? n / (gen_s + sub_s) : 0.0);
            }
        };

        // ---- local JSON stats API (HiveOS h-stats.sh reads this) ---------
        auto api_snapshot = [&]() -> std::string {
            nlohmann::json j;
            const double up = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            const auto st = client.stats();
            meow::PoolModel m;
            { std::lock_guard<std::mutex> lk(jm); m = cur_model; }
            j["name"]     = "supr-meow-tsc";
            j["ver"]      = kVersion;
            j["algo"]     = "tsc-poi";
            j["uptime"]   = static_cast<uint64_t>(up);
            j["model"]    = m.valid ? m.name + "@" + m.commit : "";
            j["pool"]     = urls[0].raw;
            j["user"]     = o.user;
            j["connected"]= client.connected();
            j["accepted"] = st.accepted;
            j["rejected"] = st.rejected;
            j["stale"]    = st.stale;
            double total_rate = 0.0;
            nlohmann::json gpus = nlohmann::json::array();
            const auto& devs = dm.devices();
            for (size_t i = 0; i < devs.size() && i < kMaxGpus; ++i) {
                const auto& gs = gpu_stats[i];
                const auto t = dm.telemetry(devs[i].index);
                // Rolling rate from the reporter once it has one interval;
                // lifetime average during the first seconds after start.
                const uint64_t rm = gs.rate_milli.load();
                const double rate = rm > 0 ? double(rm) / 1000.0
                                           : (up > 0 ? double(gs.windows.load()) / up : 0.0);
                total_rate += rate;
                nlohmann::json g;
                g["id"]       = devs[i].index;
                g["name"]     = devs[i].name;
                g["bus_id"]   = devs[i].pci_bus;
                g["poi_s"]    = rate;
                g["windows"]  = gs.windows.load();
                g["accepted"] = gs.accepted.load();
                g["rejected"] = gs.rejected.load();
                g["stale"]    = gs.stale.load();
                g["temp"]     = t.valid ? t.temp_c     : -1;
                g["fan"]      = t.valid ? t.fan_pct    : -1;
                g["power"]    = t.valid ? t.power_w    : -1;
                g["core_mhz"] = t.valid ? t.clock_core : -1;
                g["mem_mhz"]  = t.valid ? t.clock_mem  : -1;
                g["util"]     = t.valid ? t.util_gpu   : -1;
                gpus.push_back(std::move(g));
            }
            j["total_poi_s"] = total_rate;
            j["gpus"] = std::move(gpus);
            {
                nlohmann::json pc;
                pc["mode"]      = pc_unavailable ? "unavailable" : meow::precheck::mode_name(pc_mode);
                pc["rules"]     = meow::precheck::rules_version();
                pc["gates"]     = meow::precheck::gates_string(pc_gates);
                pc["checked"]   = g_pc.checked.load();
                pc["passed"]    = g_pc.passed.load();
                pc["unavailable"] = g_pc.unavailable.load();
                pc["rejected"]  = g_pc.rejected.load();
                pc["dropped"]   = g_pc.dropped.load();
                pc["blocks_withheld"] = g_pc.blocks_withheld.load();
                nlohmann::json bg = nlohmann::json::object();
                for (int gi = 0; gi < meow::precheck::kGateCount; ++gi)
                    bg[meow::precheck::gate_name(static_cast<meow::precheck::Gate>(gi))] = g_pc.by_gate[gi].load();
                pc["by_gate"]   = std::move(bg);
                pc["ruleset5_windows"]        = g_pc.r5_windows.load();
                pc["ruleset5_tier_withheld"]  = g_pc.r5_tier_withheld.load();
                pc["ruleset5_price_raised"]   = g_pc.r5_price_raised.load();
                const uint64_t nck = g_pc.checked.load();
                pc["avg_ms"]    = nck ? double(g_pc.us_total.load()) / 1000.0 / double(nck) : 0.0;
                j["precheck"] = std::move(pc);
            }
            return j.dump();
        };
        meow::StatsHttpServer api;
        if (o.api_bind != "off" && o.api_bind != "0") {
            std::string aerr;
            if (api.start(o.api_bind, api_snapshot, aerr))
                std::printf("[%s] stats API on http://%s/\n", timestamp_now().c_str(), o.api_bind.c_str());
            else
                std::printf("[%s] %swarning:%s %s — continuing without stats API\n",
                            timestamp_now().c_str(), C_Y(), C_0(), aerr.c_str());
        }

        std::vector<std::thread> workers;
        for (int w = 0; w < n_workers; ++w)
            workers.emplace_back(mine_device, w);

        // ---- periodic report (SRBMiner-style), every --log-interval s ----
        std::vector<uint64_t> last_windows(kMaxGpus, 0);
        auto last_report = std::chrono::steady_clock::now();
        const int interval = std::max(5, o.log_interval);
        while (!g_stop) {
            for (int i = 0; i < interval * 10 && !g_stop; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (g_stop) break;
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(now - last_report).count();
            last_report = now;
            const double up = std::chrono::duration<double>(now - t_start).count();
            const auto st = client.stats();

            std::printf("%s================================================================================%s\n", C_C(), C_0());
            std::printf(" %ssupr-meow-tsc %s%s | uptime %s | pool %s%s%s\n",
                        C_B(), kVersion, C_0(), human_uptime(up).c_str(),
                        client.connected() ? C_G() : C_R(),
                        client.connected() ? "connected" : "DISCONNECTED", C_0());
            double total_rate = 0.0;
            const auto& devs = dm.devices();
            for (size_t i = 0; i < devs.size() && i < kMaxGpus; ++i) {
                auto& gs = gpu_stats[i];
                const uint64_t w_now = gs.windows.load();
                const double rate = dt > 0 ? double(w_now - last_windows[i]) / dt : 0.0;
                last_windows[i] = w_now;
                gs.rate_milli.store(static_cast<uint64_t>(rate * 1000.0));  // API reads this
                total_rate += rate;
                const auto t = dm.telemetry(devs[i].index);
                char temp[16] = "-", fan[16] = "-", pw[16] = "-", clk[32] = "-";
                if (t.valid) {
                    if (t.temp_c  >= 0) std::snprintf(temp, sizeof(temp), "%dC",  t.temp_c);
                    if (t.fan_pct >= 0) std::snprintf(fan,  sizeof(fan),  "%d%%", t.fan_pct);
                    if (t.power_w >= 0) std::snprintf(pw,   sizeof(pw),   "%dW",  t.power_w);
                    if (t.clock_core >= 0 && t.clock_mem >= 0)
                        std::snprintf(clk, sizeof(clk), "%d/%d MHz", t.clock_core, t.clock_mem);
                }
                std::printf(" GPU %d: %s%6.2f PoI/s%s | %4s | fan %4s | %5s | %14s | %sacc %llu%s rej %llu stale %llu\n",
                            devs[i].index, C_B(), rate, C_0(), temp, fan, pw, clk,
                            C_G(), (unsigned long long)gs.accepted.load(), C_0(),
                            (unsigned long long)gs.rejected.load(),
                            (unsigned long long)gs.stale.load());
            }
            std::printf(" %sTOTAL: %6.2f PoI/s%s | shares: %s%llu accepted%s, %s%llu rejected%s, %llu stale\n",
                        C_B(), total_rate, C_0(),
                        C_G(), (unsigned long long)st.accepted, C_0(),
                        st.rejected ? C_R() : "", (unsigned long long)st.rejected, st.rejected ? C_0() : "",
                        (unsigned long long)st.stale);
            if (pc_mode != meow::precheck::Mode::Off) {
                std::string gates;
                for (int gi = 0; gi < meow::precheck::kGateCount; ++gi) {
                    const uint64_t c = g_pc.by_gate[gi].load();
                    if (!c) continue;
                    if (!gates.empty()) gates += ", ";
                    gates += std::string(meow::precheck::gate_name(static_cast<meow::precheck::Gate>(gi))) +
                             " " + std::to_string(c);
                }
                const uint64_t nck = g_pc.checked.load();
                std::printf(" precheck %s: %llu checked, %llu %s%s%s%s, %llu unchecked, avg %.0f ms\n",
                            meow::precheck::mode_name(pc_mode), (unsigned long long)nck,
                            (unsigned long long)g_pc.rejected.load(),
                            pc_mode == meow::precheck::Mode::On ? "dropped" : "predicted RED",
                            gates.empty() ? "" : " (", gates.c_str(), gates.empty() ? "" : ")",
                            (unsigned long long)g_pc.unavailable.load(),
                            nck ? double(g_pc.us_total.load()) / 1000.0 / double(nck) : 0.0);
                // Ruleset-5 (v1.2.3, height >= 31400) measurement, once any
                // ruleset-5 job has been judged.
                const uint64_t r5w = g_pc.r5_windows.load();
                if (r5w) {
                    const char* verb = pc_mode == meow::precheck::Mode::On ? "withheld" : "would withhold";
                    std::printf("   ruleset-5: %llu windows judged, %llu %s (free, N>128), %llu priced stricter than ruleset 4\n",
                                (unsigned long long)r5w, (unsigned long long)g_pc.r5_tier_withheld.load(),
                                verb, (unsigned long long)g_pc.r5_price_raised.load());
                }
            }
            std::printf("%s================================================================================%s\n", C_C(), C_0());
            std::fflush(stdout);
        }
        for (auto& w : workers) w.join();
        { std::lock_guard<std::mutex> lk(submit_mx); producers_done = true; }
        submit_cv.notify_all();
        for (auto& t : submitters) if (t.joinable()) t.join();

        // Give the pool a bounded opportunity to acknowledge the final batch.
        // Workers have finished and the submit queue is drained at this point.
        for (int attempt=0;attempt<20;++attempt) {
            const auto st=client.stats();
            if (st.accepted+st.rejected+st.stale >= st.submitted) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        const auto final_stats=client.stats();
        const auto resolved=final_stats.accepted+final_stats.rejected+final_stats.stale;
        std::printf("Stopped: %llu submitted, %llu accepted, %llu rejected, %llu stale, %llu awaiting reply\n",
            (unsigned long long)final_stats.submitted,(unsigned long long)final_stats.accepted,
            (unsigned long long)final_stats.rejected,(unsigned long long)final_stats.stale,
            (unsigned long long)(final_stats.submitted > resolved ? final_stats.submitted-resolved : 0));
        api.stop();
        client.stop();
        dm.restore_all();
        return 0;
    }

    std::printf("dry run — telemetry every %ds, Ctrl-C to stop\n\n", o.log_interval);
    while (!g_stop) {
        print_telemetry(dm);
        std::printf("\n");
        std::fflush(stdout);
        for (int i = 0; i < o.log_interval * 10 && !g_stop; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    std::printf("shutting down — restoring fan control and clocks\n");
    dm.restore_all();
    return 0;
}
