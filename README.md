# supr-meow-tsc

A GPU miner for TensorCash (TSC), with Linux, native Windows, HiveOS, MMPOS, SimpleMining and
Docker packages. Supports independent GPUs and shared-model mining across
matching GPU pairs.

See [v0.7.7 release notes](RELEASE-v0.7.7.md) for downloads and
upgrade instructions, and [hardware compatibility](docs/COMPATIBILITY.md) for
requirements.

> **HiveOS / MMPOS / SMOS: works on older images since 0.7.4.** v0.7.3 and earlier
> Linux packages needed glibc 2.34 and stopped with `version 'GLIBC_2.34' not found`
> on Ubuntu 20.04-based rigs. From 0.7.4 the package runs on **Ubuntu 20.04 up to the
> latest release**; the model downloads and verifies itself on first start.
> Just update the custom miner to 0.7.7.

Version **0.7.7** is a performance release with a profile for large-memory and
datacenter GPUs: 35.4 windows/s on an RTX PRO 6000 96 GB (24.7 with 0.7.6),
28.2 on an H100 (22.4) and 29.1 on an RTX 5090 (23.3). Cards with 64 GB or more
are detected and get the profile automatically. It mines **TensorCash v1.2.6b
proof v5** (mainnet height 38,700 and later); **0.7.4 and older cannot mine TSC
any more**. See the [v0.7.7 release notes](RELEASE-v0.7.7.md). Use the standard
Q8/F16 profile so the pool receives `supr-meow-tsc/0.7.7`.

## Hashrates

PoI/s per card (proof-of-inference windows per second, the figure the miner
and the pool show), measured on the live pool with default settings; the
v0.7.7 column is the released Linux package:

| GPU | v0.7.6 | v0.7.7 |
|---|---|---|
| RTX PRO 6000 Blackwell 96 GB | 24.7 | **35.4** |
| H100 80 GB | 22.4 | **28.2** |
| RTX 5090 32 GB | 23.3 | **29.1** |

Each card in a multi-card rig mines at about its single-card rate if the host
has enough CPU cores and memory (measured with eight RTX PRO 6000 in one
host). The rate depends on the host CPU as well as on the card; the RTX 5090
was measured on a 32-core host. Cards that are not listed were not measured
with this version. Details and method: [v0.7.7 release notes](RELEASE-v0.7.7.md).

## Quick start

From an extracted Linux package:

```sh
POOL_URL='stratum+tcp://tsc.suprnova.cc:3310' \
WALLET='YOUR_WALLET.rig1' DEVICES=0 ./meow-common.sh
```

For two matching cards sharing one model, use `DEVICES=0,1 SPLIT_MODEL=1`.
Each card must have at least 8 GB. Select complete adjacent pairs for larger
rigs. The launchers download and verify the required model automatically.
Keep `MODEL_DIR` on persistent storage.

For an existing compatible model and a direct binary launch:

```sh
LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
./supr-meow-tsc --q8 --model /models/Qwen3-8B-Q8_0-full-v2.gguf \
  -d 0 -o stratum+tcp://tsc.suprnova.cc:3310 -u YOUR_WALLET.rig1 -p x
```

Add `--split-model -d 0,1` for a shared pair. Use `--help` for device selection,
logging, API and tuning options. Explicit tuning settings override defaults.
See [operation notes](docs/OPERATIONS.md) for sharing a rig with other workloads.

## Native Windows

Download and extract `supr-meow-tsc-0.7.7-windows-x86_64.zip`, edit `start.cmd`
with your wallet, and run it. This is a native executable built in GitHub CI;
WSL and Docker are not required. See [Windows instructions](windows/README.txt).
The first launch downloads the same verified Q8 model used by Linux.

## Build

Use a CUDA toolkit supporting the target GPUs, CMake, a C++ compiler, OpenSSL,
ZeroMQ/cppzmq, Argon2, GMP, Boost headers (Boost.Multiprecision, for the
pre-submit check) and matching FlatBuffers compiler/headers. Docker
builds install these dependencies automatically.

Do not clone recursively: this miner uses only selected dependencies, while
nested upstream submodules can be unavailable.

```sh
git clone https://github.com/ocminer/supr-meow-tsc.git
cd supr-meow-tsc
git submodule update --init vendor/llama.cpp
bash tools/prepare-llama.sh vendor/llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target supr-meow-tsc -j
```

Build the container or the portable mining-OS package:

```sh
docker build -f docker/Dockerfile -t supr-meow-tsc:0.7.7 .
bash tools/build-hiveos-package.sh 0.7.7
```

The portable package is built against Ubuntu 20.04 (glibc 2.31) so it runs on
every current mining distribution. Do not substitute a binary built against a
newer glibc.

The [TSC Stratum specification](docs/STRATUM-TSC.md) documents pool integration.
The older vLLM backend remains in `vllm-miner/` for compatibility; the v0.7.7
packages and image above are the current release path.

The [Windows CI workflow](.github/workflows/windows.yml) builds with MSVC and CUDA,
checks proof vectors and native sockets, and packages the executable and DLLs.
Hosted Windows CI has no NVIDIA GPU; its checks do not replace a GPU mining test.
