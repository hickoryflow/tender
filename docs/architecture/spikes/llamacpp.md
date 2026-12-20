# llama.cpp spike

llama.cpp installs unattended from one pinned release tarball, runs one `llama-server` per model on a 127.0.0.1 port, and stops cleanly on SIGTERM, so a model loads and unloads without restarting Tender. I confirmed this on a Linux x86_64 orb (4 CPUs, no GPU) with build `b12977` and the 1.2 MB `stories260K.gguf` model. `internal/runtime/llamacpp` implements it, and its test loads, serves, unloads and reloads the model in one process.

## Pin a build tag, not the "latest" release

The release scheme changed in late 2026. The release GitHub marks latest, `v1.1.1`, has release notes and one asset, `nightly-tag.txt`, which names the build it describes: `b12977`. The binaries ship as prereleases tagged `bNNNNN`, several a day. Tender pins a build tag and the SHA-256 of each asset, both taken from the GitHub API (`assets[].digest`):

| Machine | Assets from `https://github.com/ggml-org/llama.cpp/releases/download/b12977/` |
| --- | --- |
| Linux x86_64, CPU | `llama-b12977-bin-ubuntu-x64.tar.gz` (24 MB) |
| Linux x86_64, CUDA | `llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz` (234 MB) plus `cudart-llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz` (444 MB: `libcudart`, `libcublas`, `libcublasLt`) |
| Linux arm64, CPU | `llama-b12977-bin-ubuntu-arm64.tar.gz` |
| Linux arm64, CUDA (DGX Spark) | `llama-b12977-bin-ubuntu-cuda-13.5-arm64.tar.gz` (229 MB) plus `cudart-llama-b12977-bin-ubuntu-cuda-13.5-arm64.tar.gz` (560 MB). Its `libggml-cuda.so` carries `sm_121a` code, the DGX Spark's GB10 |
| macOS arm64 (Metal) | `llama-b12977-bin-macos-arm64.tar.gz` (17 MB) |

A CUDA 12.8 build also exists for older drivers.

## Install is download, verify, untar

1. Download the asset, check its SHA-256, and untar it into the runtime's own directory, dropping the top `llama-bNNNNN/` directory. For CUDA, untar the `cudart` archive into the same directory.
2. Keep symlinks: the shared libraries are versioned symlink chains (`libllama.so -> libllama.so.1 -> libllama.so.1.1.1`).
3. No `LD_LIBRARY_PATH` or install step is needed. Every binary has `RUNPATH $ORIGIN` (`@rpath` on macOS), so it loads its libraries from its own directory.
4. Check it with `llama-server --version`, which prints `version: 1.1.1-dev (build 12977, commit 1579b0254)`.

The CPU tarball ships one `libggml-cpu-<arch>.so` per x86 level and picks the right one at run time, so one asset covers every x86_64 CPU.

**The CUDA build silently runs on the CPU when the NVIDIA driver is missing.** It starts and serves without error. `llama-server --list-devices` prints `Available devices: (none)`, and `--device CUDA0` fails with `invalid device: CUDA0`. The adapter picks the CUDA build only when `/proc/driver/nvidia/version` exists. After installing, it fails with a clear error when `--list-devices` shows no CUDA device. I could not test the CUDA build on a GPU here.

On macOS, a tarball fetched with Go's HTTP client gets no quarantine attribute, so Gatekeeper does not block it. This still needs confirming on a real Mac.

## Load: one process per model

```
llama-server --model <file.gguf> --alias <model> --host 127.0.0.1 --port <port> \
  --offline --no-ui --no-slots --cache-ram 0 [--embeddings, embedding models only] \
  --log-verbosity 2 --log-colors off [--ctx-size N]
```

- The port opens within about 25 ms. Until the model is loaded, `GET /health` answers `503 {"error":{"message":"Loading model",...}}`, then `200 {"status":"ok"}`. On the 135M SmolLM2 model that took about 0.2 s on CPU.
- `--alias` sets the model id that `/v1/models` and responses report.
- The server serves OpenAI `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`.
- Every flag can also come from a `LLAMA_ARG_*` environment variable, such as `LLAMA_ARG_LOG_FILE`, so the adapter removes `LLAMA_*` and `HF_*` from the process environment.

llama-server also has a router mode (`--models-dir`, `POST /models/load` and `/models/unload`), which spawns one child per model. Tender does not use it: it hides the children from Tender's supervision and gives them random ports.

## Stop with SIGTERM

SIGTERM stops the server in about 50 ms with exit code 0. The adapter sends SIGTERM to the process group, then SIGKILL after 10 seconds.

## List models: scan the model directory

llama-server has no model inventory of its own, apart from router mode. `GET /v1/models` on a running server lists only its own model. Tender lists the `*.gguf` files in its model directory and reads the checksum it saved next to each file at download time.

## Health: `GET /health`

`/health` answers `200` once the model is ready and `503` while it is loading. A refused connection means the process is down.

## Turn request logging off

With the default verbosity (3, info), the log has about 20 lines per request: slot selection, timings and token counts, but no prompt text. `--verbose` logs the full chat template output, including the prompt. `--log-verbosity 2` keeps only warnings and errors: one SmolLM2 request left two lines in the log, neither about the request. The adapter uses `--log-verbosity 2` and never passes `--verbose`, `--log-file` or `--log-prompts-dir`. The process writes to a log file that the supervisor opens, never to a pipe, so it survives a Tender restart.

## Disable the on-disk prompt cache

llama-server writes prompts or KV state to disk only when it is told to:

- `--slot-save-path` enables `POST /slots/N?action=save`, which returns 501 without it.
- `--lookup-cache-dynamic` writes a lookup cache file.
- `--log-prompts-dir` writes prompts to files.

None of these are passed. I ran requests with every other default and then searched the filesystem for new files: llama-server had written none.

In memory:

- `--cache-ram 0` disables the RAM prompt cache that keeps idle slots' prompts. It defaults to 8192 MiB.
- `--no-slots` turns off `GET /slots`, which shows running requests.
- `--embeddings` serves `/v1/embeddings`; an embedding model such as bge-small-en-v1.5 returns vectors. On b12977 chat still answers with it on, but it restricts the server to embeddings: the context computes embedding outputs and each sequence gets one output token per batch, which rules out speculative decoding. Tender passes it only for embedding models; a chat model answers `/v1/embeddings` with "This server does not support embeddings".
- An embedding input must fit in one physical batch (`--ubatch-size`, 512 by default), or llama-server refuses it. Tender starts embedding models, recognised by a `<arch>.pooling_type` key in the GGUF metadata, with `--batch-size 2048 --ubatch-size 2048`, so nomic-embed-text-v1.5 takes inputs up to 2048 tokens (1957 accepted, 2052 refused). Slots share one KV cache (`kv_unified`), so each slot gets the whole context. Chat models keep 512, because 2048 quadruples the compute buffer.
- Tender passes no `--parallel`, so b12977 picks its auto default: 4 slots sharing one KV cache of `--ctx-size` tokens (`kv_unified`). Roundhouse's batch queue relies on 4 slots, so recheck this when bumping the pinned build.
- A client that disconnects stops generation at once, streaming or not: llama-server used no CPU in the 3 s after the disconnect (against 302 ticks per 1.5 s while generating) and served the next request in 0.26 s. The proxy cancels the upstream request when Roundhouse disconnects.
- A slot still reuses its KV cache for the next request on the same slot (`cache_n: 15` on a repeated prompt). A `cache_prompt: false` request skips that reuse (`cache_n: 0`), which is what the proxy sends for `no_store`.

## What the adapter does with this

- Each model gets its own process, supervised by `internal/runtime/supervise`. A crash restarts it after 1 s, 2 s and 4 s backoff, doubling up to 30 s; the third crash within 10 minutes marks it failed.
- A pid file records the pid, start time, path and arguments. After a Tender restart, `Load` reuses the recorded port, so the arguments match and the still-running process is adopted. A recorded pid with a different start time is treated as gone and never signalled.
- Downloads go through `internal/download`, which checks free space, resumes `.part` files with HTTP Range requests, and verifies SHA-256 before the file appears under its final name.

## Open points

- `runtime_source` is one link, but the CUDA build is two upstream archives. Roundhouse's cache serves them merged into one package, and the placement's `runtime_sha256` (contract v1.2.0) is what Tender verifies it against.
- A crashed server restarts on the same port. If another process takes that port in the meantime, the restarts fail and the model is marked failed.
- I did not run the CUDA build on a GPU or the macOS build on a Mac.
