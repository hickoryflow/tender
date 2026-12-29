# Architecture

## How Tender fits

Tender has two parts on each node:

- a **control loop** that talks to Roundhouse
- a **proxy** that stands between Roundhouse and the model runtime

Tender reports, reconciles and guards. The runtime does the inference.

```mermaid
flowchart LR
    subgraph RH[Roundhouse]
        API[Control API]
        GW[Inference routing]
    end
    subgraph Node[One node]
        subgraph T[Tender]
            CL[Control loop]
            PX[Proxy]
        end
        RT[Model runtime<br/>localhost only]
    end
    CL -- "enroll, heartbeat,<br/>placement, events (outbound)" --> API
    GW -- "signed inference requests" --> PX
    PX -- "pass-through stream" --> RT
    CL -- "install, load, unload,<br/>health" --> RT
```

The control loop loads and unloads models in the runtime. The proxy passes each signed prompt through to the runtime and streams the reply back.

**Fleet stats** (contract 1.17.0). The heartbeat's `cpu_percent` is whole-machine CPU use: on Linux and WSL, the change in `/proc/stat`'s first line since the previous heartbeat (so the first heartbeat leaves it out); on macOS, the second sample of `top -l 2 -n 0 -s 1`, since Tender builds without cgo. `disk_total_mb` is the size of the filesystem holding the model directory. Each loaded model's `generated_tokens_total` comes from the proxy: a streamed reply adds one per content, reasoning or tool-call delta chunk as it passes, then the difference to the runtime's final count (usage or llama.cpp's `predicted_n`) only when that is higher, so the counter never goes down within a load. A whole reply adds its `usage.completion_tokens`. The count lives on the placement loop's entry for the model, so it starts from 0 when the model loads again or Tender restarts, and survives a runtime crash and restart.

## Runtime adapters

Each runtime sits behind one Go interface, so the placement loop never knows which runtime it is driving.

The interface has eight operations:

1. install
2. detect
3. list models on disk
4. download
5. load
6. unload
7. health
8. local endpoint

| Runtime | Machines | How Tender drives it | Order |
| --- | --- | --- | --- |
| llama.cpp | Any | One server process per placed model, each on its own local port, started and stopped by Tender | First |
| vLLM | NVIDIA workstations, DGX Spark | The same one-process-per-model pattern | Second |
| MLX | Apple silicon Macs | The same one-process-per-model pattern | Third |
| flare (NVIDIA Hyperflare) | Blackwell GPUs of compute capability 10.3, 12.0 or 12.1, such as the DGX Spark | The same one-process-per-model pattern | Fourth (contract 1.14.0) |

All four runtimes share one supervision design. Ollama is not supported because its main job, installing and managing models, is what Tender does itself.

**NVIDIA detection.** `internal/nvidia` decides whether the machine has an NVIDIA GPU, and the heartbeat's `accelerator`, the vLLM adapter, the llama.cpp CUDA build and doctor all ask it, so they agree. A GPU counts when `/proc/driver/nvidia` (Linux) or `/dev/dxg` (WSL) exists and `nvidia-smi` lists a GPU. `nvidia-smi` comes from `PATH`, then `/usr/lib/wsl/lib`, since WSL keeps the Windows driver's tools and libraries there and the systemd service's `PATH` lacks it. Runtime processes get `/usr/lib/wsl/lib` appended to `PATH` and `LD_LIBRARY_PATH` when it exists; WSL also lists it in `/etc/ld.so.conf.d/ld.wsl.conf`, so this only covers a distribution where that file is missing.

Each server process leads its own process group. On unload, and after a crash before a restart, Tender kills the whole group, because vLLM's engine core outlives a crashed API server and keeps its memory. When a server crashed while Tender was down, the next start kills what is left of its group. A pid cannot be reused while its group has members, so the leftovers can only be the crashed server's. A pid that is running again with another start time belongs to another program, and Tender leaves it and its group alone.

### llama.cpp models

- **One file.** A GGUF downloads to `<model_dir>/<name>.gguf`, with its checksum in `<name>.gguf.sha256`. A `/` in a model name becomes `--`.
- **Split GGUF** (`source_format: tar`, contract 1.8.0). A model too big for one file, such as Qwen4-35B-A3B, comes as an uncompressed tar of `<stem>-0000k-of-0000N.gguf` splits. The tar downloads to `<model_dir>/.downloads/<name>.gguf.tar` like any file, checked against its checksum, and unpacks into `<model_dir>/<name>/`. Tender reads every header first and refuses a compressed tar, any entry that is not a top-level regular file with that name, and anything but one complete set. Then it copies the splits out last first and cuts the tar off after each, so the disk holds the tar plus at most its largest split: 821.6 MB peak for a 491.4 MB tar whose largest split is 330.2 MB. The tar's checksum goes in `<name>.sha256`, which marks the directory complete, and llama-server starts on the `-00001-` file, which also holds the metadata that marks an embedding model.
- **Disk for splits.** The fit check counts `size_mb`, since the largest split is unknown before the download. Once the headers are read, Tender refuses to unpack when the largest split does not fit in free space, and keeps the tar so it resumes when space frees. An unpack that stops part way leaves a cut tar and no `.sha256`, so the next attempt downloads the tar again.
- **Changing shape.** Downloading a model in one shape removes its other shape, so each model is on disk once.

### Pools

A pool (contract 1.12.0) splits a model too big for one machine, such as across two DGX Sparks joined by their ConnectX-7 cable. Each member gets its own placement with a `pool` object: its role and rank, the link address and interface to use, its peers' link addresses, and its share of memory. Roundhouse sends requests only to the head. llama.cpp, vLLM and flare pools run; MLX can't pool.

- **Checks.** Tender rejects a pool whose rank isn't below `ranks`, whose head isn't exactly rank 0, whose peers don't name every other rank once, whose `tensor_split` doesn't have one entry per rank, or whose split is `tensor` on llama.cpp. It also rejects an `address` or `interface` that isn't on one of the node's RDMA-backed links (the heartbeat's `links`), so pool traffic never binds to the LAN.
- **llama.cpp worker** (rank 1 and up). Downloads nothing and runs `ggml-rpc-server --host <address> --port <port> --cache` with `LLAMA_CACHE=<model_dir>/.rpc-cache`, so the tensors the head sends are cached on disk and a reload sends less. The cache isn't in `model_files`, and Tender deletes it after applying a placement with no llama.cpp worker rank. The worker is healthy while the process runs and the kernel's socket table (`/proc/net/tcp`) shows it listening; Tender never connects to check, because ggml-rpc-server serves one client at a time. A worker reports `loaded`, `draining`, `unloaded` and `failed`, never `ready`, runs no test prompt, and never appears in `models_loaded` or the proxy.
- **llama.cpp head** (rank 0). Downloads the model and, before starting llama-server, connects once to each worker's port until all answer, for up to the health timeout, showing `waiting` meanwhile. It then adds `--rpc <worker>:<port>,…`, `--device RPC0,…,<local GPUs>` and `--tensor-split`. llama.cpp numbers RPC devices first, in `--rpc` order, then the local GPUs (listed once per install with `llama-server --list-devices`), so Tender reorders `tensor_split` from rank order into that order. The head's share is spread over its local GPUs; a CPU build has none, so the workers hold every layer. Naming the devices matters: without `--device`, llama-server b12977 quietly drops a worker it can't reach and loads the whole model locally. The pinned builds talk TCP only; the arm64 CUDA archive has no RDMA transport.
- **vLLM ranks.** Every rank downloads the whole model and runs `vllm serve` with vLLM's own multi-node launch, no Ray: `--tensor-parallel-size <ranks>` (split `tensor`) or `--pipeline-parallel-size <ranks>` (split `layer`), plus `--nnodes <ranks> --node-rank <rank> --master-addr <head address> --master-port <port>`. Workers add `--headless` and serve no API. `--gpu-memory-utilization` is the rank's `memory_mb` share over the GPU's total. The environment keeps traffic on the link: `VLLM_HOST_IP=<address>`, `GLOO_SOCKET_IFNAME=<interface>`, `NCCL_SOCKET_IFNAME==<interface>`, and with `rdma_devices` `NCCL_IB_HCA==<devices>` and `NCCL_IB_DISABLE=0`, otherwise `NCCL_IB_DISABLE=1` (sockets). The leading `=` makes NCCL match names exactly instead of as prefixes. Without `interface`, Tender uses the interface that holds `address`. Like any rank, a vLLM worker never appears in `models_loaded` or the proxy and never reports `ready`.
- **vLLM's rendezvous store.** Rank 0 would host a torch TCPStore on `--master-port`, and torch 2.14 binds it to every address (`::`, so `0.0.0.0` too), with no setting vLLM 0.35.0 or 0.36.0 passes. So the head runs `python -c <launcher> <address> <port> serve …` instead of `vllm serve …`: the launcher binds the store to `address:port` and runs vLLM in the same process, and `TORCHELASTIC_USE_AGENT_STORE=True` with `MASTER_ADDR` and `MASTER_PORT` equal to the master address and port makes every rank, rank 0 included, a client of that store (torch's `_agent_store_serves`). The store lives and dies with the head's vLLM.
- **vLLM ports.** Measured on the CPU build with `ss -ltnup`: on the head, the store on `address:port`, the API on 127.0.0.1, and about 15 more on `address` (Gloo pairs, vLLM's ZMQ message queues and the engine core's ZMQ queue, on random ports); on a worker, about 15 on its `address` and, from vLLM 0.36.0, one on 127.0.0.1. Nothing listens on `0.0.0.0` or `::`, which a tensor-split pool on 0.36.0 confirmed again. From the source, NCCL's bootstrap, proxy and RAS sockets bind to the `NCCL_SOCKET_IFNAME` interface's address and its RAS client socket to localhost:28028; the CPU build has no NCCL, so only the Sparks can show them.
- **vLLM joining.** A rank has joined when the kernel's socket table (`/proc/net/tcp` and `tcp6`) shows the worker's connection to the head's store: on the head one from each peer's address, on a worker one to the head. Load returns once the rank has joined, up to the health timeout, and reports `waiting` until then; the head then loads the model while Tender waits for its `/health`. A worker is healthy while it runs and holds that connection. After a crash a head restarts once its peers answer on the link (port 9, as below) and a worker once the head's store answers. A crash counts toward the three only when no peer went away after that run joined its pool, since a running vLLM never forms a pool twice and the peer is often back before the rank's own exit is noticed. The head watches each peer's store connection end while its store still listens. A worker holds a connection of its own to the head's store, from the pool's port on its address so it never looks like a joined rank, which only the head's exit or the link (TCP keepalive, about 11 seconds) can break.
- **llama.cpp crash counting.** llama-server holds one connection to each worker's port from load until it exits, idle or not (b12977's RPC dispatcher never reconnects or times out). Tender reads it from the socket table every 250 ms: the head has joined when every worker connection is there, and a worker has left when one sits in CLOSE_WAIT, meaning the worker closed its end. llama-server only touches that connection on its next request, so the loss is seen before the head exits. A head crash counts only when no worker left after that run joined, as for vLLM above, so a worker that restarts before the head's next request doesn't use up the head's restarts.
- **`pool_ranks`.** Each heartbeat lists this node's ranks with their state (`waiting`, `loading`, `ready`, `failed`) and `peer_reachable`. Tender works that out by opening a TCP connection from its link address to port 9 on each peer: a refusal comes from the peer, so it counts as reachable, and a timeout (2 seconds) or unreachable route doesn't. It never probes a runtime's port.
- **Tested** with the pinned CPU builds. llama.cpp: a worker and a head on one machine, bound to 127.0.0.1 and to an address on a dummy interface, serve a completion with the model's layers on the worker; the head waits for a late worker, and after the worker goes away it waits for the worker's return instead of failing. vLLM: a head on the host and a worker in its own network namespace, joined by a veth pair, serve a completion with split `tensor` and a chat reply with split `layer`; a head started first and a worker started first each wait for the other, and after the worker's process is killed both restart and serve the same output again. Speed, load time over the real link, NCCL over RoCE and failure timing need two Sparks.

### flare

flare is NVIDIA Hyperflare, pinned to 0.8.0 in `internal/runtime/flare`. It serves prepared "cores": a model as a signed deployment closure, with a primary `.safetensors` file and a `publisher.json`.

- **Install.** Roundhouse sends exactly one archive in `runtime_sources` (`flare-linux-arm64.tgz` or `flare-linux-amd64.tgz`). Tender accepts it only when its SHA-256 matches the one pinned in the adapter for this machine's architecture, unpacks only `flare/flare` into `<runtimes>/flare/0.8.0` and checks `flare --version`. flare's own updater never runs: each model gets a `config.toml` with `[updates] auto = false`.
- **Checks.** A placement needs the `flare` object (publisher, key fingerprint, core file, deployment), each matched against a strict pattern before it reaches flare's command line. Tender refuses flare off Linux, on a GPU whose compute capability (`nvidia-smi --query-gpu=compute_cap`, also sent as the heartbeat's `gpu_compute_capability`) isn't 10.3, 12.0 or 12.1, and `flare` settings on any other runtime.
- **Load.** `flare run <core> --deployment <id> --dangerously-accept-publisher <name> --dangerously-approve-key <fingerprint> --embedding-table-storage disk --embedding-table-cache-size 1G --memory-limit <memory_mb>M`, with its trust store, core cache and `HOME` under Tender's state directory. Roundhouse already verified the publisher, so flare trusts exactly the key it names. The head, or a lone node, adds `--host 127.0.0.1 --port <port> --served-model-name <model> --no-advertise`.
- **Pools.** Only the arm64 build has RoCE, so flare pools need arm64 nodes, split `tensor` and no `tensor_split`. Every rank downloads the core and runs `--rank <rank> --rendezvous <head address>:<port> --tensor-parallel <ranks> --prestaged`, with the pool's `rdma_devices` as `[roce] devices` in its config. Each worker keeps its connection to the head's rendezvous port open as the rank-control channel: the head has joined when every peer's connection is there, and a rank whose end sits in CLOSE_WAIT has lost a peer, which doesn't count toward its three crashes. Readiness uses port 9 as for the other runtimes, never the rendezvous port, where a stray connection would take a place in flare's admission queue.
- **Open.** flare 0.8.0 opens a short-lived listener on `0.0.0.0` during startup (`distribution.rs`), with no flag to bind it elsewhere. Speed, RoCE, memory use and that listener need checking on two Sparks. Tested here: the real 0.8.0 amd64 binary installs and accepts the single, head and worker command lines.

### vLLM and MLX

- **Install.** A pinned uv puts a managed Python 3.12 and a venv in `<runtimes>/<runtime>/<version>`, then installs the vLLM version the placement's `runtime_version` names (CUDA build, CPU build for tests), 0.35.0 or 0.36.0, or `mlx-lm==0.32.2`. Tender installs both vLLM versions so a node keeps serving 0.35.0 models until Roundhouse moves them to 0.36.0, the first release that loads Qwen4 MoE (`qwen4_moe`) models; any other version rejects the placement. vLLM first checks `nvidia-smi` (found as in NVIDIA detection above) and stops with "no NVIDIA driver found" without it, then checks that torch sees the GPU. vLLM publishes only CUDA 13.2 wheels of 0.35.0 and 0.36.0 (PyPI and wheels.vllm.ai have no others), so Tender installs torch for the same CUDA (`--torch-backend cu132`) and records it as `cuda` in `tender-install.json`. A driver that supports an older CUDA, from `nvidia-smi`'s header, runs the wheels' compiled kernels but can't compile their PTX, so a model that needs a PTX-only kernel (such as the FP4 repack on GB10) would crash mid-load with "unsupported toolchain". The heartbeat reports the driver as `gpu_driver_version` and `gpu_cuda_version` (contract 1.15.0).
- **CUDA forward compatibility** (contract 1.16.0, `internal/runtime/vllm/compat.go`). On such a driver, the vLLM install, or the next load from an install made before v0.2.21 (the placement loop installs only a missing version), downloads NVIDIA's `cuda-compat-13-2` package (driver 595.112.13 user space, sha256 pinned per architecture), unpacks only `usr/local/cuda-13.2/compat/` into `<runtimes>/cuda-compat/13.2/lib` with the venv's Python, and never installs a system package. It then calls `cuInit` through those libraries. Success with CUDA 13.2 or later is recorded as usable in `<runtimes>/cuda-compat/13.2/tender-install.json`, the vLLM install's `tender-install.json` gets `compat`, and every vLLM process, pool ranks included, starts with that directory first on `LD_LIBRARY_PATH`; nothing else sees it. Error 804 (CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE), or a driver version still too old, is recorded as unavailable, and later vllm placements needing more CUDA than the driver are rejected: "driver CUDA 13.0 is older than runtime CUDA 13.2 and forward compatibility is unavailable on this GPU". Other errors record nothing, so the next install tries again. NVIDIA documents forward compatibility only for datacenter, NGC-ready RTX and Jetson GPUs; the GB10 in a DGX Spark ran Qwen4 FP4 on vLLM 0.36.0 with it by hand. The heartbeat reports `gpu_cuda_compat` (`usable` or `unavailable`) and `gpu_cuda_compat_version`. Once the driver itself supports the CUDA, the libraries go unused. On a GPU that shares system memory, such as the DGX Spark's GB10, `nvidia-smi` reports no GPU memory (`[N/A]`), so vLLM sizes `--gpu-memory-utilization` against the system's MemTotal, and the heartbeat leaves out `gpu_memory_*`. MLX needs native arm64 macOS 14 or later and checks that Metal is available.
- **Models.** Roundhouse's cache serves a model directory (`config.json`, `*.safetensors`, tokenizer files) as one tar archive, since a placement has one link and one checksum. Tender verifies it, unpacks it and loads the directory offline (`HF_HUB_OFFLINE=1`).
- **vLLM** runs `vllm serve <dir> --served-model-name <model>` with `--disable-log-requests --disable-uvicorn-access-log`, and `--gpu-memory-utilization` set to the placement's memory over the GPU's total. A model's `reasoning_parser` (contract 1.11.0), such as `qwen3`, becomes `--reasoning-parser`, so thinking arrives in `delta.reasoning`. Contract 1.16.0 adds `tool_call_parser` (`--enable-auto-tool-choice --tool-call-parser`, without which a chat with tools gets raw tool-call markup as content), `tokenizer_mode` (`--tokenizer-mode`, only modes that need no remote code) and `tokenizer`, a directory inside the model's files passed as `--tokenizer`, such as the `tokenizer-compat` folder Qwen4 ships for clients that don't run its Python tokenizer. A parser or tokenizer mode the placed vLLM version doesn't have rejects the placement, since `vllm serve` would refuse to start; each version's list sits next to its pin, and 0.36.0 adds `ergo` and `qwen4`. It listens only once the model is warmed up.
- **MLX** runs `mlx_lm server --model <model> --log-level CRITICAL` from a working directory where the placed model's name is a symlink to its files. mlx_lm loads whatever a request's `model` names, but the proxy only forwards a request to the server of the model the body names, so that name is always the server's own model. The proxy's optional `Rewrite` hook removes `adapters` and `draft_model`, which would also load other files.
- **Still open:** the CUDA install, GPU memory sharing, load times and the GPU orphan test need an NVIDIA machine and a DGX Spark. See "Needs an NVIDIA machine" in [spikes/vllm.md](spikes/vllm.md).

### Runtime installation

- Tender installs each runtime itself, at a version pinned by the Tender release.
- It uses a release binary where the runtime publishes one, and an isolated Python environment or a container where it does not.
- When a placement carries `runtime_sources`, Tender downloads those upstream archives from Roundhouse's cache instead of GitHub, but only when their hashes are exactly the set the Tender build pins for that version and machine, in any order. The CUDA llama.cpp build is two archives. An older Roundhouse sends one `runtime_source` with `runtime_sha256`, which Tender accepts only for a build that is one archive with that pinned hash. Either way Roundhouse cannot choose what runs.
- GPU drivers must already be installed. Tender reports a clear error when they are missing.
- Phase 0 confirms how each runtime loads and unloads a model before its adapter is written, because these interfaces change between releases.

### Model downloads

- Downloads come from Roundhouse's model cache, through the signed link in the placement.
- Tender checks free disk space first, resumes interrupted downloads and verifies a checksum before loading.
- **Parallel pieces.** The first request always asks for `Range: bytes=<offset>-`. When the server answers 206 with the file's size and at least 128 MB is missing, the missing part is cut into up to `download_streams` pieces (default 4, each at least 64 MB). That first response fetches the first piece and one `Range` request each fetches the others, writing to their offsets in the `.part` file. `<file>.part.pieces` records each piece's start, end and progress, saved every 2 seconds after syncing the part file, and when the download stops, so the next attempt asks only for what is missing. The SHA-256 is then read over the whole file. A small file, or a server that answers 200 and ignores Range, downloads with one request as before, hashing as it goes.

## Placement loop

Tender compares what Roundhouse wants with what the node has, and closes the gap one safe step at a time.

1. A heartbeat reply shows a new placement version, and Tender fetches it.
2. Tender works out which models to add and which to remove.
3. It checks memory and disk for the additions. If they do not fit, it reports a rejection and changes nothing.
4. It drains each model being removed: it takes no new requests, lets running ones finish or reach a time limit, then unloads the model.
5. It installs the runtime if the node lacks it, downloads any missing model and reports progress: a `download_progress` event per 1% of the file (per 256 MB when the size is unknown), at least 2 seconds apart, plus one at 100%.
6. It loads each new model, waits for a health check, runs one test prompt and measures tokens per second. An embedding model, which llama.cpp marks with a `pooling_type` key in its GGUF metadata, cannot generate text, so it gets one tiny `/v1/embeddings` request instead and reports 0 tokens per second. When the health check or test prompt fails, the failed event's detail ends with the last 8 lines the runtime's server logged during this load, so it says why. Only output since this load started is read, and the runtime has had no traffic but Tender's fixed test request, so no prompt or reply content appears. mlx_lm loads the model on its first request and answers 404 when it can't, which Tender reports as "mlx_lm could not load the model".
7. It reports the model ready, and Roundhouse starts routing requests to it.
8. It saves the applied placement and the model inventory to the state file.

Details:

- **Fit check.** Each model needs `memory_mb`, but never less than its weights plus 10% (`size_mb` × 1.1), since weights that can't fit in memory can't load whatever memory figure the placement gave. Memory is checked twice. First, models together may use at most a budget: the card's memory on a machine with a discrete NVIDIA GPU, system memory otherwise, less the placement's `reserve_mb` (an admin's per-node reserve for other work), and on Apple silicon no more than the GPU's share of unified memory (`iogpu.wired_limit_mb` when it is set, otherwise 2/3 of RAM up to 36 GB and 3/4 above; Roundhouse uses the same share). The models that stay loaded count against it. Second, the additions must fit in what is free right now, on the card with a discrete GPU and in available memory otherwise, plus what removed models free, so a load never runs into memory a game or another app holds. A refusal about one model names it in the `placement_rejected` event's `model`. The DGX Spark shares one memory between CPU and GPU, so system memory already covers it (`nvidia-smi` reports no separate memory there). Heartbeats still report system memory only, because the contract has no GPU memory field. Downloads (`size_mb`, for files not already on disk) must fit in free disk and under `disk_limit_gb`. A split GGUF also needs room for its largest split while it unpacks, which Tender checks before unpacking (see llama.cpp models). A runtime the node has no adapter for is also a rejection, and so is a pooled MLX model. A pool rank's floor is `pool.weights_mb` × 1.1, its part of the weights. A flare core alone on a node needs only `memory_mb`, since most of its files are embedding tables flare keeps on disk; its disk check still counts `size_mb`. A llama.cpp worker's disk check counts `weights_mb` for its tensor cache instead of a download; a vLLM worker downloads the whole model like any rank (see Pools).
- **Deleting model files.** Every heartbeat lists the model files on disk in `model_files` (model, runtime, sha256, size in MB rounded up), so Roundhouse can show what is cached. A placement's `delete_files` names models whose files to delete. Tender deletes them after the placement's other steps, and only when the placement no longer lists the model and it is neither loaded nor draining; otherwise it reports `delete_skipped` with the reason. A deletion reports `files_deleted` with `freed_mb`. Each adapter removes only that model's own files (the `.gguf` with its `.sha256` and `.part`, a split GGUF or MLX directory, and its download archive) inside the model directory, refuses names with `..`, a leading dot, `\` or `:`, and never follows a symlink out. A name with no files left is a no-op. Tender applies a placement only when its version changes, so Roundhouse sends deletions in a new version.
- **What counts as a change.** A model is reloaded when its runtime, runtime version, checksum, context, reasoning parser, tool call parser, tokenizer mode, tokenizer, `pool` or `flare` settings change. The `source` link is ignored, since it changes on every fetch.
- **Time limits.** Draining waits up to 2 minutes, then unloads anyway. A loaded model has 10 minutes to pass its health check.
- **A model that fails to come up** is reported `failed` and the rest of the placement still applies. The next placement version retries it.
- **Events** wait in a queue while Roundhouse is unreachable and are sent once it answers again. The queue lives in memory, and a batch Roundhouse refuses with a 4xx is dropped. Tender cuts any `detail` to 2000 characters first, since Roundhouse refuses the whole batch when one is longer.

### Failure handling

| Failure | Behaviour |
| --- | --- |
| Runtime crash | Restart with backoff (1 s, then 2 s, up to 30 s). For vLLM and MLX, Tender reads what that run wrote to its log first: a failure no restart can fix, such as Transformers or vLLM not knowing the model's architecture, a CUDA PTX, kernel-image or driver-version error, or vLLM finding no memory left for the KV cache (only a placement with more memory fixes that), marks the model failed at once, with that line as the failure detail (at most 300 characters). Any other crash's detail names only the last exception's class, since its message could quote a request. Until the restarted runtime passes its health check, the model shows `loading` in heartbeats and the proxy refuses it, and a `failed` event says it is restarting; a `ready` event follows. Three crashes without 10 stable minutes between them mark the model failed, and the runtime unhealthy, until the next placement version, which retries it |
| Roundhouse unreachable | Keep serving the last known placement. The proxy still accepts valid tokens, because it verifies them with the stored public key. Events wait in a queue of up to 1000, which drops download progress first when full, and are sent in order once a heartbeat succeeds. A model's new download progress replaces its progress still waiting, so a backlog never delays a `ready` or `failed` event |
| Tender restart or reboot | Reload the last placement from a small local state file and bring the same models back up |
| Rejected placement | The node keeps its previous state, and the Roundhouse admin console shows why |
| A pool's other rank goes away | The head's llama-server exits on its next request to the worker. Tender restarts it only once the worker answers again, and that exit doesn't count toward the three crashes, even when the worker was already back, so the pooled model comes back when both ranks are back. ggml-rpc-server doesn't exit when the head goes away; it waits for the next client. Meanwhile the head shows `waiting` in `pool_ranks`. A crashed worker restarts like any runtime. A vLLM head notices on its next request: its engine stops and `vllm serve` exits, Tender restarts it once the peers answer on the link, and the worker, which exits when its rank fails, restarts once the head's store answers. Both rejoin by themselves, and only the rank that died first counts the crash |

## Updates

An admin updates one node at a time from the Roundhouse console. Tender never updates itself on its own.

1. The heartbeat reply carries `tender_version_wanted` and a `tender_update` with a signed cache link.
2. Tender downloads the binary and verifies its signature against a release key built into the running binary. Its private half is kept offline and in the release workflow's secret, never on Roundhouse, so a compromised Roundhouse cannot push code to nodes.
3. Tender drains, swaps the binary and restarts through the service manager. Runtime processes keep running and the new Tender adopts them, so no model reloads.
4. If the new version sends no healthy heartbeat within five minutes, the previous binary is restored.

How it works, in `internal/update`:

- **The release key** is an Ed25519 public key set at build time with `-ldflags "-X main.releaseKey=..."`. A build without one refuses every update. `scripts/release.sh` builds and signs the release binaries; `internal/update/testdata/dev-release.key` is a dev key for tests and local builds, whose versions end in `+dev`.
- **What is signed.** The signature covers `"tender " + version + "\n" + sha256 + "\n"` (lowercase hex), so a signed binary can't be offered as another version. Tender also refuses a version older than the one it runs, comparing semantic versions and ignoring `+dev`, as `rejected`. A build whose version is not semantic, such as a plain `go build` (`dev`), takes any version.
- **Download.** Tender checks the version and signature first, then downloads the binary to `<data>/updates/` and checks its SHA-256, all before anything changes. A signature mismatch, or a build with no release key, is reported as a `failed` event with `update_result: rejected`, and the node refuses that version from then on, since retrying can't fix it. Any other failure, such as the download or a checksum mismatch (a captive portal, or a damaged download), is reported with `update_result: retrying`, and the node tries again after 10 minutes. Either way the node keeps serving.
- **Swap.** Tender drains (up to 2 minutes), copies itself to `<binary>.previous`, writes `<data>/update.json` with the probation length, renames the new binary into place, and exits with code 75. The service manager restarts it, since neither systemd nor launchd restarts a clean exit.
- **Watchdog.** Before it swaps the binary, Tender installs and starts a second service, `tender-update-watchdog`, that runs `<binary>.previous update-watchdog`. If the watchdog cannot be installed, the update stops there. When `update.json` is still open five minutes after the watchdog started, it puts the previous binary back and restarts the service. It times those five minutes on the monotonic clock, so a sleep or a wall-clock jump (WSL after the host sleeps, a board with no real-time clock) does not roll back a good release. Because the watchdog is a service that starts at boot, it also rolls back a new binary that crashes before any of its code runs, even after a reboot during the probation; after a reboot the new binary gets a full five minutes again. The new Tender closes `update.json` after its first heartbeat Roundhouse accepts and removes the watchdog service; after a rollback, the previous Tender removes it.
- **After a rollback** the previous Tender sends a `failed` event with `update_result: rolled_back`, and ignores that version until Roundhouse wants another one.
- **Final results are sent again.** Roundhouse keeps an update open, holding back updates on every other node, until it hears `rolled_back` or `rejected`, but the event queue is in memory and can lose that event. So while a heartbeat reply still offers a version the node rolled back or rejected, the node sends that final result again, at most every 10 minutes. Roundhouse applies it once and ignores repeats.

Every update failure event carries `tender_version`, the version the update was to, so Roundhouse matches on that and `update_result` rather than on `detail`.

Runtime updates take the same path, except the affected models are drained and reloaded.
