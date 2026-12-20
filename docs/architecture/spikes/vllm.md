# vLLM spike

**Verdict: confirmed on CPU, pending on NVIDIA.** One `vllm serve` process per model loads and unloads cleanly under a long-lived Go supervisor, and its HTTP surface fits the `Adapter` interface. The CUDA install, GPU memory sharing, and load times still need a run on an NVIDIA machine and a DGX Spark.

Tested: vLLM 0.35.0 (`+cpu` wheel), torch 2.14.0+cpu, Python 3.12 from uv 0.12.9, Debian 13 x86_64, 4 cores, 8 GB, with `Qwen/Qwen2.5-0.5B-Instruct`. Scripts are in `spikes/vllm/` and `spikes/supervisor/`.

## Adapter operations

| Operation | How |
| --- | --- |
| Install | `spikes/vllm/install.sh <dir> 0.35.0 cuda`: a pinned uv binary, a uv-managed Python 3.12 and a venv, all under `<dir>`; then `uv pip install vllm==0.35.0 --torch-backend auto`. The PyPI wheel exists for x86_64 and aarch64 (DGX Spark). The CPU variant installs the `+cpu` wheel from the GitHub release. The CPU install took 33 s and uses 3.4 GB, 3.2 GB of it the uv cache, which Tender can delete afterwards. The container `vllm/vllm-openai:v0.35.0` (amd64 and arm64) is the fallback but needs Docker and the NVIDIA container toolkit |
| Install: missing drivers | Before installing, run `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader`. If `nvidia-smi` is missing, or it fails, Tender stops with `vllm: no NVIDIA driver found` (exit 3; confirmed on this orb). After install, also check `python -I -c 'import torch; print(torch.cuda.is_available())'` because the driver can be too old for the CUDA build in the wheel |
| Detect | `<dir>/VERSION` is written by install (`0.35.0+cpu 2.14.0+cpu`); confirm with `<dir>/venv/bin/vllm --version` |
| List models | Model dirs under Tender's model directory that hold `config.json`, `*.safetensors` (or `model.safetensors.index.json` and shards) and the tokenizer files. vLLM's `GET /v1/models` lists only the one served model, so it is no use for disk listing |
| Download | Tender's own downloader. The format is a standard Hugging Face safetensors directory: `config.json`, `generation_config.json`, `model*.safetensors` (+ index), `tokenizer.json`, `tokenizer_config.json`, plus `vocab.json`/`merges.txt` for BPE tokenizers. Roundhouse's cache should serve it as one archive or a file list |
| Load | See the command below. It opens its port only once the weights are loaded and warmed up, so the "listening" step and readiness are the same thing here |
| Unload | SIGTERM to the **process group**; it exited in 0.7 to 3.5 s with the port closed. Start it with `Setpgid`, because vLLM forks an engine core and a worker |
| Health | `GET /health` returns 200 with an empty body, or 503 when the engine is dead. `GET /v1/models` returns the `--served-model-name` |
| Endpoint | `http://127.0.0.1:<port>`; the request `model` must be the `--served-model-name`, otherwise it returns 404 with `Valid aliases: ...` |

Load command:

```sh
HF_HUB_OFFLINE=1 HF_HOME=<dir>/hf-empty VLLM_CACHE_ROOT=<dir>/cache TMPDIR=<dir>/tmp/<model> \
VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
<dir>/venv/bin/vllm serve <model-dir> --served-model-name <model> \
  --host 127.0.0.1 --port <port> --max-model-len <context> \
  --gpu-memory-utilization <memory_mb / gpu total> \
  --disable-log-requests --disable-uvicorn-access-log
```

- **Request logging off:** `--disable-log-requests` (the default; vLLM's parser makes it the inverse of `--enable-log-requests`) and `--disable-uvicorn-access-log`. Leave `--enable-log-outputs` unset. A marker string in the test prompt never appeared in the log or anywhere on disk.
- **On-disk prompt cache:** none by default. Prefix caching is in GPU memory only. KV data is written outside memory only when `--kv-offloading-size` or `--kv-transfer-config` is set, so Tender must never pass them.
- **Other disk writes:** each launch leaves a 2.5 KB `vllm_dist_*` rendezvous file in `TMPDIR`, which holds no prompt data. Setting `TMPDIR` per model lets Unload delete them.
- **Offline:** `HF_HUB_OFFLINE=1` with a local path works. A bad path exits with code 1 after about 12 s, before the port opens.

## Load and unload without restarting Tender

`spikes/supervisor` (Go, `go run spikes/supervisor/main.go spikes/vllm/plan-cpu.json`) ran this sequence in one process: load, load again (no-op), stream a reply, request the wrong model, unload, unload again (no-op), load a second server, unload it, and reload the first. Every step passed. Load took 80 to 90 s on 4 CPU cores, nearly all of it torch.compile warmup. vLLM saved no compile cache, so every load pays that time again.

**A crash leaves orphans.** `spikes/vllm/orphans.sh` killed only the API server with SIGKILL. Its engine core and worker survived with their parent set to 1, holding 4.3 GB, and the reload then hit the OOM killer. A SIGKILL to the process group removed them all. The adapter must therefore signal `-pgid` on Unload and after any crash, before it restarts the model.

Two servers at once did not fit in 8 GB on CPU, which is a limit of this orb, not of vLLM.

## Needs an NVIDIA machine and a DGX Spark

1. `install.sh <dir> 0.35.0 cuda` unattended on x86_64 + NVIDIA and on DGX Spark (aarch64, GB10), and confirm that `--torch-backend auto` picks a CUDA build that the installed driver supports.
2. The driver-preflight error on a machine with a GPU but a too-old or broken driver.
3. Load time on GPU, and whether the CUDA graph and torch.compile caches under `VLLM_CACHE_ROOT` make the second load faster.
4. Two models on one GPU, each with its own `--gpu-memory-utilization`, then unload one and check with `nvidia-smi` that its memory is freed.
5. The same orphan test on GPU: after SIGKILL of the API server, does GPU memory stay held until the group is killed?
6. Confirm that a prompt marker reaches no log and no file with prefix caching on.
7. DGX Spark's unified memory: check how `--gpu-memory-utilization` behaves when the GPU and CPU share memory.
