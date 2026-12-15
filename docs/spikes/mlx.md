# MLX spike

**Verdict: confirmed.** One `mlx_lm server` process per model loads, serves, and unloads under a long-lived Go supervisor in under a second each way. Two traps need handling in the adapter and the proxy: the request's `model` field, and logging.

Tested: mlx-lm 0.32.2 with mlx 0.32.5, Python 3.12 from uv 0.12.9, macOS 27.2 on an Apple M6 VM with 15 GB, using `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, `Qwen3-0.6B-4bit` and `Llama-3.2-3B-Instruct-4bit`. Scripts are in `spikes/mlx/` and `spikes/supervisor/`.

## Adapter operations

| Operation | How |
| --- | --- |
| Install | `spikes/mlx/install.sh <dir> 0.32.2`: a pinned uv binary, a uv-managed Python 3.12 and a venv, all under `<dir>`; then `uv pip install mlx-lm==0.32.2`. It took 4 s from a cold cache and uses 890 MB, 400 MB of it the uv cache. For an offline install from Roundhouse's cache, a 40-wheel, 82 MB wheelhouse installed with `uv pip install --no-index --find-links <wheelhouse> mlx-lm==0.32.2` (confirmed) |
| Install: missing drivers | Metal ships with macOS, so there is no driver to install. Preflight checks `uname -s` is Darwin, `uname -m` is arm64, `sysctl sysctl.proc_translated` is not 1 (Rosetta), and macOS 14 or later (the oldest mlx wheel tag). After install, `python -I -c 'import mlx.core as mx; print(mx.metal.is_available())'` must print True |
| Detect | `<dir>/VERSION` is written by install (`0.32.2 0.32.5`, for mlx-lm and mlx) |
| List models | Model dirs under Tender's model directory that hold `config.json`, `*.safetensors` and `tokenizer_config.json`. The server's `GET /v1/models` lists only the served model plus anything in the HF cache, so it is no use for disk listing |
| Download | Tender's own downloader. The format is an MLX model directory, such as an `mlx-community` repo. The minimal set that loaded is `config.json` (with the `quantization` block), `model.safetensors` (or index + shards), `tokenizer.json` and `tokenizer_config.json` |
| Load | See the command below. It listens after 0.6 s, and a 3B 4-bit model answered its first token 1.1 s after start |
| Unload | SIGTERM; it exits at once with the port closed. It is a single process with no children. After a SIGKILL (simulated crash), a reload on the same port worked |
| Health | `GET /health` returns `{"status": "ok"}` while the generation thread is alive. By its code it also returns 200 while the weights are loading, so it does not prove the model loaded. If loading fails (bad path), the process stays up and returns 503 `unavailable`. Tender must check the model dir before Load, and treat a lasting 503 as a failed load |
| Endpoint | `http://127.0.0.1:<port>`, with `"model": "default_model"` in the request |

Load command:

```sh
mkdir -p <dir>/hf-empty/hub
HF_HUB_OFFLINE=1 HF_HOME=<dir>/hf-empty HF_HUB_DISABLE_TELEMETRY=1 \
<dir>/venv/bin/python -I -m mlx_lm server --model <model-dir> \
  --host 127.0.0.1 --port <port> --log-level CRITICAL
```

The empty `hf-empty/hub` dir is needed. Without it, every `GET /v1/models` writes a `CacheNotFound` traceback to the log.

## The proxy must pin the request's model

mlx_lm loads whatever the request's `model` field names, replacing the loaded model. A request naming another model made the server try to fetch it. `HF_HUB_OFFLINE=1` stopped it with a 404, but by its code (`ModelProvider.load`) a request naming a local path would load that path. **The proxy must replace `model` with `default_model`** before it forwards a request to MLX.

## Logging and prompt cache

- **Request logging off:** `--log-level CRITICAL` is required. At the default INFO, a request with invalid JSON is logged with its raw body, which leaks prompt text. With CRITICAL, a marker string in test prompts never reached the log. The HTTP server still writes one access line per request (method, path, status) to stderr, with no content.
- **On-disk prompt cache:** none. The prompt cache is an in-memory LRU, and a file scan after a run found only `.pyc` files and the macOS Metal shader cache. `--prompt-cache-size 0` turns off in-memory reuse too (`cached_tokens` stayed 0 for a repeated prompt), if zero-retention requests should also skip memory.

## Load and unload without restarting Tender

`spikes/supervisor` (`go run spikes/supervisor/main.go spikes/mlx/plan.json`) ran this sequence in one process: load model A, load A again (no-op), stream a reply, load model B alongside, stream from both, unload A, unload A again (no-op), stream from B, reload A, SIGKILL B and reload it, then unload both. Every step passed in 5.5 s. Resident memory was 510 MB and 620 MB for the two models.

## Needs other hardware

Nothing needs NVIDIA. A run on a physical Mac with macOS 14 would confirm the oldest supported OS, since this VM runs macOS 27.
