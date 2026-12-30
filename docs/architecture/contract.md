# Contract with Roundhouse

[`api/openapi.yaml`](../../api/openapi.yaml) defines the whole interface and is the source of truth. Roundhouse keeps an identical copy, so any change goes to both projects together. The Go types in `internal/contract` mirror it, and the mock Roundhouse checks every request against it in tests. The mock also copies two Roundhouse behaviors the schema can't express: it refuses a whole event batch with 422 when any `detail` is over 2000 characters, and it offers a Tender update until the node reports that version or sends a `rolled_back` or `rejected` result for it (`retrying` keeps it open).

## Calls

| Call | Direction | Purpose |
| --- | --- | --- |
| `POST /api/nodes/enroll` | Tender to Roundhouse | Trades a one-time join token and the node's new public key for a node ID and Roundhouse's public key. Also sends the proxy URL Roundhouse should use |
| `POST /api/nodes/{id}/heartbeat` | Tender to Roundhouse | Reports the contract version it speaks (`contract_version`, since Roundhouse sends split GGUF models only to nodes on contract 1.8.0 or later), hardware (CPU architecture, memory bandwidth from Tender's spec table when it knows the GPU or Apple chip (contract 1.13.0), and on NVIDIA nodes the first GPU's name, its compute capability (contract 1.14.0, so Roundhouse sends flare only to GPUs that run it), the driver version and the newest CUDA it supports (contract 1.15.0, left out when `nvidia-smi` doesn't say), whether CUDA forward compatibility gives vLLM a newer CUDA (contract 1.16.0), so Roundhouse can avoid vLLM builds the node can't run, GPU utilization and, when the GPUs have their own, GPU memory, plus since contract 1.17.0 CPU use and the model disk's total size, since 1.23.0 its limit for model files, and since 1.20.0 the hottest GPU and CPU temperatures), direct links (contract 1.12.0: network interfaces backed by an RDMA device, read from `/sys/class/infiniband/*/device/net`, with their IPv4 address, speed and whether they are up; names outside the contract's pattern are left out), the node's ranks of pooled models (`pool_ranks`, contract 1.12.0), runtimes, models (since contract 1.17.0 each loaded model's `generated_tokens_total`, since 1.19.0 its `slots` and `in_flight`, since 1.21.0 for vLLM its FP4 path, FlashInfer and speculative acceptance rate, since 1.22.0 whether speculation is on), prefetch progress (contract 1.23.0) and queue depth every 10 seconds. The reply carries the current placement version, any Tender update wanted and, since contract 1.23.0, models to prefetch |
| `GET /api/nodes/{id}/placement` | Tender to Roundhouse | Fetches the desired models when the placement version changes |
| `POST /api/nodes/{id}/events` | Tender to Roundhouse | Reports downloads, loads, unloads, drains, rejections and failures |
| `DELETE /api/nodes/{id}` | Tender to Roundhouse | Removes the node on `tender leave`, the same as an admin revoke. A repeat call gets 401 because the key is gone, which Tender treats as already removed |
| `POST /v1/chat/completions`, `POST /v1/embeddings` | Roundhouse to Tender's proxy | OpenAI-format inference, passed through to the runtime. Since contract 1.13.0 a streamed chat reply gains a `: tender-timings {...}` SSE comment before `data: [DONE]`, and an embeddings reply an `X-Tender-Duration-Ms` header |

## Authentication

- **Control calls** are signed with the node's Ed25519 key. The signature covers the method, path, timestamp and body hash, and Roundhouse refuses a clock skew over 60 seconds. Removing the node's public key in Roundhouse revokes it.
- **Inference calls** carry a JWT that Roundhouse signs with Ed25519. It names the node and the model, lives at most 60 seconds, and the proxy checks it with the key it received at enrollment, so it keeps working while Roundhouse is down.
- **Zero retention** is the `no_store` claim inside that token, so it cannot be stripped in transit. The proxy then makes sure nothing about the request reaches disk.
