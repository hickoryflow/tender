# Contract with Roundhouse

Five calls make up the whole interface. Tender and Roundhouse both build against this contract before either has working code.

## Calls

| Call | Direction | Purpose |
| --- | --- | --- |
| `POST /api/nodes/enroll` | Tender to Roundhouse | Sends the one-time join token and the node's new public key. Receives a node ID and Roundhouse's public key |
| `POST /api/nodes/{id}/heartbeat` | Tender to Roundhouse | Sends capability and state every 10 seconds. The reply carries the current placement version and the Tender version wanted |
| `GET /api/nodes/{id}/placement` | Tender to Roundhouse | Fetches the desired state when the version changes |
| `POST /api/nodes/{id}/events` | Tender to Roundhouse | Reports download progress and each load, unload or failure |
| `POST /v1/chat/completions`, `POST /v1/embeddings` | Roundhouse to Tender's proxy | Inference in the OpenAI format, passed through to the runtime |

## Authentication

- **Control calls:** Tender signs every control call with its private key. Roundhouse checks the signature against the public key it stored at enrollment. Removing that key revokes the node.
- **Inference calls:** Roundhouse signs every inference call with a short-lived token. Tender verifies it with the Roundhouse public key it received at enrollment.
- **Zero retention:** an inference call carries a `no-store` flag for zero-retention requests.

## Heartbeat body

```json
{
  "tender_version": "0.1.0",
  "hardware": {"os": "linux", "accelerator": "nvidia", "memory_total_mb": 32000, "memory_free_mb": 9000},
  "runtimes": [{"name": "vllm", "version": "x.y", "healthy": true}],
  "models_on_disk": ["qwen3-coder-30b"],
  "models_loaded": [{"model": "qwen3-coder-30b", "runtime": "vllm", "context": 32768, "tokens_per_second": 85}],
  "queue_depth": 0,
  "placement_version": 14
}
```

## Placement reply

```json
{
  "version": 15,
  "models": [
    {"model": "qwen3-coder-30b", "runtime": "vllm", "runtime_version": "x.y", "source": "https://roundhouse.internal/cache/qwen3-coder-30b?expires=...&sig=...", "sha256": "...", "context": 32768, "memory_mb": 24000}
  ]
}
```

## Keeping the projects in step

- The contract lives in one OpenAPI file that both repositories copy.
- Roundhouse ships a mock Tender for its tests, and Tender ships a mock Roundhouse for its own.
- Roundhouse accepts the current and the previous contract version, so nodes can be updated one at a time.
