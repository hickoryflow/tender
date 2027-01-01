# Tender

Tender is the Go node client for Roundhouse. Start at `docs/README.md`; `docs/plan/build-phases.md` says when each phase is done.

## Layout

| Path | Owns |
| --- | --- |
| `api/openapi.yaml` | The contract with Roundhouse, including the signing and token formats |
| `internal/contract` | Go types for the contract. Change them together with `api/openapi.yaml` |
| `internal/identity` | Node key pair and control-call signing |
| `internal/control` | Client for enroll, heartbeat, placement and events |
| `internal/mockroundhouse`, `cmd/mock-roundhouse` | The mock Roundhouse that tests run against |
| `internal/proxy` | Inference proxy: token check, streaming pass-through, queue depth, `no-store` |
| `internal/runtime` | The `Adapter` interface; one subpackage per runtime (`llamacpp`, `vllm`, `mlx`, `flare`, `onnx`) |
| `internal/nvidia` | The one NVIDIA GPU check and `nvidia-smi` lookup, including WSL's `/dev/dxg` and `/usr/lib/wsl/lib` |
| `internal/download` | Resumable, checksum-verified downloads from the model cache |
| `internal/placement` | The reconcile loop |
| `internal/node` | The running node: heartbeat loop, proxy, placement loop and the local status and control sockets |
| `internal/config`, `internal/state` | Config file and the local state file |
| `internal/service` | systemd and launchd install |
| `internal/wslsetup` | WSL setup from inside WSL: `.wslconfig`, `/etc/wsl.conf` and the Windows sign-in task |
| `cmd/tender` | The command line |
| `docs/user/` | Plain-language guides for people running a node. No jargon |
| `docs/architecture/` | How Tender works, for an engineer or agent picking it up cold. `spikes/` holds Phase 0 findings |

## Rules

- `api/openapi.yaml` is the source of truth for the Roundhouse contract, and Roundhouse keeps a copy. Don't change it without agreement from the Tender coordinator, who takes it to the cross-project Space first.
- Standard library first. Add a dependency only when it removes real work, such as YAML parsing or OpenAPI validation.
- Never log prompt or response content. Log lifecycle events only.
- Runtimes listen on 127.0.0.1 only; the proxy is the one network port. The one exception is traffic between the ranks of a pooled model (contract 1.12.0), which binds only to the placement's `pool.address` on an RDMA-backed direct link, never to 0.0.0.0 or the LAN. A pooled model's API still listens on 127.0.0.1 behind the proxy, on the head only.
- Keep tests to a minimum: only critical code paths and critical math, such as auth, signing, no-store, downloads, supervision and the placement loop. No tests for wiring, parsing or plumbing. Tests that need the network or root go behind `-short` or an env var.
- Run `sh ci.sh main` in your orb before you push. CI runs the same script and must stay portable to Forgejo: plain shell, no GitHub-only actions or features. If CI fails after you push, fix your own code.
- Work autonomously. Bring only real, big decisions to the Tender coordinator.
- Update the docs in the same change as the code: user docs in plain, non-technical words, architecture docs short and factual. Plain Markdown only, no docs site.
- Archive a thread once its work is on main and nothing is left for it to do.
