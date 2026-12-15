# Build phases

The contract and a mock Roundhouse come first, so Tender, Roundhouse and Steward can all be built at the same time.

| Phase | Builds | Done when |
| --- | --- | --- |
| 0. Spikes | How each runtime installs unattended, loads, unloads, lists models and reports health; streaming pass-through in a Go proxy; service install on Linux, WSL and macOS | Each first-version runtime has a confirmed way to load and unload a model without restarting Tender |
| 1. Contract and mock | The OpenAPI file agreed with Roundhouse; a mock Roundhouse; enroll, heartbeat and events | Tender enrolls against the mock and its heartbeats pass schema validation |
| 2. Proxy | Token check, streaming pass-through, queue depth, the `no-store` flag | A signed request streams a reply, an unsigned one is refused, and a `no-store` request writes nothing to disk |
| 3. Placement on the first runtime | Runtime install, the reconcile loop, download, load, unload and drain for llama.cpp | A placement change in the mock ends with the model serving and no manual step on the node |
| 4. More runtimes | vLLM and MLX adapters with process supervision | The same placement test passes on an NVIDIA machine and on a Mac |
| 5. Hardening | Crash recovery, offline behaviour, signed updates with rollback, packaging | A node survives a runtime crash, a Roundhouse outage and a reboot with no manual action |

## Where the projects meet

Roundhouse v0 talks to a hand-configured runtime, which uses the same OpenAI format as Tender's proxy. Swapping in a real Tender node after Phase 2 changes only the address and the token.
