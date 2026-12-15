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

All three runtimes share one supervision design. Ollama is not supported because its main job, installing and managing models, is what Tender does itself.

### Runtime installation

- Tender installs each runtime itself, at a version pinned by the Tender release.
- It uses a release binary where the runtime publishes one, and an isolated Python environment or a container where it does not.
- GPU drivers must already be installed. Tender reports a clear error when they are missing.
- Phase 0 confirms how each runtime loads and unloads a model before its adapter is written, because these interfaces change between releases.

### Model downloads

- Downloads come from Roundhouse's model cache, through the signed link in the placement.
- Tender checks free disk space first, resumes interrupted downloads and verifies a checksum before loading.

## Placement loop

Tender compares what Roundhouse wants with what the node has, and closes the gap one safe step at a time.

1. A heartbeat reply shows a new placement version, and Tender fetches it.
2. Tender works out which models to add and which to remove.
3. It checks memory and disk for the additions. If they do not fit, it reports a rejection and changes nothing.
4. It drains each model being removed: it takes no new requests, lets running ones finish or reach a time limit, then unloads the model.
5. It installs the runtime if the node lacks it, downloads any missing model and reports progress.
6. It loads each new model, waits for a health check, runs one test prompt and measures tokens per second.
7. It reports the model ready, and Roundhouse starts routing requests to it.
8. It saves the applied placement and the model inventory to the state file.

Details:

- **Fit check.** The memory the additions need (`memory_mb`) must fit in free system memory plus what the removed models hold. Downloads (`size_mb`, for files not already on disk) must fit in free disk and under `disk_limit_gb`. A runtime the node has no adapter for is also a rejection. GPU memory is not checked yet.
- **What counts as a change.** A model is reloaded when its runtime, runtime version, checksum or context changes. The `source` link is ignored, since it changes on every fetch.
- **Time limits.** Draining waits up to 2 minutes, then unloads anyway. A loaded model has 10 minutes to pass its health check.
- **A model that fails to come up** is reported `failed` and the rest of the placement still applies. The next placement version retries it.
- **Events** wait in a queue while Roundhouse is unreachable and are sent once it answers again.

### Failure handling

| Failure | Behaviour |
| --- | --- |
| Runtime crash | Restart with backoff and report it. After three failures the model is marked failed until the placement changes |
| Roundhouse unreachable | Keep serving the last known placement. The proxy still accepts valid tokens, because it verifies them with the stored public key |
| Tender restart or reboot | Reload the last placement from a small local state file and bring the same models back up |
| Rejected placement | The node keeps its previous state, and the Roundhouse admin console shows why |

## Updates

An admin updates one node at a time from the Roundhouse console. Tender never updates itself on its own.

1. The heartbeat reply carries `tender_version_wanted` and a `tender_update` with a signed cache link.
2. Tender downloads the binary and verifies its signature against a release key built into the running binary. That key is kept offline, so a compromised Roundhouse cannot push code to nodes.
3. Tender drains, swaps the binary and restarts through the service manager. Runtime processes keep running and the new Tender adopts them, so no model reloads.
4. If the new version sends no healthy heartbeat within five minutes, the previous binary is restored.

Runtime updates take the same path, except the affected models are drained and reloaded.
