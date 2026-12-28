# Tender docs

Tender is the node client for Roundhouse. It installs and supervises local model runtimes (llama.cpp, vLLM, MLX, NVIDIA Hyperflare) on a machine and puts an authenticating proxy in front of them, so Roundhouse can place models on the machine and send it inference requests.

The docs are plain Markdown in three groups.

## User docs

Plain-language guides for people setting up and living with a node.

| Page | Contents |
| --- | --- |
| [user/getting-started.md](user/getting-started.md) | What you need and how to connect a computer |
| [user/everyday-use.md](user/everyday-use.md) | Checking on it, pausing it and removing it |

## Architecture

How Tender works, for people changing it.

| Page | Contents |
| --- | --- |
| [architecture/overview.md](architecture/overview.md) | The control loop, proxy, runtime adapters, placement loop, failure handling and updates |
| [architecture/operations.md](architecture/operations.md) | Commands, config file, file locations and service behaviour |
| [architecture/contract.md](architecture/contract.md) | The API between Tender and Roundhouse, defined in `api/openapi.yaml` |
| [architecture/release-key.md](architecture/release-key.md) | Making the release signing key and cutting a release with a tag |
| [architecture/decisions.md](architecture/decisions.md) | Settled design decisions |
| [architecture/spikes/](architecture/spikes/) | How each runtime and service manager was confirmed to work |

## Plan

| Page | Contents |
| --- | --- |
| [plan/build-phases.md](plan/build-phases.md) | Build phases and when each one is done |
| [plan/risks.md](plan/risks.md) | Tracked risks and how each is handled |
