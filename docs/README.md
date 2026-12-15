# Tender: project plan

Tender is the node client for Roundhouse. It installs and supervises local model runtimes and puts an authenticating proxy in front of them.

> Status: planning only. These documents record the agreed plan. No development has started.

## Purpose

Tender is a small Go service installed on every machine that serves models. It makes that machine a managed node of [Roundhouse](https://claude.ai/artifact/JcJiTfg1Fn8osQXinGrZnn).

### In scope

- Enrolling a machine with a one-time join token
- Reporting capability and state: memory, runtimes installed, models on disk, models loaded, speed, queue depth and health
- Carrying out placement: downloading, loading and unloading the models Roundhouse assigns
- Installing the model runtime, supervising its process and restarting it when it fails
- Guarding the runtime behind a proxy that accepts only Roundhouse's requests
- Running as a system service on Linux, WSL and Apple silicon Macs

### Out of scope

- Running inference itself
- Choosing which models to run
- Any chat or agent logic
- A user interface beyond a command line
- Loading models automatically on demand (planned for a later Roundhouse phase)

## Documents

| Document | Contents |
| --- | --- |
| [decisions.md](decisions.md) | The settled design decisions |
| [architecture.md](architecture.md) | How Tender fits with Roundhouse, the runtime adapters and the placement loop |
| [contract.md](contract.md) | The API contract between Tender and Roundhouse |
| [operations.md](operations.md) | Install, the command line, service setup and updates |
| [build-phases.md](build-phases.md) | Build phases and when each one is done |
| [risks.md](risks.md) | Tracked risks and how each is handled |
