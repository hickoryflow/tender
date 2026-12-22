# Decisions

Fifteen choices are settled. Some were carried over from the Roundhouse plan, and the rest were confirmed during Tender planning. No design decisions are open.

## Settled decisions

| Area | Decision |
| --- | --- |
| Language | Go, shipped as one binary per platform |
| Role | Supervises an existing runtime: llama.cpp, vLLM or MLX. Tender never runs a model itself |
| Placement | Roundhouse holds the desired state, which an admin sets. Tender makes the node match it |
| Network | Local network or Tailscale. No custom tunnel |
| Reporting | Every 10 seconds |
| Logging | Runtimes start with request logging off, and zero-retention requests skip any on-disk prompt cache |
| Runtimes | llama.cpp first, then vLLM, then MLX. Ollama is not supported |
| Node credential | Each node creates its own key pair when it joins and signs every control call. The private key never leaves the node |
| Model downloads | From Roundhouse's model cache, through short-lived signed links. Nodes never contact the model's original source |
| Updates | An admin starts each update, one node at a time. Binaries are signed and roll back automatically |
| Windows | Supported through WSL only for now |

## Confirmed during Tender planning

- **Plain Go, not Laravel Go.** Tender is a background service with no web pages, so it uses the Go standard library and needs no web framework.
- **A proxy in front of the runtime.** The runtime listens only on localhost. Tender exposes the one network port and checks a Roundhouse-signed token on every request, because most local runtimes have no real authentication of their own. The one exception is a pooled model's traffic between nodes, which binds only to the direct link's address (see Pools in [overview.md](overview.md)).
- **Tender dials out for control.** Enrollment, reports and placement are all calls from Tender to Roundhouse. The proxy port is the only thing Roundhouse calls inward.
- **Tender sets up the runtime.** It installs a pinned version of each runtime that a placement calls for, keeps each one in its own directory and updates it when instructed. GPU drivers and the operating system remain the machine owner's job.
