# Install and operation

A node goes from a bare machine to serving in two commands: install the binary, then join with a token.

## Command line

| Command | What it does |
| --- | --- |
| `tender join <roundhouse-url> <token>` | Enrolls the node, stores its credential and starts the service |
| `tender status` | Shows the connection, placement version, models loaded and queue depth |
| `tender logs` | Follows the service log |
| `tender drain` | Stops taking new requests so the machine can be used for something else |
| `tender leave` | Unloads models, deregisters the node and removes its credential |

## Running as a service

- **Service manager:** systemd on Linux and WSL, launchd on macOS. Tender starts at boot and restarts when it fails.
- **Config file:** the Roundhouse URL, the proxy listen address (local network or Tailscale interface), the model directory, a disk limit, and the directory where Tender keeps its runtimes.
- **State:** one small local file that holds the last placement and the model inventory. There is no database.
- **Logs:** lifecycle events only. Prompt and response content is never logged.
- **WSL:** needs systemd enabled and GPU passthrough working. Windows without WSL is not a target in the first version.

## Updates

An admin updates one node at a time from the Roundhouse console. Tender never updates itself on its own.

1. The admin sets the Tender version wanted for a node, and the next heartbeat reply carries it.
2. Tender downloads the new binary from Roundhouse's cache and verifies its signature against a release key built into the running binary.
3. Tender stops taking new requests, lets running ones finish, swaps the binary and restarts through the service manager.
4. Model runtime processes keep running across the restart, and the new Tender adopts them again, so no model reloads.
5. If the new version does not send a healthy heartbeat within five minutes, the previous binary is restored automatically.

Further rules:

- The release signing key is kept offline, not on the Roundhouse host, so a compromised Roundhouse cannot push its own code to nodes.
- Roundhouse accepts the current and the previous contract version, so nodes can be updated one at a time.
- Runtime updates follow the same path, except that the affected models are drained and reloaded.
- Runtime packages and Tender binaries are served from the same cache as model files.
