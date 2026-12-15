# Running a node

Reference for commands, config and files. The plain-language guide is in [../user/](../user/).

## Commands

| Command | What it does |
| --- | --- |
| `tender join <roundhouse-url> <token> [--proxy-url URL]` | Creates the node key, enrolls, writes the config and state, installs and starts the service. `--proxy-url` sets the address Roundhouse uses to reach the proxy, such as a Tailscale name; it defaults to one derived from `listen` |
| `tender status` | Connection, placement version, models loaded and queue depth. Needs no root |
| `tender logs` | Follows the service log (journald or the launchd log). Lifecycle events only |
| `tender drain` / `tender undrain` | Stops or resumes taking new requests; running requests finish. Heartbeats report `draining` |
| `tender leave [--local-only]` | Calls `DELETE /api/nodes/{id}` (a 401 counts as already removed), which stops routing at once. Then unloads models (stopping the service leaves runtimes running), uninstalls the service and removes the key and state file. If Roundhouse can't be reached it changes nothing; `--local-only` skips Roundhouse and leaves the node for an admin to remove. Model files stay in `model_dir` |
| `tender run` | The service entry point: heartbeat loop, proxy and placement loop. At start it brings back the placement in the state file, adopting runtimes still running. Exits 0 on SIGTERM and leaves runtimes running |

The service uses systemd on Linux and WSL and launchd on macOS, restarts on failure and starts at boot. Runtime processes outlive a Tender restart (`KillMode=process`, `AbandonProcessGroup`) and the new Tender adopts them.

## Config file

`tender join` writes the config file, so most nodes never need to edit it. The file is JSON. Fields you leave out take their defaults, and unknown fields are an error.

| Field | Default | Meaning |
| --- | --- | --- |
| `roundhouse_url` | set by `join` | Roundhouse's base URL |
| `listen` | `:8740` | The proxy's address. Use the Tailscale address, such as `100.64.0.5:8740`, to accept requests only over Tailscale |
| `model_dir` | `<data>/models` | Where downloaded models are kept |
| `disk_limit_gb` | `100` | The most space models may use. Tender rejects a placement that would go over it |
| `runtimes_dir` | `<data>/runtimes` | Where Tender installs runtimes, one directory per version |
| `state_file` | `<data>/state.json` | The node's ID, the last placement and the model inventory |

## Where files live

| | Linux and WSL | macOS |
| --- | --- | --- |
| Config file | `/etc/tender/config.json` | `/Library/Application Support/Tender/config.json` |
| `<data>` | `/var/lib/tender` | `/Library/Application Support/Tender` |
| Node private key | `<data>/node.key`, readable by root only | same |
| Status socket, for `tender status` (any user) | `/run/tender/status.sock` | `/var/run/tender/status.sock` |
| Control socket, for `drain`, `undrain` and `leave` (root only) | `/run/tender/control.sock` | `/var/run/tender/control.sock` |
| Runtime process logs and pid files | `<data>/llamacpp/` | same |

Set `TENDER_CONFIG` to use a config file somewhere else.
