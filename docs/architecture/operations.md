# Running a node

Reference for commands, config and files. The plain-language guide is in [../user/](../user/).

## Commands

| Command | What it does |
| --- | --- |
| `tender join <roundhouse-url> <token> [--proxy-url URL]` | Creates the node key, enrolls, writes the config and state, installs and starts the service. `--proxy-url` sets the address Roundhouse uses to reach the proxy, such as a Tailscale name; it defaults to one derived from `listen` |
| `tender status` | Connection, placement version, models loaded and queue depth |
| `tender logs` | Follows the service log (journald or the launchd log). Lifecycle events only |
| `tender drain` / `tender undrain` | Stops or resumes taking new requests; running requests finish. Heartbeats report `draining` |
| `tender leave` | Unloads models first (stopping the service leaves runtimes running), then deregisters, uninstalls the service and removes the key |
| `tender run` | The service entry point: heartbeat loop, proxy and placement loop. Exits 0 on SIGTERM |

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

Set `TENDER_CONFIG` to use a config file somewhere else.
