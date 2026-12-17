# Running a node

Reference for commands, config and files. The plain-language guide is in [../user/](../user/).

## Commands

| Command | What it does |
| --- | --- |
| `tender join <roundhouse-url> <token> [--proxy-url URL]` | Creates the node key, enrolls, writes the config and state, installs and starts the service. `--proxy-url` sets the address Roundhouse uses to reach the proxy, such as a Tailscale name; it defaults to one derived from `listen` |
| `tender status` | Connection, placement version, models loaded and queue depth. Needs no root |
| `tender logs` | Follows the service log (journald or the launchd log). Lifecycle events only |
| `tender drain` / `tender undrain` | Drain stops new requests, lets running ones finish, then unloads every model so the machine's memory is free, and ignores placements. Undrain loads the saved placement, fetches any newer one, then takes requests. Heartbeats report `draining`. A restart of Tender ends a drain |
| `tender leave [--local-only]` | Calls `DELETE /api/nodes/{id}` (a 401 counts as already removed), which stops routing at once. Then unloads models (stopping the service leaves runtimes running), uninstalls the service and removes the key, the state file and any `update.json`. If Roundhouse can't be reached it changes nothing; `--local-only` skips Roundhouse and leaves the node for an admin to remove. Model files stay in `model_dir` |
| `tender run` | The service entry point: heartbeat loop, proxy and placement loop. At start it brings back the placement in the state file, adopting runtimes still running. Exits 0 on SIGTERM and 75 after installing an update, so the service manager starts the new binary; either way runtimes keep running |

The service uses systemd on Linux and WSL and launchd on macOS, restarts on failure and starts at boot. Runtime processes outlive a Tender restart (`KillMode=process`, `AbandonProcessGroup`) and the new Tender adopts them, so an update or crash does not reload models. That also means `systemctl stop tender` leaves runtimes running and holding memory, though nothing can reach them except on localhost. Use `tender drain` to free the machine, or `tender leave` to remove it. During an update's probation a second service, `tender-update-watchdog`, runs the previous binary to roll back a bad update; it is removed once the probation ends.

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
| Update in progress | `<data>/update.json` | same |
| Watchdog's log | `journalctl -u tender-update-watchdog` | `/Library/Logs/Tender/tender-update-watchdog.log` |
| Previous binary, kept for rollback | `<binary>.previous`, next to the installed `tender` | same |

Set `TENDER_CONFIG` to use a config file somewhere else.

## Releases

`scripts/release.sh <version>` cross-builds `tender` for linux/amd64, linux/arm64 and darwin/arm64 into `dist/`, with the version and the release public key built in. It writes a `.sha256` and a `.sig` (base64 Ed25519 signature over the binary) next to each one. It also copies `scripts/node-install.sh` to `dist/install.sh`. It needs only a shell and Go, so it runs the same on a laptop, GitHub or Forgejo. Making the release key is in [release-key.md](release-key.md).

```sh
go run ./cmd/tender-release keygen /secure/release.key   # once; prints the public key
RELEASE_KEY=/secure/release.key sh scripts/release.sh 1.2.0
```

Without `RELEASE_KEY` the script signs with the dev key and warns; those binaries must not reach a real node. Roundhouse serves the binary from its cache and passes the `.sha256` and `.sig` contents in `tender_update`. The mock does the same through `PUT /admin/nodes/{id}/tender-update?version=V&signature=S` with the binary as the body.

## Installing from Roundhouse

Nodes install Tender from Roundhouse, so they need no GitHub account, Go or source checkout. Roundhouse serves the release loaded with `php artisan tender:release <version> <dist-dir>`, with no authentication (the join code is the secret). Until one is loaded, the console shows a plain `sudo tender join` line instead. Files come through the model cache, so on S3 they arrive as a redirect, which `curl -fsSL` follows:

| Path | Content |
| --- | --- |
| `/tender/install.sh` | `dist/install.sh` |
| `/tender/tender-<os>-<arch>` | `dist/tender-<version>-<os>-<arch>`, for `linux-amd64`, `linux-arm64` and `darwin-arm64` |
| `/tender/tender-<os>-<arch>.sha256` | its `.sha256` |

The console's "Add a machine" line is `curl -fsSL <rh>/tender/install.sh | sudo sh -s -- <rh> <join-code>`. The script picks the binary for the machine, checks its checksum, installs it as `/usr/local/bin/tender` and runs `tender join`; extra arguments such as `--proxy-url` go to `join`. The checksum only catches a damaged download; trust in the first install comes from HTTPS to your own Roundhouse. Updates after that are checked against the release key built into the binary. `mock-roundhouse -tender-dir dist-layout/` serves the same paths for testing.

