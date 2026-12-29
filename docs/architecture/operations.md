# Running a node

Reference for commands, config and files. The plain-language guide is in [../user/](../user/).

## Commands

| Command | What it does |
| --- | --- |
| `tender join [--proxy-url URL] <roundhouse-url> <token>` | The token can come from `TENDER_JOIN_CODE` instead of an argument. On WSL, first sets up WSL and Windows (see [WSL setup](#wsl-setup)) and stops if WSL must restart. Then runs the doctor checks that can fail before enrolling and stops on a `FAIL`, leaving the join code unused. Then creates the node key, enrolls, writes the config and state, installs and starts the service. `--proxy-url` sets the address Roundhouse uses to reach the proxy, such as a Tailscale name; it defaults to one derived from `listen` |
| `tender doctor` | Checks the machine and the node and prints `ok`, `warn` or `FAIL` with a one-sentence fix per check; exits 1 when any check fails. See [Doctor](#doctor) |
| `tender status` | Connection, placement version, models loaded and queue depth. Needs no root |
| `tender logs` | Follows the service log (journald or the launchd log). Lifecycle events only |
| `tender pause` / `tender resume` (also `drain` / `undrain`) | Pause stops new requests, lets running ones finish, then unloads every model so the machine's memory is free, and ignores placements. It sets `paused` in the state file first, so after a restart or reboot Tender comes up drained and loads nothing. Resume clears it, loads the saved placement, fetches any newer one, then takes requests. Heartbeats report `draining` |
| `tender leave [--local-only]` | Calls `DELETE /api/nodes/{id}` (a 401 counts as already removed), which stops routing at once. Then unloads models (stopping the service leaves runtimes running), uninstalls the service and removes the key, the state file and any `update.json`. If Roundhouse can't be reached it changes nothing; `--local-only` skips Roundhouse and leaves the node for an admin to remove. Model files stay in `model_dir` |
| `tender run` | The service entry point: heartbeat loop, proxy and placement loop. At start it brings back the placement in the state file, adopting runtimes still running. Exits 0 on SIGTERM and 75 after installing an update, so the service manager starts the new binary; either way runtimes keep running |

The service uses systemd on Linux and WSL and launchd on macOS, restarts on failure and starts at boot. Runtime processes outlive a Tender restart (`KillMode=process`, `AbandonProcessGroup`) and the new Tender adopts them, so an update or crash does not reload models. That also means `systemctl stop tender` leaves runtimes running and holding memory, though nothing can reach them except on localhost and, for a pool's ranks, the direct link. The systemd unit sets `LimitMEMLOCK=infinity` so NCCL in a vLLM pool can pin the memory it registers with the RDMA device. The unit is written when the install line runs, so a node installed earlier gets the line by running it again; until then Tender and its runtimes run as root, whose CAP_IPC_LOCK lifts the limit anyway. Use `tender pause` to free the machine, or `tender leave` to remove it. During an update's probation a second service, `tender-update-watchdog`, runs the previous binary to roll back a bad update; it is removed once the probation ends.

## Config file

`tender join` writes the config file, so most nodes never need to edit it. The file is JSON. Fields you leave out take their defaults, and unknown fields are an error.

| Field | Default | Meaning |
| --- | --- | --- |
| `roundhouse_url` | set by `join` | Roundhouse's base URL |
| `listen` | `:8740` | The proxy's address. Use the Tailscale address, such as `100.64.0.5:8740`, to accept requests only over Tailscale |
| `model_dir` | `<data>/models` | Where downloaded models are kept |
| `disk_limit_gb` | `100` | The most space models may use. Tender rejects a placement that would go over it |
| `download_streams` | `4` | How many parallel requests download a large file, from 1 to 16. One HTTPS stream from the cache reaches about 380 MB/s and 4 fill 10 GbE; use 1 for a cache that can't take more |
| `runtimes_dir` | `<data>/runtimes` | Where Tender installs runtimes, one directory per version |
| `state_file` | `<data>/state.json` | The node's ID, the proxy URL it enrolled with, the last placement and the model inventory |

## Doctor

`internal/doctor` holds the checks; `tender doctor` and `tender join` call them. They only read and explain. The WSL checks read `.wslconfig` and the scheduled tasks through `internal/wslsetup`, the same code `join` uses to set them.

| Check | Fails when | Warns when |
| --- | --- | --- |
| System | Not Linux x86_64/arm64, WSL 2 or macOS arm64; WSL 1 | |
| Service manager | No systemd as PID 1 (on WSL: not enabled in `/etc/wsl.conf`) | |
| GPU | NVIDIA driver loaded (`/proc/driver/nvidia`, or `/dev/dxg` on WSL) but `nvidia-smi`, found as in [NVIDIA detection](overview.md#runtime-adapters), missing or failing | NVIDIA GPU on the PCI bus with no driver loaded; WSL GPU without the Windows NVIDIA driver |
| CUDA (NVIDIA only) | | `nvidia-smi` doesn't report the driver's CUDA version; the driver supports an older CUDA than an installed vLLM build (from `tender-install.json`'s `cuda`, or torch's `+cuNNN` for older installs) or than the newest pinned vLLM needs, and the GPU refused CUDA forward compatibility. Passes, saying so, when vLLM runs through forward compatibility or Tender hasn't tried it yet |
| Memory | | Under 7 GB |
| Disk | Free space plus existing model files under 5 GB | That total is below `disk_limit_gb` |
| Proxy | `listen` is loopback; proxy URL is loopback while Roundhouse is not; port differs from `listen`; before joining, the port is taken | `listen` is one address that the proxy URL does not resolve to |
| WSL idle | | `.wslconfig` lacks `[general] instanceIdleTimeout` below 0 (systemd does not keep WSL running) |
| WSL startup | | No Windows scheduled task (`schtasks.exe` through interop) runs `wsl.exe` with arguments |
| WSL network | | `networkingMode` is not `mirrored` and the proxy URL, or this machine when there is none, has no Tailscale address |
| Roundhouse (joined) | Signed `GET /api/nodes/{id}/placement` fails: 401 means the key was removed | Without root, only checks that Roundhouse answers |
| Service (joined) | Not installed or not running | Running but not enabled at boot |
| Proxy reachable (joined) | Nothing accepts a TCP connection at the proxy URL from this machine | |

`.wslconfig` is found through `cmd.exe /c echo %USERPROFILE%` and `wslpath`, or as the only `/mnt/c/Users/*/.wslconfig`. The proxy URL comes from the state file, which `join` fills in; for nodes that joined before that, doctor derives it as `join` does. `join` skips the joined-only checks. On macOS the config file sits in the root-only data directory, so `tender doctor` needs sudo there.

## Where files live

| | Linux and WSL | macOS |
| --- | --- | --- |
| Config file | `/etc/tender/config.json` | `/Library/Application Support/Tender/config.json` |
| `<data>` | `/var/lib/tender` | `/Library/Application Support/Tender` |
| Node private key | `<data>/node.key`, readable by root only | same |
| Status socket, for `tender status` (any user) | `/run/tender/status.sock` | `/var/run/tender/status.sock` |
| Control socket, for `drain`, `undrain` and `leave` (root only) | `/run/tender/control.sock` | `/var/run/tender/control.sock` |
| Runtime process logs and pid files | `<data>/llamacpp/` | same |
| Tensors a llama.cpp pool worker caches, deleted when the node runs no worker rank | `<model_dir>/.rpc-cache/` | same |
| Update in progress | `<data>/update.json` | same |
| Watchdog's log | `journalctl -u tender-update-watchdog` | `/Library/Logs/Tender/tender-update-watchdog.log` |
| Previous binary, kept for rollback | `<binary>.previous`, next to the installed `tender` | same |

Set `TENDER_CONFIG` to use a config file somewhere else.

## Releases

`scripts/release.sh <version>` cross-builds `tender` for linux/amd64, linux/arm64 and darwin/arm64 into `dist/`, all three at once, with the version and the release public key built in. It writes a `.sha256` and a `.sig` (base64 Ed25519 signature over `"tender <version>\n<sha256>\n"`, from `tender-release sign <key> <version> <binary>`) next to each one. It also copies `scripts/node-install.sh` to `dist/install.sh`. It needs only a shell and Go, so it runs the same on a laptop, GitHub or Forgejo. Making the release key is in [release-key.md](release-key.md).

```sh
go run ./cmd/tender-release keygen /secure/release.key   # once; prints the public key
RELEASE_KEY=/secure/release.key sh scripts/release.sh 1.2.0   # by hand; the release workflow does this on a tag
```

Without `RELEASE_KEY` the script signs with the dev key, adds `+dev` to the version (the version those nodes report) and warns; those binaries must not reach a real node. With `RELEASE_KEY` it refuses a `+dev` version. Roundhouse serves the binary from its cache and passes the `.sha256` and `.sig` contents in `tender_update`. The mock does the same through `PUT /admin/nodes/{id}/tender-update?version=V&signature=S` with the binary as the body.

Pushing a tag `v<version>` runs `.github/workflows/release.yml`. It writes the `TENDER_RELEASE_KEY` repository secret (the key file's one line) to a temporary file, runs `release.sh <version>`, and `scripts/publish-release.sh` publishes a release named for the tag with every `dist/` file attached unchanged. The release starts as a draft and is published once all files are up. Only tags run it, so pull requests never get the secret; it refuses to build when the secret is missing. It uses only checkout, setup-go, shell and curl, and the upload script speaks both GitHub's release API and Forgejo's (an API URL ending in `/api/v1`). Roundhouse downloads these assets by name and checks them with `tender:release`, so the file names (`tender-<version>-<os>-<arch>`, `.sha256`, `.sig`, `install.sh`) are part of the contract with Roundhouse: change them only together with it. Its console's **Tender releases** card checks for new releases hourly or on **Check now**, and **Load** imports one; it also accepts names where GitHub turned `+` into `.`. The steps for cutting a release are in [release-key.md](release-key.md#make-a-release).

## Installing from Roundhouse

Nodes install Tender from Roundhouse, so they need no GitHub account, Go or source checkout. Roundhouse serves the release loaded with `php artisan tender:release <version> <dist-dir>`, with no authentication (the join code is the secret). Until one is loaded, the console shows a plain `sudo tender join` line instead. Files come through the model cache, so on S3 they arrive as a redirect, which `curl -fsSL` follows:

| Path | Content |
| --- | --- |
| `/tender/install.sh` | `dist/install.sh` |
| `/tender/tender-<os>-<arch>` | `dist/tender-<version>-<os>-<arch>`, for `linux-amd64`, `linux-arm64` and `darwin-arm64` |
| `/tender/tender-<os>-<arch>.sha256` | its `.sha256` |

The console's "Add a machine" line is `curl -fsSL <rh>/tender/install.sh | sudo sh -s -- <rh> <join-code>`. The script picks the binary for the machine and checks its checksum. It stages the binary as `/usr/local/bin/.tender.new`. When the installed build has a real release key (not `+dev`), it compares `tender version --key` of both binaries and refuses one with another key, so the install line can't change who may update a node. Then it runs `join --check` from the staged binary, which refuses while an update is on probation, refuses a different Roundhouse URL until `tender leave`, and on a joined node refuses a version older than the installed one (passed in `TENDER_INSTALLED_VERSION`), as updates do; a refusal leaves the installed binary alone. Then it moves the binary to `/usr/local/bin/tender` and runs `tender join` with the code in `TENDER_JOIN_CODE`, so the code is out of the process list during the doctor check. It still shows in the install line itself, so in `sudo`'s log and the shell history; the code works once, for an hour. Extra arguments such as `--proxy-url` go to `join`.

On a machine that already joined the same Roundhouse, `join` first makes a signed placement call. If Roundhouse accepts it, `join` keeps the node's key and ID, points the service at the new binary and restarts it, so running the install line again replaces Tender in place (for example a dev-key build with a release-key one); runtimes keep running and are adopted, and the join code stays unused. A `--proxy-url` there is saved for `tender doctor`, but Roundhouse keeps the URL from enrollment. If Roundhouse answers 401, as after an admin revoked the node, `join` unloads the old node's models, stops the service and joins as a new node with the code given; the new key and state replace the old ones only once enrollment succeeds. A 401 whose `Date` header is more than 60 seconds from the local clock is a clock problem, not a revoke, so `join` stops and says to fix the time, keeping the identity and the code unused; `tender doctor` tells the two apart the same way. Any other failure stops `join` with the code unused.

The checksum only catches a damaged download; trust in the first install comes from HTTPS to your own Roundhouse. Updates after that are checked against the release key built into the binary. `mock-roundhouse -tender-dir dist-layout/` serves the same paths for testing, and its `POST /admin/nodes/{id}/revoke` removes a node's key as a revoke in Roundhouse does.


## WSL setup

On WSL, `tender join` runs `internal/wslsetup` before anything else, through WSL interop. Each step merges into what is there, keeps the user's other settings, line endings and encoding (PowerShell 5 writes UTF-16), and skips what is already done:

| Step | What it writes |
| --- | --- |
| systemd | `[boot] systemd=true` in `/etc/wsl.conf` |
| Stay running | `[general] instanceIdleTimeout=-1` and `[wsl2] vmIdleTimeout=-1` in `%UserProfile%\.wslconfig`, unless already negative |
| Network | `[wsl2] networkingMode=mirrored` on Windows build 22621 (Windows 11 22H2) or newer, when unset or `nat`; any other mode stays. Older Windows gets a message to use Tailscale inside WSL |
| Start at sign-in | Task `Start WSL for Tender (<distro>)`, running `wsl.exe -d <distro> --exec /bin/true`, unless a task already runs `wsl.exe -d <distro>`. It is registered with `schtasks /create /xml`, with the logon trigger scoped to the current user (`%USERDOMAIN%\%USERNAME%`): Windows lets only administrators register an any-user logon trigger, and interop runs without elevation |

When it changes either config file it writes `/run/tender-wsl-restart`. While that file exists, or systemd is not running, `join` stops before the doctor checks with "run `wsl --shutdown`, reopen, paste the same line", so the join code stays unused. `/run` is empty after the restart, so the second run goes on to join. systemd configured but not running with no marker means WSL ignored it, and `join` says to run `wsl --update`. Restarting before joining also matters for the proxy URL, which `join` derives from the address that reaches Roundhouse and which changes with mirrored networking.

The distribution name comes from `$WSL_DISTRO_NAME`, or under sudo, which drops it, from `wslpath -w /` (`\\wsl.localhost\<distro>\`). Windows programs not on sudo's `PATH` run from `/mnt/c/Windows/System32`. A failure to reach Windows or to add the task is printed, not fatal; `tender doctor` reports it.
