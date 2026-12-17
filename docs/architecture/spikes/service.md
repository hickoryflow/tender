# Spike: running Tender as a system service

**Result:** the systemd unit and the launchd daemon both install, start, come back about 5 seconds after `kill -9`, stop and uninstall. The process standing in for a model runtime survives Tender's restart on both. WSL needs systemd turned on, plus a Windows-side task to start and keep the distribution running, because systemd services alone do not keep WSL alive.

`internal/service` implements both service managers, and `TestInstallRestartUninstall` checks them against the real one on the machine. The sections below say how each was confirmed, the choices in the unit and plist, and what is left for WSL.

## Confirmed on Linux (systemd 257, Debian 13, Amp orb)

```
$ sudo TENDER_SERVICE_TEST=1 /tmp/service.test -test.v -test.run Install
after install: {Installed:true Enabled:true Running:false PID:0}
started: pid 16928
killed pid 16928 with SIGKILL; restarted as pid 16969 after 5.053s
runtime stand-in pid 16934 survived the restart
stopped: stays down
uninstalled
--- PASS: TestInstallRestartUninstall (12.68s)
```

The journal for that run shows that systemd leaves the runtime process alone, as `KillMode=process` asks:

```
tender-svctest.service: Main process exited, code=killed, status=9/KILL
tender-svctest.service: Unit process 16934 (sleep) remains running after unit stopped.
tender-svctest.service: Scheduled restart job, restart counter is at 1.
tender-svctest.service: Found left-over process 16934 (sleep) in control group while starting unit. Ignoring.
```

`systemd-analyze verify` accepts the unit. Its only complaint was that `/usr/local/bin/tender` did not exist on the test machine.

## Confirmed on macOS (macOS 27.2, Apple silicon, Mac satellite)

```
after install: {Installed:true Enabled:true Running:false PID:0}
started: pid 3599
killed pid 3599 with SIGKILL; restarted as pid 3649 after 5.01s
runtime stand-in pid 3601 survived the restart
stopped: stays down
uninstalled
--- PASS: TestInstallRestartUninstall (12.09s)
```

`plutil -lint` accepts the plist.

## The unit and the plist

The production unit, `/etc/systemd/system/tender.service`:

```ini
[Unit]
Description=Tender, the Roundhouse node client
Wants=network-online.target
After=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=/usr/local/bin/tender run
Environment=TENDER_CONFIG=/etc/tender/config.json
Restart=on-failure
RestartSec=5
KillMode=process
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
```

The production plist, `/Library/LaunchDaemons/com.hickoryflow.tender.plist`, sets `RunAtLoad`, `KeepAlive` → `SuccessfulExit = false`, `ThrottleInterval = 5`, `AbandonProcessGroup`, `ExitTimeOut = 60`, and writes output to `/Library/Logs/Tender/tender.log`.

| Need | systemd | launchd |
| --- | --- | --- |
| Start at boot | `systemctl enable` (`WantedBy=multi-user.target`) | Every plist in `/Library/LaunchDaemons` loads at boot, and `RunAtLoad` starts it |
| Restart after a crash or kill, not after a clean exit | `Restart=on-failure` | `KeepAlive` → `SuccessfulExit = false` |
| Never give up restarting | `StartLimitIntervalSec=0`; the default gives up after 5 starts in 10 s | launchd never gives up; `ThrottleInterval` spaces the attempts |
| Runtimes survive Tender's restart, so the new Tender adopts them | `KillMode=process` | `AbandonProcessGroup` |
| Stop | `systemctl stop` | `launchctl bootout`; with `KeepAlive`, launchd restarts a job that was only signalled |
| Logs (`tender logs`) | `journalctl -u tender -f` | `tail -f /Library/Logs/Tender/tender.log` |

Consequences for the rest of Tender:

- **Tender must exit 0 on SIGTERM.** Both managers treat a clean exit as "do not restart". A non-zero exit after `stop` would be restarted by launchd.
- **Stopping the service leaves runtimes running.** That is what lets updates avoid reloads, but it means `tender leave` must unload every model before it uninstalls the service, or the runtimes are orphaned.
- **Runtimes should stay in Tender's process group on macOS.** `AbandonProcessGroup` covers that group; a runtime that calls `setsid` escapes it anyway, which also works. On Linux, runtimes stay in the unit's cgroup either way.
- **An update restart goes through the manager.** `systemctl restart tender` and `launchctl kickstart -k system/com.hickoryflow.tender` both restart in place without touching the runtimes.
- **launchd's root plist rule.** launchd refuses a daemon plist that is not owned by root or that others can write. Install runs as root and writes the file with mode 0644, which satisfies it.
- **Reading `launchctl print`.** Nested blocks such as `resource coalition` carry their own `state`, so `Status` reads only the job's own lines. A unit test holds a real sample.

## WSL

WSL could not be tested here: it needs a Windows machine. Everything below comes from Microsoft's WSL documentation and still needs a run on a real WSL node.

### What WSL needs

1. **WSL 2.** WSL 1 has no systemd and no GPU access. Convert with `wsl --set-version <distro> 2`.
2. **systemd turned on** in the distribution: add `[boot]` and `systemd=true` to `/etc/wsl.conf`, run `wsl --shutdown` in Windows, then reopen the distribution. With that, the Linux unit above applies unchanged.
3. **The distribution kept running.** Microsoft's systemd page says "systemd services will NOT keep your WSL instance alive". By default WSL stops an idle distribution after 15 seconds (`instanceIdleTimeout` in `%UserProfile%\.wslconfig`; `-1` turns it off) and the VM after 60 seconds (`vmIdleTimeout`). A node needs `instanceIdleTimeout=-1`, or a long-lived `wsl.exe` process.
4. **Start at Windows boot.** Windows does not start WSL at boot. A Windows Task Scheduler task "At startup" that runs `wsl.exe -d <distro> --exec /bin/true` boots the distribution, and systemd then starts Tender. Without it, Tender starts only when someone opens the distribution.
5. **GPU passthrough.** The NVIDIA driver is installed on Windows only, never inside the distribution. Inside WSL it appears as `/dev/dxg`, with `libcuda.so` and `nvidia-smi` in `/usr/lib/wsl/lib`.
6. **Reachability.** With the default NAT networking, the proxy port is not reachable from the local network. Use `networkingMode=mirrored` in `.wslconfig` (Windows 11), or run Tailscale inside the distribution and listen on its address.

### How Tender detects WSL and a missing systemd

`internal/service` does this today:

- **WSL:** `/proc/sys/kernel/osrelease` contains `microsoft`. WSL 2 kernels end in `-microsoft-standard-WSL2`; WSL 1 reports `<version>-Microsoft`, which `New` refuses with `ErrWSL1`. `IsWSL()` also fills `Hardware.WSL` in heartbeats.
- **systemd:** `/run/systemd/system` is a directory, the same test as `sd_booted(3)`. When it is missing, `New` returns `ErrWSLNoSystemd` on WSL, which tells the user the `wsl.conf` steps, and `ErrNoSystemd` elsewhere.

Left for the runtime and install work:

- **GPU:** the NVIDIA runtime adapters should look for `/dev/dxg` and `/usr/lib/wsl/lib/libcuda.so` on WSL, not `/dev/nvidia*`, and report a missing Windows driver clearly.
- **Idle shutdown and boot:** done. `tender join` on WSL sets up steps 2 to 4 and 6 itself through `internal/wslsetup` (see [operations](../operations.md#wsl-setup)). The task runs at sign-in, not at boot: an "At startup" task needs administrator rights and runs outside the user's session, where the user's WSL distributions are not available. The first real WSL node should still confirm that Tender keeps running with no terminal open.

## Not confirmed

- **A real reboot.** Neither the orb nor the Mac satellite can reboot during a run. Start at boot is shown by the unit being enabled (`UnitFileState=enabled`) and the plist sitting in `/Library/LaunchDaemons` with `RunAtLoad`, which are the standard boot paths.
- **WSL.** Untested, as described above.
