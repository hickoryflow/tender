// Command tender is the Roundhouse node client.
package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"syscall"
	"time"

	"github.com/hickoryflow/tender/internal/config"
	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/control"
	"github.com/hickoryflow/tender/internal/doctor"
	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/identity"
	"github.com/hickoryflow/tender/internal/node"
	"github.com/hickoryflow/tender/internal/nvidia"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/flare"
	"github.com/hickoryflow/tender/internal/runtime/llamacpp"
	"github.com/hickoryflow/tender/internal/runtime/mlx"
	"github.com/hickoryflow/tender/internal/runtime/onnx"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
	"github.com/hickoryflow/tender/internal/runtime/vllm"
	"github.com/hickoryflow/tender/internal/service"
	"github.com/hickoryflow/tender/internal/state"
	"github.com/hickoryflow/tender/internal/update"
	"github.com/hickoryflow/tender/internal/wslsetup"
)

// version and releaseKey are set at build time with -ldflags
// "-X main.version=... -X main.releaseKey=...". releaseKey is the base64
// Ed25519 public key that signs releases; a build without one refuses updates.
// scripts/release.sh sets both.
var (
	version    = "dev"
	releaseKey = ""
)

// maxCrashes is how many runtime crashes in a row mark a model failed:
// supervise's default, which every adapter uses.
const maxCrashes = 3

// exitUpdated is the exit code after an update. It is not 0, so systemd
// (Restart=on-failure) and launchd (KeepAlive) start the new binary.
const exitUpdated = 75

const usage = `usage: tender <command>

commands:
  join [--proxy-url URL] <roundhouse-url> <token>
                 enroll this node and start the service
  status         show connection, placement and models
  doctor         check this machine and say what to fix
  logs           follow the service log
  pause          unload every model and take no work, even after a restart,
                 to free the machine for games or other work (alias: drain)
  resume         load the models again and take work (alias: undrain)
  leave          unload models and remove this node
  run            run the service in the foreground (used by systemd and launchd)
  version [--key]
                 print this build's version, or with --key its release public key
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	cmds := map[string]func([]string) error{
		"join": join, "doctor": doctorCmd, "status": status, "logs": logs, "drain": drain,
		"undrain": undrain, "pause": drain, "resume": undrain, "leave": leave, "run": run, "version": versionCmd,
		update.WatchdogCommand: watchdog,
	}
	cmd, ok := cmds[os.Args[1]]
	if !ok {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	err := cmd(os.Args[2:])
	if errors.Is(err, node.ErrUpdated) {
		os.Exit(exitUpdated)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "tender %s: %v\n", os.Args[1], err)
		os.Exit(1)
	}
}

// versionCmd prints the version, or with --key the release public key, which
// install.sh compares before it replaces an installed binary.
func versionCmd(args []string) error {
	switch {
	case len(args) == 0:
		fmt.Println(version)
	case len(args) == 1 && args[0] == "--key":
		fmt.Println(releaseKey)
	default:
		return errors.New("usage: tender version [--key]")
	}
	return nil
}

// socketDir holds the status and control sockets of the running service.
func socketDir() string {
	if goruntime.GOOS == "darwin" {
		return "/var/run/tender"
	}
	return "/run/tender"
}

func statusSocket() string  { return filepath.Join(socketDir(), "status.sock") }
func controlSocket() string { return filepath.Join(socketDir(), "control.sock") }

func loadAll() (config.Config, *state.State, error) {
	cfg, err := config.Load(config.DefaultPath())
	if err != nil {
		return cfg, nil, err
	}
	st, err := state.Load(cfg.StateFile)
	return cfg, st, err
}

// adapters is the set of runtimes this machine can run: llama.cpp everywhere,
// vLLM on Linux and WSL with a working NVIDIA GPU, MLX on Apple silicon, and
// ONNX Runtime for face models wherever its CPU build runs. The
// placement loop picks one per model from the placement's runtime. rewrite is
// the proxy's body rewrite, set when MLX is among them.
type adapters struct {
	list    []runtime.Adapter
	rewrite func(model string, body map[string]json.RawMessage)
}

func newAdapters(cfg config.Config, onEvent func(string, supervise.Event)) adapters {
	stateDir := filepath.Dir(cfg.StateFile)
	ads := adapters{list: []runtime.Adapter{llamacpp.New(llamacpp.Config{
		RuntimeDir: cfg.RuntimesDir, ModelDir: cfg.ModelDir, StateDir: stateDir, OnEvent: onEvent,
	})}}
	switch {
	case goruntime.GOOS == "darwin" && goruntime.GOARCH == "arm64":
		m := mlx.New(mlx.Config{RuntimeDir: cfg.RuntimesDir, ModelDir: cfg.ModelDir, StateDir: stateDir, OnEvent: onEvent})
		ads.list = append(ads.list, m)
		ads.rewrite = m.RewriteRequest
	case goruntime.GOOS == "linux" && nvidia.Present():
		ads.list = append(ads.list,
			vllm.New(vllm.Config{RuntimeDir: cfg.RuntimesDir, ModelDir: cfg.ModelDir, StateDir: stateDir, OnEvent: onEvent}),
			flare.New(flare.Config{RuntimeDir: cfg.RuntimesDir, ModelDir: cfg.ModelDir, StateDir: stateDir, OnEvent: onEvent}))
	}
	if onnx.Supported() {
		ads.list = append(ads.list, onnx.New(onnx.Config{RuntimeDir: cfg.RuntimesDir, ModelDir: cfg.ModelDir, StateDir: stateDir, OnEvent: onEvent}))
	}
	return ads
}

// detach leaves every runtime server running for the next Tender to adopt.
func (a adapters) detach() {
	for _, ad := range a.list {
		ad.(interface{ Detach() }).Detach()
	}
}

// joinCodeEnv carries the join code when it is not an argument. install.sh
// uses it so the code stays out of the process list during the doctor check.
const joinCodeEnv = "TENDER_JOIN_CODE"

func join(args []string) error {
	fs := flag.NewFlagSet("join", flag.ContinueOnError)
	proxyURL := fs.String("proxy-url", "", "address Roundhouse uses to reach this node's proxy, such as http://node.tailnet:8740")
	check := fs.Bool("check", false, "only check that this machine would not refuse to join this Roundhouse, then exit (install.sh runs it before it replaces the binary)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	rhURL, token := fs.Arg(0), fs.Arg(1)
	if token == "" {
		token = os.Getenv(joinCodeEnv)
	}
	if fs.NArg() < 1 || fs.NArg() > 2 || (token == "" && !*check) {
		return errors.New("usage: tender join [--proxy-url URL] <roundhouse-url> <token>, or the token in " + joinCodeEnv)
	}
	if os.Geteuid() != 0 {
		return service.ErrNotRoot
	}
	cfgPath := config.DefaultPath()
	cfg, st, err := loadAll()
	if err != nil {
		return err
	}
	if st.NodeID != "" {
		if strings.TrimSuffix(cfg.RoundhouseURL, "/") != strings.TrimSuffix(rhURL, "/") {
			return fmt.Errorf("this node already joined %s as %s; run tender leave first", cfg.RoundhouseURL, st.NodeID)
		}
		if m, err := update.ReadMarker(filepath.Dir(cfg.StateFile)); err == nil && m.State == update.Pending {
			return errors.New("a Tender update is on probation; wait five minutes, then run this again")
		}
		// install.sh passes the installed version, so the install line can't
		// put an older Tender on a joined node, as updates can't either.
		if old := os.Getenv("TENDER_INSTALLED_VERSION"); old != "" {
			if c, ok := update.CompareVersions(version, old); ok && c < 0 {
				return fmt.Errorf("this is Tender %s, older than the installed %s; to install an older version, run tender leave first", version, old)
			}
		}
	}
	if *check {
		return nil
	}

	// Check everything that can fail before spending the one-time token. On
	// WSL, set up WSL and Windows first: turning on systemd there needs a
	// WSL restart, after which the same join line works.
	if service.IsWSL() {
		if err := wslsetup.Prepare(os.Stdout); err != nil {
			return err
		}
	}
	mgr, err := service.New()
	if err != nil {
		return err
	}
	if st.NodeID != "" {
		revoked, err := keyRevoked(cfg, st.NodeID)
		if err != nil {
			return err
		}
		if !revoked {
			return reinstall(mgr, cfg, cfgPath, st, *proxyURL)
		}
		// Roundhouse removed the node, so its key is useless: join afresh
		// with this code. The old node's models are unloaded, since the new
		// node starts with no placement, and the old service holds the proxy
		// port the doctor check needs.
		fmt.Printf("Roundhouse no longer accepts node %s, so this joins again as a new node.\n", st.NodeID)
		fmt.Println("Unloading the old node's models...")
		if err := controlCall("/unload", 10*time.Minute); err != nil {
			fmt.Printf("The service could not unload them (%v); continuing.\n", err)
		}
		if err := mgr.Stop(service.DefaultName); err != nil {
			if s, serr := mgr.Status(service.DefaultName); serr != nil || s.Running {
				return fmt.Errorf("stopping the service: %w", err)
			}
		}
		st = &state.State{Version: state.FormatVersion}
	}
	cfg.RoundhouseURL = rhURL
	if err := cfg.Validate(); err != nil {
		return err
	}
	if *proxyURL == "" {
		if *proxyURL, err = deriveProxyURL(cfg.Listen, rhURL); err != nil {
			return err
		}
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return err
	}

	if doctor.Print(os.Stdout, doctor.Run(doctor.Input{Config: cfg, ConfigPath: cfgPath, ProxyURL: *proxyURL, Joining: true})) > 0 {
		return errors.New("fix the problems above, then run tender join again; the join code is still unused")
	}

	id, err := identity.Generate()
	if err != nil {
		return err
	}
	host, _ := os.Hostname()
	client := control.New(rhURL, id, "")
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	resp, err := client.Enroll(ctx, token, host, version, *proxyURL)
	if err != nil {
		return err
	}
	if err := id.Save(cfg.KeyFile()); err != nil {
		return err
	}
	st.NodeID, st.RoundhousePublicKey, st.ProxyURL = resp.NodeID, resp.RoundhousePublicKey, *proxyURL
	if err := state.Save(cfg.StateFile, st); err != nil {
		return err
	}
	if err := config.Save(cfgPath, cfg); err != nil {
		return err
	}
	// An update marker left by a removed node must not refuse versions or
	// report a rollback for this one.
	if err := os.Remove(update.MarkerPath(filepath.Dir(cfg.StateFile))); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	fmt.Printf("Joined as %s. Roundhouse reaches this node at %s.\n", resp.NodeID, *proxyURL)

	spec := service.Spec{Name: service.DefaultName, Program: exe, Args: []string{"run"}, Env: map[string]string{config.EnvPath: cfgPath}}
	if err := mgr.Install(spec); err != nil {
		return fmt.Errorf("installing the service: %w", err)
	}
	if err := mgr.Start(service.DefaultName); err != nil {
		return fmt.Errorf("starting the service: %w", err)
	}
	fmt.Println("The tender service is running.")
	return nil
}

// keyRevoked makes one signed, read-only call and reports whether Roundhouse
// refuses this node's key with a 401, as after an admin removed the node. A
// 401 while this clock is more than identity.MaxSkew from Roundhouse's is an
// error instead: the key may be fine, and a new node would fail the same way.
func keyRevoked(cfg config.Config, nodeID string) (bool, error) {
	id, err := identity.Load(cfg.KeyFile())
	if err != nil {
		return false, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	_, err = control.New(cfg.RoundhouseURL, id, nodeID).Placement(ctx)
	var se *control.StatusError
	if errors.As(err, &se) && se.Status == http.StatusUnauthorized {
		if se.Skew > identity.MaxSkew || se.Skew < -identity.MaxSkew {
			return false, fmt.Errorf("this computer's clock is %d seconds off from Roundhouse's; fix the time and paste the line again (the join code is still unused)", int(se.Skew.Abs().Seconds()))
		}
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("checking node %s with Roundhouse: %w; the join code is still unused", nodeID, err)
	}
	return false, nil
}

// reinstall handles join on a node that already joined the same Roundhouse
// and that Roundhouse still accepts, as when the install line runs again to
// replace the binary, such as a dev-key build with a release-key one. It
// keeps the node's identity, points the service at this binary and restarts
// it; runtimes keep running and the new process adopts them. The join code
// stays unused. A new proxyURL is stored for tender doctor, but Roundhouse
// keeps the one sent at enrollment.
func reinstall(mgr service.Manager, cfg config.Config, cfgPath string, st *state.State, proxyURL string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return err
	}
	if proxyURL != "" && proxyURL != st.ProxyURL {
		old := st.ProxyURL
		st.ProxyURL = proxyURL
		if err := state.Save(cfg.StateFile, st); err != nil {
			return err
		}
		if old == "" {
			old = "the address sent when it joined"
		}
		fmt.Printf("Saved proxy URL %s. Roundhouse still reaches this node at %s; to change that, run tender leave and join again with a new code.\n", proxyURL, old)
	}
	spec := service.Spec{Name: service.DefaultName, Program: exe, Args: []string{"run"}, Env: map[string]string{config.EnvPath: cfgPath}}
	if err := mgr.Install(spec); err != nil {
		return fmt.Errorf("installing the service: %w", err)
	}
	if err := mgr.Restart(service.DefaultName); err != nil {
		return fmt.Errorf("restarting the service: %w", err)
	}
	fmt.Printf("Already joined as %s, so this kept the node and restarted it on Tender %s. The join code is still unused.\n", st.NodeID, version)
	return nil
}

// doctorCmd runs every check and fails when any check fails, so scripts can
// use it. Without root it skips the check that Roundhouse accepts the node key.
func doctorCmd(args []string) error {
	cfgPath := config.DefaultPath()
	cfg, err := config.Load(cfgPath)
	if errors.Is(err, fs.ErrPermission) {
		// On macOS the config sits in the root-only data directory.
		return fmt.Errorf("%w; run sudo tender doctor", err)
	}
	if err != nil {
		return err
	}
	in := doctor.Input{Config: cfg, ConfigPath: cfgPath}
	if cfg.RoundhouseURL != "" {
		// Used for nodes that joined before the state file kept the proxy URL.
		in.ProxyURL, _ = deriveProxyURL(cfg.Listen, cfg.RoundhouseURL)
	}
	if n := doctor.Print(os.Stdout, doctor.Run(in)); n > 0 {
		return fmt.Errorf("%d of the checks failed", n)
	}
	return nil
}

// deriveProxyURL builds the proxy URL from the listen address. When it listens
// on every interface, it uses the address this machine reaches Roundhouse
// from, which Roundhouse can most likely reach back.
func deriveProxyURL(listen, rhURL string) (string, error) {
	host, port, err := net.SplitHostPort(listen)
	if err != nil {
		return "", err
	}
	if ip := net.ParseIP(host); host == "" || ip.IsUnspecified() {
		u, err := url.Parse(rhURL)
		if err != nil {
			return "", err
		}
		rport := u.Port()
		if rport == "" {
			rport = map[string]string{"http": "80", "https": "443"}[u.Scheme]
		}
		c, err := net.Dial("udp", net.JoinHostPort(u.Hostname(), rport))
		if err != nil {
			return "", fmt.Errorf("finding this node's address (set --proxy-url): %w", err)
		}
		host = c.LocalAddr().(*net.UDPAddr).IP.String()
		c.Close()
	}
	return "http://" + net.JoinHostPort(host, port), nil
}

// socketClient talks HTTP to the running service over a Unix socket.
func socketClient(path string, timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "unix", path)
		}},
	}
}

func controlCall(path string, timeout time.Duration) error {
	resp, err := socketClient(controlSocket(), timeout).Post("http://tender"+path, "", nil)
	if err != nil {
		if os.Geteuid() != 0 {
			return service.ErrNotRoot
		}
		return fmt.Errorf("the tender service is not reachable: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("%s: %s", resp.Status, bytes.TrimSpace(msg))
	}
	return nil
}

func status(args []string) error {
	resp, err := socketClient(statusSocket(), 5*time.Second).Get("http://tender/status")
	if err != nil {
		fmt.Println("Service:    not running")
		if cfg, st, err := loadAll(); err == nil {
			if st.NodeID == "" {
				fmt.Println("Node:       not joined")
				return nil
			}
			fmt.Printf("Node:       %s\nRoundhouse: %s\n", st.NodeID, cfg.RoundhouseURL)
			if st.Placement != nil {
				fmt.Printf("Placement:  version %d, %d models\n", st.Placement.Version, len(st.Placement.Models))
			}
		}
		return nil
	}
	defer resp.Body.Close()
	var s node.Status
	if err := json.NewDecoder(resp.Body).Decode(&s); err != nil {
		return err
	}
	fmt.Println("Service:    running")
	fmt.Printf("Node:       %s\n", s.NodeID)
	switch {
	case s.Connected:
		fmt.Printf("Roundhouse: connected (last heartbeat %s ago)\n", time.Since(s.LastHeartbeat).Round(time.Second))
	case s.LastHeartbeat.IsZero():
		fmt.Printf("Roundhouse: not reached yet: %s\n", s.LastError)
	default:
		fmt.Printf("Roundhouse: unreachable since %s: %s\n", s.LastHeartbeat.Format(time.RFC3339), s.LastError)
	}
	fmt.Printf("Placement:  version %d\n", s.PlacementVersion)
	fmt.Printf("Queue:      %d requests\n", s.QueueDepth)
	if s.Draining {
		fmt.Println("Paused:     yes, no models loaded and no new work (sudo tender resume to take work again)")
	}
	if len(s.Models) == 0 && len(s.PoolRanks) == 0 {
		fmt.Println("Models:     none")
	}
	for _, m := range s.Models {
		fmt.Printf("Model:      %s (%s, %s, %.1f tokens/s)\n", m.Model, m.Runtime, m.State, m.TokensPerSecond)
		var notes []string
		switch m.FP4Path {
		case "native":
			notes = append(notes, "FP4 runs natively on the GPU")
		case "marlin":
			notes = append(notes, "FP4 runs through Marlin (weights only, slower)")
		}
		if m.FlashInfer != nil {
			notes = append(notes, map[bool]string{true: "FlashInfer on", false: "FlashInfer off"}[*m.FlashInfer])
		}
		if m.Speculation == "off" {
			notes = append(notes, "speculation off: it failed to start with it")
		}
		if r := m.SpeculativeAcceptanceRate; r != nil {
			notes = append(notes, fmt.Sprintf("speculation accepts %.0f%% of drafts", *r*100))
		}
		if len(notes) > 0 {
			fmt.Printf("            %s\n", strings.Join(notes, ", "))
		}
	}
	for _, r := range s.PoolRanks {
		link := "peer not reachable over the direct link"
		if r.PeerReachable != nil && *r.PeerReachable {
			link = "peer reachable"
		}
		fmt.Printf("Pool:       %s (%s rank %d, %s, %s)\n", r.Model, r.Role, r.Rank, r.State, link)
	}
	return nil
}

func logs(args []string) error {
	var cmd *exec.Cmd
	if goruntime.GOOS == "darwin" {
		cmd = exec.Command("tail", "-n", "100", "-F", service.LogPath(service.DefaultName))
	} else {
		cmd = exec.Command("journalctl", "-u", service.DefaultName+".service", "-n", "100", "-f")
	}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd.Run()
}

func drain(args []string) error {
	fmt.Println("Finishing running requests and unloading models...")
	if err := controlCall("/drain", 10*time.Minute); err != nil {
		return err
	}
	fmt.Println("Paused: no models are loaded and no new work starts, and it stays that way after a restart. Run sudo tender resume to take work again.")
	return nil
}

func undrain(args []string) error {
	fmt.Println("Loading models again; this can take a few minutes...")
	if err := controlCall("/undrain", 30*time.Minute); err != nil {
		return err
	}
	fmt.Println("Taking requests again.")
	return nil
}

// leave removes the node from Roundhouse first, which stops new requests,
// then unloads every model before it removes the service, since stopping the
// service leaves runtime processes running.
func leave(args []string) error {
	fs := flag.NewFlagSet("leave", flag.ContinueOnError)
	localOnly := fs.Bool("local-only", false, "clean up this machine without telling Roundhouse, such as when Roundhouse is gone")
	if err := fs.Parse(args); err != nil {
		return err
	}
	mgr, err := service.New()
	if err != nil {
		return err
	}
	if os.Geteuid() != 0 {
		return service.ErrNotRoot
	}
	cfgPath := config.DefaultPath()
	cfg, st, err := loadAll()
	if err != nil {
		return err
	}
	if st.NodeID == "" {
		return errors.New("this node has not joined")
	}

	if !*localOnly {
		id, err := identity.Load(cfg.KeyFile())
		if err != nil {
			return err
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		err = control.New(cfg.RoundhouseURL, id, st.NodeID).Deregister(ctx)
		cancel()
		if err != nil {
			return fmt.Errorf("removing the node from Roundhouse: %w (nothing changed; run tender leave --local-only to clean up this machine anyway)", err)
		}
		fmt.Println("Removed from Roundhouse.")
	}

	// The running service drains each model before unloading it.
	fmt.Println("Unloading models...")
	if err := controlCall("/unload", 10*time.Minute); err != nil {
		fmt.Printf("The service could not unload them (%v); stopping it and unloading directly.\n", err)
	}
	if err := mgr.Stop(service.DefaultName); err != nil {
		if s, serr := mgr.Status(service.DefaultName); serr != nil || s.Running {
			return fmt.Errorf("stopping the service: %w", err)
		}
	}
	// Catch anything still running, such as when the service was down.
	ads := newAdapters(cfg, nil)
	ctx := context.Background()
	names := map[string]bool{}
	if st.Placement != nil {
		for _, m := range st.Placement.Models {
			names[m.Model] = true
		}
	}
	for _, ad := range ads.list {
		if files, err := ad.ListModels(ctx); err == nil {
			for _, f := range files {
				names[f.Model] = true
			}
		}
	}
	for _, ad := range ads.list {
		for name := range names {
			if err := ad.Unload(ctx, name); err != nil {
				return fmt.Errorf("unloading %s: %w", name, err)
			}
		}
	}

	for _, name := range []string{service.DefaultName, watchdogService} {
		if err := mgr.Uninstall(name); err != nil {
			return err
		}
	}
	// update.json and the previous binary would let a later Tender roll back.
	for _, f := range []string{cfg.KeyFile(), cfg.StateFile, update.MarkerPath(filepath.Dir(cfg.StateFile))} {
		if err := os.Remove(f); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	cfg.RoundhouseURL = ""
	if err := config.Save(cfgPath, cfg); err != nil {
		return err
	}
	if *localOnly {
		fmt.Printf("Left. Node %s still appears in Roundhouse until an admin removes it there.\n", st.NodeID)
	} else {
		fmt.Println("Left.")
	}
	fmt.Printf("Downloaded models stay in %s; delete them to free the space.\n", cfg.ModelDir)
	return nil
}

func run(args []string) error {
	logger := slog.New(slog.NewTextHandler(os.Stderr, nil))
	slog.SetDefault(logger)
	cfg, st, err := loadAll()
	if err != nil {
		return err
	}
	if st.NodeID == "" || cfg.RoundhouseURL == "" {
		return errors.New("this node has not joined; run tender join first")
	}
	download.Streams = cfg.DownloadStreams
	key, err := st.RoundhouseKey()
	if err != nil {
		return err
	}
	id, err := identity.Load(cfg.KeyFile())
	if err != nil {
		return err
	}
	if err := os.MkdirAll(cfg.ModelDir, 0o755); err != nil {
		return err
	}

	var n *node.Node
	ads := newAdapters(cfg, func(model string, e supervise.Event) {
		switch e.Kind {
		case supervise.EventCrashed:
			switch {
			case e.Crashes == 0: // a pool rank whose other ranks went away
				n.ModelCrashed(model, fmt.Sprintf("runtime stopped because the pool's other ranks went away; restarting once they answer: %v", e.Err))
			case e.Crashes < maxCrashes:
				n.ModelCrashed(model, fmt.Sprintf("runtime crashed (%d of %d allowed); restarting: %v", e.Crashes, maxCrashes, e.Err))
			}
		case supervise.EventStarted:
			n.ModelRestarted(model) // only acts after a crash
		case supervise.EventFailed:
			if e.Fatal {
				n.ModelFailed(model, fmt.Sprintf("runtime failed, and restarting won't help: %v", e.Err))
			} else {
				n.ModelFailed(model, fmt.Sprintf("runtime crashed %d times: %v", e.Crashes, e.Err))
			}
		}
	})
	defer ads.detach() // runtimes keep serving; the next Tender adopts them

	ncfg := node.Config{
		Client:        control.New(cfg.RoundhouseURL, id, st.NodeID),
		RoundhouseKey: key,
		Adapters:      ads.list,
		Rewrite:       ads.rewrite,
		State:         st,
		StateFile:     cfg.StateFile,
		TenderVersion: version,
		Listen:        cfg.Listen,
		Hardware: func() contract.Hardware {
			hw := node.ReadHardware(cfg.ModelDir)
			if hw.Accelerator == "nvidia" {
				hw.GPUCUDACompat, hw.GPUCUDACompatVersion = vllm.CompatStatus(cfg.RuntimesDir)
			}
			return hw
		},
		DiskLimitMB: cfg.DiskLimitGB * 1024,
		Logger:      logger,
	}
	if exe, err := os.Executable(); err == nil {
		if exe, err = filepath.EvalSymlinks(exe); err == nil {
			key, _ := base64.StdEncoding.DecodeString(releaseKey)
			ncfg.Updater = &update.Updater{
				Key:     ed25519.PublicKey(key),
				Binary:  exe,
				Dir:     filepath.Dir(cfg.StateFile),
				Version: version,
				Logger:  logger,
				Watch:   watchService,
				Unwatch: unwatchService,
			}
		}
	}
	if err := os.MkdirAll(socketDir(), 0o755); err == nil {
		ncfg.StatusSocket, ncfg.ControlSocket = statusSocket(), controlSocket()
	} else {
		logger.Warn("no status or control socket; tender status, drain and leave cannot reach this process", "error", err)
	}
	if err := service.EnsureOOMPolicy(); err != nil {
		logger.Warn("could not set OOMPolicy=continue; a runtime killed for memory restarts Tender", "error", err)
	}
	n = node.New(ncfg)

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, os.Interrupt)
	defer stop()
	return n.Run(ctx)
}

// watchdogService names the service that runs the update watchdog during a
// probation. Being a service, it starts again at boot, so a new binary that
// crashes at once is still rolled back after a reboot.
const watchdogService = service.DefaultName + "-update-watchdog"

func watchService(previous string) error {
	mgr, err := service.New()
	if err != nil {
		return err
	}
	spec := service.Spec{Name: watchdogService, Program: previous, Args: []string{update.WatchdogCommand},
		Env: map[string]string{config.EnvPath: config.DefaultPath()}}
	if err := mgr.Install(spec); err != nil {
		return err
	}
	return mgr.Start(watchdogService)
}

func unwatchService() error {
	mgr, err := service.New()
	if err != nil {
		return err
	}
	return mgr.Uninstall(watchdogService)
}

// watchdog runs from the previous binary during an update's probation and
// rolls the update back when the new binary sends no healthy heartbeat in
// time. The updating Tender installs it as its own service; see internal/update.
func watchdog(args []string) error {
	logger := slog.New(slog.NewTextHandler(os.Stderr, nil))
	cfg, err := config.Load(config.DefaultPath())
	if err != nil {
		return err
	}
	return update.Watchdog(filepath.Dir(cfg.StateFile), func() error {
		mgr, err := service.New()
		if err != nil {
			return err
		}
		return mgr.Restart(service.DefaultName)
	}, logger)
}
