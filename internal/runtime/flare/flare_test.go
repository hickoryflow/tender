package flare

import (
	"context"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

var (
	fp   = strings.Repeat("ab", 32)
	core = &contract.FlareCore{Publisher: "local-inference-lab", KeyFingerprint: fp, CoreFile: "model.safetensors", Deployment: "gb10-tp2-cluster"}
	head = &contract.Pool{Role: contract.PoolHead, Rank: 0, Ranks: 2, Port: 29800, Address: "192.0.2.1",
		Peers: []contract.PoolPeer{{Rank: 1, Address: "192.0.2.2"}}, Split: "tensor", RDMADevices: []string{"rocep1s0f1", "roceP2p1s0f1"}, WeightsMB: 99000}
	worker = &contract.Pool{Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: 29800, Address: "192.0.2.2",
		Peers: []contract.PoolPeer{{Rank: 0, Address: "192.0.2.1"}}, Split: "tensor", WeightsMB: 99000}
)

// Flare runs only on SM103, SM120 and SM121, not on every Blackwell GPU, and
// only flare settings that are safe on its command line get through.
func TestCheckModel(t *testing.T) {
	cc := "12.1"
	a := New(Config{ComputeCapability: func() string { return cc }})
	ok := contract.PlacedModel{Model: "m", Runtime: contract.Flare, Flare: core}
	with := func(f func(*contract.PlacedModel)) contract.PlacedModel {
		m := ok
		c := *core
		m.Flare = &c
		f(&m)
		return m
	}
	for _, c := range []struct {
		name string
		cc   string
		m    contract.PlacedModel
		fits bool
	}{
		{"gb10", "12.1", ok, true},
		{"rtx pro 6000", "12.0", ok, true},
		{"gb300", "10.3", ok, true},
		{"b200 is blackwell but unsupported", "10.0", ok, false},
		{"thor", "11.0", ok, false},
		{"no gpu", "", ok, false},
		{"no flare settings", "12.1", with(func(m *contract.PlacedModel) { m.Flare = nil }), false},
		{"uppercase fingerprint", "12.1", with(func(m *contract.PlacedModel) { m.Flare.KeyFingerprint = strings.ToUpper(fp) }), false},
		{"core file outside the core", "12.1", with(func(m *contract.PlacedModel) { m.Flare.CoreFile = "../x.safetensors" }), false},
		{"publisher as a flag", "12.1", with(func(m *contract.PlacedModel) { m.Flare.Publisher = "--host" }), false},
		{"layer split", "12.1", with(func(m *contract.PlacedModel) { p := *head; p.Split = "layer"; m.Pool = &p }), false},
		{"no rdma devices", "12.1", with(func(m *contract.PlacedModel) { p := *head; p.RDMADevices = nil; m.Pool = &p }), false},
		{"tensor_split", "12.1", with(func(m *contract.PlacedModel) { p := *head; p.TensorSplit = []float64{1, 1}; m.Pool = &p }), false},
		// The amd64 build has no RoCE.
		{"tensor pool", "12.1", with(func(m *contract.PlacedModel) { m.Pool = head }), runtime.GOARCH == "arm64"},
	} {
		cc = c.cc
		if err := a.CheckModel(c.m); (err == nil) != c.fits {
			t.Errorf("%s: err = %v, want fits = %v", c.name, err, c.fits)
		}
	}
}

// Every rank keeps Engram tables on disk and trusts only the accepted key;
// only the head (or a lone node) serves the API, on 127.0.0.1; pool ranks
// start prestaged against the head's link address.
func TestServerArgs(t *testing.T) {
	m := contract.PlacedModel{Model: "org/m", Runtime: contract.Flare, MemoryMB: 100000, Flare: core}
	has := func(args []string, want ...string) bool {
		for i := range args {
			if slices.Equal(args[i:min(i+len(want), len(args))], want) {
				return true
			}
		}
		return false
	}
	for _, c := range []struct {
		name     string
		pool     *contract.Pool
		want     [][]string
		wantNone []string
	}{
		{"single", nil, [][]string{{"--host", "127.0.0.1", "--port", "41001", "--served-model-name", "org/m", "--no-advertise"}}, []string{"--rank", "--prestaged"}},
		{"head", head, [][]string{{"--host", "127.0.0.1"}, {"--rank", "0", "--rendezvous", "192.0.2.1:29800", "--tensor-parallel", "2", "--prestaged"}}, nil},
		{"worker", worker, [][]string{{"--rank", "1", "--rendezvous", "192.0.2.1:29800", "--tensor-parallel", "2", "--prestaged"}}, []string{"--host", "--port", "--served-model-name"}},
	} {
		m.Pool = c.pool
		args := serverArgs("/models/org--m/model.safetensors", "/s/m.toml", "/s/home", "org/m", 41001, m)
		for _, w := range append(c.want,
			[]string{"run", "/models/org--m/model.safetensors"},
			[]string{"--dangerously-accept-publisher", "local-inference-lab"},
			[]string{"--dangerously-approve-key", fp},
			[]string{"--deployment", "gb10-tp2-cluster"},
			[]string{"--embedding-table-storage", "disk", "--embedding-table-cache-size", "1G"},
			[]string{"--memory-limit", "100000M"},
			[]string{"--offline"},
		) {
			if !has(args, w...) {
				t.Errorf("%s: args lack %q: %q", c.name, w, args)
			}
		}
		for _, f := range append(c.wantNone, "0.0.0.0", "--hosts") {
			if slices.Contains(args, f) {
				t.Errorf("%s: args have %s: %q", c.name, f, args)
			}
		}
	}
	if got := configFile(head); !strings.Contains(got, "auto = false") || !strings.Contains(got, `devices = ["rocep1s0f1", "roceP2p1s0f1"]`) {
		t.Errorf("head config:\n%s", got)
	}
	if got := configFile(nil); strings.Contains(got, "[roce]") || !strings.Contains(got, "auto = false") {
		t.Errorf("single config:\n%s", got)
	}
}

// Roundhouse can't pick what runs: a source with another hash is refused
// before anything is downloaded.
func TestInstallRefusesUnpinnedArchive(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("flare is Linux only")
	}
	a := New(Config{RuntimeDir: t.TempDir()})
	err := a.Install(context.Background(), PinnedVersion, []contract.RuntimeArchive{{Source: "http://127.0.0.1:1/x.tgz", SHA256: strings.Repeat("0", 64)}})
	if err == nil || !strings.Contains(err.Error(), "not the one this Tender pins") {
		t.Fatalf("err = %v", err)
	}
	if err := a.Install(context.Background(), "0.7.5", nil); err == nil {
		t.Fatal("installed an unpinned version")
	}
}

// joined and peerLeft read the rank-control connection to the head's
// rendezvous address: established or closed by the peer counts as joined,
// and only the peer closing its end counts as a peer leaving.
func TestPoolSockets(t *testing.T) {
	ap := netip.MustParseAddrPort
	rv := ap("192.0.2.1:29800")
	headSock := func(from, state string) rt.Socket { return rt.Socket{Local: rv, Remote: ap(from), State: state} }
	workerSock := func(state string) rt.Socket { return rt.Socket{Local: ap("192.0.2.2:51000"), Remote: rv, State: state} }
	other := rt.Socket{Local: ap("192.0.2.1:41001"), Remote: ap("192.0.2.2:50000"), State: rt.CloseWait}
	for _, c := range []struct {
		name         string
		p            *contract.Pool
		socks        []rt.Socket
		joined, left bool
	}{
		{"head alone", head, []rt.Socket{other, {Local: rv, State: rt.Listen}}, false, false},
		{"head joined", head, []rt.Socket{headSock("192.0.2.2:51000", rt.Established)}, true, false},
		{"head, connection from elsewhere", head, []rt.Socket{headSock("198.51.100.9:51000", rt.Established)}, false, false},
		{"head, worker closed", head, []rt.Socket{headSock("192.0.2.2:51000", rt.CloseWait)}, true, true},
		{"worker joined", worker, []rt.Socket{workerSock(rt.Established)}, true, false},
		{"worker, head closed", worker, []rt.Socket{workerSock(rt.CloseWait)}, true, true},
		{"worker alone", worker, []rt.Socket{other}, false, false},
	} {
		if got := joined(c.p, c.socks); got != c.joined {
			t.Errorf("%s: joined = %v, want %v", c.name, got, c.joined)
		}
		if got := peerLeft(c.p, c.socks); got != c.left {
			t.Errorf("%s: peerLeft = %v, want %v", c.name, got, c.left)
		}
	}
}

// TestRealInstall installs the pinned release from GitHub (amd64 or arm64)
// with a stand-in nvidia-smi, then checks that flare parses every flag
// Tender passes on each rank: it gets as far as the core, which is fake.
// It needs the network; -short skips it.
func TestRealInstall(t *testing.T) {
	if testing.Short() || runtime.GOOS != "linux" {
		t.Skip("downloads flare")
	}
	bin := t.TempDir()
	os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte("#!/bin/sh\necho 12.1\n"), 0o755)
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	a := New(Config{RuntimeDir: t.TempDir(), ModelDir: t.TempDir(), StateDir: t.TempDir(), ComputeCapability: func() string { return "12.1" }})
	ctx := context.Background()
	if err := a.Install(ctx, PinnedVersion, nil); err != nil {
		t.Fatal(err)
	}
	if inst, ok, err := a.Detect(ctx); err != nil || !ok || inst.Version != PinnedVersion {
		t.Fatalf("detect = %+v %v %v", inst, ok, err)
	}
	dir := filepath.Join(a.cfg.ModelDir, "org--m")
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "publisher.json"), []byte("{}"), 0o644)
	os.WriteFile(filepath.Join(dir, "model.safetensors"), nil, 0o644)
	os.WriteFile(dir+".sha256", []byte("00\n"), 0o644)
	m := contract.PlacedModel{Model: "org/m", Runtime: contract.Flare, RuntimeVersion: PinnedVersion, MemoryMB: 1000, Flare: core}
	err := a.Load(ctx, m)
	if err == nil {
		t.Fatal("a fake core loaded")
	}
	log, _ := os.ReadFile(a.LogFile("org/m"))
	if strings.Contains(string(log), "unexpected argument") || !strings.Contains(string(log), "Verify core") {
		t.Fatalf("flare did not reach core verification: %v\n%s", err, log)
	}
}
