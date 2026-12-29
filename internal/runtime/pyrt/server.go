package pyrt

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// Servers runs one supervised server process per model, each on its own
// 127.0.0.1 port passed as --port. A restarted Tender adopts the servers the
// previous one left running, through the pid files in StateDir.
type Servers struct {
	Runtime   string // "vllm" or "mlx", for errors
	StateDir  string // pid and log files, one pair per model
	Supervise supervise.Options
	OnEvent   func(model string, e supervise.Event)

	mu    sync.Mutex
	procs map[string]*server
}

type server struct {
	proc *supervise.Process
	port int
	args []string
}

// Files returns the base path of a model's pid and log files.
func (s *Servers) Files(model string) (string, error) {
	if err := os.MkdirAll(s.StateDir, 0o700); err != nil {
		return "", err
	}
	return filepath.Join(s.StateDir, strings.ReplaceAll(model, "/", "--")), nil
}

// LogFile is where the model's server writes its output.
func (s *Servers) LogFile(model string) string {
	return filepath.Join(s.StateDir, strings.ReplaceAll(model, "/", "--")+".log")
}

// Load starts the model's server, or adopts the one a previous Tender left
// running, and returns once it accepts connections. build returns the process
// spec for a port; its LogFile and PIDFile are filled in here.
func (s *Servers) Load(ctx context.Context, model string, build func(port int) (supervise.Spec, error)) error {
	return s.LoadPool(ctx, model, build, Rank{})
}

// Rank is how LoadPool runs one rank of a pooled model.
type Rank struct {
	// Ready and Lost are supervise.Options.Ready and Lost: a restart waits
	// for Ready, and a crash doesn't count while Ready is false or after
	// Lost says a peer went away.
	Ready func() bool
	Lost  func(since time.Time) bool
	// Joined replaces the wait for the port: LoadPool returns once the
	// server runs and Joined returns true, since a rank joins its pool before
	// it loads the model, and a worker never listens on its port.
	Joined func() bool
}

// LoadPool is Load for one rank of a pooled model.
func (s *Servers) LoadPool(ctx context.Context, model string, build func(port int) (supervise.Spec, error), rank Rank) error {
	joined := rank.Joined
	base, err := s.Files(model)
	if err != nil {
		return err
	}
	s.mu.Lock()
	cur := s.procs[model]
	s.mu.Unlock()
	if cur != nil {
		st := cur.proc.State()
		if want, err := build(cur.port); err == nil && (st == supervise.Running || st == supervise.Restarting) && slices.Equal(cur.args, want.Args) {
			return s.wait(ctx, cur, joined)
		}
		if err := s.Unload(ctx, model); err != nil {
			return err
		}
	}

	// Reuse the port in the pid file so a server left running by the
	// previous Tender has the same arguments and is adopted.
	port := 0
	if _, args, err := supervise.ReadPIDFile(base + ".pid"); err == nil {
		if i := slices.Index(args, "--port"); i >= 0 && i+1 < len(args) {
			port, _ = strconv.Atoi(args[i+1])
		}
	}
	if port == 0 {
		if port, err = freePort(); err != nil {
			return err
		}
	}
	spec, err := build(port)
	if err != nil {
		return err
	}
	spec.LogFile, spec.PIDFile = base+".log", base+".pid"
	opts := s.Supervise
	opts.Ready, opts.Lost = rank.Ready, rank.Lost
	if opts.Explain == nil {
		opts.Explain = Explain
	}
	opts.OnEvent = func(e supervise.Event) {
		if s.OnEvent != nil {
			s.OnEvent(model, e)
		}
	}
	proc, err := supervise.Start(spec, opts)
	if err != nil {
		return err
	}
	srv := &server{proc: proc, port: port, args: spec.Args}
	s.mu.Lock()
	if s.procs == nil {
		s.procs = map[string]*server{}
	}
	s.procs[model] = srv
	s.mu.Unlock()
	if err := s.wait(ctx, srv, joined); err != nil {
		s.Unload(context.Background(), model)
		return fmt.Errorf("%s: %s: %w (log: %s)", s.Runtime, model, err, spec.LogFile)
	}
	return nil
}

// wait waits until the server accepts connections on its port or, when
// joined is set, until joined returns true.
func (s *Servers) wait(ctx context.Context, srv *server, joined func() bool) error {
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(srv.port))
	for {
		if srv.proc.State() == supervise.Running {
			if joined != nil {
				if joined() {
					return nil
				}
			} else if c, err := net.DialTimeout("tcp", addr, time.Second); err == nil {
				c.Close()
				return nil
			}
		}
		select {
		case <-srv.proc.Done():
			return fmt.Errorf("server %s", srv.proc.State())
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// Unload stops the model's server with its whole process group, including
// one a previous Tender left running that this one has not adopted.
func (s *Servers) Unload(ctx context.Context, model string) error {
	s.mu.Lock()
	srv := s.procs[model]
	delete(s.procs, model)
	s.mu.Unlock()
	if srv != nil {
		srv.proc.Stop()
		return nil
	}
	base, err := s.Files(model)
	if err != nil {
		return err
	}
	supervise.StopRecorded(base+".pid", s.Supervise.StopTimeout)
	return nil
}

// Detach stops supervising every server and leaves them running, for the
// next Tender to adopt.
func (s *Servers) Detach() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for model, srv := range s.procs {
		srv.proc.Detach()
		delete(s.procs, model)
	}
}

// Health returns nil when the server's GET /health answers 200.
func (s *Servers) Health(ctx context.Context, model string) error {
	base, ok := s.Endpoint(model)
	if !ok {
		return fmt.Errorf("%s: %s is not loaded", s.Runtime, model)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("%s: %s health: %w", s.Runtime, model, err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s health: %s", s.Runtime, model, resp.Status)
	}
	return nil
}

func (s *Servers) Endpoint(model string) (string, bool) {
	s.mu.Lock()
	srv := s.procs[model]
	s.mu.Unlock()
	if srv == nil {
		return "", false
	}
	if st := srv.proc.State(); st != supervise.Running && st != supervise.Restarting {
		return "", false
	}
	return fmt.Sprintf("http://127.0.0.1:%d", srv.port), true
}

// PID reports the pid of the model's server, or 0 when it is not loaded.
func (s *Servers) PID(model string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if srv := s.procs[model]; srv != nil {
		return srv.proc.PID()
	}
	return 0
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
