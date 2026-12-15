//go:build ignore

// Throwaway Phase 0 spike: one long-lived Go process that loads, tests and
// unloads several runtime server processes, the way a Tender adapter would.
// It proves models can come and go without restarting the supervisor.
//
//	go run spikes/supervisor/main.go plan.json
//
// plan.json:
//
//	{"marker": "ZEBRA-7731",
//	 "servers": {"a": {"port": 41001, "cmd": ["..."], "env": {"K": "V"},
//	                   "health": "/health", "model": "default_model"}},
//	 "steps": ["load a", "test a", "unload a"]}
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type server struct {
	Port   int               `json:"port"`
	Cmd    []string          `json:"cmd"`
	Env    map[string]string `json:"env"`
	Health string            `json:"health"`
	Model  string            `json:"model"`

	proc *exec.Cmd
	done chan error
	log  string
}

type plan struct {
	Marker  string             `json:"marker"`
	LogDir  string             `json:"log_dir"`
	Servers map[string]*server `json:"servers"`
	Steps   []string           `json:"steps"`
}

var t0 = time.Now()

func say(format string, a ...any) {
	fmt.Printf("[%7.2fs] %s\n", time.Since(t0).Seconds(), fmt.Sprintf(format, a...))
}

func main() {
	raw, err := os.ReadFile(os.Args[1])
	check(err)
	var p plan
	check(json.Unmarshal(raw, &p))
	if p.LogDir == "" {
		p.LogDir = os.TempDir()
	}
	say("supervisor pid %d", os.Getpid())
	for _, step := range p.Steps {
		verb, name, _ := strings.Cut(step, " ")
		s := p.Servers[name]
		switch verb {
		case "load":
			err = load(name, s, p.LogDir)
		case "health":
			err = waitHealthy(s, 10*time.Minute)
		case "test":
			err = test(name, s, p.Marker)
		case "wrongmodel":
			err = wrongModel(name, s)
		case "unload":
			err = unload(name, s)
		case "kill":
			err = s.proc.Process.Signal(syscall.SIGKILL)
			say("%s: SIGKILL sent to pid %d (simulated crash)", name, s.proc.Process.Pid)
			<-s.done
		}
		if err != nil {
			say("STEP %q FAILED: %v", step, err)
			for _, s := range p.Servers {
				if s.proc != nil {
					_ = unload("cleanup", s)
				}
			}
			os.Exit(1)
		}
	}
	// Did any runtime write the prompt marker to its log?
	for name, s := range p.Servers {
		b, _ := os.ReadFile(s.log)
		say("%s: log %s has %d lines, prompt marker present: %v", name, s.log,
			bytes.Count(b, []byte("\n")), bytes.Contains(b, []byte(p.Marker)))
	}
	say("supervisor exiting normally")
}

func load(name string, s *server, logDir string) error {
	if s.proc != nil && portOpen(s.Port) {
		say("%s: already loaded (idempotent no-op)", name)
		return nil
	}
	s.log = filepath.Join(logDir, name+".log")
	f, err := os.OpenFile(s.log, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	cmd := exec.Command(s.Cmd[0], s.Cmd[1:]...)
	cmd.Env = os.Environ()
	for k, v := range s.Env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}
	cmd.Stdout, cmd.Stderr = f, f
	// Own process group, so Unload can signal the runtime and every worker it forks.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	start := time.Now()
	if err := cmd.Start(); err != nil {
		return err
	}
	s.proc, s.done = cmd, make(chan error, 1)
	go func() { s.done <- cmd.Wait(); f.Close() }()
	say("%s: started pid %d on 127.0.0.1:%d", name, cmd.Process.Pid, s.Port)
	for !portOpen(s.Port) {
		select {
		case err := <-s.done:
			s.proc = nil
			return fmt.Errorf("exited before listening: %v (see %s)", err, s.log)
		case <-time.After(200 * time.Millisecond):
		}
		if time.Since(start) > 15*time.Minute {
			return errors.New("not listening after 15m")
		}
	}
	say("%s: listening after %.1fs", name, time.Since(start).Seconds())
	return nil
}

func waitHealthy(s *server, limit time.Duration) error {
	start := time.Now()
	for time.Since(start) < limit {
		code, body, err := get(s, s.Health)
		if err == nil && code == 200 {
			say("health %s -> %d %s after %.1fs", s.Health, code, strings.TrimSpace(body), time.Since(start).Seconds())
			return nil
		}
		time.Sleep(250 * time.Millisecond)
	}
	return errors.New("not healthy in time")
}

func test(name string, s *server, marker string) error {
	if err := waitHealthy(s, 10*time.Minute); err != nil {
		return err
	}
	code, body, err := get(s, "/v1/models")
	if err != nil {
		return err
	}
	say("%s: GET /v1/models -> %d %s", name, code, body)
	req := map[string]any{
		"model":      s.Model,
		"stream":     true,
		"max_tokens": 24,
		"messages":   []map[string]string{{"role": "user", "content": "Reply with one short sentence about trains. " + marker}},
	}
	b, _ := json.Marshal(req)
	start := time.Now()
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.Port), "application/json", bytes.NewReader(b))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		msg, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("chat %d: %s", resp.StatusCode, msg)
	}
	var text strings.Builder
	var first time.Duration
	chunks := 0
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || line == "[DONE]" {
			continue
		}
		var ev struct {
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(line), &ev) == nil && len(ev.Choices) > 0 && ev.Choices[0].Delta.Content != "" {
			if chunks == 0 {
				first = time.Since(start)
			}
			chunks++
			text.WriteString(ev.Choices[0].Delta.Content)
		}
	}
	say("%s: streamed %d chunks, first after %dms, total %dms, rss %s: %q", name, chunks,
		first.Milliseconds(), time.Since(start).Milliseconds(), rss(s.proc.Process.Pid), text.String())
	if chunks < 2 {
		return errors.New("expected a streamed reply")
	}
	return nil
}

// wrongModel sends a request naming a model the server was not started with.
func wrongModel(name string, s *server) error {
	b := []byte(`{"model":"mlx-community/SmolLM2-135M-Instruct","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}`)
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.Port), "application/json", bytes.NewReader(b))
	if err != nil {
		return err
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if len(body) > 300 {
		body = body[:300]
	}
	say("%s: request naming another model -> %d %s", name, resp.StatusCode, body)
	return nil
}

func unload(name string, s *server) error {
	if s.proc == nil {
		say("%s: not loaded (idempotent no-op)", name)
		return nil
	}
	pid := s.proc.Process.Pid
	start := time.Now()
	_ = syscall.Kill(-pid, syscall.SIGTERM)
	select {
	case err := <-s.done:
		say("%s: SIGTERM -> exited (%v) after %.1fs", name, err, time.Since(start).Seconds())
	case <-time.After(30 * time.Second):
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		<-s.done
		say("%s: SIGTERM ignored for 30s, SIGKILL after %.1fs", name, time.Since(start).Seconds())
	}
	s.proc = nil
	// Any forked worker left in the group?
	if err := syscall.Kill(-pid, 0); err == nil {
		say("%s: WARNING process group %d still has members", name, pid)
	}
	say("%s: port %d open after unload: %v", name, s.Port, portOpen(s.Port))
	return nil
}

func get(s *server, path string) (int, string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", fmt.Sprintf("http://127.0.0.1:%d%s", s.Port, path), nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b), nil
}

func portOpen(port int) bool {
	c, err := net.DialTimeout("tcp", "127.0.0.1:"+strconv.Itoa(port), 300*time.Millisecond)
	if err == nil {
		c.Close()
	}
	return err == nil
}

func rss(pid int) string {
	out, err := exec.Command("ps", "-o", "rss=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return "?"
	}
	kb, _ := strconv.Atoi(strings.TrimSpace(string(out)))
	return fmt.Sprintf("%dMB", kb/1024)
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
