package proxy

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

const nodeID = "node-123"

type fixture struct {
	t       *testing.T
	pub     ed25519.PublicKey
	priv    ed25519.PrivateKey
	proxy   *Proxy
	server  *httptest.Server
	logs    *syncBuffer
	runtime *httptest.Server

	genMu sync.Mutex
	gen   map[string]int // what Config.Generated received, per model
}

func (f *fixture) generated(model string) int {
	f.genMu.Lock()
	defer f.genMu.Unlock()
	return f.gen[model]
}

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// newFixture starts a fake runtime serving every model with handler, and a
// proxy in front of it.
func newFixture(t *testing.T, handler http.HandlerFunc) *fixture {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	rt := httptest.NewServer(handler)
	t.Cleanup(rt.Close)
	logs := &syncBuffer{}
	f := &fixture{t: t, pub: pub, priv: priv, logs: logs, runtime: rt, gen: map[string]int{}}
	f.proxy = New(Config{
		NodeID:        nodeID,
		RoundhouseKey: pub,
		Lookup: func(model string) (string, contract.RuntimeName, string, bool) {
			switch {
			case model == "missing":
				return "", "", "", false
			case strings.HasPrefix(model, "asr"):
				return rt.URL, contract.VLLM, contract.TaskTranscription, true
			case model == "faces":
				return rt.URL, contract.ONNX, contract.TaskFaces, true
			case strings.HasPrefix(model, "vllm"):
				return rt.URL, contract.VLLM, "", true
			}
			return rt.URL, contract.LlamaCpp, "", true
		},
		Generated: func(model string, n int) {
			f.genMu.Lock()
			defer f.genMu.Unlock()
			f.gen[model] += n
		},
		LiveOnly: func(model string) bool { return model == "asr-live" },
		Logger:   slog.New(slog.NewTextHandler(logs, nil)),
	})
	f.server = httptest.NewServer(f.proxy)
	t.Cleanup(f.server.Close)
	return f
}

func signJWT(priv ed25519.PrivateKey, alg string, claims any) string {
	enc := func(v any) string {
		b, _ := json.Marshal(v)
		return base64.RawURLEncoding.EncodeToString(b)
	}
	signing := enc(map[string]string{"alg": alg, "typ": "JWT"}) + "." + enc(claims)
	return signing + "." + base64.RawURLEncoding.EncodeToString(ed25519.Sign(priv, []byte(signing)))
}

func validClaims(model string) contract.InferenceClaims {
	now := time.Now().Unix()
	return contract.InferenceClaims{Issuer: "roundhouse", Audience: nodeID, IssuedAt: now, Expires: now + 60, ID: "jti-1", Model: model}
}

func (f *fixture) token(c contract.InferenceClaims) string { return signJWT(f.priv, "EdDSA", c) }

func (f *fixture) request(ctx context.Context, path, token, body string) *http.Request {
	f.t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, f.server.URL+path, strings.NewReader(body))
	if err != nil {
		f.t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	return req
}

func (f *fixture) do(path, token, body string) (*http.Response, string) {
	f.t.Helper()
	resp, err := http.DefaultClient.Do(f.request(context.Background(), path, token, body))
	if err != nil {
		f.t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

// The runtime writes each SSE event only after the client has received the
// previous one, so the test deadlocks (and times out) if the proxy buffers.
func TestSignedRequestStreamsEachChunkAsItArrives(t *testing.T) {
	received := make(chan struct{})
	var gotAuth string
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "text/event-stream")
		for i := range 3 {
			io.WriteString(w, "data: {\"chunk\":"+strconv.Itoa(i)+"}\n\n")
			w.(http.Flusher).Flush()
			select {
			case <-received:
			case <-time.After(5 * time.Second):
				t.Errorf("client did not receive chunk %d before the runtime wrote the next: proxy is buffering", i)
				return
			}
		}
		io.WriteString(w, "data: [DONE]\n\n")
	})

	resp, err := http.DefaultClient.Do(f.request(context.Background(), PathChatCompletions,
		f.token(validClaims("qwen")), `{"model":"qwen","stream":true,"messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("status %d, content type %q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	sc := bufio.NewScanner(resp.Body)
	var events []string
	for sc.Scan() {
		if line := sc.Text(); line != "" && !strings.HasPrefix(line, timingsPrefix) {
			events = append(events, line)
			if len(events) <= 3 {
				select {
				case received <- struct{}{}:
				case <-time.After(5 * time.Second):
					t.Fatal("runtime finished before the client saw its first chunk: proxy is buffering")
				}
			}
		}
	}
	want := []string{`data: {"chunk":0}`, `data: {"chunk":1}`, `data: {"chunk":2}`, `data: [DONE]`}
	if strings.Join(events, "|") != strings.Join(want, "|") {
		t.Fatalf("events %q, want %q", events, want)
	}
	if gotAuth != "" {
		t.Errorf("runtime received the Authorization header %q", gotAuth)
	}
}

func TestEmbeddingsPassThrough(t *testing.T) {
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != PathEmbeddings {
			t.Errorf("runtime path %q", r.URL.Path)
		}
		b, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		w.Write(b) // echo
	})
	body := `{"model":"embed","input":"hi"}`
	resp, got := f.do(PathEmbeddings, f.token(validClaims("embed")), body)
	if resp.StatusCode != 200 || got != body {
		t.Fatalf("status %d body %q", resp.StatusCode, got)
	}
	if ms, err := strconv.ParseFloat(resp.Header.Get("X-Tender-Duration-Ms"), 64); err != nil || ms < 0 {
		t.Fatalf("X-Tender-Duration-Ms = %q", resp.Header.Get("X-Tender-Duration-Ms"))
	}
}

func TestRefusesBadTokens(t *testing.T) {
	var hits int
	var mu sync.Mutex
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		hits++
		mu.Unlock()
	})
	_, otherKey, _ := ed25519.GenerateKey(rand.Reader)
	now := time.Now().Unix()
	with := func(edit func(*contract.InferenceClaims)) string {
		c := validClaims("qwen")
		edit(&c)
		return f.token(c)
	}
	valid := f.token(validClaims("qwen"))
	parts := strings.Split(valid, ".")
	tampered := parts[0] + "." + base64.RawURLEncoding.EncodeToString([]byte(
		`{"iss":"roundhouse","aud":"`+nodeID+`","exp":`+strconv.FormatInt(now+60, 10)+`,"iat":`+strconv.FormatInt(now, 10)+`,"model":"qwen","no_store":false,"jti":"x"}`)) + "." + parts[2]

	cases := map[string]string{
		"unsigned (no header)":    "",
		"not a JWT":               "abc",
		"expired":                 with(func(c *contract.InferenceClaims) { c.IssuedAt, c.Expires = now-200, now-100 }),
		"expires exactly now":     with(func(c *contract.InferenceClaims) { c.IssuedAt, c.Expires = now-60, now }),
		"no exp":                  with(func(c *contract.InferenceClaims) { c.Expires = 0 }),
		"lifetime over 60s":       with(func(c *contract.InferenceClaims) { c.Expires = now + 61 }),
		"wrong audience":          with(func(c *contract.InferenceClaims) { c.Audience = "node-999" }),
		"wrong issuer":            with(func(c *contract.InferenceClaims) { c.Issuer = "mallory" }),
		"signed by another key":   signJWT(otherKey, "EdDSA", validClaims("qwen")),
		"alg none":                strings.TrimSuffix(signJWT(f.priv, "none", validClaims("qwen")), "."+parts[2]) + ".",
		"claims tampered":         tampered,
		"token for another model": with(func(c *contract.InferenceClaims) { c.Model = "other" }),
	}
	for name, tok := range cases {
		t.Run(name, func(t *testing.T) {
			resp, body := f.do(PathChatCompletions, tok, `{"model":"qwen","messages":[]}`)
			if resp.StatusCode != http.StatusUnauthorized {
				t.Fatalf("status %d, body %s", resp.StatusCode, body)
			}
			if resp.Header.Get("WWW-Authenticate") == "" {
				t.Error("no WWW-Authenticate header")
			}
		})
	}
	// Bearer prefix with the wrong scheme.
	req := f.request(context.Background(), PathChatCompletions, "", `{"model":"qwen"}`)
	req.Header.Set("Authorization", "Basic "+valid)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("Basic auth: status %d", resp.StatusCode)
	}
	if hits != 0 {
		t.Fatalf("runtime was reached %d times by refused requests", hits)
	}

	// Control: the same fixture accepts a valid token, and one about to expire.
	if resp, body := f.do(PathChatCompletions, valid, `{"model":"qwen"}`); resp.StatusCode != 200 {
		t.Fatalf("valid token refused: %d %s", resp.StatusCode, body)
	}
	almost := with(func(c *contract.InferenceClaims) { c.IssuedAt, c.Expires = now-50, now+5 })
	if resp, body := f.do(PathChatCompletions, almost, `{"model":"qwen"}`); resp.StatusCode != 200 {
		t.Fatalf("token with 5s left refused: %d %s", resp.StatusCode, body)
	}
}

func TestRoutingErrors(t *testing.T) {
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {})
	if resp, _ := f.do(PathChatCompletions, f.token(validClaims("missing")), `{"model":"missing"}`); resp.StatusCode != 404 {
		t.Errorf("unloaded model: status %d, want 404", resp.StatusCode)
	}
	if resp, _ := f.do("/v1/completions", f.token(validClaims("qwen")), `{"model":"qwen"}`); resp.StatusCode != 404 {
		t.Errorf("other path: status %d, want 404", resp.StatusCode)
	}
	if resp, _ := f.do(PathChatCompletions, f.token(validClaims("qwen")), `not json`); resp.StatusCode != 400 {
		t.Errorf("bad body: status %d, want 400", resp.StatusCode)
	}
	f.runtime.Close()
	if resp, _ := f.do(PathChatCompletions, f.token(validClaims("qwen")), `{"model":"qwen"}`); resp.StatusCode != 503 {
		t.Errorf("runtime down: status %d, want 503", resp.StatusCode)
	}
}

func TestClientDisconnectCancelsRuntimeRequest(t *testing.T) {
	cancelled := make(chan struct{})
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: first\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
			close(cancelled)
		case <-time.After(10 * time.Second):
		}
	})
	ctx, cancel := context.WithCancel(context.Background())
	resp, err := http.DefaultClient.Do(f.request(ctx, PathChatCompletions, f.token(validClaims("qwen")), `{"model":"qwen","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	line, _ := bufio.NewReader(resp.Body).ReadString('\n')
	if line != "data: first\n" {
		t.Fatalf("first line %q", line)
	}
	cancel()
	resp.Body.Close()
	select {
	case <-cancelled:
	case <-time.After(5 * time.Second):
		t.Fatal("runtime request was not cancelled after the client disconnected")
	}
	waitCtx, done := context.WithTimeout(context.Background(), 5*time.Second)
	defer done()
	if err := f.proxy.Wait(waitCtx, ""); err != nil || f.proxy.QueueDepth() != 0 {
		t.Fatalf("queue depth %d after disconnect (%v)", f.proxy.QueueDepth(), err)
	}
}

func TestQueueDepthAndDrain(t *testing.T) {
	started := make(chan string, 4)
	release := make(chan struct{})
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Model string }
		json.NewDecoder(r.Body).Decode(&body)
		started <- body.Model
		<-release
		io.WriteString(w, `{"ok":true}`)
	})
	type result struct {
		code int
		body string
	}
	results := make(chan result, 2)
	for _, m := range []string{"a", "b"} {
		go func() {
			resp, body := f.do(PathChatCompletions, f.token(validClaims(m)), `{"model":"`+m+`"}`)
			results <- result{resp.StatusCode, body}
		}()
	}
	<-started
	<-started
	if d := f.proxy.QueueDepth(); d != 2 {
		t.Fatalf("queue depth %d, want 2", d)
	}
	if d := f.proxy.ModelQueueDepth("a"); d != 1 {
		t.Fatalf("model a queue depth %d, want 1", d)
	}

	f.proxy.DrainModel("a")
	if resp, _ := f.do(PathChatCompletions, f.token(validClaims("a")), `{"model":"a"}`); resp.StatusCode != 503 {
		t.Fatalf("draining model accepted a request: %d", resp.StatusCode)
	}
	f.proxy.Drain()
	if !f.proxy.Draining() {
		t.Fatal("Draining() false after Drain")
	}
	if resp, _ := f.do(PathChatCompletions, f.token(validClaims("c")), `{"model":"c"}`); resp.StatusCode != 503 {
		t.Fatalf("draining proxy accepted a request: %d", resp.StatusCode)
	}

	short, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if err := f.proxy.Wait(short, ""); err == nil {
		t.Fatal("Wait returned while requests were running")
	}

	close(release)
	for range 2 {
		if r := <-results; r.code != 200 || r.body != `{"ok":true}` {
			t.Fatalf("running request did not finish during drain: %d %q", r.code, r.body)
		}
	}
	waitCtx, done := context.WithTimeout(context.Background(), 5*time.Second)
	defer done()
	if err := f.proxy.Wait(waitCtx, ""); err != nil {
		t.Fatal(err)
	}
	if d := f.proxy.QueueDepth(); d != 0 {
		t.Fatalf("queue depth %d after drain, want 0", d)
	}

	f.proxy.Resume()
	f.proxy.ResumeModel("a")
	if resp, _ := f.do(PathChatCompletions, f.token(validClaims("a")), `{"model":"a"}`); resp.StatusCode != 200 {
		t.Fatalf("after resume: %d", resp.StatusCode)
	}
}

// writeBytes is this process's write_bytes from /proc/self/io: bytes it caused
// to be sent to storage, counted when pages are dirtied, so buffered writes
// count before any flush.
func writeBytes(t *testing.T) int64 {
	t.Helper()
	b, err := os.ReadFile("/proc/self/io")
	if err != nil {
		t.Skipf("no /proc/self/io: %v", err)
	}
	for line := range strings.Lines(string(b)) {
		if v, ok := strings.CutPrefix(strings.TrimSpace(line), "write_bytes: "); ok {
			n, _ := strconv.ParseInt(v, 10, 64)
			return n
		}
	}
	t.Skip("no write_bytes in /proc/self/io")
	return 0
}

func TestNoStoreWritesNothingToDisk(t *testing.T) {
	const secret = "SENTINEL-prompt-7f3a91"
	tmp := t.TempDir()
	t.Setenv("TMPDIR", tmp)
	t.Setenv("HOME", tmp)

	// Control: the counter sees an ordinary small file write.
	before := writeBytes(t)
	if err := os.WriteFile(filepath.Join(tmp, "control"), bytes.Repeat([]byte("x"), 64<<10), 0o600); err != nil {
		t.Fatal(err)
	}
	if writeBytes(t) == before {
		t.Skip("write_bytes does not count writes on this filesystem")
	}
	os.Remove(filepath.Join(tmp, "control"))

	var runtimeBody map[string]any
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&runtimeBody)
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"reply\":\""+secret+"-reply\"}\n\n")
		w.(http.Flusher).Flush()
		io.WriteString(w, "data: [DONE]\n\n")
	})
	// Warm up the connection pools so the measured request allocates as
	// little as possible.
	f.do(PathChatCompletions, f.token(validClaims("qwen")), `{"model":"qwen"}`)

	c := validClaims("qwen")
	c.NoStore = true
	body := `{"model":"qwen","stream":true,"cache_prompt":true,"messages":[{"role":"user","content":"` + secret + `"}]}`

	before = writeBytes(t)
	resp, got := f.do(PathChatCompletions, f.token(c), body)
	after := writeBytes(t)

	if resp.StatusCode != 200 || !strings.Contains(got, secret+"-reply") {
		t.Fatalf("status %d body %q", resp.StatusCode, got)
	}
	if after != before {
		t.Errorf("no_store request wrote %d bytes to disk", after-before)
	}
	if runtimeBody["cache_prompt"] != false {
		t.Errorf("runtime got cache_prompt=%v, want false", runtimeBody["cache_prompt"])
	}
	if msgs, _ := runtimeBody["messages"].([]any); len(msgs) != 1 {
		t.Errorf("runtime body lost fields: %v", runtimeBody)
	}
	logs := f.logs.String()
	if strings.Contains(logs, secret) {
		t.Errorf("logs contain prompt or reply content:\n%s", logs)
	}
	if !strings.Contains(logs, "no_store=true") {
		t.Errorf("no lifecycle line for the no_store request:\n%s", logs)
	}
	filepath.WalkDir(tmp, func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			t.Errorf("file left in TMPDIR/HOME: %s", path)
		}
		return nil
	})

	// Without no_store the proxy leaves the body alone.
	runtimeBody = nil
	f.do(PathChatCompletions, f.token(validClaims("qwen")), `{"model":"qwen","messages":[]}`)
	if _, ok := runtimeBody["cache_prompt"]; ok {
		t.Errorf("cache_prompt added without no_store: %v", runtimeBody)
	}
}

// A streamed chat completion gains one timings comment before [DONE] and is
// otherwise unchanged. For vLLM and MLX the proxy asks for usage and drops the
// usage chunk, unless the caller asked for it; llama.cpp requests go out as
// sent, and its own timings are used.
func TestStreamTimings(t *testing.T) {
	const (
		role  = `data: {"choices":[{"delta":{"role":"assistant"}}]}`
		think = `data: {"choices":[{"delta":{"reasoning":"hm"}}]}`
		text  = `data: {"choices":[{"delta":{"content":"hi"}}]}`
		usage = `data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}`
		llama = `data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"prompt_n":5,"prompt_ms":12.34,"predicted_n":3,"predicted_ms":45.6}}`
	)
	var gotOpts string
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model   string          `json:"model"`
			Options json.RawMessage `json:"stream_options"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		gotOpts = string(body.Options)
		w.Header().Set("Content-Type", "text/event-stream")
		send := func(s string) { io.WriteString(w, s+"\n\n"); w.(http.Flusher).Flush() }
		send(role)
		time.Sleep(30 * time.Millisecond) // the time to first token
		send(think)
		time.Sleep(20 * time.Millisecond)
		send(text)
		if strings.HasPrefix(body.Model, "vllm") {
			if strings.Contains(gotOpts, `"include_usage":true`) {
				send(usage)
			}
		} else {
			send(llama)
		}
		send("data: [DONE]")
	})
	run := func(model, body string) (events []string, tm Timings) {
		t.Helper()
		resp, got := f.do(PathChatCompletions, f.token(validClaims(model)), body)
		if resp.StatusCode != 200 {
			t.Fatalf("status %d", resp.StatusCode)
		}
		for _, e := range strings.Split(strings.TrimSpace(got), "\n\n") {
			if j, ok := strings.CutPrefix(e, timingsPrefix); ok {
				if err := json.Unmarshal([]byte(j), &tm); err != nil {
					t.Fatalf("timings %q: %v", j, err)
				}
				e = "timings"
			}
			events = append(events, e)
		}
		return events, tm
	}
	check := func(name string, events, want []string) {
		t.Helper()
		if strings.Join(events, "|") != strings.Join(want, "|") {
			t.Errorf("%s: events\n%q\nwant\n%q", name, events, want)
		}
	}

	events, tm := run("vllm-a", `{"model":"vllm-a","stream":true,"stream_options":{"continuous_usage_stats":false}}`)
	if gotOpts != `{"continuous_usage_stats":false,"include_usage":true}` {
		t.Errorf("stream_options sent = %s, want include_usage added and the caller's option kept", gotOpts)
	}
	check("vllm", events, []string{role, think, text, "timings", "data: [DONE]"})
	if tm.Source != "proxy" || tm.PromptTokens == nil || *tm.PromptTokens != 7 || *tm.CompletionTokens != 2 ||
		tm.TTFTMS < 30 || tm.PromptMS != tm.TTFTMS || tm.CompletionMS < 20 || tm.CompletionMS > tm.TTFTMS+1000 {
		t.Errorf("vllm timings = %+v", tm)
	}

	events, _ = run("vllm-a", `{"model":"vllm-a","stream":true,"stream_options":{"include_usage":true}}`)
	check("vllm, caller asked for usage", events, []string{role, think, text, usage, "timings", "data: [DONE]"})

	events, tm = run("qwen", `{"model":"qwen","stream":true}`)
	if gotOpts != "" {
		t.Errorf("llama.cpp request got stream_options %s", gotOpts)
	}
	check("llama.cpp", events, []string{role, think, text, llama, "timings", "data: [DONE]"})
	if tm.Source != "runtime" || *tm.PromptTokens != 5 || tm.PromptMS != 12.3 || *tm.CompletionTokens != 3 || tm.CompletionMS != 45.6 || tm.TTFTMS < 30 {
		t.Errorf("llama.cpp timings = %+v", tm)
	}
}

// generated_tokens_total must never go down within a load: each streamed
// delta counts as it passes, and the runtime's final count only adds to that.
// A whole reply counts its usage.
func TestGeneratedTokens(t *testing.T) {
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		if !body.Stream {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":4,"completion_tokens":5}}`)
			return
		}
		predicted := map[string]int{"higher": 7, "lower": 1}[body.Model]
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"a\"}}]}\n\n")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n")
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{}}],\"timings\":{\"prompt_n\":1,\"predicted_n\":%d}}\n\ndata: [DONE]\n\n", predicted)
	})
	for model, body := range map[string]string{
		"higher": `{"model":"higher","stream":true}`,
		"lower":  `{"model":"lower","stream":true}`,
		"whole":  `{"model":"whole"}`,
	} {
		if resp, _ := f.do(PathChatCompletions, f.token(validClaims(model)), body); resp.StatusCode != 200 {
			t.Fatalf("%s: status %d", model, resp.StatusCode)
		}
	}
	for model, want := range map[string]int{"higher": 7, "lower": 2, "whole": 5} {
		if got := f.generated(model); got != want {
			t.Errorf("%s: generated %d, want %d", model, got, want)
		}
	}
}

// A transcription model (contract 1.26.0) is reached only on its two paths,
// and a face model (1.27.0) only on /v1/faces,
// routed by the multipart model field or the realtime model query, each
// checked against the token; the realtime WebSocket is relayed both ways.
func TestTranscription(t *testing.T) {
	f := newFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("runtime received the Authorization header")
		}
		if r.URL.Path == PathRealtime {
			w.Header().Set("Upgrade", "websocket")
			w.Header().Set("Connection", "Upgrade")
			w.WriteHeader(http.StatusSwitchingProtocols)
			conn, brw, err := http.NewResponseController(w).Hijack()
			if err != nil {
				t.Error(err)
				return
			}
			defer conn.Close()
			line, _ := brw.ReadString('\n')
			brw.WriteString("echo " + line)
			brw.Flush()
			return
		}
		io.Copy(io.Discard, r.Body)
		io.WriteString(w, `{"text":"hi"}`)
	})
	form := func(model string, pad int) (string, string) {
		var b bytes.Buffer
		mw := multipart.NewWriter(&b)
		fw, _ := mw.CreateFormFile("file", "a.wav") // the file comes first
		fw.Write(make([]byte, pad))
		mw.WriteField("model", model)
		mw.Close()
		return b.String(), mw.FormDataContentType()
	}
	post := func(path, tokenModel, model string, pad int) int {
		body, ct := form(model, pad)
		req := f.request(context.Background(), path, f.token(validClaims(tokenModel)), body)
		req.Header.Set("Content-Type", ct)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	for _, c := range []struct {
		name               string
		path, token, model string
		pad, want          int
	}{
		{"transcribes", PathTranscriptions, "asr", "asr", 1000, 200},
		{"token for another model", PathTranscriptions, "other", "asr", 1000, 401},
		{"chat model", PathTranscriptions, "qwen", "qwen", 1000, 404},
		{"over 25 MB", PathTranscriptions, "asr", "asr", MaxUploadBytes, 413},
		{"live-only model", PathTranscriptions, "asr-live", "asr-live", 1000, 404},
		{"faces", PathFaces, "faces", "faces", 1000, 200},
		{"faces image over 25 MB", PathFaces, "faces", "faces", MaxUploadBytes, 413},
		{"faces on a transcription model", PathFaces, "asr", "asr", 1000, 404},
		{"transcription on a face model", PathTranscriptions, "faces", "faces", 1000, 404},
	} {
		if got := post(c.path, c.token, c.model, c.pad); got != c.want {
			t.Errorf("%s: status %d, want %d", c.name, got, c.want)
		}
	}
	for _, m := range []string{"asr", "faces"} {
		if resp, _ := f.do(PathChatCompletions, f.token(validClaims(m)), `{"model":"`+m+`"}`); resp.StatusCode != 404 {
			t.Errorf("chat on %s: status %d, want 404", m, resp.StatusCode)
		}
	}

	upgrade := func(token, model string) (string, net.Conn) {
		conn, err := net.Dial("tcp", strings.TrimPrefix(f.server.URL, "http://"))
		if err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(conn, "GET %s?model=%s HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nAuthorization: Bearer %s\r\n\r\n", PathRealtime, model, token)
		conn.SetDeadline(time.Now().Add(5 * time.Second))
		status, _ := bufio.NewReader(conn).ReadString('\n')
		return status, conn
	}
	if status, conn := upgrade(f.token(validClaims("other")), "asr"); !strings.Contains(status, " 401 ") {
		t.Errorf("realtime with another model's token: %q", status)
	} else {
		conn.Close()
	}
	status, conn := upgrade(f.token(validClaims("asr")), "asr")
	defer conn.Close()
	if !strings.Contains(status, " 101 ") {
		t.Fatalf("realtime upgrade: %q", status)
	}
	io.WriteString(conn, "frame\n")
	all, _ := io.ReadAll(conn)
	if !strings.HasSuffix(string(all), "echo frame\n") {
		t.Errorf("relay returned %q", all)
	}
}
