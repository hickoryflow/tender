// Package proxy is Tender's inference proxy, the node's one network port.
//
// It serves POST /v1/chat/completions and POST /v1/embeddings, and for a
// model placed with task transcription (contract 1.26.0) only POST
// /v1/audio/transcriptions and the GET /v1/realtime WebSocket, and for a
// model placed with task faces (contract 1.27.0) only POST /v1/faces. Each request
// must carry a Roundhouse-signed EdDSA JWT (see VerifyToken) whose model claim
// matches the body's model: the JSON model, the multipart model field, or
// for /v1/realtime the model query parameter. The proxy routes the request by model to the local
// runtime's base URL from Lookup and passes the reply through unbuffered,
// flushing after every write, so server-sent events reach Roundhouse as the
// runtime produces them. When the caller disconnects, the upstream request is
// cancelled, which makes the runtime stop generating.
//
// The proxy counts admitted requests for the heartbeat's queue_depth and can
// drain, globally or per model: draining refuses new requests with 503 and
// lets running ones finish, and Wait reports when they have.
//
// # Content and the disk
//
// The proxy never logs prompt or response content; it logs one lifecycle line
// per request (path, model, status, duration, no_store, jti). It holds bodies
// in memory only and writes nothing to disk for any request. It reads a
// transcription or faces upload's model field with multipart.Reader over those bytes,
// never ParseMultipartForm, which spools large files to disk. A realtime
// WebSocket is relayed frame for frame and never read.
//
// For a no_store request it also adds "cache_prompt": false to the JSON body
// it forwards. llama.cpp's server reads that field on /v1/chat/completions and
// /completion (default true) and then skips reusing its prompt cache for the
// request. llama.cpp keeps that cache in memory (the slot KV cache and the
// --cache-ram host cache); it writes prompt state to disk only through the
// /slots/{id}?action=save endpoint when started with --slot-save-path, or
// through --lookup-cache-dynamic. The proxy never exposes /slots, and the
// llama.cpp adapter must start the server without --slot-save-path,
// --lookup-cache-dynamic or --log-file, so nothing about a no_store prompt
// reaches the disk. vLLM and mlx_lm.server ignore the unknown field.
//
// # Timings
//
// A streamed chat reply gains one ": tender-timings" SSE comment before
// "data: [DONE]" (see Timings). For vLLM and mlx_lm the proxy sets
// stream_options.include_usage when the caller didn't, to get token counts,
// and drops the usage-only chunk that answers it. An embeddings reply gets an
// X-Tender-Duration-Ms header.
package proxy

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"io"
	"log"
	"log/slog"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

// Paths the proxy serves.
const (
	PathChatCompletions = "/v1/chat/completions"
	PathEmbeddings      = "/v1/embeddings"
	PathTranscriptions  = "/v1/audio/transcriptions"
	PathRealtime        = "/v1/realtime"
	PathFaces           = "/v1/faces"
)

// MaxUploadBytes caps a transcription upload and a faces image, as contracts
// 1.26.0 and 1.27.0 say.
const MaxUploadBytes = 25 << 20

// pathTask is the PlacedModel task of the models each multipart or WebSocket
// path serves. A model with a task serves only its paths, and the chat and
// embeddings paths serve only models without one.
var pathTask = map[string]string{
	PathTranscriptions: contract.TaskTranscription,
	PathRealtime:       contract.TaskTranscription,
	PathFaces:          contract.TaskFaces,
}

// DefaultMaxBodyBytes caps a request body when Config.MaxBodyBytes is zero.
const DefaultMaxBodyBytes = 64 << 20

// Lookup returns the local OpenAI-compatible base URL serving model, such as
// http://127.0.0.1:41001, the runtime behind it and the placement's task, or
// ok=false when no runtime serves it.
type Lookup func(model string) (baseURL string, rt contract.RuntimeName, task string, ok bool)

// Config configures a Proxy. NodeID, RoundhouseKey and Lookup are required.
type Config struct {
	// NodeID is the node's ID from enrollment, the tokens' expected aud.
	NodeID string
	// RoundhouseKey is the Ed25519 key from enrollment that signs tokens.
	RoundhouseKey ed25519.PublicKey
	Lookup        Lookup
	// Logger receives lifecycle lines. Default slog.Default().
	Logger *slog.Logger
	// MaxBodyBytes caps the request body. Default DefaultMaxBodyBytes.
	MaxBodyBytes int64
	// Transport reaches the runtimes. Default: a transport that never uses an
	// HTTP proxy from the environment and never decompresses.
	Transport http.RoundTripper
	// Now is the clock for token expiry. Default time.Now.
	Now func() time.Time
	// Rewrite, when set, may change the JSON body of a request for model
	// before it is forwarded, such as mlx.Adapter.RewriteRequest, which
	// removes fields that make mlx_lm load other files.
	Rewrite func(model string, body map[string]json.RawMessage)
	// Generated, when set, receives completion tokens as chat replies pass
	// through, for the heartbeat's generated_tokens_total (contract 1.17.0).
	// A stream adds one per delta chunk as it arrives, then the rest of the
	// runtime's final count, if that is higher; a whole reply adds its usage.
	Generated func(model string, tokens int)
	// LiveOnly, when set, reports a speech model that transcribes only
	// through /v1/realtime, such as Voxtral Realtime. Its uploads get 404:
	// it would decode an upload from zeros until its token limit.
	LiveOnly func(model string) bool
}

// Proxy is an http.Handler for the inference endpoints.
type Proxy struct {
	cfg Config
	rp  *httputil.ReverseProxy

	mu             sync.Mutex
	draining       bool
	drainingModels map[string]bool
	inflight       map[string]int
	total          int
	changed        chan struct{} // closed and replaced whenever a request ends
}

type targetKey struct{}

// forward is what ModifyResponse needs to know about one request.
type forward struct {
	path       string
	model      string
	stream     bool
	stripUsage bool // the proxy added stream_options.include_usage
	at         time.Time
}

type forwardKey struct{}

// New returns a Proxy for cfg.
func New(cfg Config) *Proxy {
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = DefaultMaxBodyBytes
	}
	if cfg.Transport == nil {
		cfg.Transport = &http.Transport{
			DialContext:         (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
			MaxIdleConnsPerHost: 64,
			IdleConnTimeout:     90 * time.Second,
			DisableCompression:  true,
		}
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	p := &Proxy{
		cfg:            cfg,
		drainingModels: map[string]bool{},
		inflight:       map[string]int{},
		changed:        make(chan struct{}),
	}
	p.rp = &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(pr.In.Context().Value(targetKey{}).(*url.URL))
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("Cookie")
		},
		Transport:     cfg.Transport,
		FlushInterval: -1,
		ModifyResponse: func(resp *http.Response) error {
			f, _ := resp.Request.Context().Value(forwardKey{}).(*forward)
			if f == nil || resp.StatusCode != http.StatusOK {
				return nil
			}
			switch {
			case f.path == PathEmbeddings || f.path == PathTranscriptions || f.path == PathFaces:
				resp.Header.Set("X-Tender-Duration-Ms", strconv.FormatFloat(float64(time.Since(f.at))/1e6, 'f', 1, 64))
			case f.stream && strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream"):
				r := newTimingsReader(resp.Body, f.at, time.Now, f.stripUsage)
				r.generated = p.generated(f.model)
				resp.Body = r
				resp.Header.Del("Content-Length")
				resp.ContentLength = -1
			case f.path == PathChatCompletions && !f.stream && cfg.Generated != nil:
				resp.Body = &usageReader{body: resp.Body, generated: p.generated(f.model)}
			}
			return nil
		},
		// The default logger would print transport errors; ErrorHandler
		// reports them as lifecycle lines instead.
		ErrorLog: log.New(io.Discard, "", 0),
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if r.Context().Err() != nil {
				return // the caller is gone; nobody reads a reply
			}
			cfg.Logger.Warn("proxy: runtime unreachable", "path", r.URL.Path, "error", err)
			writeError(w, http.StatusServiceUnavailable, "runtime unavailable")
		},
	}
	return p
}

// generated returns the Generated callback for model, or nil.
func (p *Proxy) generated(model string) func(int) {
	if p.cfg.Generated == nil {
		return nil
	}
	return func(n int) { p.cfg.Generated(model, n) }
}

// QueueDepth is the number of requests admitted and not yet finished, across
// all models: those waiting in a runtime's queue and those being served.
func (p *Proxy) QueueDepth() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.total
}

// ModelQueueDepth is QueueDepth for one model.
func (p *Proxy) ModelQueueDepth(model string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.inflight[model]
}

// Drain makes the proxy refuse new requests with 503. Running ones finish.
func (p *Proxy) Drain() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.draining = true
}

// Resume undoes Drain.
func (p *Proxy) Resume() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.draining = false
}

// Draining reports whether Drain is in effect.
func (p *Proxy) Draining() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.draining
}

// DrainModel refuses new requests for one model with 503, such as before the
// placement loop unloads it. Running ones finish.
func (p *Proxy) DrainModel(model string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.drainingModels[model] = true
}

// ResumeModel undoes DrainModel.
func (p *Proxy) ResumeModel(model string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.drainingModels, model)
}

// Wait blocks until no request for model is running, or none at all when
// model is "", or until ctx ends. Use it after Drain or DrainModel.
func (p *Proxy) Wait(ctx context.Context, model string) error {
	for {
		p.mu.Lock()
		n, ch := p.total, p.changed
		if model != "" {
			n = p.inflight[model]
		}
		p.mu.Unlock()
		if n == 0 {
			return nil
		}
		select {
		case <-ch:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// admit counts a request in unless the proxy or the model is draining.
func (p *Proxy) admit(model string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.draining || p.drainingModels[model] {
		return false
	}
	p.inflight[model]++
	p.total++
	return true
}

func (p *Proxy) release(model string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.inflight[model]--; p.inflight[model] == 0 {
		delete(p.inflight, model)
	}
	p.total--
	close(p.changed)
	p.changed = make(chan struct{})
}

// ServeHTTP handles one inference request.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	method := http.MethodPost
	switch r.URL.Path {
	case PathChatCompletions, PathEmbeddings, PathTranscriptions, PathFaces:
	case PathRealtime:
		method = http.MethodGet
	default:
		writeError(w, http.StatusNotFound, "not found")
		return
	}
	if r.Method != method {
		w.Header().Set("Allow", method)
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	start := p.cfg.Now()
	sw := &statusWriter{ResponseWriter: w}
	var claims contract.InferenceClaims
	defer func() {
		// Lifecycle only: never the body, headers or token.
		p.cfg.Logger.Info("proxy: request",
			"path", r.URL.Path, "model", claims.Model, "status", sw.status(),
			"duration", time.Since(start), "no_store", claims.NoStore, "jti", claims.ID,
			"client_gone", r.Context().Err() != nil)
	}()

	token, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !ok {
		sw.Header().Set("WWW-Authenticate", "Bearer")
		writeError(sw, http.StatusUnauthorized, "missing bearer token")
		return
	}
	c, err := VerifyToken(p.cfg.RoundhouseKey, p.cfg.NodeID, token, p.cfg.Now())
	if err != nil {
		sw.Header().Set("WWW-Authenticate", `Bearer error="invalid_token"`)
		writeError(sw, http.StatusUnauthorized, err.Error())
		return
	}
	claims = c

	upload := r.URL.Path == PathTranscriptions || r.URL.Path == PathFaces
	var body []byte
	var head struct {
		Model         string `json:"model"`
		Stream        bool   `json:"stream"`
		StreamOptions struct {
			IncludeUsage bool `json:"include_usage"`
		} `json:"stream_options"`
	}
	if r.URL.Path == PathRealtime {
		if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
			writeError(sw, http.StatusBadRequest, "expected a WebSocket upgrade")
			return
		}
		if head.Model = r.URL.Query().Get("model"); head.Model == "" {
			writeError(sw, http.StatusBadRequest, "the model query parameter is required")
			return
		}
	} else {
		limit := p.cfg.MaxBodyBytes
		if upload {
			limit = min(limit, MaxUploadBytes)
		}
		body, err = io.ReadAll(http.MaxBytesReader(sw, r.Body, limit))
		if err != nil {
			var tooBig *http.MaxBytesError
			if errors.As(err, &tooBig) {
				writeError(sw, http.StatusRequestEntityTooLarge, "request body too large")
			} else {
				writeError(sw, http.StatusBadRequest, "could not read request body")
			}
			return
		}
		if upload {
			if head.Model = formModel(r.Header.Get("Content-Type"), body); head.Model == "" {
				writeError(sw, http.StatusBadRequest, "body must be multipart/form-data with a model field")
				return
			}
		} else if err := json.Unmarshal(body, &head); err != nil || head.Model == "" {
			writeError(sw, http.StatusBadRequest, "body must be a JSON object with a model")
			return
		}
	}
	if head.Model != claims.Model {
		sw.Header().Set("WWW-Authenticate", `Bearer error="invalid_token"`)
		writeError(sw, http.StatusUnauthorized, "token is for another model")
		return
	}
	base, rt, task, ok := p.cfg.Lookup(claims.Model)
	if !ok {
		writeError(sw, http.StatusNotFound, "model not loaded on this node")
		return
	}
	if pathTask[r.URL.Path] != task ||
		r.URL.Path == PathTranscriptions && p.cfg.LiveOnly != nil && p.cfg.LiveOnly(claims.Model) {
		writeError(sw, http.StatusNotFound, "model does not serve "+r.URL.Path)
		return
	}
	target, err := url.Parse(base)
	if err != nil {
		writeError(sw, http.StatusServiceUnavailable, "runtime unavailable")
		return
	}
	// The timings need token counts, which vLLM and mlx_lm send only when
	// asked. llama-server puts its own timings on that same chunk, so its
	// requests are left as they are.
	fw := &forward{path: r.URL.Path, model: claims.Model, stream: r.URL.Path == PathChatCompletions && head.Stream}
	fw.stripUsage = fw.stream && !head.StreamOptions.IncludeUsage && (rt == contract.VLLM || rt == contract.MLX)
	if body != nil && !upload && (claims.NoStore || p.cfg.Rewrite != nil || fw.stripUsage) {
		if body, err = p.rewrite(claims, body, fw.stripUsage); err != nil {
			writeError(sw, http.StatusBadRequest, "body must be a JSON object with a model")
			return
		}
	}
	if !p.admit(claims.Model) {
		writeError(sw, http.StatusServiceUnavailable, "node is draining")
		return
	}
	// A deferred release still runs when ReverseProxy aborts a broken stream
	// by panicking with http.ErrAbortHandler. A realtime session counts until
	// either side closes it.
	defer p.release(claims.Model)

	fw.at = time.Now()
	ctx := context.WithValue(r.Context(), targetKey{}, target)
	r = r.WithContext(context.WithValue(ctx, forwardKey{}, fw))
	if body != nil {
		r.Body = io.NopCloser(bytes.NewReader(body))
		r.ContentLength = int64(len(body))
		r.Header.Del("Content-Length")
	}
	p.rp.ServeHTTP(sw, r)
}

// formModel returns the model field of a multipart/form-data body, or "".
// It reads the parts from memory, so nothing reaches the disk.
func formModel(contentType string, body []byte) string {
	mt, params, err := mime.ParseMediaType(contentType)
	if err != nil || mt != "multipart/form-data" {
		return ""
	}
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err != nil {
			return ""
		}
		if part.FormName() == "model" {
			b, err := io.ReadAll(io.LimitReader(part, 1024))
			if err != nil {
				return ""
			}
			return string(b)
		}
	}
}

// rewrite applies Config.Rewrite to a JSON object, for a no_store request
// sets "cache_prompt": false, and with usage sets
// stream_options.include_usage, keeping the caller's other stream options.
func (p *Proxy) rewrite(claims contract.InferenceClaims, body []byte, usage bool) ([]byte, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(body, &obj); err != nil {
		return nil, err
	}
	if usage {
		opts := map[string]json.RawMessage{}
		json.Unmarshal(obj["stream_options"], &opts) // absent or null leaves it empty
		opts["include_usage"] = json.RawMessage("true")
		obj["stream_options"], _ = json.Marshal(opts)
	}
	if p.cfg.Rewrite != nil {
		p.cfg.Rewrite(claims.Model, obj)
	}
	if claims.NoStore {
		obj["cache_prompt"] = json.RawMessage("false")
	}
	return json.Marshal(obj)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"message": msg})
}

// statusWriter records the status code. Unwrap lets ReverseProxy reach the
// underlying Flush through http.ResponseController.
type statusWriter struct {
	http.ResponseWriter
	code int
}

func (w *statusWriter) WriteHeader(code int) {
	if w.code == 0 {
		w.code = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.code == 0 {
		w.code = http.StatusOK
	}
	return w.ResponseWriter.Write(b)
}

func (w *statusWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *statusWriter) status() int {
	if w.code == 0 {
		return http.StatusOK
	}
	return w.code
}
