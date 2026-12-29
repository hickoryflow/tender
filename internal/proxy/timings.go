package proxy

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"math"
	"time"
)

// Timings is the payload of the ": tender-timings" SSE comment the proxy adds
// to every streamed chat completion, just before "data: [DONE]" (contract
// 1.13.0). TTFT is always measured here, from forwarding the request to the
// first content, reasoning or tool-call delta. Source is "runtime" when
// llama-server's own timings gave the other figures, "proxy" otherwise; then
// prompt_ms is the TTFT, completion_ms runs from the first delta to the last,
// and token counts come from the runtime's usage chunk, when it sent one.
type Timings struct {
	PromptTokens     *int    `json:"prompt_tokens,omitempty"`
	PromptMS         float64 `json:"prompt_ms"`
	CompletionTokens *int    `json:"completion_tokens,omitempty"`
	CompletionMS     float64 `json:"completion_ms"`
	TTFTMS           float64 `json:"ttft_ms"`
	Source           string  `json:"source"`
}

const timingsPrefix = ": tender-timings "

// timingsReader passes an SSE body through line by line, so every event still
// reaches the caller as soon as the runtime sends it, and writes the timings
// comment as its own event before "data: [DONE]", or at the end of a stream
// without one. With stripUsage it drops the usage-only chunk that the proxy
// asked for on the caller's behalf. It reads only the fields it needs and
// keeps no content.
type timingsReader struct {
	body       io.ReadCloser
	src        *bufio.Reader
	now        func() time.Time
	start      time.Time
	stripUsage bool

	out       []byte
	ended     bool // the source is exhausted
	written   bool // the timings comment is out
	skipBlank bool // drop the blank line after a dropped event

	first, last time.Time
	usage       *chunkUsage
	runtime     *llamaTimings

	generated func(int) // Config.Generated for this model, or nil
	deltas    int       // delta chunks counted so far
}

type chunkUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

// llamaTimings is the part of llama-server's per-request timings Tender uses.
type llamaTimings struct {
	PromptN     int     `json:"prompt_n"`
	PromptMS    float64 `json:"prompt_ms"`
	PredictedN  int     `json:"predicted_n"`
	PredictedMS float64 `json:"predicted_ms"`
}

func newTimingsReader(body io.ReadCloser, start time.Time, now func() time.Time, stripUsage bool) *timingsReader {
	return &timingsReader{body: body, src: bufio.NewReader(body), now: now, start: start, stripUsage: stripUsage}
}

func (r *timingsReader) Close() error { return r.body.Close() }

func (r *timingsReader) Read(p []byte) (int, error) {
	for len(r.out) == 0 {
		if r.ended {
			return 0, io.EOF
		}
		line, err := r.src.ReadBytes('\n')
		r.out = r.line(line)
		if err != nil {
			r.ended = true
			if err == io.EOF && !r.written {
				r.out = append(r.out, r.comment()...)
			} else if err != io.EOF {
				n := copy(p, r.out)
				r.out = r.out[n:]
				return n, err
			}
		}
	}
	n := copy(p, r.out)
	r.out = r.out[n:]
	return n, nil
}

// line returns what to pass on for one line of the stream.
func (r *timingsReader) line(line []byte) []byte {
	t := bytes.TrimRight(line, "\r\n")
	if r.skipBlank {
		r.skipBlank = false
		if len(t) == 0 {
			return nil
		}
	}
	data, ok := bytes.CutPrefix(t, []byte("data:"))
	if !ok {
		return line
	}
	data = bytes.TrimSpace(data)
	if string(data) == "[DONE]" {
		if r.written {
			return line
		}
		return append(r.comment(), line...)
	}
	var chunk struct {
		Choices []struct {
			Delta struct {
				Content          string          `json:"content"`
				Reasoning        string          `json:"reasoning"`
				ReasoningContent string          `json:"reasoning_content"`
				ToolCalls        json.RawMessage `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
		Usage   *chunkUsage   `json:"usage"`
		Timings *llamaTimings `json:"timings"`
	}
	if json.Unmarshal(data, &chunk) != nil {
		return line
	}
	n := 0
	for _, c := range chunk.Choices {
		d := c.Delta
		if d.Content != "" || d.Reasoning != "" || d.ReasoningContent != "" || (len(d.ToolCalls) > 0 && string(d.ToolCalls) != "null") {
			n++
		}
	}
	if n > 0 {
		now := r.now()
		if r.first.IsZero() {
			r.first = now
		}
		r.last = now
		r.deltas += n
		if r.generated != nil {
			r.generated(n)
		}
	}
	if chunk.Timings != nil {
		r.runtime = chunk.Timings
	}
	if chunk.Usage != nil {
		r.usage = chunk.Usage
		if r.stripUsage && len(chunk.Choices) == 0 {
			r.skipBlank = true
			return nil
		}
	}
	return line
}

// comment is the timings event, written once.
func (r *timingsReader) comment() []byte {
	r.written = true
	end := r.now()
	ms := func(d time.Duration) float64 { return math.Round(float64(d)/1e5) / 10 }
	t := Timings{Source: "proxy"}
	if r.first.IsZero() {
		t.TTFTMS = ms(end.Sub(r.start))
	} else {
		t.TTFTMS = ms(r.first.Sub(r.start))
		t.CompletionMS = ms(r.last.Sub(r.first))
	}
	t.PromptMS = t.TTFTMS
	if r.usage != nil {
		t.PromptTokens, t.CompletionTokens = &r.usage.PromptTokens, &r.usage.CompletionTokens
	}
	if rt := r.runtime; rt != nil {
		t.Source = "runtime"
		t.PromptMS = math.Round(rt.PromptMS*10) / 10
		t.CompletionMS = math.Round(rt.PredictedMS*10) / 10
		t.PromptTokens, t.CompletionTokens = &rt.PromptN, &rt.PredictedN
	}
	// Each delta chunk counted as a token as it passed; the runtime's count
	// may only add to that, since generated_tokens_total never goes down.
	if t.CompletionTokens != nil && *t.CompletionTokens > r.deltas && r.generated != nil {
		r.generated(*t.CompletionTokens - r.deltas)
	}
	b, _ := json.Marshal(t)
	return append(append([]byte(timingsPrefix), b...), "\n\n"...)
}

// maxUsageBody caps how much of a whole chat reply usageReader keeps to read
// its usage from. A longer reply still passes through, uncounted.
const maxUsageBody = 16 << 20

// usageReader passes a whole (non-streamed) chat reply through and, at its
// end, adds the reply's usage.completion_tokens to generated. It holds the
// reply only until then.
type usageReader struct {
	body      io.ReadCloser
	buf       []byte
	over      bool
	generated func(int)
}

func (r *usageReader) Read(p []byte) (int, error) {
	n, err := r.body.Read(p)
	if !r.over {
		if len(r.buf)+n > maxUsageBody {
			r.over, r.buf = true, nil
		} else {
			r.buf = append(r.buf, p[:n]...)
		}
	}
	if err == io.EOF && !r.over && r.buf != nil {
		var reply struct {
			Usage *chunkUsage `json:"usage"`
		}
		if json.Unmarshal(r.buf, &reply) == nil && reply.Usage != nil && reply.Usage.CompletionTokens > 0 {
			r.generated(reply.Usage.CompletionTokens)
		}
		r.buf = nil
		r.over = true // count once
	}
	return n, err
}

func (r *usageReader) Close() error { return r.body.Close() }
