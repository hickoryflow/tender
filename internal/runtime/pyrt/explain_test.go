package pyrt

import (
	"strings"
	"testing"
)

// The lines are vLLM's own output, as Tender's log for each failure holds it.
func TestExplain(t *testing.T) {
	ptx := `(Worker_TP0 pid=7121) INFO 12-29 05:11:54 [model_runner.py:472] Model loading took 18.2 GiB memory
(Worker_TP0 pid=7121) ERROR 12-29 05:13:14 [multiproc_executor.py:1282]   File "/venv/lib/python3.12/site-packages/vllm/model_executor/utils.py", line 88, in replace_parameter
(Worker_TP0 pid=7121) ERROR 12-29 05:13:14 [multiproc_executor.py:1282] torch.AcceleratorError: CUDA error: the provided PTX was compiled with an unsupported toolchain.
(EngineCore pid=7086) ERROR 12-29 05:13:19 [core.py:1811] RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {'EngineCore': 1}
`
	modelType := `(APIServer pid=6898) ERROR 12-29 04:40:01 [utils.py:12] pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig
(APIServer pid=6898) ERROR 12-29 04:40:01 [utils.py:12]   Value error, The checkpoint you are trying to load has model type ` + "`qwen4_moe`" + ` but Transformers does not recognize this architecture. This could be because of an issue with the checkpoint, or because your version of Transformers is out of date.` + strings.Repeat(" more", 80) + `
`
	// A crash while serving: its message may quote a request.
	serving := `(EngineCore pid=7086) ERROR 12-29 06:00:00 [core.py:900] Traceback (most recent call last):
(EngineCore pid=7086) ERROR 12-29 06:00:00 [core.py:900] ValueError: bad token in ZEBRAPROMPT tell me a secret
INFO:     Shutting down
`
	for _, c := range []struct {
		name, out, want string
		fatal           bool
	}{
		{"PTX", ptx, "torch.AcceleratorError: CUDA error: the provided PTX was compiled with an unsupported toolchain.", true},
		{"model type", modelType, "Value error, The checkpoint you are trying to load has model type `qwen4_moe` but Transformers does not recognize this architecture.", true},
		{"serving", serving, "last error: ValueError", false},
		{"quiet", "INFO: started\n", "", false},
		{"no KV cache", "(EngineCore pid=9) ERROR 12-29 05:40:00 [core.py:1811] ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine.\n", "ValueError: No available memory for the cache blocks.", true},
	} {
		why, fatal := Explain(c.out)
		if fatal != c.fatal || !strings.HasPrefix(why, c.want) || len([]rune(why)) > 301 {
			t.Errorf("%s: Explain = %q, %v; want %q…, %v, at most 300 characters", c.name, why, fatal, c.want, c.fatal)
		}
		if strings.Contains(why, "ZEBRAPROMPT") {
			t.Errorf("%s: Explain leaked request content: %q", c.name, why)
		}
	}
}
