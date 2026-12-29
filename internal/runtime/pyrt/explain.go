package pyrt

import (
	"regexp"
	"strings"
)

// fatal are messages of failures a restart can't fix: a model the runtime
// doesn't support, or a CUDA build the driver can't run. Each is fixed text
// from the runtime or CUDA, never request content.
var fatal = []string{
	"the provided PTX was compiled with an unsupported toolchain",
	"no kernel image is available for execution on the device",
	"CUDA driver version is insufficient for CUDA runtime version",
	"does not recognize this architecture", // Transformers, on an unknown model_type
	"are not supported for now",            // vLLM, on an unknown architecture
	// vLLM, when the weights leave no room for the KV cache: only a placement
	// with more memory fixes it.
	"No available memory for the cache blocks",
}

var (
	// vLLM's "(Worker_TP0 pid=7121) ERROR 12-29 05:13:14 [file.py:12] ".
	logPrefix = regexp.MustCompile(`^(?:\([^)]*\)\s+)?(?:(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? \[[^\]]*\]\s*)?`)
	// The last line of a Python traceback: "torch.AcceleratorError: ...".
	exception = regexp.MustCompile(`^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):`)
)

// Explain is supervise.Options.Explain for the Python runtimes. A fatal
// message's line is returned whole, at most 300 characters. Otherwise it
// returns only the class of the last exception the run raised, such as
// "last error: torch.OutOfMemoryError", since an exception message raised
// while serving could quote a request.
func Explain(out string) (why string, isFatal bool) {
	lines := strings.Split(out, "\n")
	for _, line := range lines {
		line = strings.TrimSpace(logPrefix.ReplaceAllString(strings.TrimSpace(line), ""))
		for _, f := range fatal {
			if strings.Contains(line, f) {
				if r := []rune(line); len(r) > 300 {
					line = string(r[:300]) + "…"
				}
				return line, true
			}
		}
	}
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(logPrefix.ReplaceAllString(strings.TrimSpace(lines[i]), ""))
		if m := exception.FindStringSubmatch(line); m != nil {
			return "last error: " + m[1], false
		}
	}
	return "", false
}
