package mockroundhouse

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"gopkg.in/yaml.v3"
)

// Contract validates JSON bodies against the schemas in api/openapi.yaml.
// OpenAPI 3.1 schemas are JSON Schema 2020-12, so a plain JSON Schema
// validator checks them, with format assertions (date-time, uri) on.
type Contract struct {
	mu       sync.Mutex // the compiler and cache are not safe for concurrent use
	compiler *jsonschema.Compiler
	schemas  map[string]*jsonschema.Schema
}

const contractURL = "file:///openapi.json"

// LoadContract reads an OpenAPI file, such as api/openapi.yaml.
func LoadContract(path string) (*Contract, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc any
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	asJSON, err := json.Marshal(doc)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(asJSON))
	if err != nil {
		return nil, err
	}
	c := jsonschema.NewCompiler()
	c.DefaultDraft(jsonschema.Draft2020)
	c.AssertFormat()
	if err := c.AddResource(contractURL, inst); err != nil {
		return nil, err
	}
	return &Contract{compiler: c, schemas: map[string]*jsonschema.Schema{}}, nil
}

// Schema names the schemas the mock checks: a components/schemas name, or
// EventBatch for the inline events request body.
const (
	SchemaEnrollRequest  = "EnrollRequest"
	SchemaEnrollResponse = "EnrollResponse"
	SchemaHeartbeat      = "Heartbeat"
	SchemaHeartbeatReply = "HeartbeatReply"
	SchemaPlacement      = "Placement"
	SchemaEvent          = "Event"
	SchemaEventBatch     = "EventBatch"
)

func pointer(name string) string {
	if name == SchemaEventBatch {
		// The request body schema of POST /api/nodes/{id}/events.
		return "/paths/" + escape("/api/nodes/{id}/events") + "/post/requestBody/content/" + escape("application/json") + "/schema"
	}
	return "/components/schemas/" + name
}

func escape(token string) string {
	token = strings.ReplaceAll(token, "~", "~0")
	token = strings.ReplaceAll(token, "/", "~1")
	token = strings.ReplaceAll(token, "{", "%7B")
	return strings.ReplaceAll(token, "}", "%7D")
}

// Validate checks data, a JSON document, against the named schema.
func (c *Contract) Validate(name string, data []byte) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	sch, ok := c.schemas[name]
	if !ok {
		var err error
		sch, err = c.compiler.Compile(contractURL + "#" + pointer(name))
		if err != nil {
			return fmt.Errorf("compiling schema %s: %w", name, err)
		}
		c.schemas[name] = sch
	}
	inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("%s: not JSON: %w", name, err)
	}
	if err := sch.Validate(inst); err != nil {
		return fmt.Errorf("%s does not match api/openapi.yaml: %w", name, err)
	}
	return nil
}
