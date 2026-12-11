package test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agy-bridge/internal/config"
	"agy-bridge/internal/server"
	"agy-bridge/internal/translate"
)

func TestNormalizeSchemaProtoEnumsAndNestedTypes(t *testing.T) {
	// Mirrors the exact Cloud Code / Gemini Schema shape that fails upstream
	// JSON Schema validation with: "3 is not valid under any of the schemas
	// listed in the 'anyOf' keyword ... 1 ... 6".
	raw := json.RawMessage(`{
		"type": 6,
		"properties": {
			"Path": {"type": 1},
			"StartLine": {"type": 3},
			"EndLine": {"type": 3},
			"ByteOffset": {"type": 3},
			"Ratio": {"type": 2},
			"Recursive": {"type": 4},
			"Tags": {
				"type": 5,
				"minItems": "1",
				"maxItems": "10",
				"items": {"type": 1}
			},
			"type": {"type": 1, "enum": [1, 3, 6]},
			"AnyVal": {"type": 0},
			"Extra": {"additionalProperties": {"type": 6}},
			"Choice": {"anyOf": [{"type": "STRING"}, {"type": "INTEGER"}]}
		},
		"required": ["Path"]
	}`)

	req := translate.Request{
		Contents: []translate.Content{{Role: "user", Parts: []translate.Part{{Text: "read"}}}},
		Tools: []translate.Tool{{FunctionDeclarations: []translate.FunctionDecl{{
			Name:        "read_file",
			Description: "Read a file",
			Parameters:  raw,
		}}}},
	}

	out, err := translate.BuildRequest(req, "meta-llama/llama-4", false, 1024)
	if err != nil {
		t.Fatalf("BuildRequest: %v", err)
	}

	var body struct {
		Tools []struct {
			Function struct {
				Parameters map[string]any `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(body.Tools) != 1 {
		t.Fatalf("tools count = %d, want 1", len(body.Tools))
	}

	params := body.Tools[0].Function.Parameters
	if params["type"] != "object" {
		t.Fatalf("root type = %#v, want %q", params["type"], "object")
	}

	props := params["properties"].(map[string]any)
	wantTypes := map[string]string{
		"Path":       "string",
		"StartLine":  "integer",
		"EndLine":    "integer",
		"ByteOffset": "integer",
		"Ratio":      "number",
		"Recursive":  "boolean",
		"Tags":       "array",
		"type":       "string",
	}
	for k, want := range wantTypes {
		prop := props[k].(map[string]any)
		if prop["type"] != want {
			t.Errorf("property %q type = %#v, want %q", k, prop["type"], want)
		}
	}

	// Literal numbers inside enum must stay untouched.
	typeEnum := props["type"].(map[string]any)["enum"].([]any)
	if len(typeEnum) != 3 || typeEnum[0].(float64) != 1 || typeEnum[2].(float64) != 6 {
		t.Errorf("enum values were altered: %#v", typeEnum)
	}

	// TYPE_UNSPECIFIED (0) must be removed rather than emitted as 0.
	anyVal := props["AnyVal"].(map[string]any)
	if _, exists := anyVal["type"]; exists {
		t.Errorf("TYPE_UNSPECIFIED should be omitted, got %#v", anyVal["type"])
	}

	tags := props["Tags"].(map[string]any)
	if tags["minItems"] != float64(1) || tags["maxItems"] != float64(10) {
		t.Errorf("minItems/maxItems not converted to numbers: %#v / %#v", tags["minItems"], tags["maxItems"])
	}
	if items := tags["items"].(map[string]any); items["type"] != "string" {
		t.Errorf("items.type = %#v, want string", items["type"])
	}

	extra := props["Extra"].(map[string]any)["additionalProperties"].(map[string]any)
	if extra["type"] != "object" {
		t.Errorf("additionalProperties.type = %#v, want object", extra["type"])
	}

	anyOf := props["Choice"].(map[string]any)["anyOf"].([]any)
	if anyOf[0].(map[string]any)["type"] != "string" || anyOf[1].(map[string]any)["type"] != "integer" {
		t.Errorf("uppercase anyOf types were not lowercased: %#v", anyOf)
	}
}

func TestBuildRequestNullParametersJSONSchemaFallsBackToParameters(t *testing.T) {
	req := translate.Request{
		Contents: []translate.Content{{Role: "user", Parts: []translate.Part{{Text: "hi"}}}},
		Tools: []translate.Tool{{FunctionDeclarations: []translate.FunctionDecl{{
			Name:                 "ping",
			ParametersJSONSchema: json.RawMessage(`null`),
			Parameters:           json.RawMessage(`{"type":6,"properties":{"count":{"type":3}}}`),
		}}}},
	}

	out, err := translate.BuildRequest(req, "m", false, 512)
	if err != nil {
		t.Fatalf("BuildRequest: %v", err)
	}
	if strings.Contains(string(out), `"parameters":null`) {
		t.Fatalf("null parametersJsonSchema shadowed parameters: %s", out)
	}
	if !strings.Contains(string(out), `"type":"object"`) || !strings.Contains(string(out), `"type":"integer"`) {
		t.Fatalf("fallback parameters not normalized: %s", out)
	}
}

func TestCloudGenerateNormalizesProtoToolSchemaEndToEnd(t *testing.T) {
	var sentBody []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sentBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		CloudServerKey:  "test-key",
		DefaultModel:    "meta-llama/llama-4",
		MaxRequestBytes: 1 << 20,
	})

	cloudReq := `{
		"model": "gemini-3.1-pro-preview",
		"requestId": "req-1",
		"request": {
			"contents": [{"role": "user", "parts": [{"text": "hello"}]}],
			"tools": [{
				"functionDeclarations": [{
					"name": "read_file",
					"description": "Read a file",
					"parameters": {
						"type": 6,
						"properties": {
							"Path": {"type": 1},
							"StartLine": {"type": 3},
							"EndLine": {"type": 3},
							"ByteOffset": {"type": 3}
						},
						"required": ["Path"]
					}
				}]
			}]
		}
	}`

	req := httptest.NewRequest(http.MethodPost, "/v1internal:generateContent", strings.NewReader(cloudReq))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", rec.Code, rec.Body.String())
	}

	var upstreamReq struct {
		Tools []struct {
			Function struct {
				Parameters struct {
					Type       string                    `json:"type"`
					Properties map[string]map[string]any `json:"properties"`
				} `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(sentBody, &upstreamReq); err != nil {
		t.Fatalf("upstream payload invalid JSON: %v (%s)", err, sentBody)
	}
	params := upstreamReq.Tools[0].Function.Parameters
	if params.Type != "object" {
		t.Fatalf("upstream root type = %q, want object", params.Type)
	}
	if params.Properties["Path"]["type"] != "string" || params.Properties["StartLine"]["type"] != "integer" {
		t.Fatalf("upstream property types not normalized: %+v", params.Properties)
	}
}
