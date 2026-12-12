package test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agy-bridge/internal/catalog"
	"agy-bridge/internal/config"
	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
	"agy-bridge/internal/server"
)

func TestZeroArgAndArraySchemasNormalizedForOpenAI(t *testing.T) {
	req := gemini.Request{
		Contents: []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: "compact"}}}},
		Tools: []gemini.Tool{{FunctionDeclarations: []gemini.FunctionDecl{
			{Name: "compact_context", Parameters: json.RawMessage(`{"type": 6}`)},
			{Name: "empty_params_tool", Parameters: json.RawMessage(`{}`)},
			{
				Name:       "list_items_tool",
				Parameters: json.RawMessage(`{"type": 6, "properties": {"tags": {"type": 5}, "kind": {"type": 1, "format": "enum", "enum": ["a", "b"]}}}`),
			},
		}}},
	}

	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 100000)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}

	var body struct {
		MaxTokens *int `json:"max_tokens"`
		Tools     []struct {
			Function struct {
				Name       string         `json:"name"`
				Parameters map[string]any `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if body.MaxTokens != nil {
		t.Fatalf("max_tokens should be omitted when requested=0, got %d", *body.MaxTokens)
	}
	for _, tl := range body.Tools {
		p := tl.Function.Parameters
		if p["type"] != "object" {
			t.Fatalf("%s root type = %v, want object", tl.Function.Name, p["type"])
		}
		if _, ok := p["properties"].(map[string]any); !ok {
			t.Fatalf("%s missing properties map: %+v", tl.Function.Name, p)
		}
	}
	props := body.Tools[2].Function.Parameters["properties"].(map[string]any)
	tags := props["tags"].(map[string]any)
	if _, ok := tags["items"].(map[string]any); !ok {
		t.Fatalf("array schema missing items: %+v", tags)
	}
	kind := props["kind"].(map[string]any)
	if _, hasFmt := kind["format"]; hasFmt {
		t.Fatalf("format=enum should be stripped, got %+v", kind)
	}
}

func TestResponsesToolsAndSchemaSetStrictFalse(t *testing.T) {
	req := gemini.Request{
		Contents: []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: "hi"}}}},
		Tools: []gemini.Tool{{FunctionDeclarations: []gemini.FunctionDecl{
			{Name: "compact_context", Parameters: json.RawMessage(`{"type":6}`)},
		}}},
		GenerationConfig: &gemini.GenerationConfig{
			ResponseMimeType: "application/json; charset=utf-8",
			ResponseSchema:   json.RawMessage(`{"type":6,"properties":{"summary":{"type":1}}}`),
		},
	}

	out, err := openai.BuildResponsesRequest(req, "gpt-5", false, 0)
	if err != nil {
		t.Fatalf("BuildResponsesRequest: %v", err)
	}
	var body struct {
		Tools []map[string]any `json:"tools"`
		Text  struct {
			Format map[string]any `json:"format"`
		} `json:"text"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if body.Tools[0]["strict"] != false {
		t.Fatalf("responses tool strict = %v, want false", body.Tools[0]["strict"])
	}
	if body.Text.Format["strict"] != false {
		t.Fatalf("responses json_schema strict = %v, want false", body.Text.Format["strict"])
	}
}

func TestToolPairingSanitizesCancelledAndOrphanedResponses(t *testing.T) {
	req := gemini.Request{
		Contents: []gemini.Content{
			{Role: "model", Parts: []gemini.Part{{FunctionResp: &gemini.FunctionResp{Name: "old_tool", Response: json.RawMessage(`{"ok":true}`)}}}},
			{Role: "user", Parts: []gemini.Part{{Text: "start"}}},
			{Role: "model", Parts: []gemini.Part{
				{FunctionCall: &gemini.FunctionCall{ID: "call_a", Name: "read_file", Args: json.RawMessage(`{"Path":"a"}`)}},
				{FunctionCall: &gemini.FunctionCall{ID: "call_b", Name: "compact_context", Args: json.RawMessage(`{}`)}},
			}},
			{Role: "model", Parts: []gemini.Part{
				{FunctionResp: &gemini.FunctionResp{
					ID:       "call_a",
					Name:     "read_file",
					Response: json.RawMessage(`{"text":"hello"}`),
					Parts:    []gemini.Part{{InlineData: &gemini.Blob{MimeType: "image/png", Data: "AAAA"}}},
				}},
			}},
			{Role: "user", Parts: []gemini.Part{{Text: "continue"}}},
		},
	}

	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}
	var body struct {
		Messages []openai.ChatMessage `json:"messages"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	open := map[string]bool{}
	for i, m := range body.Messages {
		switch m.Role {
		case "assistant":
			if len(open) != 0 {
				t.Fatalf("msg %d assistant arrived with unanswered tool_calls: %+v", i, open)
			}
			for _, tc := range m.ToolCalls {
				open[tc.ID] = true
			}
		case "tool":
			if !open[m.ToolCallID] {
				t.Fatalf("msg %d orphaned or duplicate tool_call_id %q", i, m.ToolCallID)
			}
			delete(open, m.ToolCallID)
		default:
			if len(open) != 0 {
				t.Fatalf("msg %d (%s) arrived with unanswered tool_calls: %+v", i, m.Role, open)
			}
		}
	}
	if len(open) != 0 {
		t.Fatalf("unanswered tool_calls at end of messages: %+v", open)
	}

	rout, err := openai.BuildResponsesRequest(req, "gpt-5", false, 0)
	if err != nil {
		t.Fatalf("BuildResponsesRequest: %v", err)
	}
	var rbody struct {
		Input []map[string]any `json:"input"`
	}
	if err := json.Unmarshal(rout, &rbody); err != nil {
		t.Fatalf("unmarshal responses: %v", err)
	}
	seenCall, seenOut := map[string]bool{}, map[string]bool{}
	for _, it := range rbody.Input {
		switch it["type"] {
		case "function_call":
			seenCall[it["call_id"].(string)] = true
		case "function_call_output":
			cid := it["call_id"].(string)
			if !seenCall[cid] {
				t.Fatalf("responses function_call_output %q has no preceding function_call", cid)
			}
			seenOut[cid] = true
		}
	}
	for cid := range seenCall {
		if !seenOut[cid] {
			t.Fatalf("responses function_call %q has no function_call_output", cid)
		}
	}
}

func TestImageOnlyToolResponseAlwaysEmitsContentAndLongCallIDAliased(t *testing.T) {
	oversizedID := "toolu_01234567890123456789012345678901234567890123456789"
	req := gemini.Request{
		Contents: []gemini.Content{
			{Role: "user", Parts: []gemini.Part{{Text: "screenshot"}}},
			{Role: "model", Parts: []gemini.Part{
				{FunctionCall: &gemini.FunctionCall{ID: oversizedID, Name: "capture_screen", Args: json.RawMessage(`{}`)}},
			}},
			{Role: "model", Parts: []gemini.Part{
				{FunctionResp: &gemini.FunctionResp{
					ID:    oversizedID,
					Name:  "capture_screen",
					Parts: []gemini.Part{{InlineData: &gemini.Blob{MimeType: "image/png", Data: "AAAA"}}},
				}},
			}},
		},
	}

	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}
	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	var callID, toolCallID string
	for _, m := range body.Messages {
		if m["role"] == "assistant" {
			tcs := m["tool_calls"].([]any)
			callID = tcs[0].(map[string]any)["id"].(string)
		}
		if m["role"] == "tool" {
			toolCallID = m["tool_call_id"].(string)
			content, ok := m["content"].(string)
			if !ok || content == "" {
				t.Fatalf("role=tool message must always include non-empty string content, got: %#v", m)
			}
		}
	}
	if callID == "" || len(callID) > 40 {
		t.Fatalf("oversized call ID not shortened <= 40: %q (len=%d)", callID, len(callID))
	}
	if toolCallID != callID {
		t.Fatalf("aliased tool_call_id mismatch: %q vs %q", callID, toolCallID)
	}
}

func TestToolChoiceIgnoresMissingAllowedNameAndEmptyMessagesNotNull(t *testing.T) {
	req := gemini.Request{
		Contents: []gemini.Content{{Role: "model", Parts: []gemini.Part{{Text: "hidden", Thought: true}}}},
		Tools:    []gemini.Tool{{FunctionDeclarations: []gemini.FunctionDecl{{Name: "read_file"}}}},
		ToolConfig: &gemini.ToolConfig{
			FunctionCallingConfig: &gemini.FunctionCallingConfig{
				Mode:                 "ANY",
				AllowedFunctionNames: []string{"nonexistent"},
			},
		},
	}
	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}
	if strings.Contains(string(out), `"messages":null`) || strings.Contains(string(out), `"messages":[]`) {
		t.Fatalf("messages must not be null or empty: %s", out)
	}
	if strings.Contains(string(out), `"nonexistent"`) || strings.Contains(string(out), `"read_file"}}}`) {
		t.Fatalf("must not force unmatched tool in tool_choice: %s", out)
	}
}

func TestEffortAndOrEmptyJSONAndUsageWithoutTotal(t *testing.T) {
	if got := gemini.EffortFromModel("gemini-3.8-flash-medium-1p"); got != "medium" {
		t.Fatalf("EffortFromModel(-medium-1p) = %q, want medium", got)
	}
	if got := gemini.EffortFromModel("gemini-3.1-pro-preview-max"); got != "xhigh" {
		t.Fatalf("EffortFromModel(-max) = %q, want xhigh", got)
	}
	if got := gemini.ResolveEffort("gpt-4o", &gemini.GenerationConfig{
		ThinkingConfig: &gemini.ThinkingConfig{ThinkingBudget: 4096},
	}); got != "medium" {
		t.Fatalf("ResolveEffort(budget=4096) = %q, want medium", got)
	}
	if got := gemini.ResolveEffort("gpt-5", &gemini.GenerationConfig{
		ThinkingConfig: &gemini.ThinkingConfig{ThinkingLevel: "MAX"},
	}); got != "xhigh" {
		t.Fatalf("ResolveEffort(MAX) = %q, want xhigh", got)
	}
	if got := gemini.OrEmptyJSON("null"); got != "{}" {
		t.Fatalf("OrEmptyJSON(null) = %q, want {}", got)
	}
	if got := gemini.OrEmptyJSON("123"); !strings.Contains(got, `"raw"`) {
		t.Fatalf("OrEmptyJSON(123) should wrap non-object JSON, got %q", got)
	}

	src := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"a\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"compact_context","arguments":"{\"s\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"compact_context","arguments":"\"ok\"}"}}]}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"completion_tokens_details":{"reasoning_tokens":7}}}`,
		`data: [DONE]`,
	}, "\n")

	acc := openai.NewAccum()
	if err := openai.PumpChatStream(strings.NewReader(src), acc, func([]gemini.Part, string, *gemini.Usage) {}); err != nil {
		t.Fatalf("PumpChatStream: %v", err)
	}
	parts := acc.ToolParts()
	if len(parts) != 2 {
		t.Fatalf("want 2 tool calls, got %d", len(parts))
	}
	if parts[1].FunctionCall.ID != "c2" || parts[1].FunctionCall.Name != "compact_context" {
		t.Fatalf("second tool call corrupted: %+v", parts[1].FunctionCall)
	}
	if got := string(parts[1].FunctionCall.Args); got != `{"s":"ok"}` {
		t.Fatalf("second tool call args = %s, want {\"s\":\"ok\"}", got)
	}
	if acc.Usage == nil || acc.Usage.TotalTokenCount != 120 || acc.Usage.ThoughtsTokenCount != 7 {
		t.Fatalf("usage = %+v", acc.Usage)
	}

	// OpenRouter reasoning_details format in delta & non-stream
	rdSrc := "data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"text\":\"step1\"}]}}]}\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"ans\"},\"finish_reason\":\"stop\"}]}\n" +
		"data: [DONE]\n"
	acc2 := openai.NewAccum()
	if err := openai.PumpChatStream(strings.NewReader(rdSrc), acc2, func([]gemini.Part, string, *gemini.Usage) {}); err != nil {
		t.Fatalf("PumpChatStream reasoning_details: %v", err)
	}
	if acc2.Thought.String() != "step1" || acc2.Text.String() != "ans" {
		t.Fatalf("reasoning_details stream = thought:%q text:%q", acc2.Thought.String(), acc2.Text.String())
	}
}

func TestColonModelRoutingAndCompatRetryAndSSEError(t *testing.T) {
	attempts := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"data":[{"id":"llama3.2:latest","owned_by":"ollama"}]}`))
			return
		}
		attempts++
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		if body["model"] != "llama3.2:latest" {
			t.Fatalf("expected upstream model llama3.2:latest, got %v", body["model"])
		}
		if _, has := body["stream_options"]; has {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"Extra inputs are not permitted: stream_options"}}`))
			return
		}
		if _, has := body["max_tokens"]; has {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."}}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n"))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:        upstream.URL,
		UpstreamKey:         "k",
		DefaultModel:        "fallback-model",
		CatalogSyncUpstream: true,
		MaxRequestBytes:     1 << 20,
	})

	recList := httptest.NewRecorder()
	s.Handler().ServeHTTP(recList, httptest.NewRequest(http.MethodGet, "/v1beta/models", nil))
	if recList.Code != http.StatusOK {
		t.Fatalf("list status = %d", recList.Code)
	}

	recGet := httptest.NewRecorder()
	s.Handler().ServeHTTP(recGet, httptest.NewRequest(http.MethodGet, "/v1beta/models/llama3.2:latest", nil))
	if recGet.Code != http.StatusOK || !strings.Contains(recGet.Body.String(), `"models/llama3.2:latest"`) {
		t.Fatalf("get colon model failed: code=%d body=%s", recGet.Code, recGet.Body.String())
	}

	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/llama3.2:latest:streamGenerateContent?alt=sse",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000}}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("stream status = %d (%s)", rec.Code, rec.Body.String())
	}
	if attempts != 3 {
		t.Fatalf("expected 3 attempts, got %d", attempts)
	}
	if !strings.Contains(rec.Body.String(), `"text":"ok"`) || strings.Contains(rec.Body.String(), `"parts":null`) {
		t.Fatalf("unexpected SSE output: %s", rec.Body.String())
	}
}

func TestStreamErrorEmitsSSEErrorFrameAndCountTokensUnwraps(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("data: {\"error\":{\"message\":\"context_length_exceeded\",\"type\":\"invalid_request_error\"}}\n\n"))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		DefaultModel:    "gpt-4o",
		MaxRequestBytes: 1 << 20,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/gpt-4o:streamGenerateContent?alt=sse",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	body := rec.Body.String()
	if !strings.Contains(body, "context_length_exceeded") || strings.Contains(body, `"finishReason":"STOP"`) {
		t.Fatalf("expected SSE error frame instead of STOP: %s", body)
	}

	n := gemini.EstimateTokens([]byte(`{"generateContentRequest":{"contents":[{"role":"user","parts":[{"text":"abcd"},{"text":"` + strings.Repeat("x", 400) + `","thought":true}]}]}}`))
	if n > 20 {
		t.Fatalf("EstimateTokens = %d, expected thought text ignored", n)
	}
}

func TestLongToolCallIDCapAndDeduplicationAndEmptyPJSFallback(t *testing.T) {
	longName := "mcp_github_enterprise_create_pull_request_review_comment_v2"
	req := gemini.Request{
		Contents: []gemini.Content{
			{Role: "user", Parts: []gemini.Part{{Text: "run"}}},
			{Role: "model", Parts: []gemini.Part{{FunctionCall: &gemini.FunctionCall{Name: longName, Args: json.RawMessage(`{}`)}}}},
			{Role: "model", Parts: []gemini.Part{{FunctionResp: &gemini.FunctionResp{Name: longName, Response: json.RawMessage(`{"ok":true}`)}}}},
		},
		Tools: []gemini.Tool{{FunctionDeclarations: []gemini.FunctionDecl{
			{
				Name:                 longName,
				ParametersJSONSchema: json.RawMessage(`{}`),
				Parameters:           json.RawMessage(`{"type":6,"properties":{"body":{"type":1}}}`),
			},
			{
				Name:       longName,
				Parameters: json.RawMessage(`{"type":6}`),
			},
		}}},
	}

	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}
	var body struct {
		Messages []openai.ChatMessage `json:"messages"`
		Tools    []openai.ChatTool    `json:"tools"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(body.Tools) != 1 {
		t.Fatalf("expected duplicate tool deduplicated to 1, got %d", len(body.Tools))
	}
	if !strings.Contains(string(body.Tools[0].Function.Parameters), `"body"`) {
		t.Fatalf("empty parametersJsonSchema should fall back to non-empty parameters: %s", body.Tools[0].Function.Parameters)
	}
	var callID, respID string
	for _, m := range body.Messages {
		if m.Role == "assistant" && len(m.ToolCalls) == 1 {
			callID = m.ToolCalls[0].ID
		}
		if m.Role == "tool" {
			respID = m.ToolCallID
		}
	}
	if callID == "" || len(callID) > 40 {
		t.Fatalf("generated tool_call_id %q must be non-empty and <= 40 chars (len=%d)", callID, len(callID))
	}
	if respID != callID {
		t.Fatalf("tool_call_id mismatch: %q vs %q", callID, respID)
	}
}

func TestSchemaCleansNullsNullableObjectArrayAndCombinators(t *testing.T) {
	raw := json.RawMessage(`{
		"type": 6,
		"nullable": true,
		"anyOf": [null, {"type": 6, "properties": {"a": {"type": 1}}}],
		"oneOf": [null],
		"propertyOrdering": ["a"],
		"required": null,
		"properties": {
			"opt": {"type": 1, "nullable": true},
			"arr": {"type": 5, "nullable": true},
			"obj": {"type": 6, "nullable": true},
			"nilVal": null,
			"emptyEnum": {"type": 1, "enum": []},
			"nullType": {"type": 7}
		}
	}`)
	norm := gemini.NormalizeToolSchema(raw)
	var m map[string]any
	if err := json.Unmarshal(norm, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if m["type"] != "object" {
		t.Fatalf("root tool type must stay strictly object even with nullable=true, got %v", m["type"])
	}
	if _, has := m["oneOf"]; has {
		t.Fatalf("empty oneOf after nil cleanup should be deleted: %s", norm)
	}
	if anyOf := m["anyOf"].([]any); len(anyOf) != 1 {
		t.Fatalf("nil entry in anyOf should be stripped: %s", norm)
	}
	props := m["properties"].(map[string]any)
	arr := props["arr"].(map[string]any)
	if _, ok := arr["items"].(map[string]any); !ok {
		t.Fatalf("nullable array missing items: %+v", arr)
	}
	obj := props["obj"].(map[string]any)
	if _, ok := obj["properties"].(map[string]any); !ok {
		t.Fatalf("nullable object missing properties: %+v", obj)
	}
	opt := props["opt"].(map[string]any)
	optTypes := opt["type"].([]any)
	if len(optTypes) != 2 || optTypes[0] != "string" || optTypes[1] != "null" {
		t.Fatalf("nullable string type = %#v, want [string null]", optTypes)
	}
	if props["nullType"].(map[string]any)["type"] != "null" {
		t.Fatalf("type 7 should map to null: %#v", props["nullType"])
	}
}

func TestResponsesAndChatDecodeEdgeCases(t *testing.T) {
	if got := gemini.OrEmptyJSON(`"{\"Path\":\"a.go\"}"`); got != `{"Path":"a.go"}` {
		t.Fatalf("OrEmptyJSON double-encoded = %q", got)
	}

	gr, err := openai.DecodeChatNonStream(strings.NewReader(`{"choices":[{"message":{"content":[{"type":"text","text":"part1"},{"type":"text","text":"part2"}]},"finish_reason":"stop"}]}`), "m", false)
	if err != nil || gr.Candidates[0].Content.Parts[0].Text != "part1part2" {
		t.Fatalf("array content decode failed: err=%v resp=%+v", err, gr)
	}
	if _, err := openai.DecodeChatNonStream(strings.NewReader(`{"error":{"message":"rate limit"}}`), "m", false); err == nil {
		t.Fatal("expected error from 200 OK error envelope")
	}

	if _, err := openai.DecodeResponsesNonStream(strings.NewReader(`{"status":"failed","error":{"message":"bad input"}}`), "m", false); err == nil {
		t.Fatal("expected error from failed responses payload")
	}
	rgr, err := openai.DecodeResponsesNonStream(strings.NewReader(`{"status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"cannot comply"}]}]}`), "m", false)
	if err != nil || rgr.Candidates[0].Content.Parts[0].Text != "cannot comply" {
		t.Fatalf("refusal decode failed: err=%v resp=%+v", err, rgr)
	}

	rsrc := strings.Join([]string{
		`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"compact_context","call_id":"c1","arguments":""}}`,
		`data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"k\":1}"}`,
		`data: {"type":"response.refusal.delta","delta":"note"}`,
		`data: {"type":"response.completed","response":{"status":"completed"}}`,
	}, "\n")
	acc := openai.NewAccum()
	if err := openai.PumpResponsesStream(strings.NewReader(rsrc), acc, func([]gemini.Part, string, *gemini.Usage) {}); err != nil {
		t.Fatalf("PumpResponsesStream: %v", err)
	}
	tparts := acc.ToolParts()
	if len(tparts) != 1 || tparts[0].FunctionCall.Name != "compact_context" || string(tparts[0].FunctionCall.Args) != `{"k":1}` {
		t.Fatalf("responses tool call split/corrupted: %+v", tparts)
	}
	if acc.Text.String() != "note" {
		t.Fatalf("refusal delta text = %q, want note", acc.Text.String())
	}
}

func TestMultiStepRetryDowngradesXHighAndRecoversBeyondThreeAttempts(t *testing.T) {
	attempts := 0
	var seenEfforts []any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts++
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		seenEfforts = append(seenEfforts, body["reasoning_effort"])

		if body["reasoning_effort"] == "xhigh" {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"Invalid reasoning_effort: xhigh"}}`))
			return
		}
		if _, has := body["temperature"]; has {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"Unsupported parameter: temperature"}}`))
			return
		}
		if _, has := body["top_p"]; has {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"Unsupported parameter: top_p"}}`))
			return
		}
		if _, has := body["max_tokens"]; has {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"Unsupported parameter: max_tokens"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"compact_context","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		DefaultModel:    "o3",
		MaxRequestBytes: 1 << 20,
	})

	reqBody := `{
		"contents":[{"role":"user","parts":[{"text":"compact"}]}],
		"tools":[{"functionDeclarations":[{"name":"compact_context","parameters":{"type":6}}]}],
		"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["compact_context"]}},
		"generationConfig":{"temperature":0.7,"topP":0.9,"maxOutputTokens":65535}
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/gemini-3.1-pro-max:generateContent", strings.NewReader(reqBody))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", rec.Code, rec.Body.String())
	}
	if attempts != 5 {
		t.Fatalf("attempts = %d, want 5", attempts)
	}
	if len(seenEfforts) < 2 || seenEfforts[0] != "xhigh" || seenEfforts[1] != "high" {
		t.Fatalf("expected xhigh->high downgrade, got %#v", seenEfforts)
	}
}

func TestCatalogCloneUsesActiveTemplateUniqueEnumsAndGroupedEffort(t *testing.T) {
	src := `{
		"models":{
			"claude-opus-5-5-disabled":{"displayName":"Claude Opus 5.5","supportsThinking":true,"disabled":true,"tagTitle":"Paid Pro","tagDescription":"Not included","vertexModelId":"claude@default","supportsAdaptiveThinking":true,"model":"MODEL_PLACEHOLDER_M538","modelProvider":"MODEL_PROVIDER_ANTHROPIC"},
			"gemini-4-hydrogen-high":{"displayName":"Gemini 4 Hydrogen (High)","supportsThinking":true,"recommended":true,"quotaInfo":{"remainingFraction":0.1},"model":"MODEL_PLACEHOLDER_M525","modelProvider":"MODEL_PROVIDER_GOOGLE","maxTokens":1048576}
		},
		"agentModelSorts":[{"groups":[{"modelIds":["gemini-4-hydrogen-high","claude-opus-5-5-disabled"]}]}],
		"groupedModels":{"gemini-4-hydrogen":{"displayName":"Gemini 4 Hydrogen","supportedThinkingLevels":[{"thinkingSuffix":"high","thinkingDisplayName":"High"}]}}
	}`
	out := catalog.Rewrite([]byte(src), func(id string) string { return id }, "", []catalog.ExtraModel{
		{ID: "gpt-5", DisplayName: "gpt-5", ContextLength: 400000, MaxOutputTokens: 128000},
		{ID: "deepseek-v4", DisplayName: "deepseek-v4"},
	})
	var doc struct {
		Models        map[string]map[string]any `json:"models"`
		GroupedModels map[string]struct {
			DisplayName string              `json:"displayName"`
			Levels      []map[string]string `json:"supportedThinkingLevels"`
		} `json:"groupedModels"`
	}
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	high := doc.Models["gpt-5-high"]
	if high == nil {
		t.Fatalf("expected gpt-5-high variant in models: %+v", doc.Models)
	}
	if high["modelProvider"] != "MODEL_PROVIDER_GOOGLE" {
		t.Fatalf("picked disabled Claude template instead of active Gemini template: %+v", high)
	}
	for _, badKey := range []string{"disabled", "tagTitle", "tagDescription", "vertexModelId", "supportsAdaptiveThinking"} {
		if _, has := high[badKey]; has {
			t.Fatalf("cloned model kept %q: %+v", badKey, high)
		}
	}
	qi, _ := high["quotaInfo"].(map[string]any)
	if qi["remainingFraction"] != float64(1) {
		t.Fatalf("quotaInfo.remainingFraction = %v, want 1", qi["remainingFraction"])
	}
	if high["maxTokens"] != float64(400000) {
		t.Fatalf("maxTokens = %v, want 400000", high["maxTokens"])
	}

	// All injected variants must have unique model enum values (never collide with each other).
	seenEnums := map[any]string{}
	for _, id := range []string{"gpt-5-high", "gpt-5-xhigh", "gpt-5-medium", "gpt-5-low", "deepseek-v4-high", "deepseek-v4-low"} {
		m := doc.Models[id]
		if m == nil {
			t.Fatalf("missing variant %s", id)
		}
		ev := m["model"]
		if prev, dup := seenEnums[ev]; dup {
			t.Fatalf("duplicate model enum %v shared by %s and %s", ev, prev, id)
		}
		seenEnums[ev] = id
	}

	grp, ok := doc.GroupedModels["gpt-5"]
	if !ok || len(grp.Levels) != 4 || grp.DisplayName != "Gpt 5" {
		t.Fatalf("expected groupedModels entry with 4 effort levels and Capitalized Case name for gpt-5, got %+v (ok=%v)", grp, ok)
	}
	if high["displayName"] != "Gpt 5 (High)" {
		t.Fatalf("gpt-5-high displayName = %v, want Gpt 5 (High)", high["displayName"])
	}
}

func TestCloudGenerateWithEffortSuffixResolvesBaseUpstreamModel(t *testing.T) {
	var sent map[string]any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"data":[{"id":"gpt-5"}]}`))
			return
		}
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &sent)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:        upstream.URL,
		CloudServerKey:      "k",
		DefaultModel:        "fallback-model",
		CatalogSyncUpstream: true,
		MaxRequestBytes:     1 << 20,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1internal:generateContent",
		strings.NewReader(`{"model":"gpt-5-high","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", rec.Code, rec.Body.String())
	}
	if sent["model"] != "gpt-5" {
		t.Fatalf("expected base upstream model gpt-5 (not fallback-model), got %v", sent["model"])
	}
	if sent["reasoning_effort"] != "high" {
		t.Fatalf("expected reasoning_effort=high, got %v", sent["reasoning_effort"])
	}

	// Numeric proto enums in thinkingLevel (3/100) and functionCallingConfig.mode (2=ANY)
	req2 := httptest.NewRequest(http.MethodPost, "/v1internal:generateContent",
		strings.NewReader(`{
			"model":"gpt-5",
			"request":{
				"contents":[{"role":"user","parts":[{"text":"hi"}]}],
				"tools":[{"functionDeclarations":[{"name":"compact_context","parameters":{"type":6}}]}],
				"toolConfig":{"functionCallingConfig":{"mode":2,"allowedFunctionNames":["compact_context"]}},
				"generationConfig":{"thinkingConfig":{"includeThoughts":true,"thinkingLevel":100}}
			}
		}`))
	rec2 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("numeric enum request failed: status=%d body=%s", rec2.Code, rec2.Body.String())
	}
	if sent["reasoning_effort"] != "xhigh" {
		t.Fatalf("thinkingLevel=100 -> reasoning_effort=%v, want xhigh", sent["reasoning_effort"])
	}
	tc, _ := sent["tool_choice"].(map[string]any)
	if tc["type"] != "function" {
		t.Fatalf("mode=2 (ANY) -> tool_choice=%#v, want forced function", sent["tool_choice"])
	}
}

func TestColdStartUpstreamModelAndToolChoiceRetryAndStopSafety(t *testing.T) {
	attempts := 0
	var seenToolChoices []any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"data":[{"id":"qwen3-coder"}]}`))
			return
		}
		attempts++
		var body map[string]any
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		if body["model"] != "qwen3-coder" {
			t.Fatalf("cold-start model = %v, want qwen3-coder", body["model"])
		}
		seenToolChoices = append(seenToolChoices, body["tool_choice"])
		if _, isObj := body["tool_choice"].(map[string]any); isObj {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"tool_choice object is not supported, cannot stop now"}}`))
			return
		}
		if _, hasMax := body["max_tokens"]; hasMax {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"max_tokens exceeds model limit"}}`))
			return
		}
		if _, hasStop := body["stop"]; !hasStop {
			t.Fatalf("stop parameter must not be stripped by unrelated 'cannot stop' wording")
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"compact_context","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:        upstream.URL,
		UpstreamKey:         "k",
		DefaultModel:        "fallback-model",
		CatalogSyncUpstream: true,
		MaxRequestBytes:     1 << 20,
	})

	reqBody := `{
		"contents":[{"role":"user","parts":[{"text":"compact"}]}],
		"tools":[{"functionDeclarations":[{"name":"compact_context","parameters":{"type":6}}]}],
		"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["compact_context"]}},
		"generationConfig":{"maxOutputTokens":65535,"stopSequences":["END"]}
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/qwen3-coder:generateContent", strings.NewReader(reqBody))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", rec.Code, rec.Body.String())
	}
	if attempts != 3 {
		t.Fatalf("attempts = %d, want 3 (tool_choice->auto, drop max_tokens, ok)", attempts)
	}
	if len(seenToolChoices) < 2 || seenToolChoices[1] != "auto" {
		t.Fatalf("expected tool_choice fallback to auto, got %#v", seenToolChoices)
	}
	if !strings.Contains(rec.Body.String(), `"name":"compact_context"`) {
		t.Fatalf("missing compact_context functionCall in response: %s", rec.Body.String())
	}
}
