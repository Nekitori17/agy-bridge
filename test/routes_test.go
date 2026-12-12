package test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agy-bridge/internal/config"
	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
	"agy-bridge/internal/server"
)

func TestCloudCountTokensLocalAndNative(t *testing.T) {
	googleHits := 0
	fakeGoogle := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		googleHits++
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"totalTokens":999}`))
	}))
	defer fakeGoogle.Close()

	s := server.New(config.Config{
		PassthroughBase: fakeGoogle.URL,
		NativeModels:    []string{"gemini-native-*"},
		DefaultModel:    "gpt-4o",
		MaxRequestBytes: 1 << 20,
	})

	// Non-native model: must be counted locally and not hit Google.
	largeImg := strings.Repeat("A", 16384)
	localBody := `{"model":"gpt-4o","request":{"contents":[{"role":"user","parts":[{"text":"hello world"},{"inlineData":{"mimeType":"image/png","data":"` + largeImg + `"}}]}]}}`
	req := httptest.NewRequest(http.MethodPost, "/v1internal:countTokens", strings.NewReader(localBody))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", rec.Code, rec.Body.String())
	}
	if googleHits != 0 {
		t.Fatalf("non-native countTokens unexpectedly hit Google %d times", googleHits)
	}
	var res struct {
		TotalTokens int `json:"totalTokens"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if res.TotalTokens <= 0 || res.TotalTokens > 1000 {
		t.Fatalf("totalTokens = %d, expected bounded image+text estimate (not inflated by base64)", res.TotalTokens)
	}

	// Native model: must forward to Google passthrough.
	nativeBody := `{"model":"gemini-native-pro","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}`
	req2 := httptest.NewRequest(http.MethodPost, "/v1internal:countTokens", strings.NewReader(nativeBody))
	rec2 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec2, req2)

	if rec2.Code != http.StatusOK {
		t.Fatalf("native status = %d, want 200", rec2.Code)
	}
	if googleHits != 1 {
		t.Fatalf("googleHits = %d, want 1", googleHits)
	}
	if !strings.Contains(rec2.Body.String(), `"totalTokens":999`) {
		t.Fatalf("native response = %s", rec2.Body.String())
	}
}

func TestFetchAvailableModelsSyncsUpstream(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" {
			t.Fatalf("unexpected upstream path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"data":[{"id":"gpt-4o","owned_by":"openai"},{"id":"deepseek-r1","owned_by":"deepseek"}]}`))
	}))
	defer upstream.Close()

	fakeGoogle := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"models":{"gemini-2.5-pro":{"displayName":"Gemini 2.5 Pro","supportsThinking":true,"model":"MODEL_PLACEHOLDER_M1"}},"agentModelSorts":[{"displayName":"Recommended","groups":[{"modelIds":["gemini-2.5-pro"]}]}]}`))
	}))
	defer fakeGoogle.Close()

	s := server.New(config.Config{
		UpstreamBase:        upstream.URL,
		CloudServerKey:      "test-key",
		PassthroughBase:     fakeGoogle.URL,
		CatalogSyncUpstream: true,
		MaxRequestBytes:     1 << 20,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1internal:fetchAvailableModels", strings.NewReader(`{}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", rec.Code, rec.Body.String())
	}
	var doc struct {
		Models map[string]map[string]any `json:"models"`
		Sorts  []struct {
			Groups []struct {
				ModelIDs []string `json:"modelIds"`
			} `json:"groups"`
		} `json:"agentModelSorts"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if _, ok := doc.Models["gpt-4o"]; !ok {
		t.Fatalf("gpt-4o missing from catalog: %+v", doc.Models)
	}
	if _, ok := doc.Models["deepseek-r1"]; !ok {
		t.Fatalf("deepseek-r1 missing from catalog: %+v", doc.Models)
	}
	if len(doc.Sorts[0].Groups[0].ModelIDs) != 3 {
		t.Fatalf("picker group IDs = %v, want 3 models", doc.Sorts[0].Groups[0].ModelIDs)
	}
}

func TestGeminiListAndGetModels(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"data":[{"id":"gpt-4o","owned_by":"openai","context_length":128000}]}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		DefaultModel:    "gpt-4o",
		ModelMap:        map[string]string{"gemini-3-flash": "gpt-4o-mini"},
		MaxOutputTokens: 16384,
		MaxRequestBytes: 1 << 20,
	})

	req := httptest.NewRequest(http.MethodGet, "/v1beta/models", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("list status = %d (%s)", rec.Code, rec.Body.String())
	}
	var list struct {
		Models []gemini.Model `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil {
		t.Fatalf("unmarshal list: %v", err)
	}
	if len(list.Models) < 2 {
		t.Fatalf("expected >= 2 models, got %+v", list.Models)
	}
	if list.Models[0].Name != "models/gpt-4o" || list.Models[0].InputTokenLimit != 128000 {
		t.Fatalf("unexpected first model: %+v", list.Models[0])
	}

	req2 := httptest.NewRequest(http.MethodGet, "/v1beta/models/gpt-4o", nil)
	rec2 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("get status = %d (%s)", rec2.Code, rec2.Body.String())
	}
	var single gemini.Model
	if err := json.Unmarshal(rec2.Body.Bytes(), &single); err != nil {
		t.Fatalf("unmarshal single: %v", err)
	}
	if single.Name != "models/gpt-4o" || single.OutputTokenLimit != 16384 {
		t.Fatalf("unexpected single model: %+v", single)
	}
}

func TestGeminiAndCloudEmbeddings(t *testing.T) {
	var seenReq map[string]any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/embeddings" {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &seenReq)
		w.Header().Set("Content-Type", "application/json")
		if _, isSlice := seenReq["input"].([]any); isSlice {
			w.Write([]byte(`{"data":[{"index":1,"embedding":[0.3,0.4]},{"index":0,"embedding":[0.1,0.2]}]}`))
			return
		}
		w.Write([]byte(`{"data":[{"index":0,"embedding":[0.5,0.6]}]}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		CloudServerKey:  "k",
		ModelMap:        map[string]string{"text-embedding-004": "text-embedding-3-small"},
		MaxRequestBytes: 1 << 20,
	})

	// Single embedContent on v1beta
	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/text-embedding-004:embedContent",
		strings.NewReader(`{"content":{"parts":[{"text":"hello"}]},"outputDimensionality":2}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("embed status = %d (%s)", rec.Code, rec.Body.String())
	}
	if seenReq["model"] != "text-embedding-3-small" {
		t.Fatalf("model = %v", seenReq["model"])
	}
	if !strings.Contains(rec.Body.String(), `"values":[0.5,0.6]`) {
		t.Fatalf("embed response = %s", rec.Body.String())
	}

	// Batch embedContents on v1internal
	batchBody := `{"model":"text-embedding-004","request":{"requests":[{"content":{"parts":[{"text":"a"}]}},{"content":{"parts":[{"text":"b"}]}}]}}`
	req2 := httptest.NewRequest(http.MethodPost, "/v1internal:batchEmbedContents", strings.NewReader(batchBody))
	rec2 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("batch status = %d (%s)", rec2.Code, rec2.Body.String())
	}
	if !strings.Contains(rec2.Body.String(), `[{"values":[0.1,0.2]},{"values":[0.3,0.4]}]`) {
		t.Fatalf("batch response out of order or malformed: %s", rec2.Body.String())
	}
}

func TestOpenAIResponsesAPINonStreamAndStream(t *testing.T) {
	var lastEndpoint string
	var lastPayload map[string]any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastEndpoint = r.URL.Path
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &lastPayload)
		if stream, _ := lastPayload["stream"].(bool); stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Write([]byte(strings.Join([]string{
				"event: response.reasoning_summary_text.delta",
				`data: {"type":"response.reasoning_summary_text.delta","delta":"plan "}`,
				"",
				"event: response.output_text.delta",
				`data: {"type":"response.output_text.delta","delta":"Checking"}`,
				"",
				"event: response.output_item.added",
				`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","name":"read_file","call_id":"c1","arguments":""}}`,
				"",
				"event: response.function_call_arguments.delta",
				`data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"Path\":\"a.go\"}"}`,
				"",
				"event: response.completed",
				`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":12,"output_tokens":7,"total_tokens":19}}}`,
				"",
			}, "\n")))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{
			"status":"completed",
			"output":[
				{"type":"reasoning","summary":[{"type":"summary_text","text":"thinking"}]},
				{"type":"message","content":[{"type":"output_text","text":"ok"}]},
				{"type":"function_call","name":"ping","call_id":"c2","arguments":"{\"n\":1}"}
			],
			"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}
		}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		ModelMap:        map[string]string{"gemini-3.1-pro": "gpt-5"},
		ResponsesModels: []string{"gpt-5*"},
		MaxRequestBytes: 1 << 20,
	})

	gemReq := `{
		"systemInstruction":{"parts":[{"text":"be concise"}]},
		"contents":[{"role":"user","parts":[{"text":"hi"}]}],
		"tools":[{"functionDeclarations":[{"name":"read_file","parameters":{"type":6,"properties":{"Path":{"type":1}}}}]}]
	}`

	// Non-stream
	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/gemini-3.1-pro-high:generateContent", strings.NewReader(gemReq))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("nonstream status = %d (%s)", rec.Code, rec.Body.String())
	}
	if lastEndpoint != "/responses" {
		t.Fatalf("endpoint = %q, want /responses", lastEndpoint)
	}
	if lastPayload["instructions"] != "be concise" {
		t.Fatalf("instructions = %v", lastPayload["instructions"])
	}
	tools := lastPayload["tools"].([]any)
	if tools[0].(map[string]any)["name"] != "read_file" {
		t.Fatalf("responses tool shape wrong: %+v", tools[0])
	}
	var resp gemini.Response
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	parts := resp.Candidates[0].Content.Parts
	if len(parts) != 3 || !parts[0].Thought || parts[1].Text != "ok" || parts[2].FunctionCall.Name != "ping" {
		t.Fatalf("unexpected nonstream parts: %+v", parts)
	}
	if resp.UsageMetadata == nil || resp.UsageMetadata.TotalTokenCount != 8 {
		t.Fatalf("usage lost: %+v", resp.UsageMetadata)
	}

	// Stream
	req2 := httptest.NewRequest(http.MethodPost, "/v1beta/models/gemini-3.1-pro:streamGenerateContent?alt=sse", strings.NewReader(gemReq))
	rec2 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("stream status = %d", rec2.Code)
	}
	body := rec2.Body.String()
	if !strings.Contains(body, `"thought":true`) || !strings.Contains(body, `"text":"Checking"`) || !strings.Contains(body, `"name":"read_file"`) || !strings.Contains(body, `"totalTokenCount":19`) {
		t.Fatalf("stream output missing expected chunks: %s", body)
	}
}

func TestOpenAICompletionsAPINonStreamAndStream(t *testing.T) {
	var lastEndpoint string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastEndpoint = r.URL.Path
		var body map[string]any
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		if stream, _ := body["stream"].(bool); stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Write([]byte("data: {\"choices\":[{\"text\":\"hello \"}]}\n\ndata: {\"choices\":[{\"text\":\"world\",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"text":"pong","finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}`))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		UpstreamAPI:     "completions",
		DefaultModel:    "davinci-002",
		MaxRequestBytes: 1 << 20,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/davinci-002:generateContent",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"ping"}]}]}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", rec.Code, rec.Body.String())
	}
	if lastEndpoint != "/completions" {
		t.Fatalf("endpoint = %q, want /completions", lastEndpoint)
	}
	if !strings.Contains(rec.Body.String(), `"text":"pong"`) {
		t.Fatalf("response = %s", rec.Body.String())
	}

	req2 := httptest.NewRequest(http.MethodPost, "/v1beta/models/davinci-002:streamGenerateContent?alt=sse",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"ping"}]}]}`))
	rec2 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("stream status = %d", rec2.Code)
	}
	if !strings.Contains(rec2.Body.String(), `"text":"hello "`) || !strings.Contains(rec2.Body.String(), `"text":"world"`) || !strings.Contains(rec2.Body.String(), `"totalTokenCount":5`) {
		t.Fatalf("stream body = %s", rec2.Body.String())
	}
}

func TestToolConfigMapsChoiceAndFiltersAllowed(t *testing.T) {
	req := gemini.Request{
		Contents: []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: "compact now"}}}},
		Tools: []gemini.Tool{{FunctionDeclarations: []gemini.FunctionDecl{
			{Name: "read_file", Description: "read"},
			{Name: "compact_context", Description: "compact"},
		}}},
		ToolConfig: &gemini.ToolConfig{
			FunctionCallingConfig: &gemini.FunctionCallingConfig{
				Mode:                 "ANY",
				AllowedFunctionNames: []string{"compact_context"},
			},
		},
	}

	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}
	var body struct {
		Tools      []openai.ChatTool `json:"tools"`
		ToolChoice map[string]any    `json:"tool_choice"`
		MaxTokens  *int              `json:"max_tokens"`
	}
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(body.Tools) != 1 || body.Tools[0].Function.Name != "compact_context" {
		t.Fatalf("expected tools filtered to compact_context, got %+v", body.Tools)
	}
	fnChoice, _ := body.ToolChoice["function"].(map[string]any)
	if body.ToolChoice["type"] != "function" || fnChoice["name"] != "compact_context" {
		t.Fatalf("unexpected tool_choice: %+v", body.ToolChoice)
	}
	if body.MaxTokens != nil {
		t.Fatalf("max_tokens should be omitted when 0, got %d", *body.MaxTokens)
	}

	// Responses API shape
	rout, err := openai.BuildResponsesRequest(req, "gpt-5", false, 0)
	if err != nil {
		t.Fatalf("BuildResponsesRequest: %v", err)
	}
	var rbody struct {
		ToolChoice map[string]any `json:"tool_choice"`
	}
	if err := json.Unmarshal(rout, &rbody); err != nil {
		t.Fatalf("unmarshal responses: %v", err)
	}
	if rbody.ToolChoice["type"] != "function" || rbody.ToolChoice["name"] != "compact_context" {
		t.Fatalf("unexpected responses tool_choice: %+v", rbody.ToolChoice)
	}

	// NONE mode
	req.ToolConfig.FunctionCallingConfig = &gemini.FunctionCallingConfig{Mode: "NONE"}
	nout, _ := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if !strings.Contains(string(nout), `"tool_choice":"none"`) {
		t.Fatalf("expected tool_choice none, got %s", nout)
	}
}

func TestResponseSchemaAndNonImageInlineData(t *testing.T) {
	req := gemini.Request{
		Contents: []gemini.Content{{
			Role: "user",
			Parts: []gemini.Part{
				{Text: "analyze"},
				{InlineData: &gemini.Blob{MimeType: "text/plain", Data: "aGVsbG8="}},
				{InlineData: &gemini.Blob{MimeType: "application/pdf", Data: "JVBERi0="}},
			},
		}},
		GenerationConfig: &gemini.GenerationConfig{
			ResponseMimeType: "application/json",
			ResponseSchema:   json.RawMessage(`{"type":6,"properties":{"ok":{"type":4}}}`),
		},
	}

	out, err := openai.BuildChatRequest(req, "gpt-4o", false, 0)
	if err != nil {
		t.Fatalf("BuildChatRequest: %v", err)
	}
	s := string(out)
	if strings.Contains(s, "image_url") {
		t.Fatalf("non-image inlineData must not produce image_url: %s", s)
	}
	if !strings.Contains(s, "hello") || !strings.Contains(s, "application/pdf") {
		t.Fatalf("expected decoded text and pdf placeholder: %s", s)
	}
	if !strings.Contains(s, `"type":"json_schema"`) || !strings.Contains(s, `"type":"boolean"`) {
		t.Fatalf("expected normalized json_schema response_format: %s", s)
	}
}

func TestPumpStreamSplitsZeroIndexToolCallsWithDistinctIDs(t *testing.T) {
	src := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"name":"first","arguments":"{\"a\":1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c2","function":{"name":"second","arguments":"{\"b\":2}"}}]}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"length"}]}`,
		`data: [DONE]`,
	}, "\n")

	acc := openai.NewAccum()
	if err := openai.PumpChatStream(strings.NewReader(src), acc, func([]gemini.Part, string, *gemini.Usage) {}); err != nil {
		t.Fatalf("PumpChatStream: %v", err)
	}
	parts := acc.ToolParts()
	if len(parts) != 2 {
		t.Fatalf("want 2 separate tool calls, got %d: %+v", len(parts), parts)
	}
	if parts[0].FunctionCall.Name != "first" || parts[1].FunctionCall.Name != "second" {
		t.Fatalf("tool calls corrupted: %+v", parts)
	}
	if gemini.MapFinish(acc.Finish) != "MAX_TOKENS" {
		t.Fatalf("finish = %q, want MAX_TOKENS", gemini.MapFinish(acc.Finish))
	}
}

func TestDropThoughtsBlocksInlineThinkDuringStreaming(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"secret1\",\"content\":\"<think>secret2</think>visible\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"ping\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\ndata: [DONE]\n"))
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		UpstreamKey:     "k",
		DefaultModel:    "gpt-4o",
		DropThoughts:    true,
		MaxRequestBytes: 1 << 20,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/gpt-4o:streamGenerateContent?alt=sse",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	if strings.Contains(body, "secret1") || strings.Contains(body, "secret2") || strings.Contains(body, `"thought":true`) {
		t.Fatalf("thoughts leaked when DropThoughts=true: %s", body)
	}
	if !strings.Contains(body, `"text":"visible"`) || !strings.Contains(body, `"name":"ping"`) || !strings.Contains(body, `"totalTokenCount":15`) {
		t.Fatalf("visible/tool/usage missing: %s", body)
	}
}

func TestNativePassthroughStreamsSSEAndResolveModelStripsMaxSuffix(t *testing.T) {
	cfg := config.Config{
		ModelMap: map[string]string{"gemini-3.1-pro": "gpt-5"},
	}
	if got := cfg.ResolveModel("gemini-3.1-pro-preview-max"); got != "gpt-5" {
		t.Fatalf("ResolveModel = %q, want gpt-5", got)
	}
	if got := cfg.ResolveModel("gemini-3.1-pro-xhigh"); got != "gpt-5" {
		t.Fatalf("ResolveModel = %q, want gpt-5", got)
	}

	fakeGoogle := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"native-ok\"}]}}]}}\n\n"))
	}))
	defer fakeGoogle.Close()

	s := server.New(config.Config{
		PassthroughBase: fakeGoogle.URL,
		NativeModels:    []string{"gemini-native-*"},
		MaxRequestBytes: 1 << 20,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1internal:streamGenerateContent",
		strings.NewReader(`{"model":"gemini-native-pro","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}`))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "native-ok") {
		t.Fatalf("native SSE passthrough failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
}
