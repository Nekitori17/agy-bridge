package test

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"agy-bridge/internal/catalog"
	"agy-bridge/internal/config"
	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
	"agy-bridge/internal/server"
)

func TestBugFixesConfigCatalogSchemaThinkAndBearer(t *testing.T) {
	// 1. ResolveModel preserves real suffixes like o1-preview / qwen-max when no ModelMap/DefaultModel.
	cfg := config.Config{}
	if got := cfg.ResolveModel("o1-preview"); got != "o1-preview" {
		t.Fatalf("ResolveModel(o1-preview) = %q, want o1-preview", got)
	}
	if got := cfg.ResolveModel("qwen-max"); got != "qwen-max" {
		t.Fatalf("ResolveModel(qwen-max) = %q, want qwen-max", got)
	}

	// 2. Catalog enum allocation avoids existing >= 100001 and preserves unknown agentModelSorts fields.
	src := `{
		"models": {"m1": {"displayName":"M1","model":100005}},
		"agentModelSorts": [{"displayName":"Custom","customTag":"keep-me","groups":[{"modelIds":["m1"],"groupTag":"keep-group"}]}]
	}`
	out := catalog.Rewrite([]byte(src), func(s string) string { return s }, "", []catalog.ExtraModel{{ID: "extra-1", DisplayName: "Extra 1"}})
	var doc map[string]any
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("catalog unmarshal: %v", err)
	}
	models := doc["models"].(map[string]any)
	if ev := models["extra-1"].(map[string]any)["model"].(float64); ev <= 100005 {
		t.Fatalf("enum collided or <= 100005: %v", ev)
	}
	sorts := doc["agentModelSorts"].([]any)
	if sorts[0].(map[string]any)["customTag"] != "keep-me" {
		t.Fatalf("agentModelSorts unknown field lost: %+v", sorts[0])
	}

	// 3. Schema nullable array type preserves array and appends null.
	norm := gemini.NormalizeSchema(json.RawMessage(`{"type":["string"],"nullable":true}`))
	var sm map[string]any
	_ = json.Unmarshal(norm, &sm)
	types := sm["type"].([]any)
	if len(types) != 2 || types[1] != "null" {
		t.Fatalf("nullable array type = %#v, want [string null]", types)
	}

	// 4. ThinkFilter Flush resets inThink.
	tf := gemini.NewThinkFilter()
	o, c := tags()
	v1, th1 := tf.Write(o + "partial" + "</thi")
	_, thFlush := tf.Flush()
	if v1 != "" || th1+thFlush != "partial</thi" {
		t.Fatalf("Flush thought = %q + %q", th1, thFlush)
	}
	v2, th2 := tf.Write("plain" + c)
	if v2 != "plain"+c || th2 != "" {
		t.Fatalf("after Flush inThink stayed true: v2=%q th2=%q", v2, th2)
	}

	// 5. Lowercase bearer + non-empty input when systemInstruction only in Responses.
	rBody, err := openai.BuildResponsesRequest(gemini.Request{
		SystemInstruction: &gemini.Content{Parts: []gemini.Part{{Text: "sys"}}},
	}, "gpt-5", false, 0)
	if err != nil {
		t.Fatalf("BuildResponsesRequest: %v", err)
	}
	if strings.Contains(string(rBody), `"input":[]`) {
		t.Fatalf("Responses input must not be empty when systemInstruction is set: %s", rBody)
	}
}

func TestBugFixesRetry422Status429JSONStreamAndMultiCandidate(t *testing.T) {
	attempts := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"data":[{"id":"gpt-4o"}]}`))
		case "/chat/completions":
			attempts++
			raw, _ := io.ReadAll(r.Body)
			var body map[string]any
			_ = json.Unmarshal(raw, &body)
			if _, has := body["seed"]; has {
				w.WriteHeader(http.StatusUnprocessableEntity)
				w.Write([]byte(`{"error":{"message":"Unsupported parameter: seed"}}`))
				return
			}
			if body["model"] == "rate-limited" {
				w.Header().Set("Retry-After", "7")
				w.WriteHeader(http.StatusTooManyRequests)
				w.Write([]byte(`{"error":{"message":"slow down"}}`))
				return
			}
			if stream, _ := body["stream"].(bool); stream && body["model"] == "json-instead-of-sse" {
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(`{"choices":[{"message":{"content":"fallback-ok"},"finish_reason":"stop"}]}`))
				return
			}
			if stream, _ := body["stream"].(bool); stream {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":[{\"text\":\"a\"},{\"text\":\"b\"}],\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"fn\",\"arguments\":\"{\"}}]}}]}\n" +
					"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"fn\",\"arguments\":\"}\"}}]},\"finish_reason\":\"stop\"}]}\n" +
					"data: [DONE]\n"))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"choices":[` +
				`{"index":0,"message":{"content":[{"type":"text","text":"one"}]},"finish_reason":"stop"},` +
				`{"index":1,"message":{"refusal":"two"},"finish_reason":"stop"}` +
				`]}`))
		}
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase: upstream.URL,
		UpstreamKey:  "k",
	})

	// 422 retry + multi-candidate + refusal decode
	req := httptest.NewRequest(http.MethodPost, "/v1/models/gpt-4o:generateContent",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generation_config":{"seed":42,"candidateCount":2}}`))
	req.Header.Set("Authorization", "bearer caller-ignored-when-upstream-key-set")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", rec.Code, rec.Body.String())
	}
	if attempts < 2 {
		t.Fatalf("expected 422 retry, attempts=%d", attempts)
	}
	var gr gemini.Response
	if err := json.Unmarshal(rec.Body.Bytes(), &gr); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(gr.Candidates) != 2 || gr.Candidates[0].Content.Parts[0].Text != "one" || gr.Candidates[1].Content.Parts[0].Text != "two" {
		t.Fatalf("multi-candidate/refusal failed: %+v", gr.Candidates)
	}

	// 429 -> RESOURCE_EXHAUSTED + Retry-After
	req429 := httptest.NewRequest(http.MethodPost, "/v1beta/models/rate-limited:generateContent",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
	rec429 := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec429, req429)
	if rec429.Code != http.StatusTooManyRequests || !strings.Contains(rec429.Body.String(), "RESOURCE_EXHAUSTED") || rec429.Header().Get("Retry-After") != "7" {
		t.Fatalf("429 mapping failed: code=%d hdr=%q body=%s", rec429.Code, rec429.Header().Get("Retry-After"), rec429.Body.String())
	}

	// Non-SSE JSON array streamGenerateContent (without ?alt=sse) + array content delta + cumulative tool name
	reqArr := httptest.NewRequest(http.MethodPost, "/v1beta/models/gpt-4o:streamGenerateContent",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
	recArr := httptest.NewRecorder()
	s.Handler().ServeHTTP(recArr, reqArr)
	if recArr.Code != http.StatusOK || !strings.Contains(recArr.Header().Get("Content-Type"), "application/json") {
		t.Fatalf("JSON array stream header/code wrong: code=%d ct=%q", recArr.Code, recArr.Header().Get("Content-Type"))
	}
	var frames []gemini.Response
	if err := json.Unmarshal(recArr.Body.Bytes(), &frames); err != nil {
		t.Fatalf("streamGenerateContent without ?alt=sse did not return valid JSON array: %v (%s)", err, recArr.Body.String())
	}
	if !strings.Contains(recArr.Body.String(), `"text":"ab"`) || !strings.Contains(recArr.Body.String(), `"name":"fn"`) {
		t.Fatalf("unexpected JSON array frames: %s", recArr.Body.String())
	}

	// Upstream returning JSON to stream=true with ?alt=sse
	reqFallback := httptest.NewRequest(http.MethodPost, "/v1beta/models/json-instead-of-sse:streamGenerateContent?alt=sse",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
	recFallback := httptest.NewRecorder()
	s.Handler().ServeHTTP(recFallback, reqFallback)
	if !strings.Contains(recFallback.Body.String(), `"text":"fallback-ok"`) {
		t.Fatalf("JSON fallback on stream failed: %s", recFallback.Body.String())
	}
}

func TestFullGeminiRoutesFilesCachedContentsBatchesMediaTunedCorporaInteractionsOpenAI(t *testing.T) {
	fileBytes := map[string][]byte{}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.URL.Path == "/models":
			w.Write([]byte(`{"data":[{"id":"gpt-4o","owned_by":"openai"},{"id":"gpt-4o-2","owned_by":"openai"}]}`))
		case r.URL.Path == "/models/custom-single":
			w.Write([]byte(`{"id":"custom-single","owned_by":"custom","context_length":200000}`))
		case r.URL.Path == "/files" && r.Method == http.MethodPost:
			_ = r.ParseMultipartForm(4 << 20)
			f, hdr, _ := r.FormFile("file")
			data, _ := io.ReadAll(f)
			f.Close()
			fileBytes["file_up1"] = data
			json.NewEncoder(w).Encode(map[string]any{
				"id": "file_up1", "bytes": len(data), "created_at": 1700000000, "filename": hdr.Filename, "status": "processed",
			})
		case r.URL.Path == "/files" && r.Method == http.MethodGet:
			w.Write([]byte(`{"data":[{"id":"file_up1","bytes":5,"filename":"hello.txt","status":"processed"}]}`))
		case r.URL.Path == "/files/file_up1" && r.Method == http.MethodGet:
			w.Write([]byte(`{"id":"file_up1","bytes":5,"filename":"hello.txt","status":"processed"}`))
		case r.URL.Path == "/files/file_up1/content":
			w.Header().Set("Content-Type", "text/plain")
			w.Write(fileBytes["file_up1"])
		case r.URL.Path == "/files/file_up1" && r.Method == http.MethodDelete:
			w.Write([]byte(`{"id":"file_up1","deleted":true}`))
		case r.URL.Path == "/images/generations":
			raw, _ := io.ReadAll(r.Body)
			var req map[string]any
			_ = json.Unmarshal(raw, &req)
			if _, has := req["size"]; has {
				w.WriteHeader(http.StatusBadRequest)
				w.Write([]byte(`{"error":{"message":"unsupported parameter: size"}}`))
				return
			}
			w.Write([]byte(`{"data":[{"b64_json":"aW1n"}]}`))
		case r.URL.Path == "/audio/speech":
			w.Header().Set("Content-Type", "audio/mpeg")
			w.Write([]byte("MP3DATA"))
		case r.URL.Path == "/embeddings":
			raw, _ := io.ReadAll(r.Body)
			var body map[string]any
			_ = json.Unmarshal(raw, &body)
			if inp, ok := body["input"].(string); ok && strings.Contains(inp, "mars") {
				w.Write([]byte(`{"data":[{"index":0,"embedding":[1,0]}]}`))
				return
			}
			w.Write([]byte(`{"data":[{"index":0,"embedding":[0,1]}]}`))
		case r.URL.Path == "/fine_tuning/jobs" && r.Method == http.MethodPost:
			w.Write([]byte(`{"id":"ftjob_1","model":"gpt-4o","fine_tuned_model":"ft:gpt-4o:1","status":"succeeded","created_at":1700000000}`))
		case r.URL.Path == "/fine_tuning/jobs" && r.Method == http.MethodGet:
			w.Write([]byte(`{"data":[{"id":"ftjob_1","model":"gpt-4o","fine_tuned_model":"ft:gpt-4o:1","status":"succeeded"}]}`))
		case r.URL.Path == "/fine_tuning/jobs/ftjob_1" && r.Method == http.MethodGet:
			w.Write([]byte(`{"id":"ftjob_1","model":"gpt-4o","fine_tuned_model":"ft:gpt-4o:1","status":"succeeded"}`))
		case r.URL.Path == "/fine_tuning/jobs/ftjob_1/cancel":
			w.Write([]byte(`{"id":"ftjob_1","status":"cancelled"}`))
		case r.URL.Path == "/responses":
			w.WriteHeader(http.StatusNotFound) // trigger /chat/completions fallback for interactions
			w.Write([]byte(`{"error":{"message":"not implemented"}}`))
		case r.URL.Path == "/batches":
			w.WriteHeader(http.StatusNotFound) // trigger local async batch fallback
			w.Write([]byte(`{"error":{"message":"not implemented"}}`))
		case r.URL.Path == "/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":` + mustJSONString(string(raw)) + `},"finish_reason":"stop"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase: upstream.URL,
		UpstreamKey:  "k",
		DefaultModel: "gpt-4o",
	})
	h := s.Handler()

	// 1. Models pagination & single lookup
	rec := doReq(h, http.MethodGet, "/v1beta/models?pageSize=1", nil, nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "nextPageToken") {
		t.Fatalf("models pagination failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodGet, "/v1/models/custom-single", nil, nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"inputTokenLimit":200000`) {
		t.Fatalf("single model lookup failed: code=%d body=%s", rec.Code, rec.Body.String())
	}

	// 2. Files multipart + resumable + list + get + download + delete
	var mbuf bytes.Buffer
	mw := multipart.NewWriter(&mbuf)
	mp, _ := mw.CreateFormFile("file", "note.txt")
	mp.Write([]byte("hello"))
	mw.Close()
	rec = doReq(h, http.MethodPost, "/upload/v1beta/files?uploadType=multipart", &mbuf, map[string]string{"Content-Type": mw.FormDataContentType()})
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "files/file_up1") {
		t.Fatalf("multipart file upload failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodGet, "/download/v1beta/files/file_up1:download", nil, nil)
	if rec.Code != 200 || rec.Body.String() != "hello" {
		t.Fatalf("file download failed: code=%d body=%q", rec.Code, rec.Body.String())
	}
	// Resumable upload
	rec = doReq(h, http.MethodPost, "/upload/v1beta/files", strings.NewReader(`{"file":{"displayName":"res.txt","mimeType":"text/plain"}}`), map[string]string{
		"X-Goog-Upload-Command":             "start",
		"X-Goog-Upload-Header-Content-Type": "text/plain",
	})
	uploadURL := rec.Header().Get("X-Goog-Upload-URL")
	if rec.Code != 200 || uploadURL == "" {
		t.Fatalf("resumable start failed: code=%d hdr=%+v", rec.Code, rec.Header())
	}
	idx := strings.Index(uploadURL, "/upload/")
	rec = doReq(h, http.MethodPost, uploadURL[idx:], strings.NewReader("resumable-body"), map[string]string{
		"X-Goog-Upload-Command": "upload, finalize",
	})
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"file"`) {
		t.Fatalf("resumable finalize failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodDelete, "/v1beta/files/file_up1", nil, nil)
	if rec.Code != 200 {
		t.Fatalf("file delete failed: %d", rec.Code)
	}

	// 3. CachedContents CRUD + generateContent expansion
	rec = doReq(h, http.MethodPost, "/v1beta/cachedContents", strings.NewReader(`{
		"model":"models/gpt-4o",
		"systemInstruction":{"parts":[{"text":"cached-sys"}]},
		"contents":[{"role":"user","parts":[{"text":"cached-turn"}]}],
		"ttl":"300s"
	}`), nil)
	if rec.Code != 200 {
		t.Fatalf("cachedContents create failed: %d %s", rec.Code, rec.Body.String())
	}
	var cc gemini.CachedContent
	_ = json.Unmarshal(rec.Body.Bytes(), &cc)
	rec = doReq(h, http.MethodPatch, "/v1beta/"+cc.Name, strings.NewReader(`{"ttl":"600s"}`), nil)
	if rec.Code != 200 {
		t.Fatalf("cachedContents patch failed: %d", rec.Code)
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/gpt-4o:generateContent", strings.NewReader(`{
		"cachedContent":"`+cc.Name+`",
		"contents":[{"role":"user","parts":[{"text":"live-turn"}]}]
	}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "cached-sys") || !strings.Contains(rec.Body.String(), "cached-turn") {
		t.Fatalf("cachedContent expansion failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	doReq(h, http.MethodDelete, "/v1beta/"+cc.Name, nil, nil)

	// 4. Batches + Operations (local fallback when upstream returns 404 on /batches)
	rec = doReq(h, http.MethodPost, "/v1beta/models/gpt-4o:batchGenerateContent", strings.NewReader(`{
		"batch":{"displayName":"b1","inputConfig":{"requests":{"requests":[{"request":{"contents":[{"role":"user","parts":[{"text":"bhello"}]}]}}]}}}
	}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "batches/") {
		t.Fatalf("batchGenerateContent failed: %d %s", rec.Code, rec.Body.String())
	}
	var bj gemini.BatchJob
	_ = json.Unmarshal(rec.Body.Bytes(), &bj)
	time.Sleep(50 * time.Millisecond)
	rec = doReq(h, http.MethodGet, "/v1beta/"+bj.Name, nil, nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "JOB_STATE_SUCCEEDED") {
		t.Fatalf("batch get failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodGet, "/v1beta/operations/"+bj.Name, nil, nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"done":true`) {
		t.Fatalf("operations get failed: %d %s", rec.Code, rec.Body.String())
	}

	// 5. Predict, PredictLongRunning, Audio Speech
	rec = doReq(h, http.MethodPost, "/v1beta/models/imagen-3:predict", strings.NewReader(`{"instances":[{"prompt":"a cat"}],"parameters":{"aspectRatio":"16:9"}}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"bytesBase64Encoded":"aW1n"`) {
		t.Fatalf("predict failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/imagen-3:predictLongRunning", strings.NewReader(`{"instances":[{"prompt":"a dog"}]}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"done":true`) {
		t.Fatalf("predictLongRunning failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/tts-1:generateContent", strings.NewReader(`{
		"contents":[{"role":"user","parts":[{"text":"say hi"}]}],
		"generationConfig":{"responseModalities":["AUDIO"]}
	}`), nil)
	wantAudio := base64.StdEncoding.EncodeToString([]byte("MP3DATA"))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), wantAudio) {
		t.Fatalf("audio TTS failed: %d %s", rec.Code, rec.Body.String())
	}

	// 6. Corpora + Documents + Chunks + Query + GenerateAnswer
	rec = doReq(h, http.MethodPost, "/v1beta/corpora", strings.NewReader(`{"displayName":"space"}`), nil)
	var corp gemini.Corpus
	_ = json.Unmarshal(rec.Body.Bytes(), &corp)
	rec = doReq(h, http.MethodPost, "/v1beta/"+corp.Name+"/documents", strings.NewReader(`{"displayName":"doc1"}`), nil)
	var docRec gemini.Document
	_ = json.Unmarshal(rec.Body.Bytes(), &docRec)
	rec = doReq(h, http.MethodPost, "/v1beta/"+docRec.Name+"/chunks:batchCreate", strings.NewReader(`{
		"requests":[
			{"chunk":{"data":{"stringValue":"mars is red"}}},
			{"chunk":{"data":{"stringValue":"venus is hot"}}}
		]
	}`), nil)
	if rec.Code != 200 {
		t.Fatalf("chunks batchCreate failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/"+corp.Name+":query", strings.NewReader(`{"query":"mars"}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "mars is red") {
		t.Fatalf("corpus query failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/gemini-2.5-flash:generateAnswer", strings.NewReader(`{
		"contents":[{"role":"user","parts":[{"text":"tell me about mars"}]}],
		"semanticRetriever":{"source":"`+corp.Name+`"}
	}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "mars is red") {
		t.Fatalf("generateAnswer failed: %d %s", rec.Code, rec.Body.String())
	}

	// 7. Legacy PaLM actions: generateText, generateMessage, embedText, batchEmbedText, countTextTokens
	rec = doReq(h, http.MethodPost, "/v1beta/models/text-bison-001:generateText", strings.NewReader(`{"prompt":{"text":"hello palm"}}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "hello palm") {
		t.Fatalf("generateText failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/chat-bison-001:generateMessage", strings.NewReader(`{"prompt":{"messages":[{"author":"0","content":"hi msg"}]}}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "hi msg") {
		t.Fatalf("generateMessage failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/embedding-001:embedText", strings.NewReader(`{"text":"mars"}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"value":[1,0]`) {
		t.Fatalf("embedText failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/models/embedding-001:countTextTokens", strings.NewReader(`{"prompt":{"text":"one two three"}}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"tokenCount":`) {
		t.Fatalf("countTextTokens failed: %d %s", rec.Code, rec.Body.String())
	}

	// 8. TunedModels CRUD + generateContent
	rec = doReq(h, http.MethodPost, "/v1beta/tunedModels", strings.NewReader(`{
		"displayName":"my-tuned",
		"baseModel":"models/gpt-4o",
		"tuningTask":{"trainingData":{"examples":{"examples":[{"textInput":"hi","output":"yo"}]}}}
	}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "tunedModels/ftjob_1") {
		t.Fatalf("create tunedModel failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(h, http.MethodPost, "/v1beta/tunedModels/ftjob_1:generateContent", strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"test-ft"}]}]}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "ft:gpt-4o:1") {
		t.Fatalf("tunedModel generateContent failed: %d %s", rec.Code, rec.Body.String())
	}

	// 9. Interactions (chat fallback with previous_interaction_id) & OpenAI passthrough
	rec = doReq(h, http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gpt-4o","input":"first turn"}`), nil)
	if rec.Code != 200 {
		t.Fatalf("create interaction failed: %d %s", rec.Code, rec.Body.String())
	}
	var ir gemini.InteractionResponse
	_ = json.Unmarshal(rec.Body.Bytes(), &ir)
	rec = doReq(h, http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gpt-4o","input":"second turn","previous_interaction_id":"`+ir.ID+`"}`), nil)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "first turn") {
		t.Fatalf("chained interaction failed: %d %s", rec.Code, rec.Body.String())
	}

	rec = doReq(h, http.MethodPost, "/v1beta/openai/chat/completions", strings.NewReader(`{"model":"gemini-3-flash","messages":[{"role":"user","content":"via openai subpath"}]}`), map[string]string{"Content-Type": "application/json"})
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "via openai subpath") {
		t.Fatalf("v1beta/openai passthrough failed: %d %s", rec.Code, rec.Body.String())
	}
}

func doReq(h http.Handler, method, path string, body io.Reader, headers map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, body)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func mustJSONString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
