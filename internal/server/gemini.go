package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"

	"agy-bridge/internal/gemini"
)

func (s *Server) handleGemini(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Path
	i := strings.Index(path, "/models/")
	if i < 0 {
		writeError(w, http.StatusNotFound, "unknown path "+path, "NOT_FOUND")
		return
	}
	rest := strings.TrimSuffix(path[i+len("/models/"):], "/")
	if idx := strings.Index(rest, "/operations/"); idx >= 0 {
		s.handleOperations(w, r, rest[idx+1:])
		return
	}
	if strings.HasSuffix(rest, "/operations") {
		s.handleOperations(w, r, "operations")
		return
	}
	modelPart, action, hasAction := splitModelAction(rest, r.Method)
	modelPart = strings.TrimSuffix(modelPart, "/")
	if !hasAction {
		s.handleGetModel(w, r, modelPart)
		return
	}

	key := s.Cfg.UpstreamKey
	if key == "" {
		key = callerKey(r)
	}
	model := s.resolveEffectiveModel(r.Context(), key, modelPart)
	s.seen.record(modelPart, model, "v1beta")

	switch action {
	case "countTokens":
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		raw = s.expandCountTokensRaw(raw)
		writeJSON(w, map[string]any{"totalTokens": gemini.EstimateTokens(raw)})
		return
	case "embedContent", "batchEmbedContents":
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleEmbed(w, r, key, modelPart, action, raw)
		return
	case "batchGenerateContent", "asyncBatchEmbedContent":
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleCreateBatch(w, r, key, modelPart, action, raw, nil)
		return
	case "predict", "predictLongRunning":
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handlePredict(w, r, key, modelPart, action == "predictLongRunning", raw)
		return
	case "generateAnswer":
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleGenerateAnswer(w, r, key, modelPart, raw)
		return
	case "generateText", "generateMessage", "embedText", "batchEmbedText", "countTextTokens", "countMessageTokens":
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleLegacyModelAction(w, r, key, modelPart, action, raw)
		return
	case "generateContent", "streamGenerateContent":
	default:
		writeError(w, http.StatusNotFound, "unsupported action "+action, "NOT_FOUND")
		return
	}

	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
		return
	}

	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	var g gemini.Request
	if err := json.Unmarshal(raw, &g); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key (set UPSTREAM_KEY or pass GEMINI_API_KEY)", "UNAUTHENTICATED")
		return
	}

	stream := action == "streamGenerateContent"
	g.Effort = gemini.ResolveEffort(modelPart, g.GenerationConfig)
	s.serveGeneration(w, r, key, modelPart, g, stream, raw, nil, nil)
}

func jsonFrame(parts []gemini.Part, finish string, usage *gemini.Usage, modelVersion string, wrap func(gemini.Response) any) ([]byte, bool) {
	if len(parts) == 0 && finish == "" && usage == nil {
		return nil, false
	}
	c := gemini.Candidate{
		Index:        0,
		FinishReason: finish,
		Content:      gemini.Content{Role: "model", Parts: []gemini.Part{}},
	}
	if len(parts) > 0 {
		c.Content.Parts = parts
	}
	gr := gemini.Response{
		ModelVersion:  modelVersion,
		Candidates:    []gemini.Candidate{c},
		UsageMetadata: usage,
	}
	var body any = gr
	if wrap != nil {
		body = wrap(gr)
	}
	b, err := json.Marshal(body)
	if err != nil {
		return nil, false
	}
	return b, true
}

func sseFrame(parts []gemini.Part, finish string, usage *gemini.Usage, modelVersion string, wrap func(gemini.Response) any) ([]byte, bool) {
	b, ok := jsonFrame(parts, finish, usage, modelVersion, wrap)
	if !ok {
		return nil, false
	}
	var buf bytes.Buffer
	buf.WriteString("data: ")
	buf.Write(b)
	buf.WriteString("\r\n\r\n")
	return buf.Bytes(), true
}

func sseErrorFrame(code int, msg, status string) []byte {
	b, _ := json.Marshal(map[string]any{
		"error": map[string]any{"code": code, "message": msg, "status": status},
	})
	var buf bytes.Buffer
	buf.WriteString("data: ")
	buf.Write(b)
	buf.WriteString("\r\n\r\n")
	return buf.Bytes()
}

func splitModelAction(rest, method string) (modelPart, action string, hasAction bool) {
	idx := strings.LastIndex(rest, ":")
	if idx < 0 {
		return rest, "", false
	}
	act := rest[idx+1:]
	if method == http.MethodPost {
		return rest[:idx], act, true
	}
	switch act {
	case "generateContent", "streamGenerateContent", "countTokens", "embedContent", "batchEmbedContents",
		"batchGenerateContent", "asyncBatchEmbedContent", "predict", "predictLongRunning", "generateAnswer",
		"generateText", "generateMessage", "embedText", "batchEmbedText", "countTextTokens", "countMessageTokens":
		return rest[:idx], act, true
	default:
		return rest, "", false
	}
}
