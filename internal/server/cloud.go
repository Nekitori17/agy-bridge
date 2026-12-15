package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"agy-bridge/internal/catalog"
	"agy-bridge/internal/gemini"
)

func (s *Server) handleCloud(w http.ResponseWriter, r *http.Request, method string, raw []byte) {
	switch method {
	case "generateContent", "streamGenerateContent":
		s.handleCloudGenerate(w, r, method, raw)
	case "countTokens":
		s.handleCloudCountTokens(w, r, raw)
	case "embedContent", "batchEmbedContents":
		s.handleCloudEmbed(w, r, method, raw)
	case "batchGenerateContent", "asyncBatchEmbedContent":
		s.handleCloudBatch(w, r, method, raw)
	case "predict", "predictLongRunning", "generateAnswer":
		s.handleCloudExtraModelMethod(w, r, method, raw)
	default:
		s.forwardToGoogle(w, r, raw)
	}
}

func (s *Server) cloudUpstreamKey(r *http.Request) string {
	if s.Cfg.CloudServerKey != "" {
		return s.Cfg.CloudServerKey
	}
	if s.Cfg.UpstreamKey != "" {
		return s.Cfg.UpstreamKey
	}
	return callerKey(r)
}

func (s *Server) handleCloudCountTokens(w http.ResponseWriter, r *http.Request, raw []byte) {
	var ce gemini.CloudEnvelope
	_ = json.Unmarshal(raw, &ce)
	if ce.Model != "" && s.Cfg.IsNative(ce.Model) {
		s.seen.record(ce.Model, "google-native", "v1internal")
		s.forwardToGoogle(w, r, raw)
		return
	}
	if ce.Model != "" {
		s.seen.record(ce.Model, s.resolveEffectiveModel(r.Context(), s.cloudUpstreamKey(r), ce.Model), "v1internal")
	}
	writeJSON(w, map[string]any{"totalTokens": gemini.EstimateTokens(raw)})
}

func (s *Server) handleCloudEmbed(w http.ResponseWriter, r *http.Request, method string, raw []byte) {
	var ce gemini.CloudEnvelope
	if err := json.Unmarshal(raw, &ce); err == nil && len(ce.Request) > 0 {
		if ce.Model != "" && s.Cfg.IsNative(ce.Model) {
			s.seen.record(ce.Model, "google-native", "v1internal")
			s.forwardToGoogle(w, r, raw)
			return
		}
		key := s.cloudUpstreamKey(r)
		if ce.Model != "" {
			s.seen.record(ce.Model, s.resolveEffectiveModel(r.Context(), key, ce.Model), "v1internal")
		}
		s.handleEmbed(w, r, key, ce.Model, method, ce.Request)
		return
	}
	s.handleEmbed(w, r, s.cloudUpstreamKey(r), "", method, raw)
}

func (s *Server) handleCloudBatch(w http.ResponseWriter, r *http.Request, method string, raw []byte) {
	var ce gemini.CloudEnvelope
	if err := json.Unmarshal(raw, &ce); err == nil && len(ce.Request) > 0 {
		if ce.Model != "" && s.Cfg.IsNative(ce.Model) {
			s.seen.record(ce.Model, "google-native", "v1internal")
			s.forwardToGoogle(w, r, raw)
			return
		}
		key := s.cloudUpstreamKey(r)
		if key == "" {
			writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
			return
		}
		if ce.Model != "" {
			s.seen.record(ce.Model, s.resolveEffectiveModel(r.Context(), key, ce.Model), "v1internal")
		}
		s.handleCreateBatch(w, r, key, ce.Model, method, ce.Request, &ce)
		return
	}
	s.handleCreateBatch(w, r, s.cloudUpstreamKey(r), "", method, raw, nil)
}

func (s *Server) handleCloudExtraModelMethod(w http.ResponseWriter, r *http.Request, method string, raw []byte) {
	var ce gemini.CloudEnvelope
	if err := json.Unmarshal(raw, &ce); err != nil || len(ce.Request) == 0 {
		s.forwardToGoogle(w, r, raw)
		return
	}
	if ce.Model != "" && s.Cfg.IsNative(ce.Model) {
		s.seen.record(ce.Model, "google-native", "v1internal")
		s.forwardToGoogle(w, r, raw)
		return
	}
	key := s.cloudUpstreamKey(r)
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}
	if ce.Model != "" {
		s.seen.record(ce.Model, s.resolveEffectiveModel(r.Context(), key, ce.Model), "v1internal")
	}
	switch method {
	case "predict", "predictLongRunning":
		s.handlePredict(w, r, key, ce.Model, method == "predictLongRunning", ce.Request)
	case "generateAnswer":
		s.handleGenerateAnswer(w, r, key, ce.Model, ce.Request)
	}
}

func (s *Server) handleCloudGenerate(w http.ResponseWriter, r *http.Request, method string, raw []byte) {
	var ce gemini.CloudEnvelope
	if err := json.Unmarshal(raw, &ce); err != nil || len(ce.Request) == 0 {
		msg := "bad cloud envelope: missing request"
		if err != nil {
			msg = "bad cloud envelope: " + err.Error()
		}
		writeError(w, http.StatusBadRequest, msg, "INVALID_ARGUMENT")
		return
	}

	var g gemini.Request
	if err := json.Unmarshal(ce.Request, &g); err != nil {
		writeError(w, http.StatusBadRequest, "bad request body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	if s.Cfg.IsNative(ce.Model) {
		s.seen.record(ce.Model, "google-native", "v1internal")
		logf("[native] %s -> google", ce.Model)
		s.forwardToGoogle(w, r, raw)
		return
	}

	key := s.cloudUpstreamKey(r)
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}

	model := s.resolveEffectiveModel(r.Context(), key, ce.Model)
	s.seen.record(ce.Model, model, "v1internal")
	g.Effort = gemini.ResolveEffort(ce.Model, g.GenerationConfig)
	stream := method == "streamGenerateContent"
	wrap := func(gr gemini.Response) any {
		return gemini.CloudEnvelopeResponse{Response: gr, TraceID: ce.RequestID}
	}
	s.serveGeneration(w, r, key, ce.Model, g, stream, raw, &ce, wrap)
}

func (s *Server) forwardToGoogle(w http.ResponseWriter, r *http.Request, raw []byte) {
	target := s.Cfg.PassthroughBase + r.URL.Path
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}
	method := r.Method
	if method == "" {
		method = http.MethodPost
	}
	var bodyReader io.Reader
	if len(raw) > 0 {
		bodyReader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(r.Context(), method, target, bodyReader)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error(), "INTERNAL")
		return
	}
	for _, h := range []string{"Authorization", "Content-Type", "Accept", "X-Goog-Api-Key", "X-Goog-Api-Client", "User-Agent", "X-Goog-User-Project"} {
		if v := r.Header.Get(h); v != "" {
			req.Header.Set(h, v)
		}
	}
	if len(raw) > 0 && req.Header.Get("Content-Type") == "" {
		req.Header.Set("Content-Type", "application/json")
	}

	resp, err := s.Client.Do(req)
	if err != nil {
		writeError(w, http.StatusBadGateway, "passthrough: "+err.Error(), "UNAVAILABLE")
		return
	}
	defer resp.Body.Close()

	for k, vs := range resp.Header {
		if isHopByHopHeader(k) || strings.EqualFold(k, "Content-Length") {
			continue
		}
		for _, v := range vs {
			w.Header().Add(k, v)
		}
	}
	if s.Cfg.CaptureCatalog && len(raw) > 0 && len(raw) < 262144 {
		name := strings.NewReplacer("/", "_", ":", "_", "\\", "_").Replace(r.URL.Path)
		_ = os.WriteFile(filepath.Join(os.TempDir(), "agy-bridge-pt"+name+".json"), raw, 0o600)
	}

	isCatalog := resp.StatusCode == http.StatusOK && strings.Contains(r.URL.Path, "fetchAvailableModels")
	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")

	if isSSE && !isCatalog {
		w.WriteHeader(resp.StatusCode)
		flusher, _ := w.(http.Flusher)
		buf := make([]byte, 32*1024)
		var total int64
		for {
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				total += int64(n)
				_, _ = w.Write(buf[:n])
				if flusher != nil {
					flusher.Flush()
				}
			}
			if rerr != nil {
				break
			}
		}
		logf("[passthrough] %s -> %d (stream %d bytes)", r.URL.Path, resp.StatusCode, total)
		return
	}

	if !isCatalog {
		w.WriteHeader(resp.StatusCode)
		total, _ := io.Copy(w, resp.Body)
		logf("[passthrough] %s -> %d (%d bytes)", r.URL.Path, resp.StatusCode, total)
		return
	}

	body, _ := io.ReadAll(resp.Body)
	if s.Cfg.CaptureCatalog {
		catPath := filepath.Join(os.TempDir(), "agy-bridge-catalog.json")
		_ = os.WriteFile(catPath, body, 0o644)
		logf("[catalog] captured %d bytes -> %s", len(body), catPath)
	}
	tpl := s.Cfg.CatalogLabelTemplate
	extras := catalog.ParseExtras(s.Cfg.CatalogExtra)
	if s.Cfg.CatalogSyncUpstream && s.Cfg.UpstreamBase != "" {
		key := s.Cfg.CloudServerKey
		if key == "" {
			key = s.Cfg.UpstreamKey
		}
		if upstream, uerr := s.fetchUpstreamModels(r.Context(), key); uerr == nil {
			for _, m := range upstream {
				if m.ID != "" {
					extras = append(extras, catalog.ExtraModel{
						ID:              m.ID,
						DisplayName:     m.ID,
						ContextLength:   m.ContextLength,
						MaxOutputTokens: m.MaxOutputTokens,
					})
				}
			}
		}
	}
	if tpl != "" || len(extras) > 0 {
		label := func(id string) string {
			if s.Cfg.IsNative(id) {
				return ""
			}
			return s.Cfg.ResolveModel(id)
		}
		body = catalog.Rewrite(body, label, tpl, extras)
	}
	logf("[passthrough] %s -> %d (%d bytes)", r.URL.Path, resp.StatusCode, len(body))
	w.WriteHeader(resp.StatusCode)
	w.Write(body)
}

func isHopByHopHeader(k string) bool {
	switch strings.ToLower(k) {
	case "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade":
		return true
	default:
		return false
	}
}
