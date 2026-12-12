package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"agy-bridge/internal/catalog"
	"agy-bridge/internal/config"
	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
)

type upstreamMode int

const (
	modeChat upstreamMode = iota
	modeResponses
	modeCompletions
)

func (s *Server) selectUpstreamMode(requestedModel, resolvedModel string) (upstreamMode, string) {
	if s.Cfg.UseResponsesAPI(requestedModel, resolvedModel) {
		return modeResponses, "/responses"
	}
	if s.Cfg.UseCompletionsAPI() {
		return modeCompletions, "/completions"
	}
	return modeChat, "/chat/completions"
}

func (s *Server) postUpstream(ctx context.Context, key, endpoint string, payload []byte, stream bool) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.Cfg.UpstreamBase+endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+key)
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return s.Client.Do(req)
}

func (s *Server) fetchUpstreamModels(ctx context.Context, key string) ([]gemini.UpstreamModelMeta, error) {
	if s.Cfg.UpstreamBase == "" {
		return nil, nil
	}
	cacheKey := s.Cfg.UpstreamBase + "|" + key
	now := time.Now()

	s.modelsCache.mu.Lock()
	if s.modelsCache.key == cacheKey && now.Before(s.modelsCache.expires) {
		cached := s.modelsCache.models
		s.modelsCache.mu.Unlock()
		return cached, nil
	}
	s.modelsCache.mu.Unlock()

	cctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(cctx, http.MethodGet, s.Cfg.UpstreamBase+"/models", nil)
	if err != nil {
		return nil, err
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}

	resp, err := s.Client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		s.modelsCache.mu.Lock()
		s.modelsCache.key = cacheKey
		s.modelsCache.expires = time.Now().Add(30 * time.Second)
		s.modelsCache.models = nil
		s.modelsCache.mu.Unlock()
		return nil, nil
	}
	models, err := openai.DecodeModels(resp.Body)
	if err != nil {
		return nil, err
	}

	s.modelsCache.mu.Lock()
	s.modelsCache.key = cacheKey
	s.modelsCache.expires = time.Now().Add(30 * time.Second)
	s.modelsCache.models = models
	s.modelsCache.mu.Unlock()
	return models, nil
}

func (s *Server) anyUpstreamKey(r *http.Request) string {
	if s.Cfg.UpstreamKey != "" {
		return s.Cfg.UpstreamKey
	}
	if s.Cfg.CloudServerKey != "" {
		return s.Cfg.CloudServerKey
	}
	return callerKey(r)
}

func (s *Server) handleListModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "GET required", "INVALID_ARGUMENT")
		return
	}

	upstream, err := s.fetchUpstreamModels(r.Context(), s.anyUpstreamKey(r))
	if err != nil {
		logf("[models] upstream /models failed: %v", err)
	}

	seen := map[string]bool{}
	out := []gemini.Model{}
	add := func(id string, meta *gemini.UpstreamModelMeta) {
		id = strings.TrimPrefix(strings.TrimSpace(id), "models/")
		if id == "" || seen[id] {
			return
		}
		seen[id] = true
		out = append(out, gemini.BuildModel(id, s.Cfg.MaxOutputTokens, meta))
	}

	for i := range upstream {
		m := upstream[i]
		add(m.ID, &m)
	}
	if len(s.Cfg.ModelMap) > 0 {
		keys := make([]string, 0, len(s.Cfg.ModelMap))
		for k := range s.Cfg.ModelMap {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			add(k, nil)
		}
	}
	if s.Cfg.DefaultModel != "" {
		add(s.Cfg.DefaultModel, nil)
	}
	for _, ex := range catalog.ParseExtras(s.Cfg.CatalogExtra) {
		add(ex.ID, nil)
	}
	writeJSON(w, map[string]any{"models": out})
}

func (s *Server) resolveEffectiveModel(ctx context.Context, key, requestedModel string) string {
	clean := strings.TrimPrefix(strings.TrimSpace(requestedModel), "models/")
	if clean != "" {
		stripped := config.StripModelSuffixes(clean)
		if _, explicit := s.Cfg.ModelMap[clean]; !explicit && s.Cfg.CatalogSyncUpstream && s.Cfg.UpstreamBase != "" {
			s.modelsCache.mu.Lock()
			needsWarmup := s.modelsCache.expires.IsZero()
			s.modelsCache.mu.Unlock()
			if needsWarmup {
				_, _ = s.fetchUpstreamModels(ctx, key)
			}
			s.modelsCache.mu.Lock()
			for _, m := range s.modelsCache.models {
				if m.ID == clean {
					s.modelsCache.mu.Unlock()
					return clean
				}
			}
			if stripped != clean {
				for _, m := range s.modelsCache.models {
					if m.ID == stripped {
						s.modelsCache.mu.Unlock()
						return stripped
					}
				}
			}
			s.modelsCache.mu.Unlock()
		}
		if _, explicit := s.Cfg.ModelMap[clean]; !explicit {
			for _, ex := range catalog.ParseExtras(s.Cfg.CatalogExtra) {
				if ex.ID == clean {
					return clean
				}
				if stripped != clean && ex.ID == stripped {
					return stripped
				}
			}
		}
	}
	return s.Cfg.ResolveModel(requestedModel)
}

func (s *Server) handleGetModel(w http.ResponseWriter, r *http.Request, modelPart string) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "GET required", "INVALID_ARGUMENT")
		return
	}

	key := s.anyUpstreamKey(r)
	resolved := s.resolveEffectiveModel(r.Context(), key, modelPart)
	var meta *gemini.UpstreamModelMeta
	if upstream, err := s.fetchUpstreamModels(r.Context(), key); err == nil {
		for i := range upstream {
			if upstream[i].ID == resolved || upstream[i].ID == modelPart {
				m := upstream[i]
				meta = &m
				break
			}
		}
	}
	writeJSON(w, gemini.BuildModel(modelPart, s.Cfg.MaxOutputTokens, meta))
}

func (s *Server) handleEmbed(w http.ResponseWriter, r *http.Request, key, modelPart, action string, raw []byte) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
		return
	}
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key (set UPSTREAM_KEY or pass GEMINI_API_KEY)", "UNAUTHENTICATED")
		return
	}

	batch := action == "batchEmbedContents"
	var reqs []gemini.EmbedContentRequest
	if batch {
		var b gemini.BatchEmbedContentRequest
		if err := json.Unmarshal(raw, &b); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		if len(b.Requests) == 0 {
			writeError(w, http.StatusBadRequest, "batchEmbedContents requires at least one request", "INVALID_ARGUMENT")
			return
		}
		reqs = b.Requests
	} else {
		var single gemini.EmbedContentRequest
		if err := json.Unmarshal(raw, &single); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		reqs = []gemini.EmbedContentRequest{single}
	}

	targetModel := modelPart
	if targetModel == "" && reqs[0].Model != "" {
		targetModel = strings.TrimPrefix(reqs[0].Model, "models/")
	}
	resolved := s.resolveEffectiveModel(r.Context(), key, targetModel)

	payload, err := openai.BuildEmbeddingRequest(reqs, resolved)
	if err != nil {
		writeError(w, http.StatusBadRequest, "translate: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	resp, err := s.postUpstream(r.Context(), key, "/embeddings", payload, false)
	if err != nil {
		writeError(w, http.StatusBadGateway, "upstream: "+err.Error(), "UNAVAILABLE")
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		status := "INVALID_ARGUMENT"
		if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
			status = "PERMISSION_DENIED"
		}
		writeError(w, resp.StatusCode, string(b), status)
		return
	}

	out, err := openai.DecodeEmbeddingResponse(resp.Body, batch)
	if err != nil {
		writeError(w, http.StatusBadGateway, "decode upstream: "+err.Error(), "UNAVAILABLE")
		return
	}
	writeJSON(w, out)
}

func (s *Server) serveGeneration(
	w http.ResponseWriter,
	r *http.Request,
	key string,
	requestedModel string,
	g gemini.Request,
	stream bool,
	raw []byte,
	ce *gemini.CloudEnvelope,
	wrap func(gemini.Response) any,
) {
	resolvedModel := s.resolveEffectiveModel(r.Context(), key, requestedModel)
	mode, endpoint := s.selectUpstreamMode(requestedModel, resolvedModel)

	var (
		payload []byte
		err     error
	)
	switch mode {
	case modeResponses:
		payload, err = openai.BuildResponsesRequest(g, resolvedModel, stream, s.Cfg.MaxOutputTokens)
	case modeCompletions:
		payload, err = openai.BuildCompletionsRequest(g, resolvedModel, stream, s.Cfg.MaxOutputTokens)
	default:
		payload, err = openai.BuildChatRequest(g, resolvedModel, stream, s.Cfg.MaxOutputTokens)
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "translate: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	if s.Cfg.Debug {
		dumpDebug(ce, raw, payload)
		dumpDebugResponse(nil)
	}

	prefix := ""
	if ce != nil {
		prefix = "[cloud] "
		logf("[cloud] %s model=%s endpoint=%s -> upstream (stream=%v)", requestedModel, resolvedModel, endpoint, stream)
	}

	start := time.Now()
	resp, err := s.postUpstream(r.Context(), key, endpoint, payload, stream)
	if err != nil {
		if s.Cfg.Debug {
			dumpDebugResponse([]byte("upstream error: " + err.Error()))
		}
		writeError(w, http.StatusBadGateway, "upstream: "+err.Error(), "UNAVAILABLE")
		return
	}
	defer func() {
		if resp != nil && resp.Body != nil {
			resp.Body.Close()
		}
	}()

	currentPayload := payload
	for attempt := 0; attempt < 6 && resp.StatusCode == http.StatusBadRequest; attempt++ {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		nextPayload, changed, note := openai.StripUnsupportedParams(currentPayload, b)
		resp.Body.Close()
		resp = nil
		if !changed {
			writeError(w, http.StatusBadRequest, string(b), "INVALID_ARGUMENT")
			return
		}
		retry, rerr := s.postUpstream(r.Context(), key, endpoint, nextPayload, stream)
		if rerr != nil {
			writeError(w, http.StatusBadGateway, "upstream: "+rerr.Error(), "UNAVAILABLE")
			return
		}
		resp = retry
		currentPayload = nextPayload
		logf("%supstream rejected %s; retried cleanly", prefix, note)
	}

	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		if s.Cfg.Debug {
			dumpDebugResponse(fmt.Appendf(nil, "HTTP %d: %s", resp.StatusCode, b))
		}
		logf("%supstream %d: %s", prefix, resp.StatusCode, truncate(string(b), 500))
		status := "INVALID_ARGUMENT"
		if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
			status = "PERMISSION_DENIED"
		}
		writeError(w, resp.StatusCode, string(b), status)
		return
	}

	if !stream {
		var gr gemini.Response
		switch mode {
		case modeResponses:
			gr, err = openai.DecodeResponsesNonStream(resp.Body, requestedModel, s.Cfg.DropThoughts)
		case modeCompletions:
			gr, err = openai.DecodeCompletionsNonStream(resp.Body, requestedModel, s.Cfg.DropThoughts)
		default:
			gr, err = openai.DecodeChatNonStream(resp.Body, requestedModel, s.Cfg.DropThoughts)
		}
		if err != nil {
			writeError(w, http.StatusBadGateway, "decode upstream: "+err.Error(), "UNAVAILABLE")
			return
		}
		logf("%s%s model=%s nonstream %dms", prefix, requestedModel, resolvedModel, time.Since(start).Milliseconds())
		if wrap != nil {
			writeJSON(w, wrap(gr))
		} else {
			writeJSON(w, gr)
		}
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	if flusher != nil {
		flusher.Flush()
	}

	var respBody io.Reader = resp.Body
	var debugBuf bytes.Buffer
	if s.Cfg.Debug {
		dumpDebugResponse(nil)
		logf("%supstream %d content-type=%q", prefix, resp.StatusCode, resp.Header.Get("Content-Type"))
		respBody = io.TeeReader(resp.Body, &debugBuf)
		defer func() {
			dumpDebugResponse(debugBuf.Bytes())
		}()
	}

	writeFrame := func(parts []gemini.Part, finish string, usage *gemini.Usage) {
		if frame, ok := sseFrame(parts, finish, usage, requestedModel, wrap); ok {
			w.Write(frame)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}

	acc := openai.NewAccum()
	acc.DropThoughts = s.Cfg.DropThoughts
	tf := gemini.NewThinkFilter()
	var firstAt time.Time
	emit := func(parts []gemini.Part, finish string, usage *gemini.Usage) {
		filtered := gemini.SplitInlineParts(tf, parts, s.Cfg.DropThoughts)
		if firstAt.IsZero() && len(filtered) > 0 {
			firstAt = time.Now()
		}
		writeFrame(filtered, finish, usage)
	}

	var streamErr error
	switch mode {
	case modeResponses:
		streamErr = openai.PumpResponsesStream(respBody, acc, emit)
	case modeCompletions:
		streamErr = openai.PumpCompletionsStream(respBody, acc, emit)
	default:
		streamErr = openai.PumpChatStream(respBody, acc, emit)
	}
	if streamErr != nil {
		logf("%sstream error: %v", prefix, streamErr)
		w.Write(sseErrorFrame(http.StatusBadGateway, streamErr.Error(), "UNAVAILABLE"))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	if visible, thought := tf.Flush(); visible != "" || thought != "" {
		var tail []gemini.Part
		if thought != "" && !s.Cfg.DropThoughts {
			tail = append(tail, gemini.Part{Text: thought, Thought: true})
		}
		if visible != "" {
			tail = append(tail, gemini.Part{Text: visible})
		}
		writeFrame(tail, "", nil)
	}

	writeFrame(acc.ToolParts(), gemini.MapFinish(acc.Finish), acc.Usage)

	ttft := int64(-1)
	if !firstAt.IsZero() {
		ttft = firstAt.Sub(start).Milliseconds()
	}
	cached := 0
	if acc.Usage != nil {
		cached = acc.Usage.CachedContentTokenCount
	}
	logf("%s%s model=%s stream %dms ttft=%dms text=%d thoughts=%d tools=%d cached=%d",
		prefix, requestedModel, resolvedModel, time.Since(start).Milliseconds(), ttft,
		acc.Text.Len(), acc.Thought.Len(), len(acc.ToolOrder), cached)
}
