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

func (s *Server) doUpstream(ctx context.Context, method, key, endpoint, contentType string, payload []byte, stream bool) (*http.Response, error) {
	var bodyReader io.Reader
	if len(payload) > 0 {
		bodyReader = bytes.NewReader(payload)
	}
	req, err := http.NewRequestWithContext(ctx, method, s.Cfg.UpstreamBase+endpoint, bodyReader)
	if err != nil {
		return nil, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return s.Client.Do(req)
}

func (s *Server) postUpstream(ctx context.Context, key, endpoint string, payload []byte, stream bool) (*http.Response, error) {
	return s.doUpstream(ctx, http.MethodPost, key, endpoint, "application/json", payload, stream)
}

func (s *Server) fetchUpstreamModels(ctx context.Context, key string) ([]gemini.UpstreamModelMeta, error) {
	if s.Cfg.UpstreamBase == "" {
		return nil, nil
	}
	cacheKey := s.Cfg.UpstreamBase + "|" + key
	if cached, ok := s.modelsCache.get(cacheKey); ok {
		return cached, nil
	}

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
		s.modelsCache.set(cacheKey, nil, 30*time.Second)
		return nil, nil
	}
	models, err := openai.DecodeModels(resp.Body)
	if err != nil {
		return nil, err
	}

	s.modelsCache.set(cacheKey, models, 30*time.Second)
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
	q := r.URL.Query()
	page, nextToken := paginateSlice(out, q.Get("pageSize"), q.Get("pageToken"), 200)
	res := map[string]any{"models": page}
	if nextToken != "" {
		res["nextPageToken"] = nextToken
	}
	writeJSON(w, res)
}

func (s *Server) resolveEffectiveModel(ctx context.Context, key, requestedModel string) string {
	clean := strings.TrimPrefix(strings.TrimSpace(requestedModel), "models/")
	if clean != "" {
		stripped := config.StripModelSuffixes(clean)
		if _, explicit := s.Cfg.ModelMap[clean]; !explicit && s.Cfg.CatalogSyncUpstream && s.Cfg.UpstreamBase != "" {
			if upstream, err := s.fetchUpstreamModels(ctx, key); err == nil {
				for _, m := range upstream {
					if m.ID == clean {
						return clean
					}
				}
				if stripped != clean {
					for _, m := range upstream {
						if m.ID == stripped {
							return stripped
						}
					}
				}
			}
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
	upstream, _ := s.fetchUpstreamModels(r.Context(), key)
	for i := range upstream {
		if upstream[i].ID == modelPart {
			m := upstream[i]
			meta = &m
			break
		}
	}
	if meta == nil && s.Cfg.UpstreamBase != "" && modelPart != "" {
		cctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		resp, err := s.doUpstream(cctx, http.MethodGet, key, "/models/"+modelPart, "", nil, false)
		cancel()
		if err == nil {
			if resp.StatusCode == http.StatusOK {
				if m, derr := openai.DecodeSingleModel(resp.Body); derr == nil && m.ID != "" {
					meta = &m
				}
			}
			resp.Body.Close()
		}
	}
	if meta == nil && resolved != "" && resolved != modelPart {
		for i := range upstream {
			if upstream[i].ID == resolved {
				m := upstream[i]
				meta = &m
				break
			}
		}
		if meta == nil && s.Cfg.UpstreamBase != "" {
			cctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
			resp, err := s.doUpstream(cctx, http.MethodGet, key, "/models/"+resolved, "", nil, false)
			cancel()
			if err == nil {
				if resp.StatusCode == http.StatusOK {
					if m, derr := openai.DecodeSingleModel(resp.Body); derr == nil && m.ID != "" {
						meta = &m
					}
				}
				resp.Body.Close()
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

	resolvedModels := make([]string, len(reqs))
	homogeneous := true
	firstModel := s.resolveEffectiveModel(r.Context(), key, targetModel)
	firstDims := reqs[0].OutputDimensionality
	for i := range reqs {
		rm := firstModel
		if reqs[i].Model != "" {
			rm = s.resolveEffectiveModel(r.Context(), key, strings.TrimPrefix(reqs[i].Model, "models/"))
		}
		resolvedModels[i] = rm
		if rm != firstModel || reqs[i].OutputDimensionality != firstDims {
			homogeneous = false
		}
	}

	if !batch || homogeneous {
		out, status, errMsg := s.callEmbeddings(r.Context(), key, reqs, firstModel, batch)
		if status != 0 {
			writeError(w, status, errMsg, gemini.HTTPStatusToGoogleStatus(status))
			return
		}
		writeJSON(w, out)
		return
	}

	all := make([]gemini.ContentEmbedding, 0, len(reqs))
	for i := range reqs {
		out, status, errMsg := s.callEmbeddings(r.Context(), key, []gemini.EmbedContentRequest{reqs[i]}, resolvedModels[i], false)
		if status != 0 {
			writeError(w, status, errMsg, gemini.HTTPStatusToGoogleStatus(status))
			return
		}
		if m, ok := out.(map[string]any); ok {
			if emb, ok := m["embedding"].(gemini.ContentEmbedding); ok {
				all = append(all, emb)
			}
		}
	}
	writeJSON(w, map[string]any{"embeddings": all})
}

func (s *Server) callEmbeddings(ctx context.Context, key string, reqs []gemini.EmbedContentRequest, resolved string, batch bool) (any, int, string) {
	payload, err := openai.BuildEmbeddingRequest(reqs, resolved)
	if err != nil {
		return nil, http.StatusBadRequest, "translate: " + err.Error()
	}

	resp, err := s.postUpstream(ctx, key, "/embeddings", payload, false)
	if err != nil {
		return nil, http.StatusBadGateway, "upstream: " + err.Error()
	}
	defer func() {
		if resp != nil && resp.Body != nil {
			resp.Body.Close()
		}
	}()

	currentPayload := payload
	for attempt := 0; attempt < 3 && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnprocessableEntity); attempt++ {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		nextPayload, changed, _ := openai.StripUnsupportedParams(currentPayload, b)
		resp.Body.Close()
		resp = nil
		if !changed {
			return nil, respCodeOr(http.StatusBadRequest), string(b)
		}
		retry, rerr := s.postUpstream(ctx, key, "/embeddings", nextPayload, false)
		if rerr != nil {
			return nil, http.StatusBadGateway, "upstream: " + rerr.Error()
		}
		resp = retry
		currentPayload = nextPayload
	}

	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return nil, resp.StatusCode, string(b)
	}

	out, err := openai.DecodeEmbeddingResponse(resp.Body, batch)
	if err != nil {
		return nil, http.StatusBadGateway, "decode upstream: " + err.Error()
	}
	return out, 0, ""
}

func respCodeOr(def int) int { return def }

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
	if err := s.expandCachedContent(&g); err != nil {
		writeError(w, http.StatusNotFound, err.Error(), "NOT_FOUND")
		return
	}
	s.resolveRequestFiles(r.Context(), key, &g)

	resolvedModel := s.resolveEffectiveModel(r.Context(), key, requestedModel)
	if wantsAudioOnly(g.GenerationConfig) {
		s.serveSpeech(w, r, key, requestedModel, resolvedModel, g, wrap)
		return
	}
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
	for attempt := 0; attempt < 6 && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnprocessableEntity); attempt++ {
		origCode := resp.StatusCode
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		nextPayload, changed, note := openai.StripUnsupportedParams(currentPayload, b)
		resp.Body.Close()
		resp = nil
		if !changed {
			writeError(w, origCode, string(b), gemini.HTTPStatusToGoogleStatus(origCode))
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
		if ra := resp.Header.Get("Retry-After"); ra != "" {
			w.Header().Set("Retry-After", ra)
		}
		writeError(w, resp.StatusCode, string(b), gemini.HTTPStatusToGoogleStatus(resp.StatusCode))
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

	sseMode := ce != nil ||
		strings.EqualFold(r.URL.Query().Get("alt"), "sse") ||
		strings.Contains(strings.ToLower(r.Header.Get("Accept")), "text/event-stream")

	flusher, _ := w.(http.Flusher)
	if sseMode {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		if r.ProtoMajor == 1 {
			w.Header().Set("Connection", "keep-alive")
		}
	} else {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-cache")
	}
	w.WriteHeader(http.StatusOK)
	if !sseMode {
		_, _ = w.Write([]byte("["))
	}
	if flusher != nil {
		flusher.Flush()
	}

	var respBody io.Reader = resp.Body
	var debugBuf limitedBuffer
	debugBuf.max = 4 << 20
	if s.Cfg.Debug {
		dumpDebugResponse(nil)
		logf("%supstream %d content-type=%q", prefix, resp.StatusCode, resp.Header.Get("Content-Type"))
		respBody = io.TeeReader(resp.Body, &debugBuf)
		defer func() {
			dumpDebugResponse(debugBuf.Bytes())
		}()
	}

	jsonFirst := true
	writeFrame := func(parts []gemini.Part, finish string, usage *gemini.Usage) {
		if sseMode {
			if frame, ok := sseFrame(parts, finish, usage, requestedModel, wrap); ok {
				_, _ = w.Write(frame)
				if flusher != nil {
					flusher.Flush()
				}
			}
			return
		}
		if frame, ok := jsonFrame(parts, finish, usage, requestedModel, wrap); ok {
			if !jsonFirst {
				_, _ = w.Write([]byte(",\n"))
			}
			jsonFirst = false
			_, _ = w.Write(frame)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}

	// If an upstream ignores stream=true and replies with application/json, decode as non-stream.
	upstreamCT := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(upstreamCT, "application/json") && !strings.Contains(upstreamCT, "text/event-stream") {
		var gr gemini.Response
		switch mode {
		case modeResponses:
			gr, err = openai.DecodeResponsesNonStream(respBody, requestedModel, s.Cfg.DropThoughts)
		case modeCompletions:
			gr, err = openai.DecodeCompletionsNonStream(respBody, requestedModel, s.Cfg.DropThoughts)
		default:
			gr, err = openai.DecodeChatNonStream(respBody, requestedModel, s.Cfg.DropThoughts)
		}
		if err != nil {
			if sseMode {
				_, _ = w.Write(sseErrorFrame(http.StatusBadGateway, err.Error(), "UNAVAILABLE"))
			} else {
				_, _ = w.Write([]byte("]"))
			}
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
		if len(gr.Candidates) > 0 {
			writeFrame(gr.Candidates[0].Content.Parts, gr.Candidates[0].FinishReason, gr.UsageMetadata)
		} else {
			writeFrame(nil, "STOP", gr.UsageMetadata)
		}
		if !sseMode {
			_, _ = w.Write([]byte("]"))
			if flusher != nil {
				flusher.Flush()
			}
		}
		return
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
		if sseMode {
			_, _ = w.Write(sseErrorFrame(http.StatusBadGateway, streamErr.Error(), "UNAVAILABLE"))
		} else {
			_, _ = w.Write([]byte("]"))
		}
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
	if !sseMode {
		_, _ = w.Write([]byte("]"))
		if flusher != nil {
			flusher.Flush()
		}
	}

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

type limitedBuffer struct {
	buf bytes.Buffer
	max int
}

func (l *limitedBuffer) Write(p []byte) (int, error) {
	if l.max > 0 && l.buf.Len() < l.max {
		remain := l.max - l.buf.Len()
		if len(p) > remain {
			_, _ = l.buf.Write(p[:remain])
		} else {
			_, _ = l.buf.Write(p)
		}
	}
	return len(p), nil
}

func (l *limitedBuffer) Bytes() []byte {
	return l.buf.Bytes()
}

func wantsAudioOnly(gc *gemini.GenerationConfig) bool {
	if gc == nil || len(gc.ResponseModalities) == 0 {
		return false
	}
	hasAudio, hasText := false, false
	for _, m := range gc.ResponseModalities {
		switch strings.ToUpper(strings.TrimSpace(m)) {
		case "AUDIO":
			hasAudio = true
		case "TEXT":
			hasText = true
		}
	}
	return hasAudio && !hasText
}
