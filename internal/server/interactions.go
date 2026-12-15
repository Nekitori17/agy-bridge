package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"

	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
)

func (s *Server) handleInteractions(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "interactions" || rest == "interactions/" {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleCreateInteraction(w, r, raw)
		return
	}

	id := strings.TrimSuffix(strings.TrimPrefix(rest, "interactions/"), "/")
	switch r.Method {
	case http.MethodGet:
		if item, ok := s.interactions.get(id); ok {
			writeJSON(w, item.resp)
			return
		}
		key := s.anyUpstreamKey(r)
		if s.Cfg.UpstreamBase != "" && key != "" {
			resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/responses/"+id, "", nil, false)
			if err == nil {
				defer resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					gr, derr := openai.DecodeResponsesNonStream(resp.Body, "", s.Cfg.DropThoughts)
					if derr == nil {
						writeJSON(w, geminiResponseToInteraction(id, "", gr))
						return
					}
				}
			}
		}
		writeError(w, http.StatusNotFound, "interaction not found: "+id, "NOT_FOUND")
	case http.MethodDelete:
		existed := s.interactions.delete(id)
		key := s.anyUpstreamKey(r)
		if s.Cfg.UpstreamBase != "" && key != "" {
			resp, err := s.doUpstream(r.Context(), http.MethodDelete, key, "/responses/"+id, "", nil, false)
			if err == nil {
				if resp.StatusCode < 400 {
					existed = true
				}
				resp.Body.Close()
			}
		}
		if !existed {
			writeError(w, http.StatusNotFound, "interaction not found: "+id, "NOT_FOUND")
			return
		}
		writeJSON(w, map[string]any{})
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET or DELETE required", "INVALID_ARGUMENT")
	}
}

func (s *Server) handleCreateInteraction(w http.ResponseWriter, r *http.Request, raw []byte) {
	key := s.anyUpstreamKey(r)
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}
	var req gemini.InteractionRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	resolved := s.resolveEffectiveModel(r.Context(), key, req.Model)

	// Prefer native OpenAI /responses when configured or supported by upstream.
	if s.Cfg.UpstreamBase != "" && !s.Cfg.UseCompletionsAPI() {
		respBody := map[string]any{
			"model":  resolved,
			"input":  json.RawMessage(req.Input),
			"stream": req.Stream,
		}
		if len(openai.NonNullRaw(req.Input)) == 0 {
			respBody["input"] = " "
		}
		if req.SystemInstruction != "" {
			respBody["instructions"] = req.SystemInstruction
		}
		if req.PreviousInteractionID != "" {
			respBody["previous_response_id"] = req.PreviousInteractionID
		}
		if len(openai.NonNullRaw(req.Tools)) > 0 {
			respBody["tools"] = json.RawMessage(req.Tools)
		}
		if payload, err := json.Marshal(respBody); err == nil {
			resp, perr := s.postUpstream(r.Context(), key, "/responses", payload, req.Stream)
			if perr == nil {
				if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotImplemented {
					resp.Body.Close()
				} else {
					defer resp.Body.Close()
					if resp.StatusCode >= 400 {
						b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
						writeError(w, resp.StatusCode, string(b), gemini.HTTPStatusToGoogleStatus(resp.StatusCode))
						return
					}
					if req.Stream {
						s.pumpInteractionResponsesSSE(w, r, resp.Body, req.Model)
						return
					}
					rawResp, _ := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
					var rmeta struct {
						ID string `json:"id"`
					}
					_ = json.Unmarshal(rawResp, &rmeta)
					gr, derr := openai.DecodeResponsesNonStream(bytes.NewReader(rawResp), req.Model, s.Cfg.DropThoughts)
					if derr != nil {
						writeError(w, http.StatusBadGateway, "decode upstream: "+derr.Error(), "UNAVAILABLE")
						return
					}
					id := rmeta.ID
					if id == "" {
						id = newID("int_")
					}
					ir := geminiResponseToInteraction(id, req.Model, gr)
					ir.PreviousInteractionID = req.PreviousInteractionID
					s.interactions.put(id, &storedInteraction{resp: ir})
					writeJSON(w, ir)
					return
				}
			}
		}
	}

	// Fallback to /chat/completions using interactionStore for previous_interaction_id history.
	contents := []gemini.Content{}
	sys := req.SystemInstruction
	if req.PreviousInteractionID != "" {
		if prev, ok := s.interactions.get(req.PreviousInteractionID); ok {
			contents = append(contents, prev.history...)
			if sys == "" {
				sys = prev.system
			}
		}
	}
	userContents := parseInteractionInput(req.Input)
	contents = append(contents, userContents...)

	g := gemini.Request{
		Contents: contents,
	}
	if sys != "" {
		g.SystemInstruction = &gemini.Content{Role: "system", Parts: []gemini.Part{{Text: sys}}}
	}
	if len(openai.NonNullRaw(req.GenerationConfig)) > 0 {
		var gc gemini.GenerationConfig
		if json.Unmarshal(req.GenerationConfig, &gc) == nil {
			g.GenerationConfig = &gc
		}
	}

	if req.Stream {
		payload, err := openai.BuildChatRequest(g, resolved, true, s.Cfg.MaxOutputTokens)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
			return
		}
		resp, err := s.postUpstream(r.Context(), key, "/chat/completions", payload, true)
		if err != nil {
			writeError(w, http.StatusBadGateway, "upstream: "+err.Error(), "UNAVAILABLE")
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode >= 400 {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
			writeError(w, resp.StatusCode, string(b), gemini.HTTPStatusToGoogleStatus(resp.StatusCode))
			return
		}
		flusher, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		acc := openai.NewAccum()
		acc.DropThoughts = s.Cfg.DropThoughts
		_ = openai.PumpChatStream(resp.Body, acc, func(parts []gemini.Part, finish string, usage *gemini.Usage) {
			for _, p := range parts {
				if p.Text != "" && !p.Thought {
					b, _ := json.Marshal(map[string]any{"event_type": "content.delta", "delta": map[string]any{"type": "text", "text": p.Text}})
					_, _ = w.Write([]byte("data: " + string(b) + "\r\n\r\n"))
					if flusher != nil {
						flusher.Flush()
					}
				}
			}
		})
		doneB, _ := json.Marshal(map[string]any{"event_type": "interaction.complete"})
		_, _ = w.Write([]byte("data: " + string(doneB) + "\r\n\r\n"))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	gr, status, msg := s.runNonStreamGeneration(r, key, req.Model, g)
	if status != 0 {
		writeError(w, status, msg, gemini.HTTPStatusToGoogleStatus(status))
		return
	}
	id := newID("int_")
	ir := geminiResponseToInteraction(id, req.Model, gr)
	ir.PreviousInteractionID = req.PreviousInteractionID
	var nextHist []gemini.Content
	nextHist = append(nextHist, contents...)
	if len(gr.Candidates) > 0 {
		nextHist = append(nextHist, gr.Candidates[0].Content)
	}
	s.interactions.put(id, &storedInteraction{resp: ir, history: nextHist, system: sys})
	writeJSON(w, ir)
}

func (s *Server) pumpInteractionResponsesSSE(w http.ResponseWriter, r *http.Request, body io.Reader, model string) {
	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	acc := openai.NewAccum()
	acc.DropThoughts = s.Cfg.DropThoughts
	_ = openai.PumpResponsesStream(body, acc, func(parts []gemini.Part, finish string, usage *gemini.Usage) {
		for _, p := range parts {
			if p.Text != "" && !p.Thought {
				b, _ := json.Marshal(map[string]any{"event_type": "content.delta", "delta": map[string]any{"type": "text", "text": p.Text}})
				_, _ = w.Write([]byte("data: " + string(b) + "\r\n\r\n"))
				if flusher != nil {
					flusher.Flush()
				}
			}
		}
	})
	doneB, _ := json.Marshal(map[string]any{"event_type": "interaction.complete", "model": model})
	_, _ = w.Write([]byte("data: " + string(doneB) + "\r\n\r\n"))
	if flusher != nil {
		flusher.Flush()
	}
}

func parseInteractionInput(raw json.RawMessage) []gemini.Content {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	var s string
	if json.Unmarshal(trimmed, &s) == nil {
		return []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: s}}}}
	}
	var turns []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
		Text    string          `json:"text"`
		Type    string          `json:"type"`
	}
	if json.Unmarshal(trimmed, &turns) == nil {
		var out []gemini.Content
		for _, t := range turns {
			role := t.Role
			if role == "" {
				role = "user"
			}
			if t.Text != "" {
				out = append(out, gemini.Content{Role: role, Parts: []gemini.Part{{Text: t.Text}}})
				continue
			}
			var cs string
			if json.Unmarshal(t.Content, &cs) == nil && cs != "" {
				out = append(out, gemini.Content{Role: role, Parts: []gemini.Part{{Text: cs}}})
			}
		}
		return out
	}
	return []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: string(trimmed)}}}}
}

func geminiResponseToInteraction(id, model string, gr gemini.Response) gemini.InteractionResponse {
	var outputs []map[string]any
	if len(gr.Candidates) > 0 {
		for _, p := range gr.Candidates[0].Content.Parts {
			switch {
			case p.Thought && p.Text != "":
				outputs = append(outputs, map[string]any{"type": "thought", "summary": []map[string]any{{"type": "text", "text": p.Text}}})
			case p.Text != "":
				outputs = append(outputs, map[string]any{"type": "text", "text": p.Text})
			case p.FunctionCall != nil:
				outputs = append(outputs, map[string]any{"type": "function_call", "id": p.FunctionCall.ID, "name": p.FunctionCall.Name, "arguments": p.FunctionCall.Args})
			case p.InlineData != nil:
				outputs = append(outputs, map[string]any{"type": "image", "mime_type": p.InlineData.MimeType, "data": p.InlineData.Data})
			}
		}
	}
	var usage map[string]any
	if gr.UsageMetadata != nil {
		usage = map[string]any{
			"total_input_tokens":  gr.UsageMetadata.PromptTokenCount,
			"total_output_tokens": gr.UsageMetadata.CandidatesTokenCount,
			"total_tokens":        gr.UsageMetadata.TotalTokenCount,
		}
	}
	now := time.Now().UTC().Format(time.RFC3339)
	return gemini.InteractionResponse{
		ID:        id,
		Model:     model,
		Status:    "completed",
		Outputs:   outputs,
		Usage:     usage,
		CreatedAt: now,
		UpdatedAt: now,
	}
}

// handleOpenAIPassthrough proxies /{ver}/openai/* directly to the configured OpenAI upstream.
func (s *Server) handleOpenAIPassthrough(w http.ResponseWriter, r *http.Request, subpath string) {
	if s.Cfg.UpstreamBase == "" {
		writeError(w, http.StatusBadGateway, "UPSTREAM_BASE is not configured", "UNAVAILABLE")
		return
	}
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	key := s.anyUpstreamKey(r)

	if len(raw) > 0 && strings.Contains(strings.ToLower(r.Header.Get("Content-Type")), "application/json") {
		var body map[string]json.RawMessage
		if json.Unmarshal(raw, &body) == nil {
			if rawModel, has := body["model"]; has {
				var m string
				if json.Unmarshal(rawModel, &m) == nil && m != "" {
					resolved := s.resolveEffectiveModel(r.Context(), key, m)
					if b, err := json.Marshal(resolved); err == nil {
						body["model"] = b
						if nb, merr := json.Marshal(body); merr == nil {
							raw = nb
						}
					}
				}
			}
		}
	}

	if subpath == "" {
		subpath = "/"
	}
	target := s.Cfg.UpstreamBase + subpath
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}
	var bodyReader io.Reader
	if len(raw) > 0 {
		bodyReader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(r.Context(), r.Method, target, bodyReader)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error(), "INTERNAL")
		return
	}
	if ct := r.Header.Get("Content-Type"); ct != "" {
		req.Header.Set("Content-Type", ct)
	}
	if acc := r.Header.Get("Accept"); acc != "" {
		req.Header.Set("Accept", acc)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}

	resp, err := s.Client.Do(req)
	if err != nil {
		writeError(w, http.StatusBadGateway, "upstream: "+err.Error(), "UNAVAILABLE")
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
	w.WriteHeader(resp.StatusCode)
	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	if isSSE {
		flusher, _ := w.(http.Flusher)
		buf := make([]byte, 32*1024)
		for {
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				_, _ = w.Write(buf[:n])
				if flusher != nil {
					flusher.Flush()
				}
			}
			if rerr != nil {
				break
			}
		}
		return
	}
	_, _ = io.Copy(w, resp.Body)
}
