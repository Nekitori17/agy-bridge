package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
)

func (s *Server) serveSpeech(
	w http.ResponseWriter,
	r *http.Request,
	key string,
	requestedModel string,
	resolvedModel string,
	g gemini.Request,
	wrap func(gemini.Response) any,
) {
	payload, mimeType, err := openai.BuildSpeechRequest(g, resolvedModel)
	if err != nil {
		writeError(w, http.StatusBadRequest, "translate speech: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	resp, err := s.postUpstream(r.Context(), key, "/audio/speech", payload, false)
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
	audioBytes, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		writeError(w, http.StatusBadGateway, "read audio: "+err.Error(), "UNAVAILABLE")
		return
	}
	gr := gemini.Response{
		ModelVersion: requestedModel,
		Candidates: []gemini.Candidate{{
			Index:        0,
			FinishReason: "STOP",
			Content: gemini.Content{
				Role: "model",
				Parts: []gemini.Part{{
					InlineData: &gemini.Blob{
						MimeType: mimeType,
						Data:     base64.StdEncoding.EncodeToString(audioBytes),
					},
				}},
			},
		}},
	}
	if wrap != nil {
		writeJSON(w, wrap(gr))
		return
	}
	writeJSON(w, gr)
}

func (s *Server) handlePredict(w http.ResponseWriter, r *http.Request, key, modelPart string, longRunning bool, raw []byte) {
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}
	var req gemini.PredictRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	resolved := s.resolveEffectiveModel(r.Context(), key, modelPart)
	payload, err := openai.BuildImageGenRequest(req, resolved)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
		return
	}

	resp, err := s.postUpstream(r.Context(), key, "/images/generations", payload, false)
	if err != nil {
		writeError(w, http.StatusBadGateway, "upstream: "+err.Error(), "UNAVAILABLE")
		return
	}
	defer func() {
		if resp != nil && resp.Body != nil {
			resp.Body.Close()
		}
	}()

	currentPayload := payload
	for attempt := 0; attempt < 3 && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnprocessableEntity); attempt++ {
		origCode := resp.StatusCode
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		nextPayload, changed, _ := openai.StripUnsupportedParams(currentPayload, b)
		resp.Body.Close()
		resp = nil
		if !changed {
			writeError(w, origCode, string(b), gemini.HTTPStatusToGoogleStatus(origCode))
			return
		}
		retry, rerr := s.postUpstream(r.Context(), key, "/images/generations", nextPayload, false)
		if rerr != nil {
			writeError(w, http.StatusBadGateway, "upstream: "+rerr.Error(), "UNAVAILABLE")
			return
		}
		resp = retry
		currentPayload = nextPayload
	}

	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		writeError(w, resp.StatusCode, string(b), gemini.HTTPStatusToGoogleStatus(resp.StatusCode))
		return
	}

	mimeType := "image/png"
	if req.Parameters != nil {
		if outOpts, ok := req.Parameters["outputOptions"].(map[string]any); ok {
			if mt, ok := outOpts["mimeType"].(string); ok && mt != "" {
				mimeType = mt
			}
		}
	}
	pr, err := openai.DecodeImageGenResponse(resp.Body, mimeType)
	if err != nil {
		writeError(w, http.StatusBadGateway, "decode upstream: "+err.Error(), "UNAVAILABLE")
		return
	}

	if !longRunning {
		writeJSON(w, pr)
		return
	}

	opName := "models/" + modelPart + "/operations/" + newID("op_")
	respBytes, _ := json.Marshal(map[string]any{
		"@type":       "type.googleapis.com/google.ai.generativelanguage.v1beta.PredictLongRunningResponse",
		"predictions": pr.Predictions,
	})
	op := gemini.Operation{
		Name:     opName,
		Done:     true,
		Response: respBytes,
	}
	s.operations.put(opName, op, nil, nil)
	writeJSON(w, op)
}

func (s *Server) handleGenerateAnswer(w http.ResponseWriter, r *http.Request, key, modelPart string, raw []byte) {
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}
	var req gemini.GenerateAnswerRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	var ctxParts []string
	if req.InlinePassages != nil {
		for _, p := range req.InlinePassages.Passages {
			if p.Content == nil {
				continue
			}
			var sb strings.Builder
			for _, pt := range p.Content.Parts {
				if pt.Text != "" {
					openai.AppendNote(&sb, pt.Text)
				}
			}
			if sb.Len() > 0 {
				ctxParts = append(ctxParts, fmt.Sprintf("[%s] %s", p.ID, sb.String()))
			}
		}
	}
	if req.SemanticRetriever != nil && req.SemanticRetriever.Source != "" {
		qText := ""
		if req.SemanticRetriever.Query != nil {
			for _, pt := range req.SemanticRetriever.Query.Parts {
				if pt.Text != "" {
					qText += pt.Text + " "
				}
			}
		}
		if qText == "" && len(req.Contents) > 0 {
			for _, pt := range req.Contents[len(req.Contents)-1].Parts {
				if pt.Text != "" {
					qText += pt.Text + " "
				}
			}
		}
		if chunks, err := s.queryCorpusInternal(r.Context(), key, req.SemanticRetriever.Source, strings.TrimSpace(qText), req.SemanticRetriever.MaxChunksCount); err == nil {
			for _, rc := range chunks {
				if rc.ChunkRelevanceScore >= req.SemanticRetriever.MinimumRelevanceScore {
					ctxParts = append(ctxParts, fmt.Sprintf("[%s] %s", rc.Chunk.Name, rc.Chunk.Data.StringValue))
				}
			}
		}
	}

	sysText := "Answer the user's question grounded strictly in the provided passages."
	if req.AnswerStyle != "" {
		sysText += " Answer style: " + req.AnswerStyle + "."
	}
	if len(ctxParts) > 0 {
		sysText += "\n\nGrounding passages:\n" + strings.Join(ctxParts, "\n")
	}

	g := gemini.Request{
		Contents:          req.Contents,
		SystemInstruction: &gemini.Content{Role: "system", Parts: []gemini.Part{{Text: sysText}}},
		GenerationConfig:  &gemini.GenerationConfig{Temperature: req.Temperature},
	}

	resolved := s.resolveEffectiveModel(r.Context(), key, modelPart)
	mode, ep := s.selectUpstreamMode(modelPart, resolved)
	var payload []byte
	var err error
	switch mode {
	case modeResponses:
		payload, err = openai.BuildResponsesRequest(g, resolved, false, s.Cfg.MaxOutputTokens)
	case modeCompletions:
		payload, err = openai.BuildCompletionsRequest(g, resolved, false, s.Cfg.MaxOutputTokens)
	default:
		payload, err = openai.BuildChatRequest(g, resolved, false, s.Cfg.MaxOutputTokens)
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "translate: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	resp, err := s.postUpstream(r.Context(), key, ep, payload, false)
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
	var gr gemini.Response
	switch mode {
	case modeResponses:
		gr, err = openai.DecodeResponsesNonStream(resp.Body, modelPart, s.Cfg.DropThoughts)
	case modeCompletions:
		gr, err = openai.DecodeCompletionsNonStream(resp.Body, modelPart, s.Cfg.DropThoughts)
	default:
		gr, err = openai.DecodeChatNonStream(resp.Body, modelPart, s.Cfg.DropThoughts)
	}
	if err != nil {
		writeError(w, http.StatusBadGateway, "decode upstream: "+err.Error(), "UNAVAILABLE")
		return
	}
	var cand *gemini.Candidate
	if len(gr.Candidates) > 0 {
		cand = &gr.Candidates[0]
	}
	writeJSON(w, gemini.GenerateAnswerResponse{
		Answer:                cand,
		AnswerableProbability: 1.0,
	})
}

func (s *Server) handleLegacyModelAction(w http.ResponseWriter, r *http.Request, key, modelPart, action string, raw []byte) {
	switch action {
	case "countTextTokens":
		writeJSON(w, map[string]any{"tokenCount": gemini.EstimateTokens(raw)})
		return
	case "countMessageTokens":
		writeJSON(w, map[string]any{"tokenCount": gemini.EstimateTokens(raw)})
		return
	case "embedText":
		if key == "" {
			writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
			return
		}
		var req gemini.EmbedTextRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		resolved := s.resolveEffectiveModel(r.Context(), key, modelPart)
		out, status, msg := s.callEmbeddings(r.Context(), key, []gemini.EmbedContentRequest{{
			Content: &gemini.Content{Parts: []gemini.Part{{Text: req.Text}}},
		}}, resolved, false)
		if status != 0 {
			writeError(w, status, msg, gemini.HTTPStatusToGoogleStatus(status))
			return
		}
		var vals []float64
		if m, ok := out.(map[string]any); ok {
			if emb, ok := m["embedding"].(gemini.ContentEmbedding); ok {
				vals = emb.Values
			}
		}
		writeJSON(w, map[string]any{"embedding": map[string]any{"value": vals}})
		return
	case "batchEmbedText":
		if key == "" {
			writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
			return
		}
		var req gemini.BatchEmbedTextRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		reqs := make([]gemini.EmbedContentRequest, 0, len(req.Texts)+len(req.Requests))
		for _, t := range req.Texts {
			reqs = append(reqs, gemini.EmbedContentRequest{Content: &gemini.Content{Parts: []gemini.Part{{Text: t}}}})
		}
		for _, er := range req.Requests {
			reqs = append(reqs, gemini.EmbedContentRequest{Content: &gemini.Content{Parts: []gemini.Part{{Text: er.Text}}}})
		}
		resolved := s.resolveEffectiveModel(r.Context(), key, modelPart)
		out, status, msg := s.callEmbeddings(r.Context(), key, reqs, resolved, true)
		if status != 0 {
			writeError(w, status, msg, gemini.HTTPStatusToGoogleStatus(status))
			return
		}
		var wrapped []map[string]any
		if m, ok := out.(map[string]any); ok {
			if embs, ok := m["embeddings"].([]gemini.ContentEmbedding); ok {
				for _, e := range embs {
					wrapped = append(wrapped, map[string]any{"value": e.Values})
				}
			}
		}
		writeJSON(w, map[string]any{"embeddings": wrapped})
		return
	case "generateText":
		if key == "" {
			writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
			return
		}
		var req gemini.GenerateTextRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		g := gemini.Request{
			Contents: []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: req.Prompt.Text}}}},
			GenerationConfig: &gemini.GenerationConfig{
				CandidateCount:  req.CandidateCount,
				MaxOutputTokens: req.MaxOutputTokens,
				Temperature:     req.Temperature,
				TopP:            req.TopP,
				TopK:            req.TopK,
				StopSequences:   req.StopSequences,
			},
		}
		gr, status, msg := s.runNonStreamGeneration(r, key, modelPart, g)
		if status != 0 {
			writeError(w, status, msg, gemini.HTTPStatusToGoogleStatus(status))
			return
		}
		cands := make([]gemini.TextCompletion, 0, len(gr.Candidates))
		for _, c := range gr.Candidates {
			cands = append(cands, gemini.TextCompletion{Output: joinCandidateText(c)})
		}
		writeJSON(w, gemini.GenerateTextResponse{Candidates: cands})
		return
	case "generateMessage":
		if key == "" {
			writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
			return
		}
		var req gemini.GenerateMessageRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		var contents []gemini.Content
		for _, m := range req.Prompt.Messages {
			role := "user"
			if m.Author == "1" || strings.EqualFold(m.Author, "assistant") || strings.EqualFold(m.Author, "model") {
				role = "model"
			}
			contents = append(contents, gemini.Content{Role: role, Parts: []gemini.Part{{Text: m.Content}}})
		}
		g := gemini.Request{
			Contents: contents,
			GenerationConfig: &gemini.GenerationConfig{
				CandidateCount: req.CandidateCount,
				Temperature:    req.Temperature,
				TopP:           req.TopP,
				TopK:           req.TopK,
			},
		}
		if req.Prompt.Context != "" {
			g.SystemInstruction = &gemini.Content{Role: "system", Parts: []gemini.Part{{Text: req.Prompt.Context}}}
		}
		gr, status, msg := s.runNonStreamGeneration(r, key, modelPart, g)
		if status != 0 {
			writeError(w, status, msg, gemini.HTTPStatusToGoogleStatus(status))
			return
		}
		cands := make([]gemini.LegacyMessage, 0, len(gr.Candidates))
		for _, c := range gr.Candidates {
			cands = append(cands, gemini.LegacyMessage{Author: "1", Content: joinCandidateText(c)})
		}
		writeJSON(w, gemini.GenerateMessageResponse{Candidates: cands, Messages: req.Prompt.Messages})
		return
	}
}

func (s *Server) runNonStreamGeneration(r *http.Request, key, requestedModel string, g gemini.Request) (gemini.Response, int, string) {
	resolved := s.resolveEffectiveModel(r.Context(), key, requestedModel)
	mode, ep := s.selectUpstreamMode(requestedModel, resolved)
	var payload []byte
	var err error
	switch mode {
	case modeResponses:
		payload, err = openai.BuildResponsesRequest(g, resolved, false, s.Cfg.MaxOutputTokens)
	case modeCompletions:
		payload, err = openai.BuildCompletionsRequest(g, resolved, false, s.Cfg.MaxOutputTokens)
	default:
		payload, err = openai.BuildChatRequest(g, resolved, false, s.Cfg.MaxOutputTokens)
	}
	if err != nil {
		return gemini.Response{}, http.StatusBadRequest, err.Error()
	}
	resp, err := s.postUpstream(r.Context(), key, ep, payload, false)
	if err != nil {
		return gemini.Response{}, http.StatusBadGateway, err.Error()
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return gemini.Response{}, resp.StatusCode, string(b)
	}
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
		return gemini.Response{}, http.StatusBadGateway, err.Error()
	}
	return gr, 0, ""
}

func joinCandidateText(c gemini.Candidate) string {
	var sb strings.Builder
	for _, p := range c.Content.Parts {
		if p.Text != "" && !p.Thought {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}
