package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
)

func (s *Server) handleCreateBatch(w http.ResponseWriter, r *http.Request, key, modelPart, action string, raw []byte, ce *gemini.CloudEnvelope) {
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}
	isEmbed := action == "asyncBatchEmbedContent"

	var displayName, fileName string
	var chatReqs []gemini.InlinedBatchRequest
	var embedReqs []gemini.InlinedEmbedRequest

	if isEmbed {
		var req gemini.AsyncBatchEmbedContentRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		displayName = req.Batch.DisplayName
		fileName = req.Batch.InputConfig.FileName
		embedReqs = req.Batch.InputConfig.Requests.Requests
		if modelPart == "" && req.Batch.Model != "" {
			modelPart = strings.TrimPrefix(req.Batch.Model, "models/")
		}
	} else {
		var req gemini.BatchGenerateContentRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		displayName = req.Batch.DisplayName
		fileName = req.Batch.InputConfig.FileName
		chatReqs = req.Batch.InputConfig.Requests.Requests
		if modelPart == "" && req.Batch.Model != "" {
			modelPart = strings.TrimPrefix(req.Batch.Model, "models/")
		}
	}

	resolvedModel := s.resolveEffectiveModel(r.Context(), key, modelPart)
	if !isEmbed {
		for i := range chatReqs {
			_ = s.expandCachedContent(&chatReqs[i].Request)
			s.resolveRequestFiles(r.Context(), key, &chatReqs[i].Request)
			chatReqs[i].Request.Effort = gemini.ResolveEffort(modelPart, chatReqs[i].Request.GenerationConfig)
		}
	}

	var jsonl []byte
	var err error
	endpoint := "/v1/chat/completions"
	if isEmbed {
		endpoint = "/v1/embeddings"
		if len(embedReqs) > 0 {
			jsonl, err = openai.BuildBatchEmbedJSONL(embedReqs, resolvedModel)
		}
	} else {
		mode, ep := s.selectUpstreamMode(modelPart, resolvedModel)
		switch mode {
		case modeResponses:
			endpoint = "/v1/responses"
		case modeCompletions:
			endpoint = "/v1/completions"
		default:
			_ = ep
			endpoint = "/v1/chat/completions"
		}
		if len(chatReqs) > 0 {
			jsonl, err = openai.BuildBatchChatJSONL(chatReqs, resolvedModel, endpoint, s.Cfg.MaxOutputTokens)
		}
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "translate batch: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	var inputFileID string
	if fileName != "" {
		if sf, ok := s.files.get(fileName); ok {
			if sf.openAIFileID != "" {
				inputFileID = sf.openAIFileID
			} else if len(sf.data) > 0 {
				jsonl = sf.data
			}
		}
	}

	// Attempt OpenAI /batches when upstream supports /files + /batches.
	if inputFileID == "" && len(jsonl) > 0 && s.Cfg.UpstreamBase != "" {
		body, ct, uerr := openai.BuildMultipartFileUpload("batch_input.jsonl", "application/jsonl", "batch", jsonl)
		if uerr == nil {
			resp, derr := s.doUpstream(r.Context(), http.MethodPost, key, "/files", ct, body, false)
			if derr == nil {
				if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusCreated {
					if of, ferr := openai.DecodeOpenAIFile(resp.Body); ferr == nil && of.ID != "" {
						inputFileID = of.ID
					}
				}
				resp.Body.Close()
			}
		}
	}

	if inputFileID != "" && s.Cfg.UpstreamBase != "" {
		bPayload, _ := json.Marshal(map[string]any{
			"input_file_id":     inputFileID,
			"endpoint":          endpoint,
			"completion_window": "24h",
		})
		resp, berr := s.postUpstream(r.Context(), key, "/batches", bPayload, false)
		if berr == nil {
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusCreated {
				ob, derr := openai.DecodeOpenAIBatch(resp.Body)
				if derr == nil && ob.ID != "" {
					job := openaiBatchToGemini(ob, displayName, modelPart, nil)
					s.operations.put("batches/"+ob.ID, gemini.Operation{
						Name: "batches/" + ob.ID,
						Done: job.State == "JOB_STATE_SUCCEEDED" || job.State == "JOB_STATE_FAILED" || job.State == "JOB_STATE_CANCELLED",
					}, &job, nil)
					if ce != nil {
						writeJSON(w, gemini.CloudEnvelopeResponse{Response: job, TraceID: ce.RequestID})
						return
					}
					writeJSON(w, job)
					return
				}
			}
			if resp.StatusCode != http.StatusNotFound && resp.StatusCode != http.StatusMethodNotAllowed && resp.StatusCode != http.StatusNotImplemented {
				errB, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
				writeError(w, resp.StatusCode, string(errB), gemini.HTTPStatusToGoogleStatus(resp.StatusCode))
				return
			}
		}
	}

	if len(chatReqs) == 0 && len(embedReqs) == 0 {
		writeError(w, http.StatusBadRequest, "batch requires inline requests or a valid uploaded JSONL file", "INVALID_ARGUMENT")
		return
	}

	// Local async batch runner fallback for OpenAI-compatible gateways without /batches.
	batchID := newID("batch_")
	name := "batches/" + batchID
	now := time.Now().UTC().Format(time.RFC3339)
	total := len(chatReqs)
	if isEmbed {
		total = len(embedReqs)
	}
	job := gemini.BatchJob{
		Name:        name,
		DisplayName: displayName,
		Model:       "models/" + modelPart,
		State:       "JOB_STATE_RUNNING",
		CreateTime:  now,
		UpdateTime:  now,
		BatchStats: &gemini.BatchStats{
			RequestCount:        strconv.Itoa(total),
			PendingRequestCount: strconv.Itoa(total),
		},
	}

	ctx, cancel := context.WithCancel(context.Background())
	s.operations.put(name, gemini.Operation{Name: name, Done: false}, &job, cancel)

	go s.runLocalBatch(ctx, name, key, modelPart, resolvedModel, isEmbed, chatReqs, embedReqs)

	if ce != nil {
		writeJSON(w, gemini.CloudEnvelopeResponse{Response: job, TraceID: ce.RequestID})
		return
	}
	writeJSON(w, job)
}

func (s *Server) runLocalBatch(ctx context.Context, name, key, modelPart, resolvedModel string, isEmbed bool, chatReqs []gemini.InlinedBatchRequest, embedReqs []gemini.InlinedEmbedRequest) {
	results := make([]map[string]any, 0)
	succeeded, failed := 0, 0

	if isEmbed {
		for _, item := range embedReqs {
			if ctx.Err() != nil {
				break
			}
			out, status, errMsg := s.callEmbeddings(ctx, key, []gemini.EmbedContentRequest{item.Request}, resolvedModel, false)
			if status != 0 {
				failed++
				results = append(results, map[string]any{"error": gemini.StatusBody{Code: status, Message: errMsg, Status: gemini.HTTPStatusToGoogleStatus(status)}})
			} else {
				succeeded++
				results = append(results, map[string]any{"response": out})
			}
		}
	} else {
		mode, ep := s.selectUpstreamMode(modelPart, resolvedModel)
		for _, item := range chatReqs {
			if ctx.Err() != nil {
				break
			}
			var payload []byte
			var err error
			switch mode {
			case modeResponses:
				payload, err = openai.BuildResponsesRequest(item.Request, resolvedModel, false, s.Cfg.MaxOutputTokens)
			case modeCompletions:
				payload, err = openai.BuildCompletionsRequest(item.Request, resolvedModel, false, s.Cfg.MaxOutputTokens)
			default:
				payload, err = openai.BuildChatRequest(item.Request, resolvedModel, false, s.Cfg.MaxOutputTokens)
			}
			if err != nil {
				failed++
				results = append(results, map[string]any{"error": gemini.StatusBody{Code: 400, Message: err.Error(), Status: "INVALID_ARGUMENT"}})
				continue
			}
			resp, err := s.postUpstream(ctx, key, ep, payload, false)
			if err != nil {
				failed++
				results = append(results, map[string]any{"error": gemini.StatusBody{Code: 502, Message: err.Error(), Status: "UNAVAILABLE"}})
				continue
			}
			if resp.StatusCode >= 400 {
				b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
				code := resp.StatusCode
				resp.Body.Close()
				failed++
				results = append(results, map[string]any{"error": gemini.StatusBody{Code: code, Message: string(b), Status: gemini.HTTPStatusToGoogleStatus(code)}})
				continue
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
			resp.Body.Close()
			if err != nil {
				failed++
				results = append(results, map[string]any{"error": gemini.StatusBody{Code: 502, Message: err.Error(), Status: "UNAVAILABLE"}})
				continue
			}
			succeeded++
			results = append(results, map[string]any{"response": gr})
		}
	}

	outKey := "inlinedResponses"
	if isEmbed {
		outKey = "inlinedEmbedContentResponses"
	}
	outBytes, _ := json.Marshal(map[string]any{
		outKey: map[string]any{outKey: results},
	})
	now := time.Now().UTC().Format(time.RFC3339)

	s.operations.update(name, func(so *storedOperation) {
		if ctx.Err() != nil {
			so.batch.State = "JOB_STATE_CANCELLED"
		} else {
			so.batch.State = "JOB_STATE_SUCCEEDED"
		}
		so.batch.UpdateTime = now
		so.batch.EndTime = now
		so.batch.Output = outBytes
		if so.batch.BatchStats != nil {
			so.batch.BatchStats.SuccessfulRequestCount = strconv.Itoa(succeeded)
			so.batch.BatchStats.FailedRequestCount = strconv.Itoa(failed)
			so.batch.BatchStats.PendingRequestCount = "0"
		}
		so.op.Done = true
		so.op.Response = outBytes
	})
}

func (s *Server) handleBatches(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "batches" || rest == "batches/" {
		if r.Method != http.MethodGet {
			writeError(w, http.StatusMethodNotAllowed, "GET required", "INVALID_ARGUMENT")
			return
		}
		s.handleListBatches(w, r)
		return
	}

	sub := strings.TrimPrefix(rest, "batches/")
	if strings.HasSuffix(sub, ":cancel") {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		id := strings.TrimSuffix(sub, ":cancel")
		s.handleCancelBatch(w, r, id)
		return
	}

	id := strings.TrimSuffix(sub, "/")
	switch r.Method {
	case http.MethodGet:
		s.handleGetBatch(w, r, id)
	case http.MethodDelete:
		s.handleDeleteBatch(w, r, id)
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET or DELETE required", "INVALID_ARGUMENT")
	}
}

func (s *Server) handleListBatches(w http.ResponseWriter, r *http.Request) {
	merged := map[string]gemini.BatchJob{}
	for _, b := range s.operations.listBatches() {
		merged[b.Name] = b
	}
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/batches", "", nil, false)
		if err == nil {
			if resp.StatusCode == http.StatusOK {
				if list, derr := openai.DecodeOpenAIBatchList(resp.Body); derr == nil {
					for _, ob := range list {
						job := openaiBatchToGemini(ob, "", "", nil)
						merged[job.Name] = job
					}
				}
			}
			resp.Body.Close()
		}
	}
	all := make([]gemini.BatchJob, 0, len(merged))
	for _, b := range merged {
		all = append(all, b)
	}
	q := r.URL.Query()
	page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
	res := map[string]any{"batches": page}
	if nextToken != "" {
		res["nextPageToken"] = nextToken
	}
	writeJSON(w, res)
}

func (s *Server) handleGetBatch(w http.ResponseWriter, r *http.Request, id string) {
	name := "batches/" + id
	var localDisp, localModel string
	if so, ok := s.operations.get(name); ok && so.batch != nil {
		localDisp = so.batch.DisplayName
		localModel = so.batch.Model
		if !strings.HasPrefix(id, "batch_") || so.batch.Output != nil || so.cancel != nil {
			if so.cancel != nil || s.Cfg.UpstreamBase == "" {
				writeJSON(w, *so.batch)
				return
			}
		}
	}
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/batches/"+id, "", nil, false)
		if err == nil {
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				if ob, derr := openai.DecodeOpenAIBatch(resp.Body); derr == nil {
					var output json.RawMessage
					if ob.OutputFileID != "" && strings.EqualFold(ob.Status, "completed") {
						fresp, ferr := s.doUpstream(r.Context(), http.MethodGet, key, "/files/"+ob.OutputFileID+"/content", "", nil, false)
						if ferr == nil {
							if fresp.StatusCode == http.StatusOK {
								rawOut, _ := io.ReadAll(io.LimitReader(fresp.Body, 16<<20))
								isEmbed := ob.Endpoint == "/v1/embeddings"
								items := openai.ConvertBatchOutputJSONL(rawOut, localModel, isEmbed, s.Cfg.DropThoughts)
								outKey := "inlinedResponses"
								if isEmbed {
									outKey = "inlinedEmbedContentResponses"
								}
								output, _ = json.Marshal(map[string]any{outKey: map[string]any{outKey: items}})
							}
							fresp.Body.Close()
						}
					}
					writeJSON(w, openaiBatchToGemini(ob, localDisp, localModel, output))
					return
				}
			}
		}
	}
	if so, ok := s.operations.get(name); ok && so.batch != nil {
		writeJSON(w, *so.batch)
		return
	}
	writeError(w, http.StatusNotFound, "batch not found: "+id, "NOT_FOUND")
}

func (s *Server) handleCancelBatch(w http.ResponseWriter, r *http.Request, id string) {
	name := "batches/" + id
	if so, ok := s.operations.get(name); ok {
		if so.cancel != nil {
			so.cancel()
		}
		s.operations.update(name, func(o *storedOperation) {
			if o.batch != nil {
				o.batch.State = "JOB_STATE_CANCELLED"
			}
			o.op.Done = true
		})
	}
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.postUpstream(r.Context(), key, "/batches/"+id+"/cancel", []byte("{}"), false)
		if err == nil {
			resp.Body.Close()
		}
	}
	writeJSON(w, map[string]any{})
}

func (s *Server) handleDeleteBatch(w http.ResponseWriter, r *http.Request, id string) {
	name := "batches/" + id
	existed := s.operations.delete(name)
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.postUpstream(r.Context(), key, "/batches/"+id+"/cancel", []byte("{}"), false)
		if err == nil {
			if resp.StatusCode < 400 {
				existed = true
			}
			resp.Body.Close()
		}
	}
	if !existed {
		writeError(w, http.StatusNotFound, "batch not found: "+id, "NOT_FOUND")
		return
	}
	writeJSON(w, map[string]any{})
}

func openaiBatchToGemini(ob openai.OpenAIBatch, displayName, model string, output json.RawMessage) gemini.BatchJob {
	state := openai.MapOpenAIBatchState(ob.Status)
	var stats *gemini.BatchStats
	if ob.RequestCounts != nil {
		pending := ob.RequestCounts.Total - ob.RequestCounts.Completed - ob.RequestCounts.Failed
		if pending < 0 {
			pending = 0
		}
		stats = &gemini.BatchStats{
			RequestCount:           strconv.Itoa(ob.RequestCounts.Total),
			SuccessfulRequestCount: strconv.Itoa(ob.RequestCounts.Completed),
			FailedRequestCount:     strconv.Itoa(ob.RequestCounts.Failed),
			PendingRequestCount:    strconv.Itoa(pending),
		}
	}
	var createTS, endTS string
	if ob.CreatedAt > 0 {
		createTS = time.Unix(ob.CreatedAt, 0).UTC().Format(time.RFC3339)
	}
	if ob.CompletedAt > 0 {
		endTS = time.Unix(ob.CompletedAt, 0).UTC().Format(time.RFC3339)
	}
	return gemini.BatchJob{
		Name:        "batches/" + ob.ID,
		DisplayName: displayName,
		Model:       model,
		State:       state,
		CreateTime:  createTS,
		UpdateTime:  createTS,
		EndTime:     endTS,
		BatchStats:  stats,
		Output:      output,
	}
}

func (s *Server) handleOperations(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "operations" || rest == "operations/" {
		if r.Method != http.MethodGet {
			writeError(w, http.StatusMethodNotAllowed, "GET required", "INVALID_ARGUMENT")
			return
		}
		all := s.operations.list("")
		q := r.URL.Query()
		page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
		res := map[string]any{"operations": page}
		if nextToken != "" {
			res["nextPageToken"] = nextToken
		}
		writeJSON(w, res)
		return
	}

	if strings.HasSuffix(rest, ":cancel") {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		opName := strings.TrimSuffix(rest, ":cancel")
		lookup := opName
		if _, ok := s.operations.get(lookup); !ok && strings.HasPrefix(opName, "operations/") {
			lookup = strings.TrimPrefix(opName, "operations/")
		}
		if so, ok := s.operations.get(lookup); ok {
			if so.cancel != nil {
				so.cancel()
			}
			s.operations.update(lookup, func(o *storedOperation) { o.op.Done = true })
			writeJSON(w, map[string]any{})
			return
		}
		writeError(w, http.StatusNotFound, "operation not found: "+opName, "NOT_FOUND")
		return
	}

	if strings.HasSuffix(rest, ":wait") {
		opName := strings.TrimSuffix(rest, ":wait")
		lookup := opName
		if _, ok := s.operations.get(lookup); !ok && strings.HasPrefix(opName, "operations/") {
			lookup = strings.TrimPrefix(opName, "operations/")
		}
		if so, ok := s.operations.get(lookup); ok {
			writeJSON(w, so.op)
			return
		}
		writeError(w, http.StatusNotFound, "operation not found: "+opName, "NOT_FOUND")
		return
	}

	opName := strings.TrimSuffix(rest, "/")
	lookup := opName
	if _, ok := s.operations.get(lookup); !ok && strings.HasPrefix(opName, "operations/") {
		lookup = strings.TrimPrefix(opName, "operations/")
	}
	switch r.Method {
	case http.MethodGet:
		if so, ok := s.operations.get(lookup); ok {
			writeJSON(w, so.op)
			return
		}
		// Also check OpenAI /batches/{id} if opName ends with an ID
		parts := strings.Split(opName, "/")
		id := parts[len(parts)-1]
		if bytes.Contains([]byte(opName), []byte("batches")) {
			s.handleGetBatch(w, r, id)
			return
		}
		writeError(w, http.StatusNotFound, "operation not found: "+opName, "NOT_FOUND")
	case http.MethodDelete:
		if !s.operations.delete(lookup) {
			writeError(w, http.StatusNotFound, "operation not found: "+opName, "NOT_FOUND")
			return
		}
		writeJSON(w, map[string]any{})
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET or DELETE required", "INVALID_ARGUMENT")
	}
}
