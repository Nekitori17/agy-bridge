package server

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"

	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
)

func (s *Server) handleTunedModels(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "tunedModels" || rest == "tunedModels/" {
		switch r.Method {
		case http.MethodGet:
			s.handleListTunedModels(w, r)
		case http.MethodPost:
			s.handleCreateTunedModel(w, r)
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET or POST required", "INVALID_ARGUMENT")
		}
		return
	}

	sub := strings.TrimPrefix(rest, "tunedModels/")
	if idx := strings.Index(sub, "/operations/"); idx >= 0 {
		s.handleOperations(w, r, rest)
		return
	}
	if strings.HasSuffix(sub, "/operations") {
		s.handleOperations(w, r, "operations")
		return
	}

	if id, action, ok := splitModelAction(sub, r.Method); ok {
		s.handleTunedModelAction(w, r, id, action)
		return
	}

	id := strings.TrimSuffix(sub, "/")
	switch r.Method {
	case http.MethodGet:
		s.handleGetTunedModel(w, r, id)
	case http.MethodPatch:
		s.handlePatchTunedModel(w, r, id)
	case http.MethodDelete:
		s.handleDeleteTunedModel(w, r, id)
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET, PATCH, or DELETE required", "INVALID_ARGUMENT")
	}
}

func (s *Server) handleListTunedModels(w http.ResponseWriter, r *http.Request) {
	key := s.anyUpstreamKey(r)
	var items []gemini.TunedModel
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/fine_tuning/jobs", "", nil, false)
		if err == nil {
			if resp.StatusCode == http.StatusOK {
				if jobs, derr := openai.DecodeFineTuneJobList(resp.Body); derr == nil {
					for _, j := range jobs {
						tm := openai.FineTuneJobToTunedModel(j, "")
						if ov, ok := s.tunedMeta.get(tm.Name); ok {
							if ov.DisplayName != "" {
								tm.DisplayName = ov.DisplayName
							}
							if ov.Description != "" {
								tm.Description = ov.Description
							}
						}
						items = append(items, tm)
					}
				}
			}
			resp.Body.Close()
		}
	}
	q := r.URL.Query()
	page, nextToken := paginateSlice(items, q.Get("pageSize"), q.Get("pageToken"), 50)
	res := map[string]any{"tunedModels": page}
	if nextToken != "" {
		res["nextPageToken"] = nextToken
	}
	writeJSON(w, res)
}

func (s *Server) handleCreateTunedModel(w http.ResponseWriter, r *http.Request) {
	key := s.anyUpstreamKey(r)
	if key == "" {
		writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
		return
	}
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	var tm gemini.TunedModel
	if err := json.Unmarshal(raw, &tm); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}

	baseModel := s.resolveEffectiveModel(r.Context(), key, strings.TrimPrefix(tm.BaseModel, "models/"))
	var trainFileID string
	if tm.TuningTask != nil && len(tm.TuningTask.TrainingData.Examples.Examples) > 0 {
		jsonl, err := openai.BuildFineTuneJSONL(tm.TuningTask.TrainingData.Examples.Examples)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
			return
		}
		body, ct, err := openai.BuildMultipartFileUpload("training.jsonl", "application/jsonl", "fine-tune", jsonl)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
			return
		}
		fresp, err := s.doUpstream(r.Context(), http.MethodPost, key, "/files", ct, body, false)
		if err != nil {
			writeError(w, http.StatusBadGateway, "upstream file upload: "+err.Error(), "UNAVAILABLE")
			return
		}
		if fresp.StatusCode >= 400 {
			b, _ := io.ReadAll(io.LimitReader(fresp.Body, 8192))
			code := fresp.StatusCode
			fresp.Body.Close()
			writeError(w, code, string(b), gemini.HTTPStatusToGoogleStatus(code))
			return
		}
		of, derr := openai.DecodeOpenAIFile(fresp.Body)
		fresp.Body.Close()
		if derr != nil || of.ID == "" {
			writeError(w, http.StatusBadGateway, "decode uploaded file failed", "UNAVAILABLE")
			return
		}
		trainFileID = of.ID
	}

	ftPayload := map[string]any{
		"model":         baseModel,
		"training_file": trainFileID,
	}
	if tm.TuningTask != nil && tm.TuningTask.Hyperparameters != nil {
		hp := map[string]any{}
		if tm.TuningTask.Hyperparameters.BatchSize > 0 {
			hp["batch_size"] = tm.TuningTask.Hyperparameters.BatchSize
		}
		if tm.TuningTask.Hyperparameters.EpochCount > 0 {
			hp["n_epochs"] = tm.TuningTask.Hyperparameters.EpochCount
		}
		if tm.TuningTask.Hyperparameters.LearningRate != nil {
			hp["learning_rate_multiplier"] = *tm.TuningTask.Hyperparameters.LearningRate
		}
		if len(hp) > 0 {
			ftPayload["hyperparameters"] = hp
		}
	}
	payloadBytes, _ := json.Marshal(ftPayload)
	resp, err := s.postUpstream(r.Context(), key, "/fine_tuning/jobs", payloadBytes, false)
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
	job, err := openai.DecodeFineTuneJob(resp.Body)
	if err != nil {
		writeError(w, http.StatusBadGateway, "decode fine_tuning job: "+err.Error(), "UNAVAILABLE")
		return
	}
	created := openai.FineTuneJobToTunedModel(job, tm.DisplayName)
	created.Description = tm.Description
	s.tunedMeta.set(created.Name, created)

	opName := created.Name + "/operations/" + job.ID
	metaBytes, _ := json.Marshal(map[string]any{"tunedModel": created.Name})
	op := gemini.Operation{
		Name:     opName,
		Metadata: metaBytes,
		Done:     created.State == "ACTIVE" || created.State == "FAILED",
	}
	if op.Done {
		respB, _ := json.Marshal(created)
		op.Response = respB
	}
	s.operations.put(opName, op, nil, nil)
	writeJSON(w, op)
}

func (s *Server) handleGetTunedModel(w http.ResponseWriter, r *http.Request, id string) {
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/fine_tuning/jobs/"+id, "", nil, false)
		if err == nil {
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				if job, derr := openai.DecodeFineTuneJob(resp.Body); derr == nil {
					tm := openai.FineTuneJobToTunedModel(job, "")
					if ov, ok := s.tunedMeta.get(tm.Name); ok {
						if ov.DisplayName != "" {
							tm.DisplayName = ov.DisplayName
						}
						if ov.Description != "" {
							tm.Description = ov.Description
						}
					}
					writeJSON(w, tm)
					return
				}
			}
		}
	}
	if ov, ok := s.tunedMeta.get("tunedModels/" + id); ok {
		writeJSON(w, ov)
		return
	}
	writeError(w, http.StatusNotFound, "tunedModel not found: "+id, "NOT_FOUND")
}

func (s *Server) handlePatchTunedModel(w http.ResponseWriter, r *http.Request, id string) {
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	var upd gemini.TunedModel
	if err := json.Unmarshal(raw, &upd); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	name := "tunedModels/" + id
	cur, exists := s.tunedMeta.get(name)
	if !exists {
		cur = gemini.TunedModel{Name: name, State: "ACTIVE"}
	}
	if upd.DisplayName != "" {
		cur.DisplayName = upd.DisplayName
	}
	if upd.Description != "" {
		cur.Description = upd.Description
	}
	cur.UpdateTime = time.Now().UTC().Format(time.RFC3339)
	s.tunedMeta.set(name, cur)
	writeJSON(w, cur)
}

func (s *Server) handleDeleteTunedModel(w http.ResponseWriter, r *http.Request, id string) {
	key := s.anyUpstreamKey(r)
	s.tunedMeta.delete("tunedModels/" + id)
	if s.Cfg.UpstreamBase != "" && key != "" {
		if resp, err := s.postUpstream(r.Context(), key, "/fine_tuning/jobs/"+id+"/cancel", []byte("{}"), false); err == nil {
			resp.Body.Close()
		}
	}
	writeJSON(w, map[string]any{})
}

func (s *Server) handleTunedModelAction(w http.ResponseWriter, r *http.Request, id, action string) {
	key := s.anyUpstreamKey(r)
	targetModel := id
	if ov, ok := s.tunedMeta.get("tunedModels/" + id); ok && ov.UpstreamModel != "" {
		targetModel = ov.UpstreamModel
	} else if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/fine_tuning/jobs/"+id, "", nil, false)
		if err == nil {
			if resp.StatusCode == http.StatusOK {
				if job, derr := openai.DecodeFineTuneJob(resp.Body); derr == nil && job.FineTunedModel != "" {
					targetModel = job.FineTunedModel
				}
			}
			resp.Body.Close()
		}
	}

	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
		return
	}
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	switch action {
	case "countTokens":
		raw = s.expandCountTokensRaw(raw)
		writeJSON(w, map[string]any{"totalTokens": gemini.EstimateTokens(raw)})
	case "generateContent", "streamGenerateContent":
		var g gemini.Request
		if err := json.Unmarshal(raw, &g); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		if key == "" {
			writeError(w, http.StatusUnauthorized, "no upstream API key", "UNAUTHENTICATED")
			return
		}
		g.Effort = gemini.ResolveEffort(targetModel, g.GenerationConfig)
		s.serveGeneration(w, r, key, targetModel, g, action == "streamGenerateContent", raw, nil, nil)
	case "generateText", "generateMessage", "embedText", "batchEmbedText", "countTextTokens", "countMessageTokens":
		s.handleLegacyModelAction(w, r, key, targetModel, action, raw)
	default:
		writeError(w, http.StatusNotFound, "unsupported tunedModel action "+action, "NOT_FOUND")
	}
}
