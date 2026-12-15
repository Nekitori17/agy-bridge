package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"agy-bridge/internal/gemini"
)

func (s *Server) handleCachedContents(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "cachedContents" || rest == "cachedContents/" {
		switch r.Method {
		case http.MethodGet:
			all := s.cachedContents.list()
			q := r.URL.Query()
			page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
			res := map[string]any{"cachedContents": page}
			if nextToken != "" {
				res["nextPageToken"] = nextToken
			}
			writeJSON(w, res)
		case http.MethodPost:
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var cc gemini.CachedContent
			if err := json.Unmarshal(raw, &cc); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			tok := gemini.EstimateTokens(raw)
			created, err := s.cachedContents.create(cc, tok)
			if err != nil {
				writeError(w, http.StatusBadRequest, err.Error(), "INVALID_ARGUMENT")
				return
			}
			writeJSON(w, created)
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET or POST required", "INVALID_ARGUMENT")
		}
		return
	}

	id := strings.TrimSuffix(strings.TrimPrefix(rest, "cachedContents/"), "/")
	if id == "" {
		writeError(w, http.StatusNotFound, "missing cachedContent id", "NOT_FOUND")
		return
	}

	switch r.Method {
	case http.MethodGet:
		cc, ok := s.cachedContents.get(id)
		if !ok {
			writeError(w, http.StatusNotFound, "cachedContent not found: "+id, "NOT_FOUND")
			return
		}
		writeJSON(w, cc)
	case http.MethodPatch:
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		var upd struct {
			TTL        string `json:"ttl"`
			ExpireTime string `json:"expireTime"`
		}
		if err := json.Unmarshal(raw, &upd); err != nil {
			writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
			return
		}
		cc, ok := s.cachedContents.update(id, upd.TTL, upd.ExpireTime)
		if !ok {
			writeError(w, http.StatusNotFound, "cachedContent not found: "+id, "NOT_FOUND")
			return
		}
		writeJSON(w, cc)
	case http.MethodDelete:
		if !s.cachedContents.delete(id) {
			writeError(w, http.StatusNotFound, "cachedContent not found: "+id, "NOT_FOUND")
			return
		}
		writeJSON(w, map[string]any{})
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET, PATCH, or DELETE required", "INVALID_ARGUMENT")
	}
}

func (s *Server) expandCachedContent(req *gemini.Request) error {
	if strings.TrimSpace(req.CachedContent) == "" {
		return nil
	}
	cc, ok := s.cachedContents.get(req.CachedContent)
	if !ok {
		return fmt.Errorf("cachedContent not found: %s", req.CachedContent)
	}
	if cc.SystemInstruction != nil {
		if req.SystemInstruction == nil {
			req.SystemInstruction = cc.SystemInstruction
		} else {
			combined := make([]gemini.Part, 0, len(cc.SystemInstruction.Parts)+len(req.SystemInstruction.Parts))
			combined = append(combined, cc.SystemInstruction.Parts...)
			combined = append(combined, req.SystemInstruction.Parts...)
			req.SystemInstruction = &gemini.Content{Role: req.SystemInstruction.Role, Parts: combined}
		}
	}
	if len(cc.Contents) > 0 {
		combined := make([]gemini.Content, 0, len(cc.Contents)+len(req.Contents))
		combined = append(combined, cc.Contents...)
		combined = append(combined, req.Contents...)
		req.Contents = combined
	}
	if len(cc.Tools) > 0 {
		req.Tools = append(append([]gemini.Tool{}, cc.Tools...), req.Tools...)
	}
	if req.ToolConfig == nil && cc.ToolConfig != nil {
		req.ToolConfig = cc.ToolConfig
	}
	req.CachedContent = ""
	return nil
}

func (s *Server) expandCountTokensRaw(raw []byte) []byte {
	var req gemini.Request
	if err := json.Unmarshal(raw, &req); err != nil || req.CachedContent == "" {
		return raw
	}
	if err := s.expandCachedContent(&req); err != nil {
		return raw
	}
	if b, err := json.Marshal(req); err == nil {
		return b
	}
	return raw
}
