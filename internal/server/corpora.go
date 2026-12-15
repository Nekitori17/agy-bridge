package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"

	"agy-bridge/internal/gemini"
)

func (s *Server) handleCorpora(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "corpora" || rest == "corpora/" {
		switch r.Method {
		case http.MethodGet:
			s.handleListCorpora(w, r)
		case http.MethodPost:
			s.handleCreateCorpus(w, r)
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET or POST required", "INVALID_ARGUMENT")
		}
		return
	}

	sub := strings.TrimPrefix(rest, "corpora/")
	parts := strings.Split(strings.TrimSuffix(sub, "/"), "/")

	// corpora/{corpus}:query
	if len(parts) == 1 && strings.HasSuffix(parts[0], ":query") {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		corpusID := strings.TrimSuffix(parts[0], ":query")
		s.handleQueryCorpusHTTP(w, r, "corpora/"+corpusID)
		return
	}

	// corpora/{corpus}
	if len(parts) == 1 {
		corpusName := "corpora/" + parts[0]
		switch r.Method {
		case http.MethodGet:
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "corpus not found: "+corpusName, "NOT_FOUND")
				return
			}
			writeJSON(w, sc.corpus)
		case http.MethodPatch:
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var upd gemini.Corpus
			if err := json.Unmarshal(raw, &upd); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			if ok {
				if upd.DisplayName != "" {
					sc.corpus.DisplayName = upd.DisplayName
				}
				sc.corpus.UpdateTime = time.Now().UTC().Format(time.RFC3339)
			}
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "corpus not found: "+corpusName, "NOT_FOUND")
				return
			}
			writeJSON(w, sc.corpus)
		case http.MethodDelete:
			s.corpora.mu.Lock()
			_, ok := s.corpora.corpora[corpusName]
			delete(s.corpora.corpora, corpusName)
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "corpus not found: "+corpusName, "NOT_FOUND")
				return
			}
			writeJSON(w, map[string]any{})
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET, PATCH, or DELETE required", "INVALID_ARGUMENT")
		}
		return
	}

	corpusName := "corpora/" + parts[0]
	if parts[1] != "documents" {
		writeError(w, http.StatusNotFound, "unknown corpora path", "NOT_FOUND")
		return
	}

	// corpora/{corpus}/documents
	if len(parts) == 2 {
		switch r.Method {
		case http.MethodGet:
			s.handleListDocuments(w, r, corpusName)
		case http.MethodPost:
			s.handleCreateDocument(w, r, corpusName)
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET or POST required", "INVALID_ARGUMENT")
		}
		return
	}

	// corpora/{corpus}/documents/{doc}:query
	if len(parts) == 3 && strings.HasSuffix(parts[2], ":query") {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		docID := strings.TrimSuffix(parts[2], ":query")
		s.handleQueryCorpusHTTP(w, r, corpusName+"/documents/"+docID)
		return
	}

	docName := corpusName + "/documents/" + parts[2]
	if len(parts) == 3 {
		switch r.Method {
		case http.MethodGet:
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			var sd *storedDoc
			if ok {
				sd, ok = sc.docs[docName]
			}
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "document not found: "+docName, "NOT_FOUND")
				return
			}
			writeJSON(w, sd.doc)
		case http.MethodPatch:
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var upd gemini.Document
			if err := json.Unmarshal(raw, &upd); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			var sd *storedDoc
			if ok {
				sd, ok = sc.docs[docName]
				if ok {
					if upd.DisplayName != "" {
						sd.doc.DisplayName = upd.DisplayName
					}
					if len(upd.CustomMetadata) > 0 {
						sd.doc.CustomMetadata = upd.CustomMetadata
					}
					sd.doc.UpdateTime = time.Now().UTC().Format(time.RFC3339)
				}
			}
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "document not found: "+docName, "NOT_FOUND")
				return
			}
			writeJSON(w, sd.doc)
		case http.MethodDelete:
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			if ok {
				_, ok = sc.docs[docName]
				delete(sc.docs, docName)
			}
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "document not found: "+docName, "NOT_FOUND")
				return
			}
			writeJSON(w, map[string]any{})
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET, PATCH, or DELETE required", "INVALID_ARGUMENT")
		}
		return
	}

	// corpora/{corpus}/documents/{doc}/chunks...
	if len(parts) >= 4 && strings.HasPrefix(parts[3], "chunks") {
		s.handleChunks(w, r, corpusName, docName, parts[3:])
		return
	}

	writeError(w, http.StatusNotFound, "unknown corpora path", "NOT_FOUND")
}

func (s *Server) handleListCorpora(w http.ResponseWriter, r *http.Request) {
	s.corpora.mu.Lock()
	all := make([]gemini.Corpus, 0, len(s.corpora.corpora))
	for _, sc := range s.corpora.corpora {
		all = append(all, sc.corpus)
	}
	s.corpora.mu.Unlock()
	sort.Slice(all, func(i, j int) bool { return all[i].Name < all[j].Name })
	q := r.URL.Query()
	page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
	res := map[string]any{"corpora": page}
	if nextToken != "" {
		res["nextPageToken"] = nextToken
	}
	writeJSON(w, res)
}

func (s *Server) handleCreateCorpus(w http.ResponseWriter, r *http.Request) {
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	var c gemini.Corpus
	if err := json.Unmarshal(raw, &c); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	if c.Name == "" {
		c.Name = "corpora/" + newID("corpus_")
	} else if !strings.HasPrefix(c.Name, "corpora/") {
		c.Name = "corpora/" + c.Name
	}
	now := time.Now().UTC().Format(time.RFC3339)
	c.CreateTime = now
	c.UpdateTime = now

	s.corpora.mu.Lock()
	s.corpora.corpora[c.Name] = &storedCorpus{corpus: c, docs: map[string]*storedDoc{}}
	s.corpora.mu.Unlock()
	writeJSON(w, c)
}

func (s *Server) handleListDocuments(w http.ResponseWriter, r *http.Request, corpusName string) {
	s.corpora.mu.Lock()
	sc, ok := s.corpora.corpora[corpusName]
	var all []gemini.Document
	if ok {
		for _, d := range sc.docs {
			all = append(all, d.doc)
		}
	}
	s.corpora.mu.Unlock()
	if !ok {
		writeError(w, http.StatusNotFound, "corpus not found: "+corpusName, "NOT_FOUND")
		return
	}
	sort.Slice(all, func(i, j int) bool { return all[i].Name < all[j].Name })
	q := r.URL.Query()
	page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
	res := map[string]any{"documents": page}
	if nextToken != "" {
		res["nextPageToken"] = nextToken
	}
	writeJSON(w, res)
}

func (s *Server) handleCreateDocument(w http.ResponseWriter, r *http.Request, corpusName string) {
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	var d gemini.Document
	if err := json.Unmarshal(raw, &d); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	if d.Name == "" {
		d.Name = corpusName + "/documents/" + newID("doc_")
	} else if !strings.HasPrefix(d.Name, corpusName+"/documents/") {
		d.Name = corpusName + "/documents/" + strings.TrimPrefix(d.Name, "documents/")
	}
	now := time.Now().UTC().Format(time.RFC3339)
	d.CreateTime = now
	d.UpdateTime = now

	s.corpora.mu.Lock()
	sc, ok := s.corpora.corpora[corpusName]
	if ok {
		sc.docs[d.Name] = &storedDoc{doc: d, chunks: map[string]*storedChunk{}}
	}
	s.corpora.mu.Unlock()
	if !ok {
		writeError(w, http.StatusNotFound, "corpus not found: "+corpusName, "NOT_FOUND")
		return
	}
	writeJSON(w, d)
}

func (s *Server) handleChunks(w http.ResponseWriter, r *http.Request, corpusName, docName string, chunkParts []string) {
	head := chunkParts[0]
	if len(chunkParts) == 1 && (head == "chunks" || head == "chunks:batchCreate" || head == "chunks:batchUpdate" || head == "chunks:batchDelete") {
		switch head {
		case "chunks":
			switch r.Method {
			case http.MethodGet:
				s.corpora.mu.Lock()
				sc, ok := s.corpora.corpora[corpusName]
				var all []gemini.Chunk
				if ok {
					if sd, ok2 := sc.docs[docName]; ok2 {
						for _, ch := range sd.chunks {
							all = append(all, ch.chunk)
						}
					} else {
						ok = false
					}
				}
				s.corpora.mu.Unlock()
				if !ok {
					writeError(w, http.StatusNotFound, "document not found: "+docName, "NOT_FOUND")
					return
				}
				sort.Slice(all, func(i, j int) bool { return all[i].Name < all[j].Name })
				q := r.URL.Query()
				page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
				res := map[string]any{"chunks": page}
				if nextToken != "" {
					res["nextPageToken"] = nextToken
				}
				writeJSON(w, res)
			case http.MethodPost:
				raw, ok := s.readBody(w, r)
				if !ok {
					return
				}
				var ch gemini.Chunk
				if err := json.Unmarshal(raw, &ch); err != nil {
					writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
					return
				}
				created, code, msg := s.upsertChunk(r.Context(), s.anyUpstreamKey(r), corpusName, docName, ch)
				if code != 0 {
					writeError(w, code, msg, gemini.HTTPStatusToGoogleStatus(code))
					return
				}
				writeJSON(w, created)
			default:
				writeError(w, http.StatusMethodNotAllowed, "GET or POST required", "INVALID_ARGUMENT")
			}
		case "chunks:batchCreate":
			if r.Method != http.MethodPost {
				writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
				return
			}
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var body struct {
				Requests []struct {
					Chunk gemini.Chunk `json:"chunk"`
				} `json:"requests"`
			}
			if err := json.Unmarshal(raw, &body); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			out := make([]gemini.Chunk, 0, len(body.Requests))
			for _, req := range body.Requests {
				ch, code, msg := s.upsertChunk(r.Context(), s.anyUpstreamKey(r), corpusName, docName, req.Chunk)
				if code != 0 {
					writeError(w, code, msg, gemini.HTTPStatusToGoogleStatus(code))
					return
				}
				out = append(out, ch)
			}
			writeJSON(w, map[string]any{"chunks": out})
		case "chunks:batchUpdate":
			if r.Method != http.MethodPost {
				writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
				return
			}
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var body struct {
				Requests []struct {
					Chunk gemini.Chunk `json:"chunk"`
				} `json:"requests"`
			}
			if err := json.Unmarshal(raw, &body); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			out := make([]gemini.Chunk, 0, len(body.Requests))
			for _, req := range body.Requests {
				ch, code, msg := s.upsertChunk(r.Context(), s.anyUpstreamKey(r), corpusName, docName, req.Chunk)
				if code != 0 {
					writeError(w, code, msg, gemini.HTTPStatusToGoogleStatus(code))
					return
				}
				out = append(out, ch)
			}
			writeJSON(w, map[string]any{"chunks": out})
		case "chunks:batchDelete":
			if r.Method != http.MethodPost {
				writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
				return
			}
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var body struct {
				Requests []struct {
					Name string `json:"name"`
				} `json:"requests"`
			}
			if err := json.Unmarshal(raw, &body); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			s.corpora.mu.Lock()
			if sc, ok := s.corpora.corpora[corpusName]; ok {
				if sd, ok2 := sc.docs[docName]; ok2 {
					for _, req := range body.Requests {
						delete(sd.chunks, req.Name)
					}
				}
			}
			s.corpora.mu.Unlock()
			writeJSON(w, map[string]any{})
		}
		return
	}

	if len(chunkParts) == 2 && chunkParts[0] == "chunks" {
		chunkName := docName + "/chunks/" + chunkParts[1]
		switch r.Method {
		case http.MethodGet:
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			var found *storedChunk
			if ok {
				if sd, ok2 := sc.docs[docName]; ok2 {
					found, ok = sd.chunks[chunkName]
				} else {
					ok = false
				}
			}
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "chunk not found: "+chunkName, "NOT_FOUND")
				return
			}
			writeJSON(w, found.chunk)
		case http.MethodPatch:
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			var ch gemini.Chunk
			if err := json.Unmarshal(raw, &ch); err != nil {
				writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			ch.Name = chunkName
			updated, code, msg := s.upsertChunk(r.Context(), s.anyUpstreamKey(r), corpusName, docName, ch)
			if code != 0 {
				writeError(w, code, msg, gemini.HTTPStatusToGoogleStatus(code))
				return
			}
			writeJSON(w, updated)
		case http.MethodDelete:
			s.corpora.mu.Lock()
			sc, ok := s.corpora.corpora[corpusName]
			if ok {
				if sd, ok2 := sc.docs[docName]; ok2 {
					_, ok = sd.chunks[chunkName]
					delete(sd.chunks, chunkName)
				} else {
					ok = false
				}
			}
			s.corpora.mu.Unlock()
			if !ok {
				writeError(w, http.StatusNotFound, "chunk not found: "+chunkName, "NOT_FOUND")
				return
			}
			writeJSON(w, map[string]any{})
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET, PATCH, or DELETE required", "INVALID_ARGUMENT")
		}
		return
	}
	writeError(w, http.StatusNotFound, "unknown chunks path", "NOT_FOUND")
}

func (s *Server) upsertChunk(ctx context.Context, key, corpusName, docName string, ch gemini.Chunk) (gemini.Chunk, int, string) {
	if ch.Name == "" {
		ch.Name = docName + "/chunks/" + newID("chunk_")
	} else if !strings.HasPrefix(ch.Name, docName+"/chunks/") {
		ch.Name = docName + "/chunks/" + ch.Name
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if ch.CreateTime == "" {
		ch.CreateTime = now
	}
	ch.UpdateTime = now
	ch.State = "STATE_ACTIVE"

	var vec []float64
	if s.Cfg.UpstreamBase != "" && key != "" && ch.Data.StringValue != "" {
		model := s.resolveEffectiveModel(ctx, key, "text-embedding-004")
		out, status, _ := s.callEmbeddings(ctx, key, []gemini.EmbedContentRequest{{
			Content: &gemini.Content{Parts: []gemini.Part{{Text: ch.Data.StringValue}}},
		}}, model, false)
		if status == 0 {
			if m, ok := out.(map[string]any); ok {
				if emb, ok := m["embedding"].(gemini.ContentEmbedding); ok {
					vec = emb.Values
				}
			}
		}
	}

	s.corpora.mu.Lock()
	defer s.corpora.mu.Unlock()
	sc, ok := s.corpora.corpora[corpusName]
	if !ok {
		return gemini.Chunk{}, http.StatusNotFound, "corpus not found: " + corpusName
	}
	sd, ok := sc.docs[docName]
	if !ok {
		return gemini.Chunk{}, http.StatusNotFound, "document not found: " + docName
	}
	sd.chunks[ch.Name] = &storedChunk{chunk: ch, vec: vec}
	return ch, 0, ""
}

func (s *Server) handleQueryCorpusHTTP(w http.ResponseWriter, r *http.Request, source string) {
	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}
	var req gemini.QueryCorpusRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	chunks, err := s.queryCorpusInternal(r.Context(), s.anyUpstreamKey(r), source, req.Query, req.ResultsCount)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error(), "NOT_FOUND")
		return
	}
	writeJSON(w, map[string]any{"relevantChunks": chunks})
}

func (s *Server) queryCorpusInternal(ctx context.Context, key, source, query string, maxResults int) ([]gemini.RelevantChunk, error) {
	if maxResults <= 0 {
		maxResults = 10
	}
	var qVec []float64
	if s.Cfg.UpstreamBase != "" && key != "" && query != "" {
		model := s.resolveEffectiveModel(ctx, key, "text-embedding-004")
		out, status, _ := s.callEmbeddings(ctx, key, []gemini.EmbedContentRequest{{
			Content: &gemini.Content{Parts: []gemini.Part{{Text: query}}},
		}}, model, false)
		if status == 0 {
			if m, ok := out.(map[string]any); ok {
				if emb, ok := m["embedding"].(gemini.ContentEmbedding); ok {
					qVec = emb.Values
				}
			}
		}
	}

	parts := strings.Split(strings.TrimPrefix(source, "/"), "/")
	if len(parts) < 2 || parts[0] != "corpora" {
		return nil, fmt.Errorf("invalid source %s", source)
	}
	corpusName := "corpora/" + parts[1]
	docFilter := ""
	if len(parts) >= 4 && parts[2] == "documents" {
		docFilter = corpusName + "/documents/" + parts[3]
	}

	s.corpora.mu.Lock()
	sc, ok := s.corpora.corpora[corpusName]
	if !ok {
		s.corpora.mu.Unlock()
		return nil, fmt.Errorf("corpus not found: %s", corpusName)
	}
	var candidates []*storedChunk
	for dname, sd := range sc.docs {
		if docFilter != "" && dname != docFilter {
			continue
		}
		for _, ch := range sd.chunks {
			candidates = append(candidates, ch)
		}
	}
	s.corpora.mu.Unlock()

	qLower := strings.ToLower(query)
	scored := make([]gemini.RelevantChunk, 0, len(candidates))
	for _, ch := range candidates {
		score := 0.0
		if len(qVec) > 0 && len(ch.vec) == len(qVec) {
			score = cosineSimilarity(qVec, ch.vec)
		} else if qLower != "" && strings.Contains(strings.ToLower(ch.chunk.Data.StringValue), qLower) {
			score = 1.0
		}
		scored = append(scored, gemini.RelevantChunk{
			ChunkRelevanceScore: score,
			Chunk:               ch.chunk,
		})
	}
	sort.Slice(scored, func(i, j int) bool {
		return scored[i].ChunkRelevanceScore > scored[j].ChunkRelevanceScore
	})
	if len(scored) > maxResults {
		scored = scored[:maxResults]
	}
	return scored, nil
}
