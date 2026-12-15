// Package server exposes the Gemini and Cloud Code HTTP surface.
package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"agy-bridge/internal/config"
	"agy-bridge/internal/gemini"
)

type registry struct {
	mu   sync.Mutex
	hits map[string]*modelHit
}

func (r *registry) record(requested, mapped, route string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	key := route + "\x00" + requested
	h, ok := r.hits[key]
	if !ok {
		h = &modelHit{Requested: requested, Mapped: mapped, Route: route}
		r.hits[key] = h
	}
	h.Count++
	h.LastSeen = time.Now()
	h.Mapped = mapped
}

func (r *registry) snapshot() []modelHit {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]modelHit, 0, len(r.hits))
	for _, h := range r.hits {
		out = append(out, *h)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Route != out[j].Route {
			return out[i].Route < out[j].Route
		}
		return out[i].Requested < out[j].Requested
	})
	return out
}

type modelHit struct {
	Requested string    `json:"requested"`
	Mapped    string    `json:"mapped"`
	Route     string    `json:"route"`
	Count     int       `json:"count"`
	LastSeen  time.Time `json:"last_seen"`
}

// Server holds shared state for every HTTP handler.
type Server struct {
	Cfg            config.Config
	Client         *http.Client
	seen           *registry
	modelsCache    *modelsCache
	cachedContents *cachedContentStore
	files          *fileStore
	operations     *operationStore
	corpora        *corpusStore
	interactions   *interactionStore
	tunedMeta      *tunedModelMetaStore
}

// New builds a Server with bounded connection/header timeouts and no global
// request timeout so multi-minute streaming turns can complete.
func New(cfg config.Config) *Server {
	cfg.UpstreamBase = strings.TrimRight(cfg.UpstreamBase, "/")
	cfg.PassthroughBase = strings.TrimRight(cfg.PassthroughBase, "/")
	if cfg.MaxRequestBytes <= 0 {
		cfg.MaxRequestBytes = 64 << 20
	}
	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 60 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		IdleConnTimeout:       90 * time.Second,
		ForceAttemptHTTP2:     true,
	}
	return &Server{
		Cfg:            cfg,
		Client:         &http.Client{Transport: transport},
		seen:           &registry{hits: map[string]*modelHit{}},
		modelsCache:    newModelsCache(),
		cachedContents: newCachedContentStore(),
		files:          newFileStore(),
		operations:     newOperationStore(),
		corpora:        newCorpusStore(),
		interactions:   newInteractionStore(),
		tunedMeta:      newTunedModelMetaStore(),
	}
}

// Handler returns the root HTTP mux.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", s.handleHealth)
	mux.HandleFunc("/seen", s.handleSeen)
	mux.HandleFunc("/", s.handle)
	return mux
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, map[string]any{
		"ok":            true,
		"upstream":      s.Cfg.UpstreamBase,
		"default_model": s.Cfg.DefaultModel,
		"model_map":     s.Cfg.ModelMap,
	})
}

func (s *Server) handleSeen(w http.ResponseWriter, r *http.Request) {
	seen := s.seen.snapshot()
	ids := make([]string, 0, len(seen))
	for _, h := range seen {
		ids = append(ids, h.Requested)
	}
	writeJSON(w, map[string]any{
		"count":  len(seen),
		"models": ids,
		"detail": seen,
	})
}

func (s *Server) handle(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, s.Cfg.MaxRequestBytes)
	path := r.URL.Path

	if strings.Contains(path, "/v1internal/") {
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.forwardToGoogle(w, r, raw)
		return
	}

	if i := strings.Index(path, "v1internal:"); i >= 0 {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleCloud(w, r, path[i+len("v1internal:"):], raw)
		return
	}

	kind, _, rest := splitGeminiPath(path)
	switch kind {
	case "upload":
		if rest == "files" || strings.HasPrefix(rest, "files/") || strings.HasPrefix(rest, "files:") {
			s.handleFilesUpload(w, r, rest)
			return
		}
	case "download":
		if strings.HasPrefix(rest, "files/") {
			s.handleFilesDownload(w, r, rest)
			return
		}
	case "api":
		switch {
		case rest == "openai" || strings.HasPrefix(rest, "openai/"):
			s.handleOpenAIPassthrough(w, r, strings.TrimPrefix(rest, "openai"))
			return
		case rest == "files" || strings.HasPrefix(rest, "files/") || strings.HasPrefix(rest, "files:"):
			s.handleFiles(w, r, rest)
			return
		case rest == "cachedContents" || strings.HasPrefix(rest, "cachedContents/"):
			s.handleCachedContents(w, r, rest)
			return
		case rest == "batches" || strings.HasPrefix(rest, "batches/"):
			s.handleBatches(w, r, rest)
			return
		case rest == "tunedModels" || strings.HasPrefix(rest, "tunedModels/"):
			s.handleTunedModels(w, r, rest)
			return
		case rest == "operations" || strings.HasPrefix(rest, "operations/"):
			s.handleOperations(w, r, rest)
			return
		case rest == "corpora" || strings.HasPrefix(rest, "corpora/"):
			s.handleCorpora(w, r, rest)
			return
		case rest == "interactions" || strings.HasPrefix(rest, "interactions/"):
			s.handleInteractions(w, r, rest)
			return
		case rest == "models" || rest == "models/":
			s.handleListModels(w, r)
			return
		case strings.HasPrefix(rest, "models/"):
			s.handleGemini(w, r)
			return
		}
	}

	if strings.HasSuffix(path, "/models") || strings.HasSuffix(path, "/models/") {
		s.handleListModels(w, r)
		return
	}

	s.handleGemini(w, r)
}

func splitGeminiPath(path string) (kind, ver, rest string) {
	trimmed := strings.TrimPrefix(path, "/")
	for _, prefix := range []string{"upload/", "download/"} {
		if strings.HasPrefix(trimmed, prefix) {
			sub := strings.TrimPrefix(trimmed, prefix)
			if v, r, ok := cutAPIVersion(sub); ok {
				return strings.TrimSuffix(prefix, "/"), v, r
			}
		}
	}
	if v, r, ok := cutAPIVersion(trimmed); ok {
		return "api", v, r
	}
	if strings.HasPrefix(trimmed, "models") {
		return "api", "", trimmed
	}
	return "", "", trimmed
}

func cutAPIVersion(p string) (ver, rest string, ok bool) {
	for _, v := range []string{"v1beta", "v1alpha", "v1"} {
		if p == v {
			return v, "", true
		}
		if strings.HasPrefix(p, v+"/") {
			return v, strings.TrimPrefix(p, v+"/"), true
		}
	}
	return "", p, false
}

func (s *Server) readBody(w http.ResponseWriter, r *http.Request) ([]byte, bool) {
	raw, err := io.ReadAll(r.Body)
	if err == nil {
		return raw, true
	}
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		msg := fmt.Sprintf("request body is larger than < 1 MiB (%d bytes)", s.Cfg.MaxRequestBytes)
		if mb := s.Cfg.MaxRequestBytes >> 20; mb > 0 {
			msg = fmt.Sprintf("request body is larger than %d MiB", mb)
		}
		writeError(w, http.StatusRequestEntityTooLarge, msg, "INVALID_ARGUMENT")
		return nil, false
	}
	writeError(w, http.StatusBadRequest, "read body: "+err.Error(), "INVALID_ARGUMENT")
	return nil, false
}

func writeError(w http.ResponseWriter, code int, msg, status string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"code": code, "message": msg, "status": status},
	})
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func callerKey(r *http.Request) string {
	if k := strings.TrimSpace(r.Header.Get("X-Goog-Api-Key")); k != "" {
		return k
	}
	if k := strings.TrimSpace(r.URL.Query().Get("key")); k != "" {
		return k
	}
	if a := r.Header.Get("Authorization"); len(a) >= 7 && strings.EqualFold(a[:7], "Bearer ") {
		return strings.TrimSpace(a[7:])
	}
	return ""
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

func logf(format string, args ...any) {
	log.Printf(format, args...)
}

func dumpDebug(ce *gemini.CloudEnvelope, raw, payload []byte) {
	dir := os.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-req.json"), payload, 0o600)
	if ce != nil {
		_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-cloud.json"), raw, 0o600)
		if len(ce.Request) > 0 {
			_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-cloud-inner.json"), ce.Request, 0o600)
		}
		return
	}
	_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-gemini.json"), raw, 0o600)
}

func dumpDebugResponse(raw []byte) {
	_ = os.WriteFile(filepath.Join(os.TempDir(), "agy-bridge-last-resp.txt"), raw, 0o600)
}
