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

type modelsCache struct {
	mu      sync.Mutex
	key     string
	expires time.Time
	models  []gemini.UpstreamModelMeta
}

type modelHit struct {
	Requested string    `json:"requested"`
	Mapped    string    `json:"mapped"`
	Route     string    `json:"route"`
	Count     int       `json:"count"`
	LastSeen  time.Time `json:"last_seen"`
}

type registry struct {
	mu   sync.Mutex
	hits map[string]*modelHit
}

func (r *registry) record(requested, mapped, route string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	h, ok := r.hits[requested]
	if !ok {
		h = &modelHit{Requested: requested, Mapped: mapped, Route: route}
		r.hits[requested] = h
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

// Server holds shared state for every HTTP handler.
type Server struct {
	Cfg         config.Config
	Client      *http.Client
	seen        *registry
	modelsCache modelsCache
}

// New builds a Server with bounded connection/header timeouts and no global
// request timeout so multi-minute streaming turns can complete.
func New(cfg config.Config) *Server {
	cfg.UpstreamBase = strings.TrimRight(cfg.UpstreamBase, "/")
	cfg.PassthroughBase = strings.TrimRight(cfg.PassthroughBase, "/")
	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 60 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		IdleConnTimeout:       90 * time.Second,
		ForceAttemptHTTP2:     true,
	}
	return &Server{
		Cfg:    cfg,
		Client: &http.Client{Transport: transport},
		seen:   &registry{hits: map[string]*modelHit{}},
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

	if strings.HasSuffix(path, "/models") || strings.HasSuffix(path, "/models/") {
		s.handleListModels(w, r)
		return
	}

	s.handleGemini(w, r)
}

func (s *Server) readBody(w http.ResponseWriter, r *http.Request) ([]byte, bool) {
	raw, err := io.ReadAll(r.Body)
	if err == nil {
		return raw, true
	}
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		writeError(w, http.StatusRequestEntityTooLarge,
			fmt.Sprintf("request body is larger than %d MiB", s.Cfg.MaxRequestBytes>>20), "INVALID_ARGUMENT")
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
	if k := r.Header.Get("X-Goog-Api-Key"); k != "" {
		return k
	}
	if k := r.URL.Query().Get("key"); k != "" {
		return k
	}
	if a := r.Header.Get("Authorization"); strings.HasPrefix(a, "Bearer ") {
		return strings.TrimPrefix(a, "Bearer ")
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
	_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-req.json"), payload, 0o644)
	if ce != nil {
		_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-cloud.json"), raw, 0o644)
		if len(ce.Request) > 0 {
			_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-cloud-inner.json"), ce.Request, 0o644)
		}
		return
	}
	_ = os.WriteFile(filepath.Join(dir, "agy-bridge-last-gemini.json"), raw, 0o644)
}

func dumpDebugResponse(raw []byte) {
	_ = os.WriteFile(filepath.Join(os.TempDir(), "agy-bridge-last-resp.txt"), raw, 0o644)
}
