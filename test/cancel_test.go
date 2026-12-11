package test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"agy-bridge/internal/config"
	"agy-bridge/internal/server"
)

// A client that disconnects must take the upstream call with it: the handler
// used to post without the request context, so the turn finished and billed
// after the caller had already walked away.
func TestPostStopsWhenTheCallerCancels(t *testing.T) {
	reached := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(reached)
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer upstream.Close()

	s := server.New(config.Config{
		UpstreamBase:    upstream.URL,
		DefaultModel:    "test-model",
		MaxRequestBytes: 1 << 20,
	})
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-reached
		cancel()
	}()

	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1beta/models/test-model:generateContent", strings.NewReader(body)).WithContext(ctx)
	req.Header.Set("X-Goog-Api-Key", "key")
	rec := httptest.NewRecorder()

	start := time.Now()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want %d (%s)", rec.Code, http.StatusBadGateway, rec.Body.String())
	}
	if waited := time.Since(start); waited > time.Second {
		t.Fatalf("the canceled request waited %s for the upstream", waited)
	}
}
