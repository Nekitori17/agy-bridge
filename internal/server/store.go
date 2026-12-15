package server

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"agy-bridge/internal/gemini"
)

func newID(prefix string) string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return prefix + hex.EncodeToString(b[:])
}

// modelsCache caches GET /models responses per (upstreamBase|key) up to 64 keys.
type modelsCacheEntry struct {
	expires time.Time
	models  []gemini.UpstreamModelMeta
}

type modelsCache struct {
	mu      sync.Mutex
	entries map[string]modelsCacheEntry
}

func newModelsCache() *modelsCache {
	return &modelsCache{entries: map[string]modelsCacheEntry{}}
}

func (c *modelsCache) get(key string) ([]gemini.UpstreamModelMeta, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	ent, ok := c.entries[key]
	if !ok || time.Now().After(ent.expires) {
		if ok {
			delete(c.entries, key)
		}
		return nil, false
	}
	return ent.models, true
}

func (c *modelsCache) set(key string, models []gemini.UpstreamModelMeta, ttl time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.entries) >= 64 {
		now := time.Now()
		for k, v := range c.entries {
			if now.After(v.expires) {
				delete(c.entries, k)
			}
		}
		if len(c.entries) >= 64 {
			for k := range c.entries {
				delete(c.entries, k)
				break
			}
		}
	}
	c.entries[key] = modelsCacheEntry{
		expires: time.Now().Add(ttl),
		models:  models,
	}
}

// cachedContentStore manages Gemini /cachedContents in memory with TTL expiry.
type cachedEntry struct {
	item      gemini.CachedContent
	expiresAt time.Time
	createdAt time.Time
}

type cachedContentStore struct {
	mu      sync.Mutex
	entries map[string]*cachedEntry
}

func newCachedContentStore() *cachedContentStore {
	return &cachedContentStore{entries: map[string]*cachedEntry{}}
}

func (s *cachedContentStore) pruneLocked(now time.Time) {
	for k, e := range s.entries {
		if !e.expiresAt.IsZero() && now.After(e.expiresAt) {
			delete(s.entries, k)
		}
	}
}

func parseTTLOrExpire(ttlStr, expireStr string, now time.Time) (time.Time, error) {
	if expireStr != "" {
		if t, err := time.Parse(time.RFC3339Nano, expireStr); err == nil {
			return t.UTC(), nil
		}
		if t, err := time.Parse(time.RFC3339, expireStr); err == nil {
			return t.UTC(), nil
		}
	}
	if ttlStr != "" {
		if d, err := time.ParseDuration(strings.TrimSpace(ttlStr)); err == nil && d > 0 {
			return now.Add(d).UTC(), nil
		}
	}
	return now.Add(1 * time.Hour).UTC(), nil
}

func (s *cachedContentStore) create(in gemini.CachedContent, tokenCount int) (gemini.CachedContent, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	s.pruneLocked(now)

	if len(s.entries) >= 256 {
		var oldestK string
		var oldestT time.Time
		for k, e := range s.entries {
			if oldestK == "" || e.createdAt.Before(oldestT) {
				oldestK = k
				oldestT = e.createdAt
			}
		}
		if oldestK != "" {
			delete(s.entries, oldestK)
		}
	}

	name := in.Name
	if name == "" {
		name = "cachedContents/" + newID("cc_")
	} else if !strings.HasPrefix(name, "cachedContents/") {
		name = "cachedContents/" + name
	}
	exp, _ := parseTTLOrExpire(in.TTL, in.ExpireTime, now)
	in.Name = name
	in.CreateTime = now.Format(time.RFC3339)
	in.UpdateTime = in.CreateTime
	in.ExpireTime = exp.Format(time.RFC3339)
	if tokenCount > 0 {
		in.UsageMetadata = &gemini.CachedTokenUsage{TotalTokenCount: tokenCount}
	}
	cp := in
	s.entries[name] = &cachedEntry{item: cp, expiresAt: exp, createdAt: now}
	return cp, nil
}

func (s *cachedContentStore) get(name string) (gemini.CachedContent, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	s.pruneLocked(now)
	if !strings.HasPrefix(name, "cachedContents/") {
		name = "cachedContents/" + name
	}
	e, ok := s.entries[name]
	if !ok {
		return gemini.CachedContent{}, false
	}
	return e.item, true
}

func (s *cachedContentStore) list() []gemini.CachedContent {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	s.pruneLocked(now)
	out := make([]gemini.CachedContent, 0, len(s.entries))
	for _, e := range s.entries {
		out = append(out, e.item)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func (s *cachedContentStore) update(name, ttlStr, expireStr string) (gemini.CachedContent, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	s.pruneLocked(now)
	if !strings.HasPrefix(name, "cachedContents/") {
		name = "cachedContents/" + name
	}
	e, ok := s.entries[name]
	if !ok {
		return gemini.CachedContent{}, false
	}
	exp, _ := parseTTLOrExpire(ttlStr, expireStr, now)
	e.expiresAt = exp
	e.item.ExpireTime = exp.Format(time.RFC3339)
	e.item.UpdateTime = now.Format(time.RFC3339)
	if ttlStr != "" {
		e.item.TTL = ttlStr
	}
	return e.item, true
}

func (s *cachedContentStore) delete(name string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !strings.HasPrefix(name, "cachedContents/") {
		name = "cachedContents/" + name
	}
	_, ok := s.entries[name]
	delete(s.entries, name)
	return ok
}

// fileStore tracks Gemini /files metadata, resumable upload sessions, and bounded local file fallback.
type storedFile struct {
	meta         gemini.File
	openAIFileID string
	data         []byte
	createdAt    time.Time
}

type uploadSession struct {
	id          string
	displayName string
	mimeType    string
	buf         bytes.Buffer
	createdAt   time.Time
}

type fileStore struct {
	mu        sync.Mutex
	files     map[string]*storedFile
	byURI     map[string]string
	sessions  map[string]*uploadSession
	dataBytes int64
	maxBytes  int64
}

func newFileStore() *fileStore {
	return &fileStore{
		files:    map[string]*storedFile{},
		byURI:    map[string]string{},
		sessions: map[string]*uploadSession{},
		maxBytes: 64 << 20,
	}
}

func normalizeFileName(name string) string {
	name = strings.TrimSpace(name)
	if name == "" {
		return ""
	}
	if !strings.HasPrefix(name, "files/") {
		return "files/" + name
	}
	return name
}

func (s *fileStore) put(meta gemini.File, openAIID string, data []byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	name := normalizeFileName(meta.Name)
	meta.Name = name
	var storedData []byte
	if len(data) > 0 && int64(len(data)) <= s.maxBytes {
		for s.dataBytes+int64(len(data)) > s.maxBytes {
			var oldestK string
			var oldestT time.Time
			for k, f := range s.files {
				if len(f.data) > 0 && (oldestK == "" || f.createdAt.Before(oldestT)) {
					oldestK = k
					oldestT = f.createdAt
				}
			}
			if oldestK == "" {
				break
			}
			s.dataBytes -= int64(len(s.files[oldestK].data))
			s.files[oldestK].data = nil
		}
		storedData = make([]byte, len(data))
		copy(storedData, data)
		s.dataBytes += int64(len(storedData))
	}
	if old, ok := s.files[name]; ok && len(old.data) > 0 {
		s.dataBytes -= int64(len(old.data))
	}
	s.files[name] = &storedFile{
		meta:         meta,
		openAIFileID: openAIID,
		data:         storedData,
		createdAt:    time.Now(),
	}
	if meta.URI != "" {
		s.byURI[meta.URI] = name
	}
	if meta.DownloadURI != "" {
		s.byURI[meta.DownloadURI] = name
	}
}

func (s *fileStore) get(nameOrURI string) (*storedFile, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if mapped, ok := s.byURI[nameOrURI]; ok {
		if f, ok2 := s.files[mapped]; ok2 {
			return f, true
		}
	}
	name := normalizeFileName(nameOrURI)
	f, ok := s.files[name]
	return f, ok
}

func (s *fileStore) delete(name string) (*storedFile, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	name = normalizeFileName(name)
	f, ok := s.files[name]
	if !ok {
		return nil, false
	}
	if len(f.data) > 0 {
		s.dataBytes -= int64(len(f.data))
	}
	if f.meta.URI != "" {
		delete(s.byURI, f.meta.URI)
	}
	if f.meta.DownloadURI != "" {
		delete(s.byURI, f.meta.DownloadURI)
	}
	delete(s.files, name)
	return f, true
}

func (s *fileStore) list() []gemini.File {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]gemini.File, 0, len(s.files))
	for _, f := range s.files {
		out = append(out, f.meta)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func (s *fileStore) newSession(displayName, mimeType string) *uploadSession {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.sessions) >= 128 {
		now := time.Now()
		for k, sess := range s.sessions {
			if now.Sub(sess.createdAt) > time.Hour {
				delete(s.sessions, k)
			}
		}
	}
	id := newID("up_")
	sess := &uploadSession{
		id:          id,
		displayName: displayName,
		mimeType:    mimeType,
		createdAt:   time.Now(),
	}
	s.sessions[id] = sess
	return sess
}

func (s *fileStore) getSession(id string) (*uploadSession, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	sess, ok := s.sessions[id]
	return sess, ok
}

func (s *fileStore) deleteSession(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.sessions, id)
}

// operationStore tracks Long-Running Operations and local fallback Batch jobs.
type storedOperation struct {
	op        gemini.Operation
	batch     *gemini.BatchJob
	cancel    context.CancelFunc
	createdAt time.Time
}

type operationStore struct {
	mu  sync.Mutex
	ops map[string]*storedOperation
}

func newOperationStore() *operationStore {
	return &operationStore{ops: map[string]*storedOperation{}}
}

func (s *operationStore) put(name string, op gemini.Operation, batch *gemini.BatchJob, cancel context.CancelFunc) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.ops) >= 512 {
		var oldestK string
		var oldestT time.Time
		for k, v := range s.ops {
			if oldestK == "" || v.createdAt.Before(oldestT) {
				oldestK = k
				oldestT = v.createdAt
			}
		}
		if oldestK != "" {
			delete(s.ops, oldestK)
		}
	}
	op.Name = name
	s.ops[name] = &storedOperation{
		op:        op,
		batch:     batch,
		cancel:    cancel,
		createdAt: time.Now(),
	}
}

func (s *operationStore) get(name string) (*storedOperation, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.ops[name]
	return v, ok
}

func (s *operationStore) update(name string, fn func(*storedOperation)) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.ops[name]
	if !ok {
		return false
	}
	fn(v)
	return true
}

func (s *operationStore) list(prefix string) []gemini.Operation {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]gemini.Operation, 0)
	for k, v := range s.ops {
		if prefix == "" || strings.HasPrefix(k, prefix) {
			out = append(out, v.op)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func (s *operationStore) listBatches() []gemini.BatchJob {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []gemini.BatchJob
	for _, v := range s.ops {
		if v.batch != nil {
			out = append(out, *v.batch)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func (s *operationStore) delete(name string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.ops[name]
	if ok && v.cancel != nil {
		v.cancel()
	}
	delete(s.ops, name)
	return ok
}

// corpusStore implements Gemini Semantic Retrieval (corpora/documents/chunks) backed by OpenAI embeddings.
type storedChunk struct {
	chunk gemini.Chunk
	vec   []float64
}

type storedDoc struct {
	doc    gemini.Document
	chunks map[string]*storedChunk
}

type storedCorpus struct {
	corpus gemini.Corpus
	docs   map[string]*storedDoc
}

type corpusStore struct {
	mu      sync.Mutex
	corpora map[string]*storedCorpus
}

func newCorpusStore() *corpusStore {
	return &corpusStore{corpora: map[string]*storedCorpus{}}
}

func cosineSimilarity(a, b []float64) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// interactionStore tracks Gemini Interactions API sessions for chat fallback & GET/DELETE.
type storedInteraction struct {
	resp    gemini.InteractionResponse
	history []gemini.Content
	system  string
}

type interactionStore struct {
	mu    sync.Mutex
	items map[string]*storedInteraction
}

func newInteractionStore() *interactionStore {
	return &interactionStore{items: map[string]*storedInteraction{}}
}

func (s *interactionStore) put(id string, item *storedInteraction) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.items) >= 256 {
		for k := range s.items {
			delete(s.items, k)
			break
		}
	}
	s.items[id] = item
}

func (s *interactionStore) get(id string) (*storedInteraction, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.items[id]
	return v, ok
}

func (s *interactionStore) delete(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.items[id]
	delete(s.items, id)
	return ok
}

// tunedModelMetaStore remembers displayName/description/hyperparams overrides for fine-tuning jobs.
type tunedModelMetaStore struct {
	mu   sync.Mutex
	meta map[string]gemini.TunedModel
}

func newTunedModelMetaStore() *tunedModelMetaStore {
	return &tunedModelMetaStore{meta: map[string]gemini.TunedModel{}}
}

func (s *tunedModelMetaStore) set(name string, tm gemini.TunedModel) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.meta[name] = tm
}

func (s *tunedModelMetaStore) get(name string) (gemini.TunedModel, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.meta[name]
	return v, ok
}

func (s *tunedModelMetaStore) delete(name string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.meta, name)
}

// paginateSlice slices items according to Gemini pageSize and pageToken query params.
func paginateSlice[T any](items []T, pageSizeStr, pageToken string, defaultSize int) ([]T, string) {
	size := defaultSize
	if size <= 0 {
		size = 50
	}
	if n, err := strconv.Atoi(strings.TrimSpace(pageSizeStr)); err == nil && n > 0 {
		size = n
	}
	offset := 0
	if n, err := strconv.Atoi(strings.TrimSpace(pageToken)); err == nil && n >= 0 {
		offset = n
	}
	if offset >= len(items) {
		return []T{}, ""
	}
	end := offset + size
	next := ""
	if end < len(items) {
		next = strconv.Itoa(end)
	} else {
		end = len(items)
	}
	return items[offset:end], next
}
