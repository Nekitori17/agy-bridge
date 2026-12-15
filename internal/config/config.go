// Package config loads agy-bridge settings from the environment.
package config

import (
	"os"
	"strconv"
	"strings"
)

// Config holds every tunable the bridge understands.
type Config struct {
	// Listen is the address the bridge binds to.
	Listen string
	// UpstreamBase is the OpenAI-compatible base URL, without a trailing slash.
	UpstreamBase string
	// UpstreamKey is used for the public Gemini route when set. When empty the
	// caller's own key (GEMINI_API_KEY / x-goog-api-key) is used instead.
	UpstreamKey string
	// CloudServerKey is used for the Cloud Code route, whose caller presents a
	// Google OAuth bearer that is not a usable upstream credential.
	CloudServerKey string
	// DefaultModel is the upstream model every unrecognised Gemini model maps to.
	DefaultModel string
	// MaxRequestBytes bounds one inbound request body, so a huge or malicious
	// POST cannot exhaust memory. Attachments arrive base64-encoded, so the
	// default is generous.
	MaxRequestBytes int64
	// MaxOutputTokens clamps maxOutputTokens. Antigravity asks for 65535, which
	// some upstreams reject. 0 disables the clamp.
	MaxOutputTokens int
	// ModelMap maps Gemini model IDs to upstream model IDs.
	ModelMap map[string]string
	// Debug dumps the last request bodies to /tmp.
	Debug bool
	// PassthroughBase is the Google Cloud Code host used for non-generation RPCs.
	PassthroughBase string
	// CaptureCatalog dumps the raw fetchAvailableModels response, so the model
	// catalog schema can be extended safely instead of guessed.
	CaptureCatalog bool
	// NativeModels are model IDs served by Google itself, forwarded with the
	// caller's own OAuth token. Everything else goes to the upstream.
	NativeModels []string
	// CatalogExtra lists model IDs to force into the picker even when the
	// account tier does not return them, as "id|Display Name,id2|Name2".
	CatalogExtra string
	// CatalogLabelTemplate renders the picker label. "{name}" is the original
	// display name, "{model}" the upstream model this deployment resolves to.
	// Empty disables relabelling.
	CatalogLabelTemplate string
	// CatalogLabels rewrites model display names in the IDE catalog to show the
	// upstream model that actually serves them.
	CatalogLabels bool
	// CatalogSyncUpstream merges models returned by upstream GET /models into
	// v1internal:fetchAvailableModels when an upstream base and key are set.
	CatalogSyncUpstream bool
	// UpstreamAPI selects the upstream generation endpoint: "chat"
	// (/chat/completions, default), "responses" (/responses), or "completions"
	// (/completions).
	UpstreamAPI string
	// ResponsesModels lists Gemini or mapped model IDs (exact or prefix*) that
	// should use OpenAI /responses even when UpstreamAPI is "chat".
	ResponsesModels []string
	// DropThoughts stops forwarding reasoning deltas. Reasoning models often
	// narrate raw JSON tool syntax, which renders as noise in the client's
	// thinking panel.
	DropThoughts bool
}

// Load reads the environment into a Config.
func Load() Config {
	return Config{
		Listen:              strings.TrimSpace(envStr("LISTEN", "127.0.0.1:911")),
		UpstreamBase:        strings.TrimRight(strings.TrimSpace(envStr("UPSTREAM_BASE", "https://api.openai.com/v1")), "/"),
		UpstreamKey:         strings.TrimSpace(envStr("UPSTREAM_KEY", "")),
		CloudServerKey:      strings.TrimSpace(envStr("CLOUD_SERVER_KEY", "")),
		DefaultModel:        strings.TrimSpace(envStr("DEFAULT_MODEL", "")),
		MaxRequestBytes:     maxRequestBytes(envInt("MAX_REQUEST_MB", 64)),
		MaxOutputTokens:     envInt("MAX_OUTPUT_TOKENS", 100000),
		ModelMap:            ParseModelMap(envStr("MODEL_MAP", "")),
		Debug:               envStr("DEBUG", "") != "",
		PassthroughBase:     strings.TrimRight(strings.TrimSpace(envStr("CLOUD_CODE_PASSTHROUGH_BASE", "https://cloudcode-pa.googleapis.com")), "/"),
		CaptureCatalog:      envStr("CAPTURE_CATALOG", "") != "",
		CatalogLabels:       envStr("CATALOG_LABELS", "") != "",
		CatalogSyncUpstream: envBool("CATALOG_SYNC_UPSTREAM", true),
		CatalogExtra:        envStr("CATALOG_EXTRA", ""),
		NativeModels:        splitList(envStr("NATIVE_MODELS", "")),
		UpstreamAPI:         strings.ToLower(strings.TrimSpace(envStr("UPSTREAM_API", "chat"))),
		ResponsesModels:     splitList(envStr("RESPONSES_MODELS", "")),
		CatalogLabelTemplate: func() string {
			if envStr("CATALOG_LABELS", "") == "" {
				return ""
			}
			return envStr("CATALOG_LABEL_TEMPLATE", "{name} · {model}")
		}(),
		DropThoughts: envStr("DROP_THOUGHTS", "") != "",
	}
}

// IsNative reports whether this model ID should be served by Google instead of
// the configured upstream. Matching is exact, or by prefix when the configured
// entry ends with "*".
func (c Config) IsNative(modelID string) bool {
	return matchPatternList(c.NativeModels, modelID)
}

// UseResponsesAPI reports whether generation for modelID (checked against both
// the requested and resolved model IDs) should target OpenAI /responses.
func (c Config) UseResponsesAPI(requestedModel, resolvedModel string) bool {
	if strings.EqualFold(c.UpstreamAPI, "responses") {
		return true
	}
	return matchPatternList(c.ResponsesModels, requestedModel) || matchPatternList(c.ResponsesModels, resolvedModel)
}

// UseCompletionsAPI reports whether generation should target legacy /completions.
func (c Config) UseCompletionsAPI() bool {
	return strings.EqualFold(c.UpstreamAPI, "completions")
}

func matchPatternList(patterns []string, modelID string) bool {
	modelID = strings.TrimPrefix(modelID, "models/")
	if modelID == "" {
		return false
	}
	for _, p := range patterns {
		if p == modelID {
			return true
		}
		if strings.HasSuffix(p, "*") && strings.HasPrefix(modelID, strings.TrimSuffix(p, "*")) {
			return true
		}
	}
	return false
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// StripModelSuffixes strips effort and route suffixes appended by Antigravity.
func StripModelSuffixes(modelID string) string {
	m := strings.TrimPrefix(strings.TrimSpace(modelID), "models/")
	suffixes := []string{
		"-xhigh", "-max", "-high", "-medium", "-low",
		"-lite", "-preview", "-thinking", "-1p", "-thoughts",
	}
	for {
		stripped := false
		for _, suffix := range suffixes {
			if trimmed := strings.TrimSuffix(m, suffix); trimmed != m {
				m = trimmed
				stripped = true
			}
		}
		if !stripped {
			return m
		}
	}
}

// ResolveModel maps a Gemini model ID to its configured upstream model.
func (c Config) ResolveModel(geminiModel string) string {
	orig := strings.TrimPrefix(strings.TrimSpace(geminiModel), "models/")

	if v, ok := c.ModelMap[orig]; ok {
		return v
	}

	stripped := StripModelSuffixes(orig)
	if v, ok := c.ModelMap[stripped]; ok {
		return v
	}

	// Longest configured key that prefixes the requested ID wins, so
	// "gemini-3.8-flash" still covers "gemini-3.8-flash-experimental".
	bestKey, bestVal := "", ""
	for k, v := range c.ModelMap {
		if (strings.HasPrefix(orig, k) || strings.HasPrefix(stripped, k)) && len(k) > len(bestKey) {
			bestKey, bestVal = k, v
		}
	}
	if bestKey != "" {
		return bestVal
	}

	if c.DefaultModel != "" {
		return c.DefaultModel
	}
	return orig
}

// ParseModelMap parses "a=x,b=y" into a map.
func ParseModelMap(s string) map[string]string {
	m := map[string]string{}
	for _, pair := range strings.Split(s, ",") {
		pair = strings.TrimSpace(pair)
		if pair == "" {
			continue
		}
		if k, v, ok := strings.Cut(pair, "="); ok {
			m[strings.TrimSpace(k)] = strings.TrimSpace(v)
		}
	}
	return m
}

func envStr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

// maxRequestBytes turns the configured MiB cap into bytes, refusing values that
// would disable the bound.
func maxRequestBytes(mb int) int64 {
	if mb < 1 {
		mb = 1
	}
	return int64(mb) * 1024 * 1024
}

func envInt(k string, def int) int {
	if v := os.Getenv(k); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func envBool(k string, def bool) bool {
	v := strings.TrimSpace(strings.ToLower(os.Getenv(k)))
	if v == "" {
		return def
	}
	switch v {
	case "0", "false", "no", "off":
		return false
	case "1", "true", "yes", "on":
		return true
	default:
		return def
	}
}
