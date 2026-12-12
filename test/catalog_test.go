package test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agy-bridge/internal/catalog"
	"agy-bridge/internal/config"
	"agy-bridge/internal/gemini"
	"agy-bridge/internal/server"
)

func fetchCatalogThroughServer(t *testing.T, cfg config.Config, upstreamPayload string) []byte {
	t.Helper()
	fakeGoogle := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(upstreamPayload))
	}))
	defer fakeGoogle.Close()

	cfg.PassthroughBase = fakeGoogle.URL
	if cfg.MaxRequestBytes == 0 {
		cfg.MaxRequestBytes = 1 << 20
	}
	s := server.New(cfg)

	req := httptest.NewRequest(http.MethodPost, "/v1internal:fetchAvailableModels", strings.NewReader("{}"))
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", rec.Code, rec.Body.String())
	}
	return rec.Body.Bytes()
}

func TestRelabelCatalog(t *testing.T) {
	src := `{"models":{
	  "gemini-3.8-flash-high":{"displayName":"Gemini 3.8 Flash (High)","supportsImages":true,"model":"MODEL_PLACEHOLDER_M1"},
	  "chat_20706":{"maxTokens":16384}
	},"defaultAgentModelId":"gemini-3.8-flash-high"}`

	out := fetchCatalogThroughServer(t, config.Config{
		ModelMap:             map[string]string{"gemini-3.8-flash-high": "deepseek-v4-flash"},
		CatalogLabels:        true,
		CatalogLabelTemplate: "{name} · {model}",
	}, src)

	var doc struct {
		Models map[string]struct {
			DisplayName  string `json:"displayName"`
			SupportsImgs bool   `json:"supportsImages"`
			Model        string `json:"model"`
		} `json:"models"`
		Default string `json:"defaultAgentModelId"`
	}
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("output is not valid JSON: %v", err)
	}
	if got := doc.Models["gemini-3.8-flash-high"].DisplayName; got != "Gemini 3.8 Flash (High) · deepseek-v4-flash" {
		t.Fatalf("displayName = %q", got)
	}
	if !doc.Models["gemini-3.8-flash-high"].SupportsImgs {
		t.Fatal("capabilities were dropped")
	}
	if doc.Models["gemini-3.8-flash-high"].Model != "MODEL_PLACEHOLDER_M1" {
		t.Fatal("enum placeholder was changed")
	}
	if doc.Default != "gemini-3.8-flash-high" {
		t.Fatal("unrelated fields were altered")
	}
}

func TestRelabelCatalogLeavesUnknownPayloadsAlone(t *testing.T) {
	src := `{"something":"else"}`
	out := fetchCatalogThroughServer(t, config.Config{
		DefaultModel:         "x",
		CatalogLabels:        true,
		CatalogLabelTemplate: "{name} · {model}",
	}, src)
	if string(out) != src {
		t.Fatalf("payload should be untouched, got %s", out)
	}
}

func TestRelabelCatalogInvalidJSON(t *testing.T) {
	src := `not json at all`
	out := fetchCatalogThroughServer(t, config.Config{
		DefaultModel:         "x",
		CatalogLabels:        true,
		CatalogLabelTemplate: "{name} · {model}",
	}, src)
	if !strings.Contains(string(out), "not json") {
		t.Fatalf("invalid body must pass through, got %s", out)
	}
}

func TestRewriteCatalogAddsExtras(t *testing.T) {
	src := `{"models":{
	  "gemini-3.8-flash-high":{"displayName":"Gemini 3.8 Flash (High)","supportsThinking":true,"model":"MODEL_PLACEHOLDER_M1"},
	  "gemini-2.5-pro":{"displayName":"Gemini 2.5 Pro","supportsThinking":true,"model":"MODEL_PLACEHOLDER_M2"}
	},"agentModelSorts":[{"displayName":"Recommended","groups":[{"modelIds":["gemini-3.8-flash-high"]}]}]}`

	rawExtra := "gemini-3.1-pro-preview|Gemini 3.1 Pro, gemini-3.1-pro-preview|Duplicate"
	extras := catalog.ParseExtras(rawExtra)
	if len(extras) != 2 {
		t.Fatalf("ParseExtras returned %d entries", len(extras))
	}

	out := fetchCatalogThroughServer(t, config.Config{
		DefaultModel: "deepseek-v4-flash",
		CatalogExtra: rawExtra,
	}, src)

	var doc struct {
		Models map[string]map[string]any `json:"models"`
		Sorts  []struct {
			Groups []struct {
				ModelIDs []string `json:"modelIds"`
			} `json:"groups"`
		} `json:"agentModelSorts"`
	}
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("invalid JSON: %v", err)
	}
	added, ok := doc.Models["gemini-3.1-pro-preview"]
	if !ok {
		t.Fatal("extra model missing from catalog")
	}
	if added["displayName"] != "Gemini 3.1 Pro" {
		t.Fatalf("extra displayName = %v", added["displayName"])
	}
	if added["model"] == nil {
		t.Fatal("clone lost its enum placeholder")
	}
	ids := doc.Sorts[0].Groups[0].ModelIDs
	found := false
	for _, id := range ids {
		if id == "gemini-3.1-pro-preview" {
			found = true
		}
	}
	if !found {
		t.Fatalf("extra model not added to picker group: %v", ids)
	}
	if len(ids) != len(unique(ids)) {
		t.Fatalf("duplicate model IDs in picker group: %v", ids)
	}
}

func TestFormatDisplayNameCapitalizedCase(t *testing.T) {
	cases := map[string]string{
		"big-pickle":                        "Big Pickle",
		"BIG_PICKLE":                        "Big Pickle",
		"big_pickle":                        "Big Pickle",
		"bigPickle":                         "Big Pickle",
		"BigPickle":                         "Big Pickle",
		"XMLParser":                         "Xml Parser",
		"mimo-v2.6-flash-free":              "Mimo V2.6 Flash Free",
		"meta/muse-ember-1.1:free":          "Meta Muse Ember 1.1 Free",
		"nvidia/nemotron-3.5-super-vl:free": "Nvidia Nemotron 3.5 Super Vl Free",
		"myMixed_camelCase-Model:V2.1":      "My Mixed Camel Case Model V2.1",
		"claude.sonnet_v2":                  "Claude Sonnet V2",
		"Gemini 3.1 Pro (preview)":          "Gemini 3.1 Pro (Preview)",
	}
	for in, want := range cases {
		if got := gemini.FormatDisplayName(in); got != want {
			t.Errorf("FormatDisplayName(%q) = %q, want %q", in, got, want)
		}
	}
}

func unique(in []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}
