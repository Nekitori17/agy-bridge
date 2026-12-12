// Package gemini defines Gemini generateContent and Cloud Code wire types and helpers.
package gemini

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
)

// Part is a single piece of a Gemini content block.
type Part struct {
	Text             string        `json:"text,omitempty"`
	Thought          bool          `json:"thought,omitempty"`
	ThoughtSignature string        `json:"thoughtSignature,omitempty"`
	FunctionCall     *FunctionCall `json:"functionCall,omitempty"`
	FunctionResp     *FunctionResp `json:"functionResponse,omitempty"`
	InlineData       *Blob         `json:"inlineData,omitempty"`
	FileData         *FileData     `json:"fileData,omitempty"`
}

// FileData references external or uploaded media by URI.
type FileData struct {
	MimeType string `json:"mimeType,omitempty"`
	FileURI  string `json:"fileUri,omitempty"`
}

// FunctionCall is a tool invocation emitted by the model.
type FunctionCall struct {
	ID   string          `json:"id,omitempty"`
	Name string          `json:"name"`
	Args json.RawMessage `json:"args,omitempty"`
}

// FunctionResp is a tool result fed back by the client.
type FunctionResp struct {
	ID       string          `json:"id,omitempty"`
	Name     string          `json:"name"`
	Response json.RawMessage `json:"response,omitempty"`
	Parts    []Part          `json:"parts,omitempty"`
}

// Blob is inline binary data, usually an image.
type Blob struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

// Content is one turn.
type Content struct {
	Role  string `json:"role"`
	Parts []Part `json:"parts"`
}

// Tool is a Gemini tool block.
type Tool struct {
	FunctionDeclarations []FunctionDecl `json:"functionDeclarations"`
}

// FunctionDecl declares one callable function.
type FunctionDecl struct {
	Name                 string          `json:"name"`
	Description          string          `json:"description"`
	Parameters           json.RawMessage `json:"parameters,omitempty"`
	ParametersJSONSchema json.RawMessage `json:"parametersJsonSchema,omitempty"`
}

// FlexString unmarshals either a JSON string or JSON number as a string,
// handling Protobuf enums serialized as either names or integers.
type FlexString string

func (f *FlexString) UnmarshalJSON(data []byte) error {
	b := bytes.TrimSpace(data)
	if len(b) == 0 || bytes.Equal(b, []byte("null")) {
		*f = ""
		return nil
	}
	if b[0] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		*f = FlexString(s)
		return nil
	}
	*f = FlexString(b)
	return nil
}

// FunctionCallingConfig mirrors Gemini's toolConfig.functionCallingConfig.
type FunctionCallingConfig struct {
	Mode                 FlexString `json:"mode,omitempty"`
	AllowedFunctionNames []string   `json:"allowedFunctionNames,omitempty"`
}

// ToolConfig mirrors Gemini's toolConfig block.
type ToolConfig struct {
	FunctionCallingConfig *FunctionCallingConfig `json:"functionCallingConfig,omitempty"`
}

// ThinkingConfig mirrors Gemini's thinking knobs.
type ThinkingConfig struct {
	IncludeThoughts bool       `json:"includeThoughts,omitempty"`
	ThinkingBudget  int        `json:"thinkingBudget,omitempty"`
	ThinkingLevel   FlexString `json:"thinkingLevel,omitempty"`
}

// GenerationConfig mirrors the generation parameters forwarded to upstreams.
type GenerationConfig struct {
	MaxOutputTokens    int             `json:"maxOutputTokens,omitempty"`
	Temperature        *float64        `json:"temperature,omitempty"`
	TopP               *float64        `json:"topP,omitempty"`
	TopK               *int            `json:"topK,omitempty"`
	StopSequences      []string        `json:"stopSequences,omitempty"`
	ResponseMimeType   string          `json:"responseMimeType,omitempty"`
	ResponseSchema     json.RawMessage `json:"responseSchema,omitempty"`
	ResponseJSONSchema json.RawMessage `json:"responseJsonSchema,omitempty"`
	ThinkingConfig     *ThinkingConfig `json:"thinkingConfig,omitempty"`
}

// Request is a Gemini generateContent request body.
type Request struct {
	Effort            string            `json:"-"`
	Contents          []Content         `json:"contents"`
	SystemInstruction *Content          `json:"systemInstruction,omitempty"`
	Tools             []Tool            `json:"tools,omitempty"`
	ToolConfig        *ToolConfig       `json:"toolConfig,omitempty"`
	GenerationConfig  *GenerationConfig `json:"generationConfig,omitempty"`
}

// Usage is Gemini's usageMetadata.
type Usage struct {
	PromptTokenCount        int `json:"promptTokenCount,omitempty"`
	CandidatesTokenCount    int `json:"candidatesTokenCount,omitempty"`
	TotalTokenCount         int `json:"totalTokenCount,omitempty"`
	CachedContentTokenCount int `json:"cachedContentTokenCount,omitempty"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount,omitempty"`
}

// Candidate is one generation result.
type Candidate struct {
	Content      Content `json:"content"`
	FinishReason string  `json:"finishReason,omitempty"`
	Index        int     `json:"index"`
}

// Response is a Gemini generateContent response body.
type Response struct {
	Candidates    []Candidate `json:"candidates"`
	UsageMetadata *Usage      `json:"usageMetadata,omitempty"`
	ModelVersion  string      `json:"modelVersion,omitempty"`
}

// CloudEnvelope is the Cloud Code (v1internal) request wrapper used by the IDE.
type CloudEnvelope struct {
	Model     string          `json:"model"`
	Project   string          `json:"project,omitempty"`
	RequestID string          `json:"requestId,omitempty"`
	Request   json.RawMessage `json:"request,omitempty"`
}

// CloudEnvelopeResponse is the Cloud Code (v1internal) response wrapper.
type CloudEnvelopeResponse struct {
	Response any    `json:"response"`
	TraceID  string `json:"traceId,omitempty"`
}

// Model is one entry in GET /v1beta/models or GET /v1beta/models/{model}.
type Model struct {
	Name                       string   `json:"name"`
	BaseModelID                string   `json:"baseModelId,omitempty"`
	Version                    string   `json:"version,omitempty"`
	DisplayName                string   `json:"displayName,omitempty"`
	Description                string   `json:"description,omitempty"`
	InputTokenLimit            int      `json:"inputTokenLimit,omitempty"`
	OutputTokenLimit           int      `json:"outputTokenLimit,omitempty"`
	SupportedGenerationMethods []string `json:"supportedGenerationMethods,omitempty"`
}

// UpstreamModelMeta holds optional model metadata from OpenAI GET /models.
type UpstreamModelMeta struct {
	ID              string `json:"id"`
	OwnedBy         string `json:"owned_by,omitempty"`
	ContextLength   int    `json:"context_length,omitempty"`
	MaxOutputTokens int    `json:"max_output_tokens,omitempty"`
}

// EmbedContentRequest mirrors Gemini :embedContent.
type EmbedContentRequest struct {
	Model                string   `json:"model,omitempty"`
	Content              *Content `json:"content,omitempty"`
	TaskType             string   `json:"taskType,omitempty"`
	Title                string   `json:"title,omitempty"`
	OutputDimensionality int      `json:"outputDimensionality,omitempty"`
}

// BatchEmbedContentRequest mirrors Gemini :batchEmbedContents.
type BatchEmbedContentRequest struct {
	Requests []EmbedContentRequest `json:"requests"`
}

// ContentEmbedding is one embedding vector in Gemini's format.
type ContentEmbedding struct {
	Values []float64 `json:"values"`
}

var dummySig = base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{0x5a}, 64))

// FuncCallPart builds a functionCall part with a placeholder thoughtSignature.
func FuncCallPart(name, args string) Part {
	return FuncCallPartWithID("", name, args)
}

// FuncCallPartWithID builds a functionCall part preserving the upstream call ID.
func FuncCallPartWithID(id, name, args string) Part {
	return Part{
		FunctionCall: &FunctionCall{
			ID:   id,
			Name: name,
			Args: json.RawMessage(OrEmptyJSON(args)),
		},
		ThoughtSignature: dummySig,
	}
}

// OrEmptyJSON returns a valid JSON object string, falling back to {} or {"raw":...}.
func OrEmptyJSON(s string) string {
	s = strings.TrimSpace(s)
	if s == "" || s == "null" {
		return "{}"
	}
	if strings.HasPrefix(s, "{") && json.Valid([]byte(s)) {
		return s
	}
	if strings.HasPrefix(s, "\"") && json.Valid([]byte(s)) {
		var inner string
		if err := json.Unmarshal([]byte(s), &inner); err == nil {
			inner = strings.TrimSpace(inner)
			if strings.HasPrefix(inner, "{") && json.Valid([]byte(inner)) {
				return inner
			}
		}
	}
	b, _ := json.Marshal(map[string]any{"raw": s})
	return string(b)
}

// EffortFromModel extracts the reasoning effort suffix encoded in modelID.
func EffortFromModel(modelID string) string {
	m := strings.TrimPrefix(modelID, "models/")
	for {
		trimmed := m
		for _, suffix := range []string{"-lite", "-preview", "-thinking", "-1p", "-thoughts"} {
			trimmed = strings.TrimSuffix(trimmed, suffix)
		}
		if trimmed == m {
			break
		}
		m = trimmed
	}
	switch {
	case strings.HasSuffix(m, "-max"), strings.HasSuffix(m, "-xhigh"):
		return "xhigh"
	case strings.HasSuffix(m, "-high"):
		return "high"
	case strings.HasSuffix(m, "-medium"):
		return "medium"
	case strings.HasSuffix(m, "-low"):
		return "low"
	default:
		return ""
	}
}

// ResolveEffort derives reasoning_effort from modelID or generationConfig.thinkingConfig.
func ResolveEffort(modelID string, gc *GenerationConfig) string {
	if e := EffortFromModel(modelID); e != "" {
		return e
	}
	if gc == nil || gc.ThinkingConfig == nil {
		return ""
	}
	tc := gc.ThinkingConfig
	lvl := strings.TrimPrefix(strings.ToUpper(strings.TrimSpace(string(tc.ThinkingLevel))), "THINKING_LEVEL_")
	switch lvl {
	case "MINIMAL":
		return "minimal"
	case "LOW", "1":
		return "low"
	case "MEDIUM", "2":
		return "medium"
	case "HIGH", "3", "4":
		return "high"
	case "XHIGH", "MAX", "100":
		return "xhigh"
	}
	if tc.ThinkingBudget > 0 {
		switch {
		case tc.ThinkingBudget <= 2048:
			return "low"
		case tc.ThinkingBudget <= 8192:
			return "medium"
		default:
			return "high"
		}
	}
	return ""
}

// MapFinish maps an OpenAI finish_reason to a Gemini finishReason.
func MapFinish(r string) string {
	switch r {
	case "length":
		return "MAX_TOKENS"
	case "content_filter":
		return "SAFETY"
	default:
		return "STOP"
	}
}

// AppendTextAndThought splits inline <think> tags from text and appends parts.
func AppendTextAndThought(parts []Part, text string, dropThoughts bool) []Part {
	visible, inlineThought := SplitThink(text)
	if inlineThought != "" && !dropThoughts {
		parts = append(parts, Part{Text: inlineThought, Thought: true})
	}
	if visible != "" {
		parts = append(parts, Part{Text: visible})
	}
	return parts
}

// EstimateTokens computes an approximate token count, avoiding base64 inflation.
func EstimateTokens(raw []byte) int {
	payload := raw
	var env CloudEnvelope
	if err := json.Unmarshal(raw, &env); err == nil && len(env.Request) > 0 {
		payload = env.Request
	}
	var wrapped struct {
		GenerateContentRequest json.RawMessage `json:"generateContentRequest"`
	}
	if err := json.Unmarshal(payload, &wrapped); err == nil && len(wrapped.GenerateContentRequest) > 0 {
		payload = wrapped.GenerateContentRequest
	}

	var req Request
	if err := json.Unmarshal(payload, &req); err != nil || (len(req.Contents) == 0 && req.SystemInstruction == nil && len(req.Tools) == 0) {
		if n := len(payload) / 4; n > 0 || len(payload) == 0 {
			return n
		}
		return 1
	}

	chars, blobs := 0, 0
	countContent := func(c *Content) {
		if c == nil {
			return
		}
		chars += len(c.Role)
		for _, p := range c.Parts {
			if !p.Thought {
				chars += len(p.Text)
			}
			if p.FunctionCall != nil {
				chars += len(p.FunctionCall.Name) + len(p.FunctionCall.Args)
			}
			if p.FunctionResp != nil {
				chars += len(p.FunctionResp.Name) + len(p.FunctionResp.Response)
				for _, rp := range p.FunctionResp.Parts {
					chars += len(rp.Text)
					if rp.InlineData != nil {
						blobs++
					}
				}
			}
			if p.InlineData != nil {
				blobs++
			}
		}
	}

	countContent(req.SystemInstruction)
	for i := range req.Contents {
		countContent(&req.Contents[i])
	}
	for _, t := range req.Tools {
		for _, fd := range t.FunctionDeclarations {
			chars += len(fd.Name) + len(fd.Description) + len(fd.Parameters) + len(fd.ParametersJSONSchema)
		}
	}

	if tokens := chars/4 + blobs*258; tokens > 0 || len(payload) == 0 {
		return tokens
	}
	return 1
}

// BuildModel renders a Gemini v1beta Model descriptor.
func BuildModel(id string, defaultOut int, meta *UpstreamModelMeta) Model {
	id = strings.TrimPrefix(id, "models/")
	inLimit, outLimit := 128000, defaultOut
	if outLimit <= 0 {
		outLimit = 32000
	}
	desc := "OpenAI-compatible model proxied by agy-bridge"
	if meta != nil {
		if meta.ContextLength > 0 {
			inLimit = meta.ContextLength
		}
		if meta.MaxOutputTokens > 0 {
			outLimit = meta.MaxOutputTokens
		}
		if meta.OwnedBy != "" {
			desc = fmt.Sprintf("OpenAI-compatible model (%s) proxied by agy-bridge", meta.OwnedBy)
		}
	}
	return Model{
		Name:             "models/" + id,
		BaseModelID:      id,
		Version:          "1.0",
		DisplayName:      FormatDisplayName(id),
		Description:      desc,
		InputTokenLimit:  inLimit,
		OutputTokenLimit: outLimit,
		SupportedGenerationMethods: []string{
			"generateContent",
			"streamGenerateContent",
			"countTokens",
			"embedContent",
			"batchEmbedContents",
		},
	}
}

// FormatDisplayName normalizes any single-case or mixed-case model ID/name
// (snake_case, kebab-case, camelCase, PascalCase, slash/colon paths, ALL CAPS)
// into clean Capitalized Case words while preserving version dots like 2.6.
func FormatDisplayName(s string) string {
	runes := []rune(strings.TrimSpace(s))
	if len(runes) == 0 {
		return ""
	}

	var words []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			words = append(words, capitalizeWord(cur.String()))
			cur.Reset()
		}
	}

	for i, r := range runes {
		if r == '-' || r == '_' || r == '/' || r == ':' || unicode.IsSpace(r) {
			flush()
			continue
		}
		if r == '.' {
			prevDigit := i > 0 && unicode.IsDigit(runes[i-1])
			nextDigit := i+1 < len(runes) && unicode.IsDigit(runes[i+1])
			if !prevDigit && !nextDigit {
				flush()
				continue
			}
		}
		if i > 0 && cur.Len() > 0 {
			prev := runes[i-1]
			nextLower := i+1 < len(runes) && unicode.IsLower(runes[i+1])
			if (unicode.IsLower(prev) && unicode.IsUpper(r)) ||
				(unicode.IsUpper(prev) && unicode.IsUpper(r) && nextLower) {
				flush()
			}
		}
		cur.WriteRune(r)
	}
	flush()
	return strings.Join(words, " ")
}

func capitalizeWord(w string) string {
	var sb strings.Builder
	capped := false
	for _, r := range w {
		if !capped && unicode.IsLetter(r) {
			sb.WriteRune(unicode.ToUpper(r))
			capped = true
			continue
		}
		if unicode.IsLetter(r) {
			sb.WriteRune(unicode.ToLower(r))
		} else {
			sb.WriteRune(r)
		}
	}
	return sb.String()
}
