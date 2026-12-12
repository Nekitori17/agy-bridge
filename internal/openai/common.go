// Package openai translates between Gemini/Cloud Code requests and OpenAI
// /chat/completions, /responses, /completions, /models, and /embeddings APIs.
package openai

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"agy-bridge/internal/gemini"
)

const maxCallIDLen = 40

// CallTracker keeps assistant tool_call IDs and tool response IDs 1:1 paired
// and within OpenAI's 40-character ID limit.
type CallTracker struct {
	seq        int
	usedIDs    map[string]bool
	idAlias    map[string]string
	openOrder  []string
	openNames  map[string]string
	openByName map[string][]string
}

// NewCallTracker creates an empty CallTracker.
func NewCallTracker() *CallTracker {
	return &CallTracker{
		usedIDs:    map[string]bool{},
		idAlias:    map[string]string{},
		openNames:  map[string]string{},
		openByName: map[string][]string{},
	}
}

func (t *CallTracker) Next(explicitID, name string) string {
	orig := strings.TrimSpace(explicitID)
	id := orig
	if id == "" || len(id) > maxCallIDLen || t.usedIDs[id] {
		safeName := sanitizeCallName(name)
		for {
			t.seq++
			prefix := fmt.Sprintf("call_%d_", t.seq)
			candidate := prefix + safeName
			if len(candidate) > maxCallIDLen {
				avail := maxCallIDLen - len(prefix)
				if avail <= 0 {
					candidate = fmt.Sprintf("call_%d", t.seq)
				} else {
					candidate = prefix + safeName[:avail]
				}
			}
			if !t.usedIDs[candidate] {
				id = candidate
				break
			}
		}
		if orig != "" {
			if _, exists := t.idAlias[orig]; !exists {
				t.idAlias[orig] = id
			}
		}
	}
	t.usedIDs[id] = true
	t.openOrder = append(t.openOrder, id)
	t.openNames[id] = name
	t.openByName[name] = append(t.openByName[name], id)
	return id
}

func sanitizeCallName(name string) string {
	var sb strings.Builder
	for i := 0; i < len(name); i++ {
		c := name[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
			sb.WriteByte(c)
		}
	}
	return sb.String()
}

func (t *CallTracker) removeOpen(id string) {
	name, ok := t.openNames[id]
	if !ok {
		return
	}
	delete(t.openNames, id)
	for i, oid := range t.openOrder {
		if oid == id {
			t.openOrder = append(t.openOrder[:i], t.openOrder[i+1:]...)
			break
		}
	}
	q := t.openByName[name]
	for i, qid := range q {
		if qid == id {
			t.openByName[name] = append(q[:i], q[i+1:]...)
			break
		}
	}
}

func (t *CallTracker) Consume(explicitID, name string) (string, bool) {
	if rawID := strings.TrimSpace(explicitID); rawID != "" {
		if alias, ok := t.idAlias[rawID]; ok {
			if _, open := t.openNames[alias]; open {
				delete(t.idAlias, rawID)
				t.removeOpen(alias)
				return alias, true
			}
		}
		if _, ok := t.openNames[rawID]; ok {
			t.removeOpen(rawID)
			return rawID, true
		}
	}
	if q := t.openByName[name]; len(q) > 0 {
		id := q[0]
		t.removeOpen(id)
		return id, true
	}
	return "", false
}

func (t *CallTracker) DrainMissing() []string {
	if len(t.openOrder) == 0 {
		return nil
	}
	missing := make([]string, len(t.openOrder))
	copy(missing, t.openOrder)
	t.openOrder = nil
	t.openNames = map[string]string{}
	t.openByName = map[string][]string{}
	return missing
}

// NormalizedTool is a deduplicated, schema-normalized function declaration.
type NormalizedTool struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

// NormalizedToolsAndChoice filters/normalizes tool declarations and resolves tool_choice.
func NormalizedToolsAndChoice(g gemini.Request) (tools []NormalizedTool, mode string, forcedName string) {
	var allowed map[string]bool
	var fccMode string
	var allowedNames []string
	if g.ToolConfig != nil && g.ToolConfig.FunctionCallingConfig != nil {
		fcc := g.ToolConfig.FunctionCallingConfig
		fccMode = strings.TrimPrefix(strings.ToUpper(strings.TrimSpace(string(fcc.Mode))), "MODE_")
		switch fccMode {
		case "1":
			fccMode = "AUTO"
		case "2":
			fccMode = "ANY"
		case "3":
			fccMode = "NONE"
		case "4":
			fccMode = "VALIDATED"
		}
		allowedNames = fcc.AllowedFunctionNames
		if len(allowedNames) > 0 {
			allowed = make(map[string]bool, len(allowedNames))
			for _, n := range allowedNames {
				allowed[n] = true
			}
		}
	}

	var all, filtered []NormalizedTool
	seenNames := map[string]bool{}
	for _, t := range g.Tools {
		for _, fd := range t.FunctionDeclarations {
			if fd.Name == "" || seenNames[fd.Name] {
				continue
			}
			seenNames[fd.Name] = true
			nt := NormalizedTool{
				Name:        fd.Name,
				Description: fd.Description,
				Parameters:  ToolParameters(fd),
			}
			all = append(all, nt)
			if allowed != nil && allowed[fd.Name] {
				filtered = append(filtered, nt)
			}
		}
	}
	if len(filtered) > 0 {
		tools = filtered
	} else {
		tools = all
	}
	if len(tools) == 0 {
		return nil, "", ""
	}

	switch fccMode {
	case "NONE":
		return tools, "none", ""
	case "ANY":
		if len(allowedNames) == 1 && len(filtered) == 1 {
			return tools, "required", filtered[0].Name
		}
		if len(allowedNames) == 0 && len(tools) == 1 {
			return tools, "required", tools[0].Name
		}
		return tools, "required", ""
	default:
		return tools, "auto", ""
	}
}

// ToolParameters picks and normalizes parametersJsonSchema or parameters.
func ToolParameters(fd gemini.FunctionDecl) json.RawMessage {
	pjs := NonNullRaw(fd.ParametersJSONSchema)
	p := NonNullRaw(fd.Parameters)
	switch {
	case len(pjs) > 0 && !(isEmptyJSONObject(pjs) && len(p) > 0 && !isEmptyJSONObject(p)):
		return gemini.NormalizeToolSchema(pjs)
	case len(p) > 0:
		return gemini.NormalizeToolSchema(p)
	default:
		return json.RawMessage(`{"type":"object","properties":{}}`)
	}
}

func NonNullRaw(b json.RawMessage) json.RawMessage {
	b = bytes.TrimSpace(b)
	if len(b) == 0 || bytes.Equal(b, []byte("null")) {
		return nil
	}
	return b
}

func isEmptyJSONObject(raw json.RawMessage) bool {
	var m map[string]json.RawMessage
	return json.Unmarshal(raw, &m) == nil && len(m) == 0
}

// SystemText concatenates systemInstruction parts into a single prompt string.
func SystemText(g gemini.Request) string {
	if g.SystemInstruction == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range g.SystemInstruction.Parts {
		if p.Text == "" {
			continue
		}
		if sb.Len() > 0 {
			sb.WriteByte('\n')
		}
		sb.WriteString(p.Text)
	}
	return sb.String()
}

// ResolveResponseFormat resolves Gemini responseMimeType/Schema to normalized JSON Schema.
func ResolveResponseFormat(gc *gemini.GenerationConfig) (schema json.RawMessage, wantJSON bool) {
	if gc == nil {
		return nil, false
	}
	if s := NonNullRaw(gc.ResponseJSONSchema); len(s) > 0 {
		return gemini.NormalizeSchema(s), true
	}
	if s := NonNullRaw(gc.ResponseSchema); len(s) > 0 {
		return gemini.NormalizeSchema(s), true
	}
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(gc.ResponseMimeType)), "application/json") {
		return nil, true
	}
	return nil, false
}

// ClampOutputTokens clamps requested tokens when maxOutput > 0.
func ClampOutputTokens(requested, maxOutput int) int {
	if requested <= 0 {
		return 0
	}
	if maxOutput > 0 && requested > maxOutput {
		return maxOutput
	}
	return requested
}

// AppendNote appends a line to sb if note is non-empty.
func AppendNote(sb *strings.Builder, note string) {
	if note == "" {
		return
	}
	if sb.Len() > 0 {
		sb.WriteByte('\n')
	}
	sb.WriteString(note)
}

func makeImagePart(imgURL string, chatFormat bool) map[string]any {
	if chatFormat {
		return map[string]any{"type": "image_url", "image_url": map[string]any{"url": imgURL}}
	}
	return map[string]any{"type": "input_image", "image_url": imgURL}
}

// ResolveInlineData turns inlineData into an image URL or text note.
func ResolveInlineData(b *gemini.Blob) (imageURL, textNote string) {
	if b == nil {
		return "", ""
	}
	mime := strings.ToLower(strings.TrimSpace(b.MimeType))
	if mime == "" {
		mime = "image/png"
	}
	if strings.HasPrefix(mime, "image/") {
		return "data:" + mime + ";base64," + b.Data, ""
	}
	if strings.HasPrefix(mime, "text/") || mime == "application/json" || mime == "application/xml" {
		if decoded, err := base64.StdEncoding.DecodeString(b.Data); err == nil && len(decoded) <= 256*1024 {
			return "", string(decoded)
		}
	}
	return "", fmt.Sprintf("[attached %s omitted]", mime)
}

// ResolveFileData turns fileData into an image URL or text note.
func ResolveFileData(fd *gemini.FileData) (imageURL, textNote string) {
	if fd == nil || strings.TrimSpace(fd.FileURI) == "" {
		return "", ""
	}
	uri := strings.TrimSpace(fd.FileURI)
	mime := strings.ToLower(strings.TrimSpace(fd.MimeType))
	if strings.HasPrefix(mime, "image/") && (strings.HasPrefix(uri, "http://") || strings.HasPrefix(uri, "https://") || strings.HasPrefix(uri, "data:")) {
		return uri, ""
	}
	if mime != "" {
		return "", fmt.Sprintf("[attached file %s: %s]", mime, uri)
	}
	return "", fmt.Sprintf("[attached file: %s]", uri)
}

// ExtractFunctionRespContent extracts text and images from a Gemini FunctionResp.
func ExtractFunctionRespContent(fr *gemini.FunctionResp, chatFormat bool) (text string, images []map[string]any) {
	if fr == nil {
		return "{}", nil
	}
	var sb strings.Builder
	if raw := NonNullRaw(fr.Response); len(raw) > 0 {
		sb.Write(raw)
	}
	for _, p := range fr.Parts {
		switch {
		case p.Text != "":
			AppendNote(&sb, p.Text)
		case p.InlineData != nil:
			if imgURL, note := ResolveInlineData(p.InlineData); imgURL != "" {
				images = append(images, makeImagePart(imgURL, chatFormat))
			} else {
				AppendNote(&sb, note)
			}
		case p.FileData != nil:
			if imgURL, note := ResolveFileData(p.FileData); imgURL != "" {
				images = append(images, makeImagePart(imgURL, chatFormat))
			} else {
				AppendNote(&sb, note)
			}
		}
	}
	if sb.Len() == 0 && len(images) == 0 {
		return "{}", nil
	}
	return sb.String(), images
}

// BuildUsage builds a Gemini Usage if any token count is non-zero.
func BuildUsage(prompt, completion, total, cached, thoughts int) *gemini.Usage {
	if prompt == 0 && completion == 0 && total == 0 {
		return nil
	}
	if total == 0 {
		total = prompt + completion
	}
	return &gemini.Usage{
		PromptTokenCount:        prompt,
		CandidatesTokenCount:    completion,
		TotalTokenCount:         total,
		CachedContentTokenCount: cached,
		ThoughtsTokenCount:      thoughts,
	}
}

// EmitFunc receives converted Gemini parts, finish reason, and usage during streaming.
type EmitFunc func(parts []gemini.Part, finish string, usage *gemini.Usage)

// SSEErrorPayload decodes an OpenAI stream/response error object.
type SSEErrorPayload struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    any    `json:"code"`
}

func (e *SSEErrorPayload) Err() error {
	if e == nil || (e.Message == "" && e.Type == "") {
		return nil
	}
	if e.Message != "" {
		return fmt.Errorf("upstream stream error: %s", e.Message)
	}
	return fmt.Errorf("upstream stream error: %s", e.Type)
}

// ScanSSEData iterates over non-DONE `data:` lines of an SSE stream.
func ScanSSEData(body io.Reader, handle func(data string) error) error {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		if err := handle(data); err != nil {
			return err
		}
	}
	return scanner.Err()
}

// Accum collects streamed OpenAI deltas into final text, thoughts, tool calls, and usage.
type Accum struct {
	DropThoughts   bool
	Text           strings.Builder
	Thought        strings.Builder
	ToolOrder      []int
	Tools          map[int]*ChatToolCall
	byCallID       map[string]int
	lastToolIdx    int
	zeroIndexSplit bool
	Usage          *gemini.Usage
	Finish         string
}

// NewAccum returns an initialized Accum.
func NewAccum() *Accum {
	return &Accum{
		Tools:    map[int]*ChatToolCall{},
		byCallID: map[string]int{},
	}
}

// AddToolDelta merges a streamed ChatToolCall delta into Accum.
func (a *Accum) AddToolDelta(tc ChatToolCall) {
	if a.Tools == nil {
		a.Tools = map[int]*ChatToolCall{}
	}
	if a.byCallID == nil {
		a.byCallID = map[string]int{}
	}

	idx := tc.Index
	if tc.ID != "" {
		if mapped, ok := a.byCallID[tc.ID]; ok {
			idx = mapped
		} else if existing, exists := a.Tools[idx]; exists && existing.ID != "" && existing.ID != tc.ID {
			if idx == 0 {
				a.zeroIndexSplit = true
			}
			idx = len(a.Tools)
			for _, taken := a.Tools[idx]; taken; _, taken = a.Tools[idx] {
				idx++
			}
		}
	} else if a.zeroIndexSplit && tc.Index == 0 && len(a.ToolOrder) > 0 {
		idx = a.lastToolIdx
	}

	cur, ok := a.Tools[idx]
	if !ok {
		cur = &ChatToolCall{Index: idx, Type: "function"}
		a.Tools[idx] = cur
		a.ToolOrder = append(a.ToolOrder, idx)
	}
	a.lastToolIdx = idx
	if tc.ID != "" {
		cur.ID = tc.ID
		a.byCallID[tc.ID] = idx
	}
	if tc.Function.Name != "" && tc.Function.Name != cur.Function.Name {
		cur.Function.Name += tc.Function.Name
	}
	cur.Function.Arguments += tc.Function.Arguments
}

// ToolParts renders accumulated tool calls as Gemini functionCall parts.
func (a *Accum) ToolParts() []gemini.Part {
	parts := make([]gemini.Part, 0, len(a.ToolOrder))
	for _, idx := range a.ToolOrder {
		tc := a.Tools[idx]
		parts = append(parts, gemini.FuncCallPartWithID(tc.ID, tc.Function.Name, tc.Function.Arguments))
	}
	return parts
}

// StripUnsupportedParams removes or downgrades OpenAI request fields rejected by
// an upstream 400 error, returning the updated payload if anything changed.
func StripUnsupportedParams(payload, errBody []byte) (next []byte, changed bool, note string) {
	var body map[string]json.RawMessage
	if err := json.Unmarshal(payload, &body); err != nil {
		return nil, false, ""
	}
	lowerErr := bytes.ToLower(errBody)
	var notes []string

	if mentionsWord(lowerErr, []byte("reasoning_effort")) || mentionsWord(lowerErr, []byte("reasoning")) {
		if rawEffort, has := body["reasoning_effort"]; has {
			switch string(bytes.TrimSpace(rawEffort)) {
			case `"xhigh"`:
				body["reasoning_effort"] = json.RawMessage(`"high"`)
				notes = append(notes, "reasoning_effort->high")
			case `"minimal"`:
				body["reasoning_effort"] = json.RawMessage(`"low"`)
				notes = append(notes, "reasoning_effort->low")
			default:
				delete(body, "reasoning_effort")
				notes = append(notes, "reasoning_effort")
			}
			changed = true
		}
		if rawR, has := body["reasoning"]; has {
			var r map[string]string
			if json.Unmarshal(rawR, &r) == nil && r["effort"] == "xhigh" {
				r["effort"] = "high"
				if b, err := json.Marshal(r); err == nil {
					body["reasoning"] = b
					notes = append(notes, "reasoning.effort->high")
					changed = true
				}
			} else {
				delete(body, "reasoning")
				notes = append(notes, "reasoning")
				changed = true
			}
		}
	}

	if mentionsWord(lowerErr, []byte("stream_options")) {
		if _, has := body["stream_options"]; has {
			delete(body, "stream_options")
			changed = true
			notes = append(notes, "stream_options")
		}
	}

	renamedMaxTokens := false
	if mentionsWord(lowerErr, []byte("max_completion_tokens")) {
		if val, has := body["max_tokens"]; has {
			body["max_completion_tokens"] = val
			delete(body, "max_tokens")
			changed = true
			renamedMaxTokens = true
			notes = append(notes, "max_tokens->max_completion_tokens")
		}
	}
	if !renamedMaxTokens {
		for _, k := range []string{"max_tokens", "max_completion_tokens", "max_output_tokens"} {
			if mentionsWord(lowerErr, []byte(k)) {
				if _, has := body[k]; has {
					delete(body, k)
					changed = true
					notes = append(notes, k)
				}
			}
		}
	}

	if mentionsWord(lowerErr, []byte("tool_choice")) {
		if rawTC, has := body["tool_choice"]; has {
			if !bytes.Equal(bytes.TrimSpace(rawTC), []byte(`"auto"`)) {
				body["tool_choice"] = json.RawMessage(`"auto"`)
				changed = true
				notes = append(notes, "tool_choice->auto")
			} else {
				delete(body, "tool_choice")
				changed = true
				notes = append(notes, "tool_choice")
			}
		}
	}

	if mentionsWord(lowerErr, []byte("response_format")) || mentionsWord(lowerErr, []byte("json_schema")) {
		if _, has := body["response_format"]; has {
			delete(body, "response_format")
			changed = true
			notes = append(notes, "response_format")
		}
		if _, has := body["text"]; has && mentionsWord(lowerErr, []byte("json_schema")) {
			delete(body, "text")
			changed = true
			notes = append(notes, "text")
		}
	}

	for _, k := range []string{"temperature", "top_p", "parallel_tool_calls"} {
		if mentionsWord(lowerErr, []byte(k)) {
			if _, has := body[k]; has {
				delete(body, k)
				changed = true
				notes = append(notes, k)
			}
		}
	}

	if mentionsStopParam(lowerErr) {
		if _, has := body["stop"]; has {
			delete(body, "stop")
			changed = true
			notes = append(notes, "stop")
		}
	}

	if !changed {
		return nil, false, ""
	}
	out, err := json.Marshal(body)
	if err != nil {
		return nil, false, ""
	}
	return out, true, strings.Join(notes, ",")
}

func isIdentChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || b == '_'
}

func mentionsWord(haystack, word []byte) bool {
	if len(word) == 0 {
		return false
	}
	for off := 0; ; {
		idx := bytes.Index(haystack[off:], word)
		if idx < 0 {
			return false
		}
		start := off + idx
		end := start + len(word)
		if (start == 0 || !isIdentChar(haystack[start-1])) && (end == len(haystack) || !isIdentChar(haystack[end])) {
			return true
		}
		off = start + 1
	}
}

func mentionsStopParam(lowerErr []byte) bool {
	for _, pat := range [][]byte{
		[]byte("'stop'"), []byte(`"stop"`), []byte("`stop`"),
		[]byte("parameter stop"), []byte("parameter: stop"),
		[]byte("field stop"), []byte("field: stop"), []byte("permitted: stop"),
	} {
		if bytes.Contains(lowerErr, pat) {
			return true
		}
	}
	return false
}
