package openai

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"agy-bridge/internal/gemini"
)

// BuildResponsesRequest translates a Gemini Request into an OpenAI POST /responses payload.
func BuildResponsesRequest(g gemini.Request, model string, stream bool, maxOutput int) ([]byte, error) {
	input := []any{}
	tracker := NewCallTracker()

	flushMissingTools := func() {
		for _, missingID := range tracker.DrainMissing() {
			input = append(input, map[string]any{
				"type":    "function_call_output",
				"call_id": missingID,
				"output":  `{"status":"cancelled or omitted"}`,
			})
		}
	}

	for _, c := range g.Contents {
		isModel := c.Role == "model" || c.Role == "assistant"

		var text strings.Builder
		var contentParts []map[string]any
		var orphanImages []map[string]any
		var rawCalls []*gemini.FunctionCall
		var outputItems []map[string]any
		var orphanNotes []string

		for _, p := range c.Parts {
			switch {
			case p.FunctionCall != nil:
				rawCalls = append(rawCalls, p.FunctionCall)
			case p.FunctionResp != nil:
				respText, respImages := ExtractFunctionRespContent(p.FunctionResp, false)
				if id, ok := tracker.Consume(p.FunctionResp.ID, p.FunctionResp.Name); ok {
					var outVal any = respText
					if len(respImages) > 0 {
						outParts := make([]map[string]any, 0, 1+len(respImages))
						if respText != "" {
							outParts = append(outParts, map[string]any{"type": "input_text", "text": respText})
						}
						outParts = append(outParts, respImages...)
						outVal = outParts
					}
					outputItems = append(outputItems, map[string]any{
						"type":    "function_call_output",
						"call_id": id,
						"output":  outVal,
					})
				} else {
					orphanNotes = append(orphanNotes, fmt.Sprintf("[tool result %s: %s]", p.FunctionResp.Name, respText))
					if isModel {
						orphanImages = append(orphanImages, respImages...)
					} else {
						contentParts = append(contentParts, respImages...)
					}
				}
			case p.InlineData != nil:
				if part, note := ResolveInlineDataPart(p.InlineData, false); part != nil {
					contentParts = append(contentParts, part)
				} else {
					AppendNote(&text, note)
				}
			case p.FileData != nil:
				if part, note := ResolveFileDataPart(p.FileData, false); part != nil {
					contentParts = append(contentParts, part)
				} else {
					AppendNote(&text, note)
				}
			case p.ExecutableCode != nil:
				AppendNote(&text, fmt.Sprintf("[executable code (%s):\n%s]", p.ExecutableCode.Language, p.ExecutableCode.Code))
			case p.CodeExecutionResult != nil:
				AppendNote(&text, fmt.Sprintf("[code execution result (%s):\n%s]", p.CodeExecutionResult.Outcome, p.CodeExecutionResult.Output))
			case p.Text != "" && !p.Thought:
				text.WriteString(p.Text)
			}
		}

		for _, item := range outputItems {
			input = append(input, item)
		}

		if isModel {
			if len(contentParts) > 0 {
				AppendNote(&text, fmt.Sprintf("[%d attached image(s) omitted]", len(contentParts)))
			}
			if len(orphanNotes) > 0 || len(orphanImages) > 0 {
				flushMissingTools()
				if len(orphanImages) > 0 {
					var oparts []map[string]any
					if len(orphanNotes) > 0 {
						oparts = append(oparts, map[string]any{"type": "input_text", "text": strings.Join(orphanNotes, "\n")})
					}
					oparts = append(oparts, orphanImages...)
					input = append(input, map[string]any{"type": "message", "role": "user", "content": oparts})
				} else {
					input = append(input, map[string]any{"type": "message", "role": "user", "content": strings.Join(orphanNotes, "\n")})
				}
			}
			if text.Len() > 0 || len(rawCalls) > 0 {
				flushMissingTools()
				if text.Len() > 0 {
					input = append(input, map[string]any{
						"type":    "message",
						"role":    "assistant",
						"content": []map[string]any{{"type": "output_text", "text": text.String()}},
					})
				}
				for _, fc := range rawCalls {
					id := tracker.Next(fc.ID, fc.Name)
					input = append(input, map[string]any{
						"type":      "function_call",
						"call_id":   id,
						"name":      fc.Name,
						"arguments": gemini.OrEmptyJSON(string(fc.Args)),
					})
				}
			}
		} else {
			for _, note := range orphanNotes {
				AppendNote(&text, note)
			}
			if text.Len() > 0 || len(contentParts) > 0 {
				flushMissingTools()
				if len(contentParts) > 0 {
					var parts []map[string]any
					if text.Len() > 0 {
						parts = append(parts, map[string]any{"type": "input_text", "text": text.String()})
					}
					parts = append(parts, contentParts...)
					input = append(input, map[string]any{"type": "message", "role": "user", "content": parts})
				} else {
					input = append(input, map[string]any{"type": "message", "role": "user", "content": text.String()})
				}
			}
		}
	}
	flushMissingTools()

	sys := SystemText(g)
	if len(input) == 0 {
		input = append(input, map[string]any{"type": "message", "role": "user", "content": " "})
	}

	body := map[string]any{
		"model":  model,
		"input":  input,
		"stream": stream,
	}
	if sys != "" {
		body["instructions"] = sys
	}

	var tools []map[string]any
	if decls, mode, forcedName := NormalizedToolsAndChoice(g); len(decls) > 0 {
		tools = make([]map[string]any, 0, len(decls))
		for _, d := range decls {
			tl := map[string]any{
				"type":       "function",
				"name":       d.Name,
				"parameters": d.Parameters,
				"strict":     false,
			}
			if d.Description != "" {
				tl["description"] = d.Description
			}
			tools = append(tools, tl)
		}
		if forcedName != "" {
			body["tool_choice"] = map[string]any{"type": "function", "name": forcedName}
		} else {
			body["tool_choice"] = mode
		}
	}
	hasWebSearch, hasCodeExec := false, false
	for _, t := range g.Tools {
		if !hasWebSearch && (len(NonNullRaw(t.GoogleSearch)) > 0 || len(NonNullRaw(t.GoogleSearchRetrieval)) > 0) {
			tools = append(tools, map[string]any{"type": "web_search_preview"})
			hasWebSearch = true
		}
		if !hasCodeExec && len(NonNullRaw(t.CodeExecution)) > 0 {
			tools = append(tools, map[string]any{"type": "code_interpreter", "container": map[string]any{"type": "auto"}})
			hasCodeExec = true
		}
	}
	if len(tools) > 0 {
		body["tools"] = tools
	}

	if g.Effort != "" {
		body["reasoning"] = map[string]any{"effort": g.Effort}
	}

	if gc := g.GenerationConfig; gc != nil {
		if n := ClampOutputTokens(gc.MaxOutputTokens, maxOutput); n > 0 {
			if n < 16 {
				n = 16
			}
			body["max_output_tokens"] = n
		}
		if gc.Temperature != nil {
			body["temperature"] = *gc.Temperature
		}
		if gc.TopP != nil {
			body["top_p"] = *gc.TopP
		}
		if schema, wantJSON := ResolveResponseFormat(gc); wantJSON {
			if len(schema) > 0 {
				body["text"] = map[string]any{
					"format": map[string]any{"type": "json_schema", "name": "response", "schema": schema, "strict": false},
				}
			} else {
				body["text"] = map[string]any{"format": map[string]any{"type": "json_object"}}
			}
		}
	}

	return json.Marshal(body)
}

type responsesPayload struct {
	Status            string           `json:"status"`
	Error             *SSEErrorPayload `json:"error"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Output []struct {
		Type    string `json:"type"`
		Name    string `json:"name"`
		CallID  string `json:"call_id"`
		Args    string `json:"arguments"`
		Result  string `json:"result"`
		Summary []struct {
			Text string `json:"text"`
		} `json:"summary"`
		Content []struct {
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		} `json:"content"`
	} `json:"output"`
	Usage *responsesUsage `json:"usage"`
}

type responsesUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	TotalTokens        int `json:"total_tokens"`
	InputTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

func (u *responsesUsage) toGemini() *gemini.Usage {
	if u == nil {
		return nil
	}
	cached, thoughts := 0, 0
	if u.InputTokensDetails != nil {
		cached = u.InputTokensDetails.CachedTokens
	}
	if u.OutputTokensDetails != nil {
		thoughts = u.OutputTokensDetails.ReasoningTokens
	}
	return BuildUsage(u.InputTokens, u.OutputTokens, u.TotalTokens, cached, thoughts)
}

func mapResponsesFinish(status, reason string) string {
	if status == "incomplete" && reason == "max_output_tokens" {
		return "length"
	}
	if reason == "content_filter" {
		return "content_filter"
	}
	return "stop"
}

// DecodeResponsesNonStream converts a non-streaming /responses body to Gemini format.
func DecodeResponsesNonStream(body io.Reader, modelVersion string, dropThoughts bool) (gemini.Response, error) {
	var out responsesPayload
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return gemini.Response{}, err
	}
	if err := out.Error.Err(); err != nil {
		return gemini.Response{}, err
	}
	if out.Status == "failed" && len(out.Output) == 0 {
		return gemini.Response{}, fmt.Errorf("upstream response failed")
	}

	var parts []gemini.Part
	for _, item := range out.Output {
		switch item.Type {
		case "reasoning":
			if dropThoughts {
				continue
			}
			for _, s := range item.Summary {
				if s.Text != "" {
					parts = append(parts, gemini.Part{Text: s.Text, Thought: true})
				}
			}
			for _, c := range item.Content {
				if c.Text != "" {
					parts = append(parts, gemini.Part{Text: c.Text, Thought: true})
				}
			}
		case "message":
			for _, c := range item.Content {
				txt := c.Text
				if txt == "" {
					txt = c.Refusal
				}
				if txt != "" {
					parts = gemini.AppendTextAndThought(parts, txt, dropThoughts)
				}
			}
		case "function_call":
			parts = append(parts, gemini.FuncCallPartWithID(item.CallID, item.Name, item.Args))
		case "image_generation_call":
			if item.Result != "" {
				parts = append(parts, gemini.Part{
					InlineData: &gemini.Blob{MimeType: "image/png", Data: item.Result},
				})
			}
		}
	}
	if len(parts) == 0 {
		parts = append(parts, gemini.Part{Text: ""})
	}

	reason := ""
	if out.IncompleteDetails != nil {
		reason = out.IncompleteDetails.Reason
	}
	return gemini.Response{
		ModelVersion: modelVersion,
		Candidates: []gemini.Candidate{{
			Index:        0,
			Content:      gemini.Content{Role: "model", Parts: parts},
			FinishReason: gemini.MapFinish(mapResponsesFinish(out.Status, reason)),
		}},
		UsageMetadata: out.Usage.toGemini(),
	}, nil
}

// PumpResponsesStream reads an OpenAI /responses SSE stream into acc and emits deltas.
func PumpResponsesStream(body io.Reader, acc *Accum, emit EmitFunc) error {
	byItemID := map[string]int{}
	idxItemID := map[int]string{}
	nextIdx := 0

	ensureTool := func(itemID string, outputIdx int, name, callID string) *ChatToolCall {
		if itemID != "" {
			if idx, ok := byItemID[itemID]; ok {
				return acc.Tools[idx]
			}
			if tc, ok := acc.Tools[outputIdx]; ok && idxItemID[outputIdx] == "" {
				byItemID[itemID] = outputIdx
				idxItemID[outputIdx] = itemID
				return tc
			}
		}
		if tc, ok := acc.Tools[outputIdx]; ok && itemID == "" {
			return tc
		}
		idx := outputIdx
		if _, exists := acc.Tools[idx]; exists {
			idx = nextIdx
			for _, taken := acc.Tools[idx]; taken; _, taken = acc.Tools[idx] {
				idx++
			}
		}
		if idx >= nextIdx {
			nextIdx = idx + 1
		}
		tc := &ChatToolCall{Index: idx, ID: callID, Type: "function", Function: ChatFunc{Name: name}}
		acc.Tools[idx] = tc
		acc.ToolOrder = append(acc.ToolOrder, idx)
		if itemID != "" {
			byItemID[itemID] = idx
			idxItemID[idx] = itemID
		}
		return tc
	}

	return ScanSSEData(body, func(data string) error {
		var ev struct {
			Type        string           `json:"type"`
			Message     string           `json:"message"`
			Error       *SSEErrorPayload `json:"error"`
			Delta       string           `json:"delta"`
			Name        string           `json:"name"`
			Arguments   string           `json:"arguments"`
			ItemID      string           `json:"item_id"`
			OutputIndex int              `json:"output_index"`
			Item        *struct {
				ID        string `json:"id"`
				Type      string `json:"type"`
				Name      string `json:"name"`
				CallID    string `json:"call_id"`
				Arguments string `json:"arguments"`
			} `json:"item"`
			Response *responsesPayload `json:"response"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			return nil
		}

		switch ev.Type {
		case "error":
			if err := ev.Error.Err(); err != nil {
				return err
			}
			if ev.Message != "" {
				return fmt.Errorf("upstream stream error: %s", ev.Message)
			}
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			if ev.Delta != "" {
				acc.Thought.WriteString(ev.Delta)
				if !acc.DropThoughts {
					emit([]gemini.Part{{Text: ev.Delta, Thought: true}}, "", nil)
				}
			}
		case "response.output_text.delta", "response.refusal.delta":
			if ev.Delta != "" {
				acc.Text.WriteString(ev.Delta)
				emit([]gemini.Part{{Text: ev.Delta}}, "", nil)
			}
		case "response.output_item.added":
			if ev.Item != nil && ev.Item.Type == "function_call" {
				tc := ensureTool(ev.Item.ID, ev.OutputIndex, ev.Item.Name, ev.Item.CallID)
				tc.Function.Arguments += ev.Item.Arguments
			}
		case "response.function_call_arguments.delta":
			tc := ensureTool(ev.ItemID, ev.OutputIndex, "", "")
			tc.Function.Arguments += ev.Delta
		case "response.function_call_arguments.done":
			tc := ensureTool(ev.ItemID, ev.OutputIndex, ev.Name, "")
			if ev.Name != "" && tc.Function.Name == "" {
				tc.Function.Name = ev.Name
			}
			if ev.Arguments != "" {
				tc.Function.Arguments = ev.Arguments
			}
		case "response.output_item.done":
			if ev.Item != nil && ev.Item.Type == "function_call" {
				tc := ensureTool(ev.Item.ID, ev.OutputIndex, ev.Item.Name, ev.Item.CallID)
				if ev.Item.Name != "" {
					tc.Function.Name = ev.Item.Name
				}
				if ev.Item.CallID != "" {
					tc.ID = ev.Item.CallID
				}
				if ev.Item.Arguments != "" && tc.Function.Arguments == "" {
					tc.Function.Arguments = ev.Item.Arguments
				}
			}
		case "response.completed", "response.incomplete":
			if ev.Response != nil {
				if acc.Text.Len() == 0 && len(acc.ToolOrder) == 0 && len(ev.Response.Output) > 0 {
					for i, item := range ev.Response.Output {
						switch item.Type {
						case "reasoning":
							if !acc.DropThoughts && acc.Thought.Len() == 0 {
								for _, s := range item.Summary {
									if s.Text != "" {
										acc.Thought.WriteString(s.Text)
										emit([]gemini.Part{{Text: s.Text, Thought: true}}, "", nil)
									}
								}
							}
						case "message":
							for _, c := range item.Content {
								txt := c.Text
								if txt == "" {
									txt = c.Refusal
								}
								if txt != "" {
									acc.Text.WriteString(txt)
									emit([]gemini.Part{{Text: txt}}, "", nil)
								}
							}
						case "function_call":
							tc := ensureTool("", i, item.Name, item.CallID)
							if item.Name != "" {
								tc.Function.Name = item.Name
							}
							if item.CallID != "" {
								tc.ID = item.CallID
							}
							if item.Args != "" {
								tc.Function.Arguments = item.Args
							}
						case "image_generation_call":
							if item.Result != "" {
								emit([]gemini.Part{{InlineData: &gemini.Blob{MimeType: "image/png", Data: item.Result}}}, "", nil)
							}
						}
					}
				}
				if u := ev.Response.Usage.toGemini(); u != nil {
					acc.Usage = u
				}
				reason := ""
				if ev.Response.IncompleteDetails != nil {
					reason = ev.Response.IncompleteDetails.Reason
				}
				acc.Finish = mapResponsesFinish(ev.Response.Status, reason)
			}
		case "response.failed":
			if ev.Response != nil {
				if err := ev.Response.Error.Err(); err != nil {
					return err
				}
			}
			return fmt.Errorf("upstream response failed")
		}
		return nil
	})
}
