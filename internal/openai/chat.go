package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"agy-bridge/internal/gemini"
)

// ChatMessage is one message in an OpenAI /chat/completions request.
type ChatMessage struct {
	Role       string         `json:"role"`
	Content    any            `json:"content,omitempty"`
	ToolCalls  []ChatToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
}

// ChatToolCall is a tool invocation in /chat/completions.
type ChatToolCall struct {
	Index    int      `json:"index,omitempty"`
	ID       string   `json:"id,omitempty"`
	Type     string   `json:"type,omitempty"`
	Function ChatFunc `json:"function"`
}

// ChatFunc holds the name/arguments pair of a tool call.
type ChatFunc struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ChatTool is a tool declaration in /chat/completions.
type ChatTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
	} `json:"function"`
}

// BuildChatRequest translates a Gemini Request into an OpenAI /chat/completions payload.
func BuildChatRequest(g gemini.Request, model string, stream bool, maxOutput int) ([]byte, error) {
	msgs := []ChatMessage{}
	if sys := SystemText(g); sys != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: sys})
	}

	tracker := NewCallTracker()
	var pendingToolImages []map[string]any

	flushMissingTools := func() {
		for _, missingID := range tracker.DrainMissing() {
			msgs = append(msgs, ChatMessage{
				Role:       "tool",
				ToolCallID: missingID,
				Content:    `{"status":"cancelled or omitted"}`,
			})
		}
		if len(pendingToolImages) > 0 {
			parts := make([]map[string]any, 0, 1+len(pendingToolImages))
			parts = append(parts, map[string]any{"type": "text", "text": "[tool response image(s)]"})
			parts = append(parts, pendingToolImages...)
			msgs = append(msgs, ChatMessage{Role: "user", Content: parts})
			pendingToolImages = nil
		}
	}

	for _, c := range g.Contents {
		isModel := c.Role == "model" || c.Role == "assistant"

		var rawCalls []*gemini.FunctionCall
		var toolMsgs []ChatMessage
		var orphanNotes []string
		var text strings.Builder
		var images []map[string]any

		for _, p := range c.Parts {
			switch {
			case p.FunctionCall != nil:
				rawCalls = append(rawCalls, p.FunctionCall)
			case p.FunctionResp != nil:
				respText, respImages := ExtractFunctionRespContent(p.FunctionResp, true)
				if id, ok := tracker.Consume(p.FunctionResp.ID, p.FunctionResp.Name); ok {
					if respText == "" {
						respText = "[image attached]"
					}
					toolMsgs = append(toolMsgs, ChatMessage{Role: "tool", ToolCallID: id, Content: respText})
					pendingToolImages = append(pendingToolImages, respImages...)
				} else {
					orphanNotes = append(orphanNotes, fmt.Sprintf("[tool result %s: %s]", p.FunctionResp.Name, respText))
					if isModel {
						pendingToolImages = append(pendingToolImages, respImages...)
					} else {
						images = append(images, respImages...)
					}
				}
			case p.InlineData != nil:
				if imgURL, note := ResolveInlineData(p.InlineData); imgURL != "" {
					images = append(images, makeImagePart(imgURL, true))
				} else {
					AppendNote(&text, note)
				}
			case p.FileData != nil:
				if imgURL, note := ResolveFileData(p.FileData); imgURL != "" {
					images = append(images, makeImagePart(imgURL, true))
				} else {
					AppendNote(&text, note)
				}
			case p.Text != "" && !p.Thought:
				text.WriteString(p.Text)
			}
		}

		if len(toolMsgs) > 0 {
			msgs = append(msgs, toolMsgs...)
		}

		if isModel {
			if len(images) > 0 {
				AppendNote(&text, fmt.Sprintf("[%d attached image(s) omitted]", len(images)))
			}
			if len(orphanNotes) > 0 {
				flushMissingTools()
				msgs = append(msgs, ChatMessage{Role: "user", Content: strings.Join(orphanNotes, "\n")})
			}
			if len(rawCalls) > 0 || text.Len() > 0 {
				flushMissingTools()
				calls := make([]ChatToolCall, 0, len(rawCalls))
				for _, fc := range rawCalls {
					id := tracker.Next(fc.ID, fc.Name)
					calls = append(calls, ChatToolCall{
						ID: id, Type: "function",
						Function: ChatFunc{Name: fc.Name, Arguments: gemini.OrEmptyJSON(string(fc.Args))},
					})
				}
				m := ChatMessage{Role: "assistant", ToolCalls: calls}
				if text.Len() > 0 || len(calls) == 0 {
					m.Content = text.String()
				}
				msgs = append(msgs, m)
			}
		} else {
			for _, note := range orphanNotes {
				AppendNote(&text, note)
			}
			if text.Len() > 0 || len(images) > 0 {
				flushMissingTools()
				if len(images) > 0 {
					var parts []map[string]any
					if text.Len() > 0 {
						parts = append(parts, map[string]any{"type": "text", "text": text.String()})
					}
					parts = append(parts, images...)
					msgs = append(msgs, ChatMessage{Role: "user", Content: parts})
				} else {
					msgs = append(msgs, ChatMessage{Role: "user", Content: text.String()})
				}
			}
		}
	}
	flushMissingTools()

	if len(msgs) == 0 {
		msgs = append(msgs, ChatMessage{Role: "user", Content: " "})
	}

	body := map[string]any{
		"model":    model,
		"messages": msgs,
		"stream":   stream,
	}
	if stream {
		body["stream_options"] = map[string]any{"include_usage": true}
	}

	if decls, mode, forcedName := NormalizedToolsAndChoice(g); len(decls) > 0 {
		tools := make([]ChatTool, 0, len(decls))
		for _, d := range decls {
			var tl ChatTool
			tl.Type = "function"
			tl.Function.Name = d.Name
			tl.Function.Description = d.Description
			tl.Function.Parameters = d.Parameters
			tools = append(tools, tl)
		}
		body["tools"] = tools
		if forcedName != "" {
			body["tool_choice"] = map[string]any{
				"type":     "function",
				"function": map[string]any{"name": forcedName},
			}
		} else {
			body["tool_choice"] = mode
		}
	}

	if g.Effort != "" {
		body["reasoning_effort"] = g.Effort
	}

	if gc := g.GenerationConfig; gc != nil {
		if n := ClampOutputTokens(gc.MaxOutputTokens, maxOutput); n > 0 {
			body["max_tokens"] = n
		}
		if gc.Temperature != nil {
			body["temperature"] = *gc.Temperature
		}
		if gc.TopP != nil {
			body["top_p"] = *gc.TopP
		}
		if len(gc.StopSequences) > 0 {
			body["stop"] = gc.StopSequences
		}
		if schema, wantJSON := ResolveResponseFormat(gc); wantJSON {
			if len(schema) > 0 {
				body["response_format"] = map[string]any{
					"type":        "json_schema",
					"json_schema": map[string]any{"name": "response", "schema": schema},
				}
			} else {
				body["response_format"] = map[string]any{"type": "json_object"}
			}
		}
	}

	return json.Marshal(body)
}

type reasoningPart struct {
	Text    string `json:"text"`
	Summary string `json:"summary"`
}

func extractReasoningDetails(items []reasoningPart) string {
	if len(items) == 0 {
		return ""
	}
	var sb strings.Builder
	for _, it := range items {
		if it.Text != "" {
			sb.WriteString(it.Text)
		} else if it.Summary != "" {
			sb.WriteString(it.Summary)
		}
	}
	return sb.String()
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

type chatUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	TotalTokens         int `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *chatUsage) toGemini() *gemini.Usage {
	if u == nil {
		return nil
	}
	return BuildUsage(u.PromptTokens, u.CompletionTokens, u.TotalTokens, u.PromptTokensDetails.CachedTokens, u.CompletionTokensDetails.ReasoningTokens)
}

// DecodeChatNonStream converts a non-streaming /chat/completions response to Gemini format.
func DecodeChatNonStream(body io.Reader, modelVersion string, dropThoughts bool) (gemini.Response, error) {
	var out struct {
		Error   *SSEErrorPayload `json:"error"`
		Choices []struct {
			Message struct {
				Content          json.RawMessage `json:"content"`
				ReasoningContent string          `json:"reasoning_content"`
				Reasoning        string          `json:"reasoning"`
				ReasoningDetails []reasoningPart `json:"reasoning_details"`
				ToolCalls        []ChatToolCall  `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage *chatUsage `json:"usage"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return gemini.Response{}, err
	}
	if len(out.Choices) == 0 {
		if err := out.Error.Err(); err != nil {
			return gemini.Response{}, err
		}
	}

	gr := gemini.Response{ModelVersion: modelVersion, Candidates: []gemini.Candidate{{Index: 0}}}
	if len(out.Choices) > 0 {
		ch := out.Choices[0]
		var parts []gemini.Part
		reasoning := ch.Message.ReasoningContent
		if reasoning == "" {
			reasoning = ch.Message.Reasoning
		}
		if reasoning == "" {
			reasoning = extractReasoningDetails(ch.Message.ReasoningDetails)
		}
		if reasoning != "" && !dropThoughts {
			parts = append(parts, gemini.Part{Text: reasoning, Thought: true})
		}
		parts = gemini.AppendTextAndThought(parts, extractChatMessageContent(ch.Message.Content), dropThoughts)
		for _, tc := range ch.Message.ToolCalls {
			parts = append(parts, gemini.FuncCallPartWithID(tc.ID, tc.Function.Name, tc.Function.Arguments))
		}
		if len(parts) == 0 {
			parts = append(parts, gemini.Part{Text: ""})
		}
		gr.Candidates[0].Content = gemini.Content{Role: "model", Parts: parts}
		gr.Candidates[0].FinishReason = gemini.MapFinish(ch.FinishReason)
	}
	gr.UsageMetadata = out.Usage.toGemini()
	return gr, nil
}

func extractChatMessageContent(raw json.RawMessage) string {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			sb.WriteString(p.Text)
		}
		return sb.String()
	}
	return ""
}

// PumpChatStream reads an OpenAI /chat/completions SSE stream into acc and emits deltas.
func PumpChatStream(body io.Reader, acc *Accum, emit EmitFunc) error {
	return ScanSSEData(body, func(data string) error {
		var chunk struct {
			Error   *SSEErrorPayload `json:"error"`
			Choices []struct {
				Delta struct {
					Content          string          `json:"content"`
					ReasoningContent string          `json:"reasoning_content"`
					Reasoning        string          `json:"reasoning"`
					ReasoningDetails []reasoningPart `json:"reasoning_details"`
					ToolCalls        []ChatToolCall  `json:"tool_calls"`
				} `json:"delta"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Usage *chatUsage `json:"usage"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return nil
		}
		if err := chunk.Error.Err(); err != nil {
			return err
		}
		if u := chunk.Usage.toGemini(); u != nil {
			acc.Usage = u
		}
		for _, ch := range chunk.Choices {
			if t := firstNonEmpty(ch.Delta.ReasoningContent, ch.Delta.Reasoning, extractReasoningDetails(ch.Delta.ReasoningDetails)); t != "" {
				acc.Thought.WriteString(t)
				if !acc.DropThoughts {
					emit([]gemini.Part{{Text: t, Thought: true}}, "", nil)
				}
			}
			if ch.Delta.Content != "" {
				acc.Text.WriteString(ch.Delta.Content)
				emit([]gemini.Part{{Text: ch.Delta.Content}}, "", nil)
			}
			for _, tc := range ch.Delta.ToolCalls {
				acc.AddToolDelta(tc)
			}
			if ch.FinishReason != "" {
				acc.Finish = ch.FinishReason
			}
		}
		return nil
	})
}
