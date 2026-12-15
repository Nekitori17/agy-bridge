package openai

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"agy-bridge/internal/gemini"
)

// BuildCompletionsRequest translates a Gemini Request into an OpenAI legacy POST /completions payload.
func BuildCompletionsRequest(g gemini.Request, model string, stream bool, maxOutput int) ([]byte, error) {
	var sb strings.Builder
	if sys := SystemText(g); sys != "" {
		sb.WriteString("System: ")
		sb.WriteString(sys)
		sb.WriteString("\n\n")
	}
	for _, c := range g.Contents {
		role := "User"
		if c.Role == "model" || c.Role == "assistant" {
			role = "Assistant"
		}
		var parts []string
		for _, p := range c.Parts {
			switch {
			case p.Text != "" && !p.Thought:
				parts = append(parts, p.Text)
			case p.InlineData != nil:
				if _, note := ResolveInlineData(p.InlineData); note != "" {
					parts = append(parts, note)
				} else {
					parts = append(parts, "[attached image]")
				}
			case p.FileData != nil:
				if _, note := ResolveFileData(p.FileData); note != "" {
					parts = append(parts, note)
				} else {
					parts = append(parts, "[attached file]")
				}
			case p.ExecutableCode != nil:
				parts = append(parts, fmt.Sprintf("[executable code (%s):\n%s]", p.ExecutableCode.Language, p.ExecutableCode.Code))
			case p.CodeExecutionResult != nil:
				parts = append(parts, fmt.Sprintf("[code execution result (%s):\n%s]", p.CodeExecutionResult.Outcome, p.CodeExecutionResult.Output))
			case p.FunctionCall != nil:
				parts = append(parts, "[call "+p.FunctionCall.Name+"("+string(p.FunctionCall.Args)+")]")
			case p.FunctionResp != nil:
				respText, _ := ExtractFunctionRespContent(p.FunctionResp, false)
				parts = append(parts, "[result "+p.FunctionResp.Name+": "+respText+"]")
			}
		}
		if len(parts) > 0 {
			sb.WriteString(role)
			sb.WriteString(": ")
			sb.WriteString(strings.Join(parts, "\n"))
			sb.WriteString("\n\n")
		}
	}
	sb.WriteString("Assistant:")

	body := map[string]any{
		"model":  model,
		"prompt": sb.String(),
		"stream": stream,
	}
	if stream {
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	if gc := g.GenerationConfig; gc != nil {
		if gc.CandidateCount > 1 {
			body["n"] = gc.CandidateCount
		}
		if n := ClampOutputTokens(gc.MaxOutputTokens, maxOutput); n > 0 {
			body["max_tokens"] = n
		}
		if gc.Temperature != nil {
			body["temperature"] = *gc.Temperature
		}
		if gc.TopP != nil {
			body["top_p"] = *gc.TopP
		}
		if gc.PresencePenalty != nil {
			body["presence_penalty"] = *gc.PresencePenalty
		}
		if gc.FrequencyPenalty != nil {
			body["frequency_penalty"] = *gc.FrequencyPenalty
		}
		if gc.Seed != nil {
			body["seed"] = *gc.Seed
		}
		if gc.Logprobs != nil {
			body["logprobs"] = *gc.Logprobs
		}
		if len(gc.StopSequences) > 0 {
			body["stop"] = gc.StopSequences
		}
	}
	return json.Marshal(body)
}

// DecodeCompletionsNonStream converts an OpenAI /completions response into a Gemini Response.
func DecodeCompletionsNonStream(body io.Reader, modelVersion string, dropThoughts bool) (gemini.Response, error) {
	var out struct {
		Error   *SSEErrorPayload `json:"error"`
		Choices []struct {
			Index        int    `json:"index"`
			Text         string `json:"text"`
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

	gr := gemini.Response{ModelVersion: modelVersion}
	if len(out.Choices) == 0 {
		gr.Candidates = []gemini.Candidate{{Index: 0}}
	} else {
		gr.Candidates = make([]gemini.Candidate, 0, len(out.Choices))
		for i, ch := range out.Choices {
			parts := gemini.AppendTextAndThought(nil, ch.Text, dropThoughts)
			if len(parts) == 0 {
				parts = append(parts, gemini.Part{Text: ""})
			}
			idx := ch.Index
			if idx == 0 && i > 0 {
				idx = i
			}
			gr.Candidates = append(gr.Candidates, gemini.Candidate{
				Index:        idx,
				Content:      gemini.Content{Role: "model", Parts: parts},
				FinishReason: gemini.MapFinish(ch.FinishReason),
			})
		}
	}
	gr.UsageMetadata = out.Usage.toGemini()
	return gr, nil
}

// PumpCompletionsStream reads an OpenAI /completions SSE stream into acc and emits deltas.
func PumpCompletionsStream(body io.Reader, acc *Accum, emit EmitFunc) error {
	return ScanSSEData(body, func(data string) error {
		var chunk struct {
			Error   *SSEErrorPayload `json:"error"`
			Choices []struct {
				Text         string `json:"text"`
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
			if ch.Text != "" {
				acc.Text.WriteString(ch.Text)
				emit([]gemini.Part{{Text: ch.Text}}, "", nil)
			}
			if ch.FinishReason != "" {
				acc.Finish = ch.FinishReason
			}
		}
		return nil
	})
}
