package openai

import (
	"encoding/json"
	"io"
	"sort"
	"strings"

	"agy-bridge/internal/gemini"
)

// DecodeModels parses an OpenAI GET /models payload.
func DecodeModels(body io.Reader) ([]gemini.UpstreamModelMeta, error) {
	var out struct {
		Error *SSEErrorPayload           `json:"error"`
		Data  []gemini.UpstreamModelMeta `json:"data"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return nil, err
	}
	if err := out.Error.Err(); err != nil && len(out.Data) == 0 {
		return nil, err
	}
	return out.Data, nil
}

// DecodeSingleModel parses an OpenAI GET /models/{model} payload.
func DecodeSingleModel(body io.Reader) (gemini.UpstreamModelMeta, error) {
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		gemini.UpstreamModelMeta
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return gemini.UpstreamModelMeta{}, err
	}
	if err := out.Error.Err(); err != nil && out.ID == "" {
		return gemini.UpstreamModelMeta{}, err
	}
	return out.UpstreamModelMeta, nil
}

// BuildEmbeddingRequest converts Gemini embedContent requests into OpenAI POST /embeddings.
func BuildEmbeddingRequest(reqs []gemini.EmbedContentRequest, model string) ([]byte, error) {
	inputs := make([]string, 0, len(reqs))
	dims := 0
	for _, r := range reqs {
		var sb strings.Builder
		if r.Title != "" {
			sb.WriteString(r.Title)
		}
		if r.Content != nil {
			for _, p := range r.Content.Parts {
				if p.Text != "" {
					AppendNote(&sb, p.Text)
				} else if p.InlineData != nil {
					if _, note := ResolveInlineData(p.InlineData); note != "" {
						AppendNote(&sb, note)
					}
				}
			}
		}
		inputs = append(inputs, sb.String())
		if dims == 0 && r.OutputDimensionality > 0 {
			dims = r.OutputDimensionality
		}
	}

	body := map[string]any{"model": model}
	if len(inputs) == 1 {
		body["input"] = inputs[0]
	} else {
		body["input"] = inputs
	}
	if dims > 0 {
		body["dimensions"] = dims
	}
	return json.Marshal(body)
}

// DecodeEmbeddingResponse converts OpenAI /embeddings into Gemini embedContent/batchEmbedContents.
func DecodeEmbeddingResponse(body io.Reader, batch bool) (any, error) {
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		Data  []struct {
			Index     int       `json:"index"`
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return nil, err
	}
	if err := out.Error.Err(); err != nil && len(out.Data) == 0 {
		return nil, err
	}
	sort.Slice(out.Data, func(i, j int) bool {
		return out.Data[i].Index < out.Data[j].Index
	})

	embeddings := make([]gemini.ContentEmbedding, len(out.Data))
	for i, d := range out.Data {
		embeddings[i] = gemini.ContentEmbedding{Values: d.Embedding}
	}
	if !batch {
		var first gemini.ContentEmbedding
		if len(embeddings) > 0 {
			first = embeddings[0]
		}
		return map[string]any{"embedding": first}, nil
	}
	return map[string]any{"embeddings": embeddings}, nil
}
