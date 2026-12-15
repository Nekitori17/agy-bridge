package openai

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/textproto"
	"strconv"
	"strings"
	"time"

	"agy-bridge/internal/gemini"
)

// OpenAIFile mirrors an OpenAI /v1/files object.
type OpenAIFile struct {
	ID        string `json:"id"`
	Object    string `json:"object,omitempty"`
	Bytes     int64  `json:"bytes,omitempty"`
	CreatedAt int64  `json:"created_at,omitempty"`
	Filename  string `json:"filename,omitempty"`
	Purpose   string `json:"purpose,omitempty"`
	Status    string `json:"status,omitempty"`
}

// BuildMultipartFileUpload creates a multipart/form-data body for POST /v1/files.
func BuildMultipartFileUpload(filename, mimeType, purpose string, data []byte) ([]byte, string, error) {
	if filename == "" {
		filename = "upload.bin"
	}
	if purpose == "" {
		purpose = "user_data"
	}
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	if err := mw.WriteField("purpose", purpose); err != nil {
		return nil, "", err
	}
	h := make(textproto.MIMEHeader)
	h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename="%s"`, strings.NewReplacer(`"`, "_", "\r", "", "\n", "").Replace(filename)))
	if mimeType != "" {
		h.Set("Content-Type", mimeType)
	} else {
		h.Set("Content-Type", "application/octet-stream")
	}
	part, err := mw.CreatePart(h)
	if err != nil {
		return nil, "", err
	}
	if _, err := part.Write(data); err != nil {
		return nil, "", err
	}
	if err := mw.Close(); err != nil {
		return nil, "", err
	}
	return buf.Bytes(), mw.FormDataContentType(), nil
}

// DecodeOpenAIFile parses a single OpenAI /files response.
func DecodeOpenAIFile(body io.Reader) (OpenAIFile, error) {
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		OpenAIFile
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return OpenAIFile{}, err
	}
	if err := out.Error.Err(); err != nil && out.ID == "" {
		return OpenAIFile{}, err
	}
	return out.OpenAIFile, nil
}

// DecodeOpenAIFileList parses an OpenAI GET /files response.
func DecodeOpenAIFileList(body io.Reader) ([]OpenAIFile, error) {
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		Data  []OpenAIFile     `json:"data"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return nil, err
	}
	if err := out.Error.Err(); err != nil && len(out.Data) == 0 {
		return nil, err
	}
	return out.Data, nil
}

// ToGeminiFile converts an OpenAIFile plus optional local metadata into a Gemini File.
func ToGeminiFile(f OpenAIFile, name, displayName, mimeType, sha256Hex, uri string) gemini.File {
	if name == "" {
		name = "files/" + f.ID
	}
	if !strings.HasPrefix(name, "files/") {
		name = "files/" + name
	}
	if displayName == "" {
		displayName = f.Filename
	}
	if mimeType == "" {
		mimeType = "application/octet-stream"
	}
	ts := ""
	if f.CreatedAt > 0 {
		ts = time.Unix(f.CreatedAt, 0).UTC().Format(time.RFC3339)
	}
	state := "ACTIVE"
	switch strings.ToLower(f.Status) {
	case "uploaded", "processed", "":
		state = "ACTIVE"
	case "error", "failed":
		state = "FAILED"
	case "processing":
		state = "PROCESSING"
	}
	return gemini.File{
		Name:        name,
		DisplayName: displayName,
		MimeType:    mimeType,
		SizeBytes:   strconv.FormatInt(f.Bytes, 10),
		CreateTime:  ts,
		UpdateTime:  ts,
		Sha256Hash:  sha256Hex,
		URI:         uri,
		State:       state,
		Source:      "UPLOADED",
	}
}

// BuildImageGenRequest translates a Gemini :predict (Imagen) request into OpenAI POST /images/generations.
func BuildImageGenRequest(req gemini.PredictRequest, model string) ([]byte, error) {
	prompt := ""
	if len(req.Instances) > 0 {
		if p, ok := req.Instances[0]["prompt"].(string); ok {
			prompt = p
		}
	}
	if strings.TrimSpace(prompt) == "" {
		return nil, fmt.Errorf("predict requires instances[0].prompt")
	}
	body := map[string]any{
		"model":           model,
		"prompt":          prompt,
		"response_format": "b64_json",
	}
	if req.Parameters != nil {
		if n, ok := req.Parameters["sampleCount"].(float64); ok && int(n) > 0 {
			body["n"] = int(n)
		}
		if ar, ok := req.Parameters["aspectRatio"].(string); ok {
			switch strings.TrimSpace(ar) {
			case "16:9", "4:3":
				body["size"] = "1536x1024"
			case "9:16", "3:4":
				body["size"] = "1024x1536"
			case "1:1":
				body["size"] = "1024x1024"
			}
		}
		if sz, ok := req.Parameters["size"].(string); ok && sz != "" {
			body["size"] = sz
		}
	}
	return json.Marshal(body)
}

// DecodeImageGenResponse converts OpenAI /images/generations output into a Gemini PredictResponse.
func DecodeImageGenResponse(body io.Reader, mimeType string) (gemini.PredictResponse, error) {
	if mimeType == "" {
		mimeType = "image/png"
	}
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		Data  []struct {
			B64JSON       string `json:"b64_json"`
			URL           string `json:"url"`
			RevisedPrompt string `json:"revised_prompt"`
		} `json:"data"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return gemini.PredictResponse{}, err
	}
	if err := out.Error.Err(); err != nil && len(out.Data) == 0 {
		return gemini.PredictResponse{}, err
	}
	preds := make([]map[string]any, 0, len(out.Data))
	for _, d := range out.Data {
		p := map[string]any{"mimeType": mimeType}
		if d.B64JSON != "" {
			p["bytesBase64Encoded"] = d.B64JSON
		}
		if d.URL != "" {
			p["uri"] = d.URL
		}
		if d.RevisedPrompt != "" {
			p["prompt"] = d.RevisedPrompt
		}
		preds = append(preds, p)
	}
	return gemini.PredictResponse{Predictions: preds}, nil
}

// BuildSpeechRequest converts a Gemini AUDIO-modality request into OpenAI POST /audio/speech.
func BuildSpeechRequest(g gemini.Request, model string) (payload []byte, mimeType string, err error) {
	var sb strings.Builder
	if sys := SystemText(g); sys != "" {
		sb.WriteString(sys)
	}
	for _, c := range g.Contents {
		for _, p := range c.Parts {
			if p.Text != "" && !p.Thought {
				AppendNote(&sb, p.Text)
			}
		}
	}
	voice := "alloy"
	respFmt := "mp3"
	mimeType = "audio/mpeg"
	if g.GenerationConfig != nil {
		if sc := g.GenerationConfig.SpeechConfig; sc != nil && sc.VoiceConfig != nil && sc.VoiceConfig.PrebuiltVoiceConfig != nil {
			if v := strings.TrimSpace(sc.VoiceConfig.PrebuiltVoiceConfig.VoiceName); v != "" {
				voice = strings.ToLower(v)
			}
		}
		switch strings.ToLower(strings.TrimSpace(g.GenerationConfig.ResponseMimeType)) {
		case "audio/wav", "audio/x-wav":
			respFmt = "wav"
			mimeType = "audio/wav"
		case "audio/opus":
			respFmt = "opus"
			mimeType = "audio/opus"
		case "audio/flac":
			respFmt = "flac"
			mimeType = "audio/flac"
		}
	}
	payload, err = json.Marshal(map[string]any{
		"model":           model,
		"input":           sb.String(),
		"voice":           voice,
		"response_format": respFmt,
	})
	return payload, mimeType, err
}

// OpenAIBatch mirrors an OpenAI /v1/batches object.
type OpenAIBatch struct {
	ID            string           `json:"id"`
	Status        string           `json:"status"`
	Endpoint      string           `json:"endpoint,omitempty"`
	InputFileID   string           `json:"input_file_id,omitempty"`
	OutputFileID  string           `json:"output_file_id,omitempty"`
	ErrorFileID   string           `json:"error_file_id,omitempty"`
	CreatedAt     int64            `json:"created_at,omitempty"`
	CompletedAt   int64            `json:"completed_at,omitempty"`
	RequestCounts *BatchReqCounts  `json:"request_counts,omitempty"`
	Error         *SSEErrorPayload `json:"error,omitempty"`
}

// BatchReqCounts tracks counts in an OpenAI Batch object.
type BatchReqCounts struct {
	Total     int `json:"total"`
	Completed int `json:"completed"`
	Failed    int `json:"failed"`
}

// DecodeOpenAIBatch decodes an OpenAI /batches/{id} response.
func DecodeOpenAIBatch(body io.Reader) (OpenAIBatch, error) {
	var b OpenAIBatch
	if err := json.NewDecoder(body).Decode(&b); err != nil {
		return OpenAIBatch{}, err
	}
	if err := b.Error.Err(); err != nil && b.ID == "" {
		return OpenAIBatch{}, err
	}
	return b, nil
}

// DecodeOpenAIBatchList decodes an OpenAI GET /batches response.
func DecodeOpenAIBatchList(body io.Reader) ([]OpenAIBatch, error) {
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		Data  []OpenAIBatch    `json:"data"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return nil, err
	}
	if err := out.Error.Err(); err != nil && len(out.Data) == 0 {
		return nil, err
	}
	return out.Data, nil
}

// MapOpenAIBatchState maps OpenAI batch statuses to Gemini BatchState strings.
func MapOpenAIBatchState(status string) string {
	switch strings.ToLower(status) {
	case "validating", "in_progress", "finalizing":
		return "JOB_STATE_RUNNING"
	case "completed":
		return "JOB_STATE_SUCCEEDED"
	case "failed":
		return "JOB_STATE_FAILED"
	case "cancelling", "cancelled":
		return "JOB_STATE_CANCELLED"
	case "expired":
		return "JOB_STATE_EXPIRED"
	default:
		return "JOB_STATE_PENDING"
	}
}

// BuildBatchChatJSONL encodes inline Gemini generateContent requests into OpenAI Batch JSONL.
func BuildBatchChatJSONL(reqs []gemini.InlinedBatchRequest, model, endpoint string, maxOutput int) ([]byte, error) {
	var buf bytes.Buffer
	for i, item := range reqs {
		var bodyBytes []byte
		var err error
		switch endpoint {
		case "/v1/responses":
			bodyBytes, err = BuildResponsesRequest(item.Request, model, false, maxOutput)
		case "/v1/completions":
			bodyBytes, err = BuildCompletionsRequest(item.Request, model, false, maxOutput)
		default:
			endpoint = "/v1/chat/completions"
			bodyBytes, err = BuildChatRequest(item.Request, model, false, maxOutput)
		}
		if err != nil {
			return nil, err
		}
		line, err := json.Marshal(map[string]any{
			"custom_id": fmt.Sprintf("req-%d", i),
			"method":    "POST",
			"url":       endpoint,
			"body":      json.RawMessage(bodyBytes),
		})
		if err != nil {
			return nil, err
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

// BuildBatchEmbedJSONL encodes inline Gemini embedContent requests into OpenAI Batch JSONL.
func BuildBatchEmbedJSONL(reqs []gemini.InlinedEmbedRequest, model string) ([]byte, error) {
	var buf bytes.Buffer
	for i, item := range reqs {
		bodyBytes, err := BuildEmbeddingRequest([]gemini.EmbedContentRequest{item.Request}, model)
		if err != nil {
			return nil, err
		}
		line, err := json.Marshal(map[string]any{
			"custom_id": fmt.Sprintf("req-%d", i),
			"method":    "POST",
			"url":       "/v1/embeddings",
			"body":      json.RawMessage(bodyBytes),
		})
		if err != nil {
			return nil, err
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

// ConvertBatchOutputJSONL converts OpenAI Batch output JSONL lines into Gemini inlinedResponses.
func ConvertBatchOutputJSONL(raw []byte, modelVersion string, embed bool, dropThoughts bool) []map[string]any {
	scanner := bufio.NewScanner(bytes.NewReader(raw))
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	var items []map[string]any
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var row struct {
			CustomID string `json:"custom_id"`
			Response *struct {
				StatusCode int             `json:"status_code"`
				Body       json.RawMessage `json:"body"`
			} `json:"response"`
			Error *SSEErrorPayload `json:"error"`
		}
		if json.Unmarshal(line, &row) != nil {
			continue
		}
		entry := map[string]any{}
		if row.Error != nil && (row.Error.Message != "" || row.Error.Type != "") {
			entry["error"] = map[string]any{"code": 500, "message": row.Error.Message, "status": "INTERNAL"}
			items = append(items, entry)
			continue
		}
		if row.Response != nil && len(row.Response.Body) > 0 {
			if embed {
				if resp, err := DecodeEmbeddingResponse(bytes.NewReader(row.Response.Body), false); err == nil {
					entry["response"] = resp
				}
			} else {
				if gr, err := DecodeChatNonStream(bytes.NewReader(row.Response.Body), modelVersion, dropThoughts); err == nil {
					entry["response"] = gr
				} else if gr, err := DecodeResponsesNonStream(bytes.NewReader(row.Response.Body), modelVersion, dropThoughts); err == nil {
					entry["response"] = gr
				}
			}
		}
		items = append(items, entry)
	}
	return items
}

// BuildFineTuneJSONL converts Gemini TuningExamples into OpenAI chat fine-tuning JSONL.
func BuildFineTuneJSONL(examples []gemini.TuningExample) ([]byte, error) {
	var buf bytes.Buffer
	for _, ex := range examples {
		line, err := json.Marshal(map[string]any{
			"messages": []map[string]string{
				{"role": "user", "content": ex.TextInput},
				{"role": "assistant", "content": ex.Output},
			},
		})
		if err != nil {
			return nil, err
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

// FineTuneJob mirrors an OpenAI /v1/fine_tuning/jobs object.
type FineTuneJob struct {
	ID             string           `json:"id"`
	Model          string           `json:"model"`
	FineTunedModel string           `json:"fine_tuned_model,omitempty"`
	Status         string           `json:"status"`
	CreatedAt      int64            `json:"created_at,omitempty"`
	FinishedAt     int64            `json:"finished_at,omitempty"`
	Error          *SSEErrorPayload `json:"error,omitempty"`
}

// DecodeFineTuneJob decodes a single OpenAI fine-tuning job.
func DecodeFineTuneJob(body io.Reader) (FineTuneJob, error) {
	var j FineTuneJob
	if err := json.NewDecoder(body).Decode(&j); err != nil {
		return FineTuneJob{}, err
	}
	if err := j.Error.Err(); err != nil && j.ID == "" {
		return FineTuneJob{}, err
	}
	return j, nil
}

// DecodeFineTuneJobList decodes OpenAI GET /fine_tuning/jobs.
func DecodeFineTuneJobList(body io.Reader) ([]FineTuneJob, error) {
	var out struct {
		Error *SSEErrorPayload `json:"error"`
		Data  []FineTuneJob    `json:"data"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		return nil, err
	}
	if err := out.Error.Err(); err != nil && len(out.Data) == 0 {
		return nil, err
	}
	return out.Data, nil
}

// FineTuneJobToTunedModel converts an OpenAI FineTuneJob into a Gemini TunedModel.
func FineTuneJobToTunedModel(j FineTuneJob, displayName string) gemini.TunedModel {
	state := "CREATING"
	switch strings.ToLower(j.Status) {
	case "succeeded":
		state = "ACTIVE"
	case "failed", "cancelled":
		state = "FAILED"
	}
	name := "tunedModels/" + j.ID
	if displayName == "" {
		displayName = j.FineTunedModel
		if displayName == "" {
			displayName = j.ID
		}
	}
	ts := ""
	if j.CreatedAt > 0 {
		ts = time.Unix(j.CreatedAt, 0).UTC().Format(time.RFC3339)
	}
	return gemini.TunedModel{
		Name:          name,
		BaseModel:     "models/" + j.Model,
		DisplayName:   displayName,
		State:         state,
		CreateTime:    ts,
		UpdateTime:    ts,
		UpstreamModel: j.FineTunedModel,
	}
}
