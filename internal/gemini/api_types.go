package gemini

import "encoding/json"

// CachedContent represents a Gemini v1beta/v1alpha CachedContent resource.
type CachedContent struct {
	Name              string            `json:"name,omitempty"`
	Model             string            `json:"model,omitempty"`
	DisplayName       string            `json:"displayName,omitempty"`
	SystemInstruction *Content          `json:"systemInstruction,omitempty"`
	Contents          []Content         `json:"contents,omitempty"`
	Tools             []Tool            `json:"tools,omitempty"`
	ToolConfig        *ToolConfig       `json:"toolConfig,omitempty"`
	CreateTime        string            `json:"createTime,omitempty"`
	UpdateTime        string            `json:"updateTime,omitempty"`
	ExpireTime        string            `json:"expireTime,omitempty"`
	TTL               string            `json:"ttl,omitempty"`
	UsageMetadata     *CachedTokenUsage `json:"usageMetadata,omitempty"`
}

// CachedTokenUsage summarizes cached token count on a CachedContent resource.
type CachedTokenUsage struct {
	TotalTokenCount int `json:"totalTokenCount,omitempty"`
}

// File represents a Gemini File resource.
type File struct {
	Name           string      `json:"name"`
	DisplayName    string      `json:"displayName,omitempty"`
	MimeType       string      `json:"mimeType,omitempty"`
	SizeBytes      string      `json:"sizeBytes,omitempty"`
	CreateTime     string      `json:"createTime,omitempty"`
	UpdateTime     string      `json:"updateTime,omitempty"`
	ExpirationTime string      `json:"expirationTime,omitempty"`
	Sha256Hash     string      `json:"sha256Hash,omitempty"`
	URI            string      `json:"uri,omitempty"`
	DownloadURI    string      `json:"downloadUri,omitempty"`
	State          string      `json:"state,omitempty"`
	Source         string      `json:"source,omitempty"`
	Error          *StatusBody `json:"error,omitempty"`
}

// StatusBody represents a Google RPC Status object inside Operations/Files.
type StatusBody struct {
	Code    int    `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
	Status  string `json:"status,omitempty"`
}

// Operation represents a Gemini Long-Running Operation resource.
type Operation struct {
	Name     string          `json:"name"`
	Metadata json.RawMessage `json:"metadata,omitempty"`
	Done     bool            `json:"done"`
	Error    *StatusBody     `json:"error,omitempty"`
	Response json.RawMessage `json:"response,omitempty"`
}

// InlinedBatchRequest wraps a single generateContent request inside a batch.
type InlinedBatchRequest struct {
	Request  Request         `json:"request"`
	Metadata json.RawMessage `json:"metadata,omitempty"`
}

// InlinedEmbedRequest wraps a single embedContent request inside an async batch.
type InlinedEmbedRequest struct {
	Request  EmbedContentRequest `json:"request"`
	Metadata json.RawMessage     `json:"metadata,omitempty"`
}

// BatchGenerateContentRequest mirrors POST /models/{model}:batchGenerateContent.
type BatchGenerateContentRequest struct {
	Batch struct {
		DisplayName string `json:"displayName,omitempty"`
		Model       string `json:"model,omitempty"`
		InputConfig struct {
			FileName string `json:"fileName,omitempty"`
			Requests struct {
				Requests []InlinedBatchRequest `json:"requests,omitempty"`
			} `json:"requests,omitempty"`
		} `json:"inputConfig,omitempty"`
	} `json:"batch"`
}

// AsyncBatchEmbedContentRequest mirrors POST /models/{model}:asyncBatchEmbedContent.
type AsyncBatchEmbedContentRequest struct {
	Batch struct {
		DisplayName string `json:"displayName,omitempty"`
		Model       string `json:"model,omitempty"`
		InputConfig struct {
			FileName string `json:"fileName,omitempty"`
			Requests struct {
				Requests []InlinedEmbedRequest `json:"requests,omitempty"`
			} `json:"requests,omitempty"`
		} `json:"inputConfig,omitempty"`
	} `json:"batch"`
}

// BatchStats reports request counts for a batch job.
type BatchStats struct {
	RequestCount           string `json:"requestCount,omitempty"`
	SuccessfulRequestCount string `json:"successfulRequestCount,omitempty"`
	FailedRequestCount     string `json:"failedRequestCount,omitempty"`
	PendingRequestCount    string `json:"pendingRequestCount,omitempty"`
}

// BatchJob represents a Gemini Batch resource / Operation metadata+response.
type BatchJob struct {
	Name        string          `json:"name"`
	DisplayName string          `json:"displayName,omitempty"`
	Model       string          `json:"model,omitempty"`
	State       string          `json:"state,omitempty"`
	CreateTime  string          `json:"createTime,omitempty"`
	UpdateTime  string          `json:"updateTime,omitempty"`
	EndTime     string          `json:"endTime,omitempty"`
	BatchStats  *BatchStats     `json:"batchStats,omitempty"`
	Output      json.RawMessage `json:"output,omitempty"`
	Error       *StatusBody     `json:"error,omitempty"`
}

// PredictRequest mirrors POST /models/{model}:predict (e.g. Imagen).
type PredictRequest struct {
	Instances  []map[string]any `json:"instances"`
	Parameters map[string]any   `json:"parameters,omitempty"`
}

// PredictResponse mirrors the Gemini :predict response.
type PredictResponse struct {
	Predictions []map[string]any `json:"predictions"`
}

// GroundingPassage is one inline passage for generateAnswer.
type GroundingPassage struct {
	ID      string   `json:"id,omitempty"`
	Content *Content `json:"content,omitempty"`
}

// GroundingPassages holds inlinePassages for generateAnswer.
type GroundingPassages struct {
	Passages []GroundingPassage `json:"passages,omitempty"`
}

// SemanticRetrieverConfig identifies a corpus/document for generateAnswer.
type SemanticRetrieverConfig struct {
	Source                string   `json:"source,omitempty"`
	Query                 *Content `json:"query,omitempty"`
	MaxChunksCount        int      `json:"maxChunksCount,omitempty"`
	MinimumRelevanceScore float64  `json:"minimumRelevanceScore,omitempty"`
}

// GenerateAnswerRequest mirrors POST /models/{model}:generateAnswer.
type GenerateAnswerRequest struct {
	Contents          []Content                `json:"contents"`
	AnswerStyle       string                   `json:"answerStyle,omitempty"`
	SafetySettings    json.RawMessage          `json:"safetySettings,omitempty"`
	InlinePassages    *GroundingPassages       `json:"inlinePassages,omitempty"`
	SemanticRetriever *SemanticRetrieverConfig `json:"semanticRetriever,omitempty"`
	Temperature       *float64                 `json:"temperature,omitempty"`
}

// GenerateAnswerResponse mirrors the Gemini :generateAnswer response.
type GenerateAnswerResponse struct {
	Answer                *Candidate `json:"answer,omitempty"`
	AnswerableProbability float64    `json:"answerableProbability,omitempty"`
	InputFeedback         any        `json:"inputFeedback,omitempty"`
}

// TextPrompt is the legacy PaLM prompt input for generateText.
type TextPrompt struct {
	Text string `json:"text"`
}

// GenerateTextRequest mirrors legacy POST /models/{model}:generateText.
type GenerateTextRequest struct {
	Prompt          TextPrompt `json:"prompt"`
	Temperature     *float64   `json:"temperature,omitempty"`
	CandidateCount  int        `json:"candidateCount,omitempty"`
	MaxOutputTokens int        `json:"maxOutputTokens,omitempty"`
	TopP            *float64   `json:"topP,omitempty"`
	TopK            *int       `json:"topK,omitempty"`
	StopSequences   []string   `json:"stopSequences,omitempty"`
}

// TextCompletion is one candidate in a legacy GenerateTextResponse.
type TextCompletion struct {
	Output string `json:"output"`
}

// GenerateTextResponse mirrors legacy :generateText output.
type GenerateTextResponse struct {
	Candidates []TextCompletion `json:"candidates"`
}

// LegacyMessage is one turn in a legacy generateMessage request/response.
type LegacyMessage struct {
	Author  string `json:"author,omitempty"`
	Content string `json:"content"`
}

// MessagePrompt is the prompt container for legacy generateMessage.
type MessagePrompt struct {
	Context  string          `json:"context,omitempty"`
	Examples []any           `json:"examples,omitempty"`
	Messages []LegacyMessage `json:"messages"`
}

// GenerateMessageRequest mirrors legacy POST /models/{model}:generateMessage.
type GenerateMessageRequest struct {
	Prompt         MessagePrompt `json:"prompt"`
	Temperature    *float64      `json:"temperature,omitempty"`
	CandidateCount int           `json:"candidateCount,omitempty"`
	TopP           *float64      `json:"topP,omitempty"`
	TopK           *int          `json:"topK,omitempty"`
}

// GenerateMessageResponse mirrors legacy :generateMessage output.
type GenerateMessageResponse struct {
	Candidates []LegacyMessage `json:"candidates"`
	Messages   []LegacyMessage `json:"messages,omitempty"`
}

// EmbedTextRequest mirrors legacy POST /models/{model}:embedText.
type EmbedTextRequest struct {
	Text string `json:"text"`
}

// BatchEmbedTextRequest mirrors legacy POST /models/{model}:batchEmbedText.
type BatchEmbedTextRequest struct {
	Texts    []string           `json:"texts,omitempty"`
	Requests []EmbedTextRequest `json:"requests,omitempty"`
}

// TuningExample is a single supervised fine-tuning input/output pair.
type TuningExample struct {
	TextInput string `json:"textInput,omitempty"`
	Output    string `json:"output,omitempty"`
}

// Hyperparameters configures fine-tuning runs.
type Hyperparameters struct {
	BatchSize    int      `json:"batchSize,omitempty"`
	LearningRate *float64 `json:"learningRate,omitempty"`
	EpochCount   int      `json:"epochCount,omitempty"`
}

// TuningTask describes a Gemini TunedModel training configuration.
type TuningTask struct {
	StartTime    string `json:"startTime,omitempty"`
	CompleteTime string `json:"completeTime,omitempty"`
	TrainingData struct {
		Examples struct {
			Examples []TuningExample `json:"examples,omitempty"`
		} `json:"examples,omitempty"`
	} `json:"trainingData,omitempty"`
	Hyperparameters *Hyperparameters `json:"hyperparameters,omitempty"`
}

// TunedModel represents a Gemini TunedModel resource.
type TunedModel struct {
	Name          string      `json:"name,omitempty"`
	BaseModel     string      `json:"baseModel,omitempty"`
	DisplayName   string      `json:"displayName,omitempty"`
	Description   string      `json:"description,omitempty"`
	State         string      `json:"state,omitempty"`
	CreateTime    string      `json:"createTime,omitempty"`
	UpdateTime    string      `json:"updateTime,omitempty"`
	TuningTask    *TuningTask `json:"tuningTask,omitempty"`
	Temperature   *float64    `json:"temperature,omitempty"`
	TopP          *float64    `json:"topP,omitempty"`
	TopK          *int        `json:"topK,omitempty"`
	UpstreamModel string      `json:"-"`
}

// Corpus represents a Gemini Semantic Retrieval Corpus resource.
type Corpus struct {
	Name        string `json:"name,omitempty"`
	DisplayName string `json:"displayName,omitempty"`
	CreateTime  string `json:"createTime,omitempty"`
	UpdateTime  string `json:"updateTime,omitempty"`
}

// CustomMetadata is key/value metadata attached to a Document or Chunk.
type CustomMetadata struct {
	Key             string `json:"key"`
	StringValue     string `json:"stringValue,omitempty"`
	StringListValue *struct {
		Values []string `json:"values,omitempty"`
	} `json:"stringListValue,omitempty"`
	NumericValue *float64 `json:"numericValue,omitempty"`
}

// Document represents a Gemini Semantic Retrieval Document inside a Corpus.
type Document struct {
	Name           string           `json:"name,omitempty"`
	DisplayName    string           `json:"displayName,omitempty"`
	CustomMetadata []CustomMetadata `json:"customMetadata,omitempty"`
	CreateTime     string           `json:"createTime,omitempty"`
	UpdateTime     string           `json:"updateTime,omitempty"`
}

// ChunkData holds text payload of a Corpus Chunk.
type ChunkData struct {
	StringValue string `json:"stringValue"`
}

// Chunk represents a retrievable text chunk inside a Document.
type Chunk struct {
	Name           string           `json:"name,omitempty"`
	Data           ChunkData        `json:"data"`
	CustomMetadata []CustomMetadata `json:"customMetadata,omitempty"`
	CreateTime     string           `json:"createTime,omitempty"`
	UpdateTime     string           `json:"updateTime,omitempty"`
	State          string           `json:"state,omitempty"`
}

// QueryCorpusRequest mirrors POST /corpora/{id}:query and /documents/{doc}:query.
type QueryCorpusRequest struct {
	Query           string `json:"query"`
	MetadataFilters []any  `json:"metadataFilters,omitempty"`
	ResultsCount    int    `json:"resultsCount,omitempty"`
}

// RelevantChunk is one scored match returned by :query.
type RelevantChunk struct {
	ChunkRelevanceScore float64 `json:"chunkRelevanceScore"`
	Chunk               Chunk   `json:"chunk"`
}

// InteractionRequest mirrors POST /{ver}/interactions.
type InteractionRequest struct {
	Model                 string          `json:"model,omitempty"`
	Input                 json.RawMessage `json:"input,omitempty"`
	SystemInstruction     string          `json:"system_instruction,omitempty"`
	Tools                 json.RawMessage `json:"tools,omitempty"`
	PreviousInteractionID string          `json:"previous_interaction_id,omitempty"`
	GenerationConfig      json.RawMessage `json:"generation_config,omitempty"`
	ResponseFormat        json.RawMessage `json:"response_format,omitempty"`
	ResponseMimeType      string          `json:"response_mime_type,omitempty"`
	Stream                bool            `json:"stream,omitempty"`
	Background            bool            `json:"background,omitempty"`
}

// InteractionResponse mirrors the Gemini Interactions API response object.
type InteractionResponse struct {
	ID                    string           `json:"id"`
	Model                 string           `json:"model,omitempty"`
	Status                string           `json:"status,omitempty"`
	Outputs               []map[string]any `json:"outputs,omitempty"`
	Usage                 map[string]any   `json:"usage,omitempty"`
	PreviousInteractionID string           `json:"previous_interaction_id,omitempty"`
	CreatedAt             string           `json:"created_at,omitempty"`
	UpdatedAt             string           `json:"updated_at,omitempty"`
}
