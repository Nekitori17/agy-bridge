# agy-bridge

Run **Google Antigravity** on any third-party LLM — OpenAI, OpenRouter, Together, Groq, vLLM,
Ollama, or any OpenAI-compatible gateway speaking `/chat/completions`, `/responses`, or
`/completions`.

Antigravity's CLI talks the public Gemini `v1beta` API and the IDE talks the Cloud Code
`v1internal` API; both accept an endpoint override. `agy-bridge` sits on that override and
translates requests, streaming responses, tool calls, reasoning effort, schemas, and embeddings
1:1 with OpenAI-compatible upstreams.

```
Antigravity CLI ──Gemini v1beta──┐
                                 ├──► agy-bridge ──OpenAI /v1/{chat/completions,responses,completions}──► upstream
Antigravity IDE ──Cloud Code─────┘
```

![Antigravity IDE editing a project while the model picker reports which upstream is serving it](docs/images/antigravity-ide.png)

## Features

- **Two protocols, one binary.** Public Gemini `v1beta` for the CLI and Cloud Code `v1internal:*`
  for the Antigravity IDE and its hub.
- **Multiple OpenAI upstreams.** Supports `/chat/completions` (default), `/responses`
  (`UPSTREAM_API=responses` or per-model `RESPONSES_MODELS`), `/completions`, `/models`, and
  `/embeddings`.
- **Full tool calling & schema normalization.** Converts Gemini/Protobuf `functionDeclarations`
  (integer/uppercase `type` enums, stringified `int64` constraints, `nullable`,
  `parametersJsonSchema` fallback, zero-arg tools like `compact_context`) to OpenAI JSON Schema,
  pairs `functionResponse` under `role: "model"` with `tool_call_id` (capped `<= 40` chars),
  handles cancelled/orphaned tool turns, and attaches `thoughtSignature` on returned calls.
- **IDE model picker & effort levels.** Automatically syncs upstream `/models` (plus
  `CATALOG_EXTRA`) into `v1internal:fetchAvailableModels`, formats model names in **Capitalized
  Case**, and registers `Low` / `Medium` / `High` / `Extra High` effort variants in
  `groupedModels`.
- **Reasoning & inline `<think>` handling.** Maps effort suffixes and numeric/string
  `thinkingLevel`/`thinkingBudget` to `reasoning_effort` (or `reasoning.effort`), surfaces
  `reasoning_content` / `reasoning` / `reasoning_details` / `<think>` blocks as Gemini thought
  parts, or hides them with `DROP_THOUGHTS=1`.
- **400 auto-compatibility retry.** Automatically strips or downgrades rejected parameters
  (`stream_options`, `max_tokens` -> `max_completion_tokens`, `reasoning_effort: "xhigh"` ->
  `"high"`, `tool_choice`, `response_format`, `temperature`, `top_p`, `stop`,
  `parallel_tool_calls`) and retries cleanly.
- **Selective Google passthrough.** Native models matching `NATIVE_MODELS` and non-generation
  account/quota RPCs forward to Google with the caller's bearer token.
- **Zero external dependencies.** Go standard library only.

## Quick start

### Linux / macOS

```bash
make build
UPSTREAM_BASE=https://api.openai.com/v1 UPSTREAM_KEY=sk-... CLOUD_SERVER_KEY=sk-... DEFAULT_MODEL=gpt-4o-mini ./bin/agy-bridge
```

Point the CLI at it:

```bash
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:911
export GEMINI_API_KEY=anything
agy
```

### Windows

Build from source:

```powershell
go build -trimpath -ldflags "-s -w" -o bin\agy-bridge.exe .\cmd\agy-bridge
```

Run the bridge (for example in PowerShell or via a `.bat` launcher):

```powershell
$env:UPSTREAM_BASE="https://api.openai.com/v1"
$env:UPSTREAM_KEY="sk-..."
$env:CLOUD_SERVER_KEY="sk-..."
$env:DEFAULT_MODEL="gpt-4o-mini"
.\bin\agy-bridge.exe
```

Point Antigravity IDE at it using either:
- `%APPDATA%\Antigravity IDE\User\settings.json`:
  ```json
  { "jetski.cloudCodeUrl": "http://127.0.0.1:911" }
  ```
- or launch the IDE with `CLOUD_CODE_URL=http://127.0.0.1:911` in the environment.

For the CLI:

```powershell
$env:GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:911"
$env:GEMINI_API_KEY="unused"
agy
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `LISTEN` | `127.0.0.1:911` | Bind address. |
| `UPSTREAM_BASE` | `https://api.openai.com/v1` | OpenAI-compatible base URL (trailing `/` trimmed). |
| `UPSTREAM_KEY` | *empty* | Upstream key for the `v1beta` route. Empty uses the caller's `GEMINI_API_KEY` / `x-goog-api-key`. |
| `CLOUD_SERVER_KEY` | *empty* | Upstream key for the Cloud Code (`v1internal:*`) IDE route. |
| `DEFAULT_MODEL` | *empty* | Fallback upstream model for IDs not in `MODEL_MAP` or upstream `/models`. |
| `MODEL_MAP` | *empty* | Comma-separated mapping, e.g. `gemini-3.1-pro=gpt-5,gemini-3-flash=deepseek-v4-flash`. |
| `UPSTREAM_API` | `chat` | Generation endpoint: `chat` (`/chat/completions`), `responses` (`/responses`), or `completions` (`/completions`). |
| `RESPONSES_MODELS` | *empty* | Model IDs or `prefix*` patterns routed to `/responses` even when `UPSTREAM_API=chat`. |
| `NATIVE_MODELS` | *empty* | Model IDs or `prefix*` patterns forwarded directly to Google instead of upstream. |
| `CATALOG_SYNC_UPSTREAM` | `true` | Merge models from upstream `GET /models` into `v1internal:fetchAvailableModels` and resolve them directly (including `-low`/`-medium`/`-high`/`-xhigh` variants). |
| `CATALOG_EXTRA` | *empty* | Extra picker models as `id\|Display Name,id2\|Name2`. |
| `CATALOG_LABELS` | *empty* | Non-empty rewrites existing picker labels using `CATALOG_LABEL_TEMPLATE`. |
| `CATALOG_LABEL_TEMPLATE` | `{name} · {model}` | Template when `CATALOG_LABELS` is enabled. |
| `CAPTURE_CATALOG` | *empty* | Non-empty dumps raw `fetchAvailableModels` and passthrough payloads to the OS temp directory. |
| `DROP_THOUGHTS` | *empty* | Non-empty strips reasoning deltas and `<think>` blocks from client responses. |
| `MAX_REQUEST_MB` | `64` | Maximum request body size in MiB (minimum `1`; oversized bodies return `413`). |
| `MAX_OUTPUT_TOKENS` | `100000` | Clamp for `maxOutputTokens` (`0` disables clamping). |
| `CLOUD_CODE_PASSTHROUGH_BASE` | `https://cloudcode-pa.googleapis.com` | Google Cloud Code host for native models and account/UI passthrough RPCs. |
| `DEBUG` | *empty* | Non-empty dumps the last Gemini/Cloud requests, translated upstream payload, and last upstream response/error (`agy-bridge-last-*`) into the OS temp directory (`%TEMP%` / `/tmp`). |

## Endpoints

All public Gemini REST paths support `/v1`, `/v1beta`, and `/v1alpha` prefixes.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/{ver}/models`, `/{ver}/models/{model}` | List or inspect models via OpenAI `/models`. |
| `POST` | `/{ver}/models/{model}:generateContent` | Non-streaming generation via `/chat/completions`, `/responses`, `/completions`, or `/audio/speech` (TTS). |
| `POST` | `/{ver}/models/{model}:streamGenerateContent` | Streaming generation (SSE with `?alt=sse` or `Accept: text/event-stream`, JSON array otherwise). |
| `POST` | `/{ver}/models/{model}:countTokens` | Local token count estimate (expands `cachedContent`, avoids base64 inflation). |
| `POST` | `/{ver}/models/{model}:embedContent`, `:batchEmbedContents` | Single and batch embeddings via OpenAI `/embeddings`. |
| `POST` | `/{ver}/models/{model}:batchGenerateContent`, `:asyncBatchEmbedContent` | Async batches via OpenAI `/batches` (with local async runner fallback). |
| `POST` | `/{ver}/models/{model}:predict`, `:predictLongRunning` | Image generation via OpenAI `/images/generations` (sync or LRO). |
| `POST` | `/{ver}/models/{model}:generateAnswer` | Grounded QA over `inlinePassages` or `corpora` semantic retrieval. |
| `POST` | `/{ver}/models/{model}:generateText`, `:generateMessage`, `:embedText`, `:batchEmbedText`, `:countTextTokens`, `:countMessageTokens` | Legacy PaLM-compatible actions mapped to OpenAI `/chat/completions` & `/embeddings`. |
| `GET/POST/DELETE` | `/upload/{ver}/files`, `/{ver}/files`, `/{ver}/files/{id}`, `/download/{ver}/files/{id}:download`, `/{ver}/files:register` | Resumable, multipart, and raw file uploads via OpenAI `/files` (with local fallback). |
| `GET/POST/PATCH/DELETE` | `/{ver}/cachedContents`, `/{ver}/cachedContents/{id}` | Context cache store expanded into generation & token-count requests. |
| `GET/POST/DELETE` | `/{ver}/batches`, `/{ver}/batches/{id}`, `:cancel`, `/{ver}/operations/...` | Batch jobs and Long-Running Operations management. |
| `GET/POST/PATCH/DELETE` | `/{ver}/tunedModels`, `/{ver}/tunedModels/{id}`, `/{ver}/tunedModels/{id}:{action}` | Fine-tuning jobs via OpenAI `/fine_tuning/jobs` and inference on tuned models. |
| `GET/POST/PATCH/DELETE` | `/{ver}/corpora`, `.../documents`, `.../chunks`, `:batchCreate`, `:query` | Semantic retrieval corpora/documents/chunks backed by OpenAI `/embeddings`. |
| `GET/POST/DELETE` | `/{ver}/interactions`, `/{ver}/interactions/{id}` | Interactions API mapped to OpenAI `/responses` (with `/chat/completions` fallback). |
| `ANY` | `/{ver}/openai/*` | Direct OpenAI-compatible subpath proxy with model mapping & key injection. |
| `POST` | `/v1internal:generateContent`, `:streamGenerateContent`, `:countTokens`, `:embedContent`, `:batchEmbedContents`, `:batchGenerateContent`, `:asyncBatchEmbedContent`, `:predict`, `:predictLongRunning`, `:generateAnswer` | Cloud Code generation, embeddings, batches, predict, and grounded QA. |
| `POST` / `GET` | `/v1internal:*` / `/v1internal/*` | Forwarded to Google (`fetchAvailableModels` optionally rewritten). |
| `GET` | `/health` | Effective configuration summary. |
| `GET` | `/seen` | Observed model IDs and their resolved targets. |

## Architecture

```text
cmd/agy-bridge/         CLI entrypoint and HTTP server setup
internal/
  config/               Environment loading, model mapping, suffix stripping
  gemini/               Gemini & Cloud Code types, effort/token/display helpers, schema normalizer, <think> filter
  openai/               OpenAI /chat/completions, /responses, /completions, /models, /embeddings translators & 400 retry helper
  catalog/              Cloud Code fetchAvailableModels rewriting, Capitalized Case formatting, groupedModels effort picker
  server/               HTTP router, Gemini & Cloud Code handlers, upstream client, /models cache, SSE pump
test/                   Unit and end-to-end integration tests
```

## Development

```bash
go test -race ./...
go vet ./...
make build    # or go build -trimpath -ldflags "-s -w" -o bin/agy-bridge.exe ./cmd/agy-bridge
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## License

MIT — see [LICENSE](LICENSE).

Antigravity is a Google product. This project is unaffiliated with Google and ships no Google code.
