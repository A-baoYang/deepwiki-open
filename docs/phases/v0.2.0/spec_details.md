# v0.2.0 Spec: Context Length Management & LLM Request Logging

## Background

DeepWiki 目前使用 Google Gemini 2.5 Flash 作為預設 LLM，其 context window 高達 1M tokens，
因此 codebase 中從未實作 prompt 長度管控。當用戶改用 Ollama 搭載本地模型（如 `gpt-oss:20b`，
context window 僅 8K~32K），會面臨兩個問題：

1. **Prompt 超過模型 context window** → Ollama server OOM 或回傳錯誤
2. **目前的「超過長度就跳過 RAG」策略** (`websocket_wiki.py:82-84`) 會導致生成的 wiki 完全沒有
   codebase context，品質嚴重下降

此外，目前沒有完整的 LLM request body logging，無法觀察每次 prompt 的內容、token 用量與成本。

---

## Feature 1: Smart Context Budget Management

### Goal

在送出 prompt 前，根據模型的 context window 上限，智慧地分配 token 預算給各 prompt 組件，
**永遠保留 RAG context**（至少 top_k=3），而非直接跳過。

### Current Flow (Problem)

```
websocket_wiki.py:

1. count_tokens(input) → if > 8000 → input_too_large = True
2. if input_too_large → SKIP RAG entirely        ← Problem: 沒有 codebase context
3. assemble prompt (no size check)
4. send to LLM → may crash if prompt > context window
```

### Proposed Flow

```
1. Load model's max_context_tokens from config
2. Always perform RAG retrieval (top_k=20)
3. Assemble prompt components separately, each with token count
4. Run budget allocator:
   a. Reserve tokens for: output + system_prompt + query (fixed costs)
   b. Remaining budget → allocate to: RAG context > conversation_history > file_content
   c. If RAG context exceeds budget → reduce top_k progressively (20→10→5→3), never below 3
   d. If still over → truncate conversation_history (keep last N turns)
   e. If still over → truncate file_content (keep first N tokens)
5. Assemble final prompt from budgeted components
6. Send to LLM with confidence it fits
```

### Design

#### 1.1 Model Config: `max_context_tokens`

**File**: `api/config/generator.json`

每個模型新增 `max_context_tokens` 欄位，表示模型可接受的最大 input tokens。
同時為 Ollama 新增 `gpt-oss:20b` 設定。

```jsonc
// generator.json → providers.ollama.models
//
// gpt-oss:20b 規格：
//   原生最大 context: 131,072 tokens (128K)
//   Ollama 最低強制值: 8,192 (設更低會被自動覆蓋)
//   Ollama 預設: 依 VRAM 自動決定 (<24GB→4K, 24-48GB→32K, >=48GB→256K)
//   此處 num_ctx=16384 為保守設定，適合 VRAM < 24GB 的機器。
//   若 VRAM 充足，可調高至 32768 或更高。
{
  "gpt-oss:20b": {
    "options": {
      "temperature": 0.7,
      "top_p": 0.8,
      "num_ctx": 16384          // Ollama server context window (保守值，原生支援至 131072)
    },
    "max_context_tokens": 14336  // num_ctx - 2048 (output reserve)
  },
  "qwen3:1.7b": {
    "options": {
      "temperature": 0.7,
      "top_p": 0.8,
      "num_ctx": 32000
    },
    "max_context_tokens": 28000  // 32000 - 4000
  },
  "llama3:8b": {
    "options": {
      "temperature": 0.7,
      "top_p": 0.8,
      "num_ctx": 8000
    },
    "max_context_tokens": 6000   // 8000 - 2000
  }
}
```

其他 provider（Google、OpenAI 等）不設此欄位，表示不限制（沿用目前行為）。

#### 1.2 Context Budget Allocator

**New file**: `api/context_budget.py`

```python
@dataclass
class PromptComponents:
    system_prompt: str
    conversation_history: str  # already formatted
    file_content: str          # already formatted
    rag_context_docs: list     # list of Document objects (ordered by relevance)
    query: str

@dataclass
class BudgetedPrompt:
    final_prompt: str
    token_counts: dict         # per-component token counts
    total_tokens: int
    rag_docs_used: int         # how many RAG docs were included
    truncation_applied: dict   # which components were truncated

def allocate_context_budget(
    components: PromptComponents,
    max_context_tokens: int | None,    # None = unlimited
    output_reserve: int = 2048,
    min_rag_docs: int = 3,
    count_tokens_fn = count_tokens,
) -> BudgetedPrompt:
    """
    Allocate token budget across prompt components.

    Priority order (highest first):
    1. system_prompt + query (never truncated)
    2. RAG context (reduce top_k progressively, minimum min_rag_docs)
    3. conversation_history (truncate from oldest turns)
    4. file_content (truncate from end)
    """
```

**Truncation strategy (progressive)**:

| Step | Action | Detail |
|------|--------|--------|
| 1 | Count fixed costs | `system_prompt + query` tokens (never truncated) |
| 2 | Calculate budget | `max_context_tokens - fixed_costs` |
| 3 | Try full context | All 20 RAG docs + full history + full file |
| 4 | Reduce RAG | If over → keep top 10, then 5, then `min_rag_docs` docs |
| 5 | Trim history | If still over → keep last 2 turns, then 1, then 0 |
| 6 | Trim file | If still over → truncate file_content to fit remaining budget |

#### 1.3 Integration Point

**File**: `api/websocket_wiki.py`

修改 `handle_websocket_chat()`:

```python
# BEFORE (current code, lines 76-84):
tokens = count_tokens(last_message.content, ...)
if tokens > 8000:
    input_too_large = True
# ... later: if not input_too_large: do RAG

# AFTER:
# 1. Always do RAG (remove input_too_large skip)
# 2. After prompt assembly, apply budget allocator
from api.context_budget import allocate_context_budget, PromptComponents

components = PromptComponents(
    system_prompt=system_prompt,
    conversation_history=conversation_history,
    file_content=file_content,
    rag_context_docs=retrieved_documents[0].documents if retrieved_documents else [],
    query=query,
)

model_config = get_model_config(request.provider, request.model)
max_tokens = model_config.get("max_context_tokens")  # None for unlimited

budgeted = allocate_context_budget(components, max_tokens)
prompt = budgeted.final_prompt

# Log budget allocation result
logger.info(f"Context budget: {budgeted.token_counts}, "
            f"RAG docs used: {budgeted.rag_docs_used}/{len(components.rag_context_docs)}, "
            f"truncated: {budgeted.truncation_applied}")
```

#### 1.4 Remove legacy skip logic

移除 `websocket_wiki.py:76-84` 的 `input_too_large` 邏輯，以及 line 196 的
`if not input_too_large:` guard。RAG retrieval 改為**永遠執行**。

Token limit error fallback (`websocket_wiki.py:720`) 保留作為最後防線，
但在正常流程中不應再觸發。

---

## Feature 2: LLM Request Logger

### Goal

記錄每次 Code Wiki 生成過程中所有 LLM requests 的完整資訊，包含：
- 完整 prompt 內容（structured components）
- Input / Output / Total token counts
- 請求次數（per session）
- Model / Provider 資訊
- Response time
- 預估成本（optional, 基於 token pricing）

### Design

#### 2.1 LLM Request Log Schema

**New file**: `api/llm_logger.py`

```python
@dataclass
class LLMRequestLog:
    request_id: str              # UUID
    session_id: str              # per wiki generation session
    timestamp: str               # ISO 8601
    provider: str                # google, ollama, openai, etc.
    model: str                   # model name
    prompt_components: dict      # structured: {system_prompt, rag_context, history, query, ...}
    full_prompt: str             # assembled prompt text
    prompt_tokens: int           # input token count
    completion_tokens: int | None  # output token count (if available)
    total_tokens: int | None
    duration_ms: int             # response time
    rag_docs_count: int          # how many RAG docs were included
    budget_info: dict | None     # from BudgetedPrompt.truncation_applied
    error: str | None            # error message if failed

class LLMRequestLogger:
    """Per-session logger that accumulates LLM request logs."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.logs: list[LLMRequestLog] = []

    def log_request(self, log: LLMRequestLog):
        """Append a request log and write to file."""
        self.logs.append(log)
        self._write_to_file(log)
        self._write_to_app_log(log)

    def get_summary(self) -> dict:
        """Return session summary: total requests, total tokens, etc."""
        return {
            "session_id": self.session_id,
            "total_requests": len(self.logs),
            "total_prompt_tokens": sum(l.prompt_tokens for l in self.logs),
            "total_completion_tokens": sum(
                l.completion_tokens for l in self.logs if l.completion_tokens
            ),
            "total_duration_ms": sum(l.duration_ms for l in self.logs),
            "models_used": list(set(f"{l.provider}/{l.model}" for l in self.logs)),
        }

    def _write_to_file(self, log: LLMRequestLog):
        """Write individual log entry to JSONL file."""
        # Output: api/logs/llm_requests.jsonl
        ...

    def _write_to_app_log(self, log: LLMRequestLog):
        """Write summary line to application log."""
        logger.info(
            f"[LLM Request] session={log.session_id} model={log.provider}/{log.model} "
            f"prompt_tokens={log.prompt_tokens} completion_tokens={log.completion_tokens} "
            f"duration={log.duration_ms}ms rag_docs={log.rag_docs_count}"
        )
```

#### 2.2 Log File Format

**Output path**: `api/logs/llm_requests.jsonl`

每行一個 JSON 物件（JSONL 格式），方便 grep/jq 查詢：

```jsonc
{
  "request_id": "abc-123",
  "session_id": "sess-456",
  "timestamp": "2026-02-26T12:00:00Z",
  "provider": "ollama",
  "model": "gpt-oss:20b",
  "prompt_components": {
    "system_prompt_tokens": 280,
    "conversation_history_tokens": 1500,
    "rag_context_tokens": 4200,
    "rag_docs_count": 12,
    "file_content_tokens": 0,
    "query_tokens": 45
  },
  "full_prompt_length": 24680,       // char count (not full text, to save space)
  "prompt_tokens": 6025,
  "completion_tokens": 1830,
  "total_tokens": 7855,
  "duration_ms": 12450,
  "budget_info": {
    "max_context_tokens": 14336,
    "rag_docs_original": 20,
    "rag_docs_used": 12,
    "history_truncated": false,
    "file_content_truncated": false
  },
  "error": null
}
```

`full_prompt` 完整文字只在 DEBUG level 時寫入，INFO level 只寫 token counts。
可透過環境變數 `DEEPWIKI_LOG_FULL_PROMPT=true` 開啟完整 prompt logging。

#### 2.3 Integration Point

**File**: `api/websocket_wiki.py`

在 `handle_websocket_chat()` 中：

```python
from api.llm_logger import LLMRequestLogger, LLMRequestLog
import time, uuid

# At session start:
session_id = str(uuid.uuid4())
llm_logger = LLMRequestLogger(session_id)

# Before each LLM call:
start_time = time.monotonic()

# After each LLM call (in each provider branch):
duration_ms = int((time.monotonic() - start_time) * 1000)

llm_logger.log_request(LLMRequestLog(
    request_id=str(uuid.uuid4()),
    session_id=session_id,
    timestamp=datetime.utcnow().isoformat(),
    provider=request.provider,
    model=request.model,
    prompt_components={...},     # from budgeted.token_counts
    full_prompt=prompt if os.getenv("DEEPWIKI_LOG_FULL_PROMPT") else "",
    prompt_tokens=budgeted.total_tokens,
    completion_tokens=completion_tokens,  # extract from response if available
    total_tokens=...,
    duration_ms=duration_ms,
    rag_docs_count=budgeted.rag_docs_used,
    budget_info=budgeted.truncation_applied,
    error=None,
))

# At session end:
summary = llm_logger.get_summary()
logger.info(f"[Session Summary] {summary}")
```

#### 2.4 Token Usage Extraction per Provider

不同 provider 回傳 token usage 的方式不同，需分別處理：

| Provider | Streaming token usage | How to extract |
|----------|-----------------------|----------------|
| **Ollama** | Yes (final chunk) | `chunk.get("eval_count")`, `chunk.get("prompt_eval_count")` |
| **OpenAI** | Yes (`stream_options`) | 加 `stream_options={"include_usage": True}` 至 model_kwargs |
| **Google** | Yes (`usage_metadata`) | `response.usage_metadata.prompt_token_count` |
| **Bedrock** | Partial | Response header 或 `usage` field |
| **OpenRouter** | Yes | Same as OpenAI format |
| **Azure** | Yes | Same as OpenAI format |
| **Dashscope** | Yes | `response.usage` |

每個 provider 的 streaming response handler 需新增 token usage 收集邏輯。

---

## Feature 1 Supplementary: Generator Config Update

### `api/config/generator.json` Changes

```jsonc
{
  "providers": {
    "ollama": {
      "default_model": "qwen3:1.7b",
      "supportsCustomModel": true,
      "models": {
        // NEW: gpt-oss:20b (native max 131072, Ollama min 8192)
        "gpt-oss:20b": {
          "options": {
            "temperature": 0.7,
            "top_p": 0.8,
            "num_ctx": 16384       // 保守值，VRAM 充足可調高
          },
          "max_context_tokens": 14336
        },
        "qwen3:1.7b": {
          "options": {
            "temperature": 0.7,
            "top_p": 0.8,
            "num_ctx": 32000
          },
          "max_context_tokens": 28000
        },
        "llama3:8b": {
          "options": {
            "temperature": 0.7,
            "top_p": 0.8,
            "num_ctx": 8000
          },
          "max_context_tokens": 6000
        },
        "qwen3:8b": {
          "options": {
            "temperature": 0.7,
            "top_p": 0.8,
            "num_ctx": 32000
          },
          "max_context_tokens": 28000
        }
      }
    }
  }
}
```

---

## Files Changed Summary

| File | Action | Description |
|------|--------|-------------|
| `api/config/generator.json` | MODIFY | 新增 `gpt-oss:20b` config；所有 Ollama models 加 `max_context_tokens` |
| `api/context_budget.py` | NEW | Context budget allocator：智慧分配 token 預算 |
| `api/llm_logger.py` | NEW | LLM request logger：記錄每次 request 的完整資訊 |
| `api/websocket_wiki.py` | MODIFY | 整合 budget allocator + logger；移除 `input_too_large` skip logic |
| `api/config.py` | MODIFY | `get_model_config()` 回傳包含 `max_context_tokens` |

---

## Out of Scope

- Cost pricing table（各模型每 token 價格）— 可後續擴充
- Web UI dashboard 顯示 token usage — 可後續擴充
- `api/rag.py` 中的 `adal.Generator` path 的 budget management — 目前主要流程走
  `websocket_wiki.py` 的直接 prompt assembly，RAG Generator 只在特定場景使用
- Embedder request logging — 只記錄 LLM (generation) requests

---

## Testing Plan

1. **Unit tests for `context_budget.py`**:
   - Prompt fits within budget → no truncation
   - Prompt exceeds budget → RAG docs reduced progressively
   - Extreme case: budget very small → keeps min_rag_docs=3, truncates everything else
   - `max_context_tokens=None` → no truncation (backward compatible)

2. **Integration test**:
   - Ollama with `llama3:8b` (num_ctx=8000) on a large repo → verify prompt fits
   - Check `api/logs/llm_requests.jsonl` contains expected fields
   - Verify session summary logs correct totals

3. **E2E test** (`tests/e2e/test_llm_e2e.py`):
   - Real API calls to Google Gemini and OpenAI (+ Ollama when available)
   - Verifies: budget allocation → LLM streaming → response content → token extraction → JSONL logging
   - Budget-constrained test: 20 docs with max_context_tokens=500 → verifies truncation + LLM still works
   - Multi-provider session logging: aggregated summary across providers
   - Skips providers whose API keys are not configured (never fails due to missing credentials)

4. **Manual test**:
   - Run `docker compose up -d` with Ollama provider
   - Generate a Code Wiki for a medium-sized repo
   - Inspect `api/logs/llm_requests.jsonl` for prompt details and token counts
   - Verify wiki quality is acceptable with reduced context
