# v0.2.0 Tasks: Context Length Management & LLM Request Logging

> Generated from: [spec_details.md](./spec_details.md)

## Task Dependencies

```
T1 (generator.json) ─┐
                      ├──► T5 (websocket integration)
T2 (config.py) ──────┤          │
                      │          ▼
T3 (context_budget) ──┘    T6 (token extraction per provider)
                                 │
T4 (llm_logger) ────────────────►│
                                 ▼
                           T7 (unit tests)
T3 + T4 ──────────────► T8 (e2e tests)
```

---

## T1: Update generator.json

- **File**: `api/config/generator.json`
- **Blocked by**: none

### Changes

1. 新增 `providers.ollama.models["gpt-oss:20b"]`:
   ```json
   "gpt-oss:20b": {
     "options": { "temperature": 0.7, "top_p": 0.8, "num_ctx": 16384 },
     "max_context_tokens": 14336
   }
   ```
2. 為既有 Ollama models 加上 `max_context_tokens`:
   - `qwen3:1.7b` → `28000` (32000 - 4000)
   - `llama3:8b` → `6000` (8000 - 2000)
   - `qwen3:8b` → `28000` (32000 - 4000)
3. 其他 provider **不加** `max_context_tokens`（None = 不限制）

### Acceptance Criteria

- [ ] `gpt-oss:20b` config 存在，num_ctx=16384
- [ ] 所有 Ollama models 有 `max_context_tokens`
- [ ] JSON 語法正確，app 正常啟動

---

## T2: Update config.py — propagate max_context_tokens

- **File**: `api/config.py`
- **Blocked by**: T1

### Changes

修改 `get_model_config()` (line 359)，使 `max_context_tokens` 被提取到回傳結果的頂層，
**不混入 `model_kwargs`**（避免被當成 API 參數送給 LLM provider）。

**Ollama path** (line 402-407):
```python
if provider == "ollama":
    if "options" in model_params:
        result["model_kwargs"] = {"model": model, **model_params["options"]}
    # NEW: extract max_context_tokens
    if "max_context_tokens" in model_params:
        result["max_context_tokens"] = model_params["max_context_tokens"]
```

**Other providers** (line 408-410):
```python
else:
    params = model_params.copy()
    max_ctx = params.pop("max_context_tokens", None)
    result["model_kwargs"] = {"model": model, **params}
    if max_ctx is not None:
        result["max_context_tokens"] = max_ctx
```

### Acceptance Criteria

- [ ] `get_model_config("ollama", "gpt-oss:20b")` returns `{"max_context_tokens": 14336, "model_kwargs": {...}}`
- [ ] `get_model_config("google", "gemini-2.5-flash")` does NOT have `max_context_tokens`
- [ ] `max_context_tokens` never appears inside `model_kwargs`

---

## T3: Implement context_budget.py

- **File**: `api/context_budget.py` (NEW)
- **Blocked by**: none (可與 T1/T2 平行開發)

### Description

新建 context budget allocator 模組。

**Data structures**:
- `PromptComponents`: holds raw prompt parts (system_prompt, conversation_history, file_content, rag_context_docs, query)
- `BudgetedPrompt`: holds assembled prompt + metadata (token_counts, rag_docs_used, truncation_applied)

**Core function**: `allocate_context_budget(components, max_context_tokens, min_rag_docs=3)`

**Logic**:
1. If `max_context_tokens is None` → assemble all components without truncation (backward compat)
2. Count fixed costs: `tokens(system_prompt) + tokens(query)` — never truncated
3. Remaining budget = `max_context_tokens - fixed_costs`
4. Try to fit: all RAG docs + full history + full file_content
5. If over budget, progressive reduction:

| Priority | Component | Reduction steps |
|----------|-----------|-----------------|
| Highest | RAG context | 20 → 10 → 5 → `min_rag_docs` (always keep top-ranked docs) |
| Medium | conversation_history | all → last 2 turns → last 1 → 0 turns |
| Lowest | file_content | truncate to fit remaining budget |

6. Assemble final prompt string (same format as `websocket_wiki.py:418-438`)
7. Return `BudgetedPrompt` with per-component token counts and truncation metadata

**Prompt format** (must match current codebase):
```
/no_think {system_prompt}\n\n
<conversation_history>...</conversation_history>\n\n
<currentFileContent path="...">...</currentFileContent>\n\n
<START_OF_CONTEXT>\n{context}\n<END_OF_CONTEXT>\n\n
<query>\n{query}\n</query>\n\nAssistant:
```

**Helper**: `format_rag_context(docs)` — groups docs by file_path, formats with headers
(extract from `websocket_wiki.py:215-234`)

### Acceptance Criteria

- [ ] `max_context_tokens=None` → no truncation, prompt identical to current behavior
- [ ] Budget exceeded → RAG docs reduced progressively, min 3 docs kept
- [ ] Budget very small → keeps min_rag_docs, drops history and file_content
- [ ] Output prompt format matches existing `websocket_wiki.py` format exactly
- [ ] `BudgetedPrompt.token_counts` has per-component breakdown
- [ ] `BudgetedPrompt.truncation_applied` reports what was truncated

---

## T4: Implement llm_logger.py

- **File**: `api/llm_logger.py` (NEW)
- **Blocked by**: none (可與 T1-T3 平行開發)

### Description

新建 LLM request logger 模組。

**Data structures**:
- `LLMRequestLog` dataclass: request_id, session_id, timestamp, provider, model, prompt_components (dict), full_prompt, prompt_tokens, completion_tokens, total_tokens, duration_ms, rag_docs_count, budget_info, error

**Class**: `LLMRequestLogger`

Methods:
1. `__init__(session_id)` — initialize with session ID
2. `log_request(log: LLMRequestLog)` — append log, write to JSONL file + application log
3. `get_summary() -> dict` — return session totals (total_requests, total_prompt_tokens, total_completion_tokens, total_duration_ms, models_used)

**File output**: `api/logs/llm_requests.jsonl` (JSONL format, one JSON object per line)

**Log levels**:
- INFO: token counts, duration, model info (per-request summary line)
- DEBUG or `DEEPWIKI_LOG_FULL_PROMPT=true`: full prompt text in JSONL

**JSONL schema** (per line):
```json
{
  "request_id": "uuid",
  "session_id": "uuid",
  "timestamp": "ISO8601",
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
  "full_prompt_length": 24680,
  "prompt_tokens": 6025,
  "completion_tokens": 1830,
  "total_tokens": 7855,
  "duration_ms": 12450,
  "budget_info": { "max_context_tokens": 14336, "rag_docs_original": 20, "rag_docs_used": 12 },
  "error": null
}
```

### Acceptance Criteria

- [ ] JSONL file created at `api/logs/llm_requests.jsonl`
- [ ] Each `log_request()` call appends one JSON line
- [ ] Application log shows summary line per request at INFO level
- [ ] `get_summary()` returns correct aggregated totals
- [ ] `DEEPWIKI_LOG_FULL_PROMPT=true` includes full prompt text in JSONL
- [ ] File I/O errors are caught and logged, never crash the main flow

---

## T5: Integrate budget + logger into websocket_wiki.py

- **File**: `api/websocket_wiki.py`
- **Blocked by**: T2, T3, T4

### Description

This is the main integration task. Modify `handle_websocket_chat()` to use the new modules.

### Changes

#### 5a. Remove `input_too_large` skip logic

**Delete** (lines 76-84):
```python
input_too_large = False
if request.messages and len(request.messages) > 0:
    last_message = request.messages[-1]
    if hasattr(last_message, 'content') and last_message.content:
        tokens = count_tokens(last_message.content, request.provider == "ollama")
        logger.info(f"Request size: {tokens} tokens")
        if tokens > 8000:
            logger.warning(...)
            input_too_large = True
```

**Delete** `if not input_too_large:` guard (line 196). RAG retrieval is now **always** performed.

#### 5b. Replace prompt assembly with budget allocator

**Replace** lines 418-438 (prompt assembly) with:
```python
from api.context_budget import allocate_context_budget, PromptComponents

components = PromptComponents(
    system_prompt=system_prompt,
    conversation_history=conversation_history,
    file_content=file_content,
    rag_context_docs=documents if retrieved_documents else [],
    query=query,
)

model_config_full = get_model_config(request.provider, request.model)
max_ctx = model_config_full.get("max_context_tokens")

budgeted = allocate_context_budget(components, max_ctx)
prompt = budgeted.final_prompt
```

#### 5c. Add LLM request logging

```python
from api.llm_logger import LLMRequestLogger, LLMRequestLog
import time, uuid
from datetime import datetime

# At function start:
session_id = str(uuid.uuid4())
llm_logger = LLMRequestLogger(session_id)

# Before LLM call:
llm_start_time = time.monotonic()

# After streaming completes (in each provider branch):
duration_ms = int((time.monotonic() - llm_start_time) * 1000)
llm_logger.log_request(LLMRequestLog(
    request_id=str(uuid.uuid4()),
    session_id=session_id,
    timestamp=datetime.utcnow().isoformat(),
    provider=request.provider,
    model=request.model,
    prompt_components=budgeted.token_counts,
    full_prompt=prompt if os.getenv("DEEPWIKI_LOG_FULL_PROMPT") else "",
    prompt_tokens=budgeted.total_tokens,
    completion_tokens=completion_tokens,  # from T6
    total_tokens=budgeted.total_tokens + (completion_tokens or 0),
    duration_ms=duration_ms,
    rag_docs_count=budgeted.rag_docs_used,
    budget_info=budgeted.truncation_applied,
    error=None,
))

# At function end:
logger.info(f"[Session Summary] {llm_logger.get_summary()}")
```

#### 5d. Keep token limit fallback as safety net

Preserve the `websocket_wiki.py:720` error catch (`"maximum context length" in error_message`)
as a last-resort fallback. With the budget allocator in place, it should rarely trigger.

### Acceptance Criteria

- [ ] `input_too_large` logic completely removed
- [ ] RAG retrieval always executes (no conditional skip)
- [ ] Prompt is assembled by `allocate_context_budget()`, not inline code
- [ ] Every LLM call is logged via `LLMRequestLogger`
- [ ] Session summary logged at end of each WebSocket session
- [ ] Existing providers (google, openai, openrouter, bedrock, azure, dashscope, ollama) still work
- [ ] Token limit fallback (line 720) still works as safety net

---

## T6: Token usage extraction per provider

- **File**: `api/websocket_wiki.py` (streaming response handlers)
- **Blocked by**: T5

### Description

在每個 provider 的 streaming response handler 中，提取 completion token usage。
目前所有 streaming handler 只把 text 送回 WebSocket，不收集 token usage。

### Changes per provider

| Provider | Location | How to extract |
|----------|----------|----------------|
| **Ollama** | lines ~578-600 | Final chunk contains `prompt_eval_count` and `eval_count`. Accumulate from async iterator. |
| **OpenAI** | lines ~620-640 | Add `stream_options={"include_usage": True}` to model_kwargs. Final chunk has `usage` field. |
| **OpenRouter** | lines ~610-620 | Same as OpenAI — add `stream_options`, read final chunk `usage`. |
| **Google** | lines ~708-713 | After `model.generate_content(stream=True)`, check `response.usage_metadata` on last chunk. |
| **Bedrock** | lines ~640-670 | Check response metadata or final chunk for token counts. |
| **Azure** | lines ~670-685 | Same as OpenAI format. |
| **Dashscope** | lines ~685-705 | Check final response for `usage` field. |

Each handler should:
1. Initialize `completion_tokens = None`
2. During streaming, watch for usage data in chunks
3. After streaming completes, set `completion_tokens` value
4. Pass to `llm_logger.log_request()`

### Acceptance Criteria

- [ ] Ollama: `completion_tokens` populated from final chunk
- [ ] OpenAI/OpenRouter/Azure: `stream_options` added, `completion_tokens` extracted
- [ ] Google: `usage_metadata` extracted after streaming
- [ ] Token counts appear in `llm_requests.jsonl`
- [ ] If extraction fails, `completion_tokens=None` (never crash)

---

## T7: Tests

- **Files**: `tests/unit/test_context_budget.py` (NEW), `tests/unit/test_llm_logger.py` (NEW)
- **Blocked by**: T3, T4

### test_context_budget.py

| Test case | Description |
|-----------|-------------|
| `test_no_limit` | `max_context_tokens=None` → no truncation, all docs included |
| `test_within_budget` | Total fits in budget → no truncation |
| `test_reduce_rag_docs` | Budget forces RAG reduction: 20 → 10 → 5 |
| `test_min_rag_docs` | Budget very tight → keeps exactly `min_rag_docs=3` |
| `test_truncate_history` | After RAG reduction, history gets truncated |
| `test_truncate_file_content` | After history removed, file_content truncated |
| `test_extreme_small_budget` | Budget barely fits system_prompt + query + 3 docs |
| `test_empty_components` | No history, no file, no RAG docs → works without error |
| `test_prompt_format` | Output prompt format matches expected template |

### test_llm_logger.py

| Test case | Description |
|-----------|-------------|
| `test_log_request` | Single request logged to JSONL |
| `test_session_summary` | Multiple requests → correct aggregated totals |
| `test_jsonl_format` | Each line is valid JSON, parseable by `json.loads()` |
| `test_full_prompt_env` | `DEEPWIKI_LOG_FULL_PROMPT=true` → prompt text in JSONL |
| `test_no_full_prompt_default` | Default → `full_prompt` is empty string |
| `test_file_io_error` | Log directory missing → error caught, no crash |

### Acceptance Criteria

- [ ] All unit tests pass
- [ ] No existing tests broken

---

## T8: E2E Tests with Real LLM API Calls

- **File**: `tests/e2e/test_llm_e2e.py` (NEW)
- **Blocked by**: T3, T4 (uses context_budget + llm_logger directly)

### Description

End-to-end tests that make real LLM API calls to verify the full pipeline:
budget allocation → prompt assembly → LLM streaming → response content → token extraction → JSONL logging.

Skips providers whose API keys are not configured (never fails due to missing credentials).

### Test cases

| Test case | Description |
|-----------|-------------|
| `test_google_e2e` | Full pipeline: budget → Gemini API → streaming → token extraction → JSONL log |
| `test_google_budget_constrained` | 20 docs with max_context_tokens=500 → verifies truncation + LLM still works |
| `test_openai_e2e` | Full pipeline with OpenAI: stream_options usage extraction, JSONL log |
| `test_ollama_e2e` | Budget-constrained call to local Ollama, eval_count extraction |
| `test_multi_provider_session_logging` | Session logger aggregates across Google + OpenAI correctly |

### Acceptance Criteria

- [ ] Google tests pass (when GOOGLE_API_KEY set): response received, completion_tokens extracted, JSONL correct
- [ ] OpenAI tests pass (when OPENAI_API_KEY set): response received, completion_tokens extracted, JSONL correct
- [ ] Ollama tests pass (when Ollama reachable): budget constraint honored, eval_count extracted
- [ ] Multi-provider session: aggregated summary correct
- [ ] Missing API keys → graceful skip, not failure

---

## Implementation Order (recommended)

```
Phase A (parallel):
  T1: generator.json update
  T3: context_budget.py (new module, no dependencies)
  T4: llm_logger.py (new module, no dependencies)

Phase B (depends on A):
  T2: config.py update (needs T1)

Phase C (depends on A+B):
  T5: websocket_wiki.py integration (needs T2, T3, T4)

Phase D (depends on C):
  T6: token extraction per provider (needs T5)

Phase E (parallel with D):
  T7: unit tests (needs T3, T4; can start before T5/T6)
  T8: e2e tests (needs T3, T4; can run independently)
```

Estimated: T1-T4 can be done in parallel as Phase A, making the total sequential path: **A → B → C → D**.
