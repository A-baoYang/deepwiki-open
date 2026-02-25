"""LLM request logger for tracking prompts, token usage, and costs.

Logs each LLM request to a JSONL file (api/logs/llm_requests.jsonl) and
to the application log. Provides per-session summaries.
"""

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default log file path
_DEFAULT_LOG_DIR = Path(__file__).parent / "logs"
_DEFAULT_LOG_FILE = _DEFAULT_LOG_DIR / "llm_requests.jsonl"


@dataclass
class LLMRequestLog:
    """A single LLM request log entry."""
    request_id: str
    session_id: str
    timestamp: str                         # ISO 8601
    provider: str                          # google, ollama, openai, etc.
    model: str                             # model name
    prompt_components: dict                # per-component token counts
    full_prompt: str                       # full prompt text (empty unless enabled)
    prompt_tokens: int                     # input token count
    completion_tokens: Optional[int]       # output token count (None if unavailable)
    total_tokens: Optional[int]
    duration_ms: int                       # response time in milliseconds
    rag_docs_count: int                    # how many RAG docs were included
    budget_info: Optional[dict] = None     # from BudgetedPrompt.truncation_applied
    error: Optional[str] = None            # error message if failed


class LLMRequestLogger:
    """Per-session logger that accumulates LLM request logs.

    Usage:
        session_logger = LLMRequestLogger(session_id="abc-123")
        session_logger.log_request(LLMRequestLog(...))
        summary = session_logger.get_summary()
    """

    def __init__(self, session_id: str, log_file: Optional[Path] = None):
        self.session_id = session_id
        self.logs: list[LLMRequestLog] = []
        self._log_file = log_file or _DEFAULT_LOG_FILE
        self._log_full_prompt = os.getenv("DEEPWIKI_LOG_FULL_PROMPT", "").lower() in (
            "true", "1", "yes",
        )

    def log_request(self, log_entry: LLMRequestLog) -> None:
        """Append a request log, write to JSONL file and application log."""
        self.logs.append(log_entry)
        self._write_to_file(log_entry)
        self._write_to_app_log(log_entry)

    def get_summary(self) -> dict:
        """Return session summary with aggregated totals."""
        return {
            "session_id": self.session_id,
            "total_requests": len(self.logs),
            "total_prompt_tokens": sum(entry.prompt_tokens for entry in self.logs),
            "total_completion_tokens": sum(
                entry.completion_tokens for entry in self.logs
                if entry.completion_tokens is not None
            ),
            "total_duration_ms": sum(entry.duration_ms for entry in self.logs),
            "models_used": list(set(
                f"{entry.provider}/{entry.model}" for entry in self.logs
            )),
            "errors": sum(1 for entry in self.logs if entry.error),
        }

    def _write_to_file(self, log_entry: LLMRequestLog) -> None:
        """Write a single log entry as one JSON line to the JSONL file."""
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)

            record = asdict(log_entry)

            # Control full prompt logging
            if not self._log_full_prompt:
                # Replace full prompt with just its length
                record["full_prompt_length"] = len(record.get("full_prompt", ""))
                record.pop("full_prompt", None)
            else:
                record["full_prompt_length"] = len(record.get("full_prompt", ""))

            with open(self._log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        except Exception as e:
            logger.warning(f"Failed to write LLM request log to file: {e}")

    def _write_to_app_log(self, log_entry: LLMRequestLog) -> None:
        """Write a summary line to the application log at INFO level."""
        error_info = f" error={log_entry.error}" if log_entry.error else ""
        logger.info(
            f"[LLM Request] session={log_entry.session_id} "
            f"model={log_entry.provider}/{log_entry.model} "
            f"prompt_tokens={log_entry.prompt_tokens} "
            f"completion_tokens={log_entry.completion_tokens} "
            f"duration={log_entry.duration_ms}ms "
            f"rag_docs={log_entry.rag_docs_count}"
            f"{error_info}"
        )


def create_request_log(
    request_id: str,
    session_id: str,
    provider: str,
    model: str,
    prompt_tokens: int,
    duration_ms: int,
    rag_docs_count: int,
    prompt_components: Optional[dict] = None,
    full_prompt: str = "",
    completion_tokens: Optional[int] = None,
    budget_info: Optional[dict] = None,
    error: Optional[str] = None,
) -> LLMRequestLog:
    """Convenience factory for creating LLMRequestLog entries."""
    total = prompt_tokens + (completion_tokens or 0) if completion_tokens is not None else None
    return LLMRequestLog(
        request_id=request_id,
        session_id=session_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        provider=provider,
        model=model,
        prompt_components=prompt_components or {},
        full_prompt=full_prompt,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total,
        duration_ms=duration_ms,
        rag_docs_count=rag_docs_count,
        budget_info=budget_info,
        error=error,
    )
