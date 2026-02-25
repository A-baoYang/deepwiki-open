#!/usr/bin/env python3
"""Unit tests for api/llm_logger.py."""

import json
import os
import sys
import tempfile
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from api.llm_logger import LLMRequestLog, LLMRequestLogger, create_request_log


# --- Test cases ---

passed = 0
total = 0


def check(name, condition, detail=""):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"  PASS: {name}")
    else:
        print(f"  FAIL: {name} -- {detail}")


def _make_log_entry(
    request_id="req-001",
    session_id="sess-001",
    provider="ollama",
    model="gpt-oss:20b",
    prompt_tokens=1000,
    completion_tokens=500,
    duration_ms=3000,
    rag_docs_count=10,
    error=None,
):
    """Create a sample LLMRequestLog."""
    return create_request_log(
        request_id=request_id,
        session_id=session_id,
        provider=provider,
        model=model,
        prompt_tokens=prompt_tokens,
        duration_ms=duration_ms,
        rag_docs_count=rag_docs_count,
        prompt_components={"system_prompt_tokens": 200, "rag_context_tokens": 800},
        full_prompt="test prompt content",
        completion_tokens=completion_tokens,
        budget_info={"max_context_tokens": 14336, "rag_docs_used": 10},
        error=error,
    )


def test_log_request():
    """Single request logged to JSONL."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "test.jsonl"
        logger = LLMRequestLogger("sess-001", log_file=log_file)

        entry = _make_log_entry()
        logger.log_request(entry)

        check("log_request: file exists", log_file.exists())
        check("log_request: one entry in memory", len(logger.logs) == 1)

        lines = log_file.read_text().strip().split("\n")
        check("log_request: one line in JSONL", len(lines) == 1)

        record = json.loads(lines[0])
        check("log_request: provider correct", record["provider"] == "ollama")
        check("log_request: model correct", record["model"] == "gpt-oss:20b")
        check("log_request: prompt_tokens correct", record["prompt_tokens"] == 1000)


def test_session_summary():
    """Multiple requests → correct aggregated totals."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "test.jsonl"
        logger = LLMRequestLogger("sess-002", log_file=log_file)

        logger.log_request(_make_log_entry(
            request_id="req-A", prompt_tokens=1000, completion_tokens=500, duration_ms=2000,
        ))
        logger.log_request(_make_log_entry(
            request_id="req-B", prompt_tokens=2000, completion_tokens=800, duration_ms=3000,
        ))

        summary = logger.get_summary()
        check("summary: total_requests=2", summary["total_requests"] == 2)
        check("summary: total_prompt_tokens=3000", summary["total_prompt_tokens"] == 3000)
        check("summary: total_completion_tokens=1300", summary["total_completion_tokens"] == 1300)
        check("summary: total_duration_ms=5000", summary["total_duration_ms"] == 5000)
        check("summary: no errors", summary["errors"] == 0)


def test_jsonl_format():
    """Each line is valid JSON, parseable by json.loads()."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "test.jsonl"
        logger = LLMRequestLogger("sess-003", log_file=log_file)

        logger.log_request(_make_log_entry(request_id="req-1"))
        logger.log_request(_make_log_entry(request_id="req-2"))
        logger.log_request(_make_log_entry(request_id="req-3"))

        lines = log_file.read_text().strip().split("\n")
        check("jsonl: three lines", len(lines) == 3)

        all_valid = True
        for i, line in enumerate(lines):
            try:
                json.loads(line)
            except json.JSONDecodeError:
                all_valid = False
                break
        check("jsonl: all lines valid JSON", all_valid)


def test_full_prompt_env():
    """DEEPWIKI_LOG_FULL_PROMPT=true → prompt text in JSONL."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "test.jsonl"
        os.environ["DEEPWIKI_LOG_FULL_PROMPT"] = "true"
        try:
            logger = LLMRequestLogger("sess-004", log_file=log_file)
            logger.log_request(_make_log_entry())

            record = json.loads(log_file.read_text().strip())
            check("full_prompt_env: full_prompt present", "full_prompt" in record)
            check("full_prompt_env: full_prompt not empty", len(record.get("full_prompt", "")) > 0)
        finally:
            os.environ.pop("DEEPWIKI_LOG_FULL_PROMPT", None)


def test_no_full_prompt_default():
    """Default → full_prompt is replaced by full_prompt_length."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "test.jsonl"
        os.environ.pop("DEEPWIKI_LOG_FULL_PROMPT", None)
        logger = LLMRequestLogger("sess-005", log_file=log_file)
        logger.log_request(_make_log_entry())

        record = json.loads(log_file.read_text().strip())
        check("no_full_prompt: full_prompt absent", "full_prompt" not in record)
        check("no_full_prompt: full_prompt_length present", "full_prompt_length" in record)
        check("no_full_prompt: length > 0", record.get("full_prompt_length", 0) > 0)


def test_file_io_error():
    """Non-existent parent directory with read-only path → error caught, no crash."""
    bad_path = Path("/nonexistent/readonly/dir/test.jsonl")
    logger = LLMRequestLogger("sess-006", log_file=bad_path)

    # Should not raise — file I/O errors are caught internally
    try:
        logger.log_request(_make_log_entry())
        check("io_error: no crash on bad path", True)
    except Exception as e:
        check("io_error: no crash on bad path", False, f"raised {e}")

    # Summary still works
    summary = logger.get_summary()
    check("io_error: summary still works", summary["total_requests"] == 1)


def test_create_request_log_factory():
    """create_request_log convenience factory works."""
    log = create_request_log(
        request_id="r1",
        session_id="s1",
        provider="google",
        model="gemini-2.5-flash",
        prompt_tokens=500,
        duration_ms=1000,
        rag_docs_count=5,
        completion_tokens=200,
    )
    check("factory: type is LLMRequestLog", isinstance(log, LLMRequestLog))
    check("factory: total_tokens computed", log.total_tokens == 700)
    check("factory: timestamp present", log.timestamp is not None and len(log.timestamp) > 0)


def test_error_tracking():
    """Errors are tracked in summary."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "test.jsonl"
        logger = LLMRequestLogger("sess-007", log_file=log_file)

        logger.log_request(_make_log_entry(error=None))
        logger.log_request(_make_log_entry(error="token limit exceeded"))
        logger.log_request(_make_log_entry(error="timeout"))

        summary = logger.get_summary()
        check("error_tracking: 2 errors", summary["errors"] == 2)
        check("error_tracking: 3 total requests", summary["total_requests"] == 3)


# --- Run ---

if __name__ == "__main__":
    print("=== test_llm_logger.py ===\n")
    test_log_request()
    test_session_summary()
    test_jsonl_format()
    test_full_prompt_env()
    test_no_full_prompt_default()
    test_file_io_error()
    test_create_request_log_factory()
    test_error_tracking()

    print(f"\n=== Results: {passed}/{total} passed ===")
    if passed == total:
        print("ALL TESTS PASSED")
        sys.exit(0)
    else:
        print(f"{total - passed} test(s) FAILED")
        sys.exit(1)
