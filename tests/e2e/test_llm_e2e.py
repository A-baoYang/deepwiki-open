#!/usr/bin/env python3
"""End-to-end tests for the LLM pipeline with real API calls.

Tests the full flow: PromptComponents → allocate_context_budget → LLM API call
→ streaming response → LLM request logging.

Prerequisites:
  - At least one API key set (GOOGLE_API_KEY or OPENAI_API_KEY)
  - Run: python tests/e2e/test_llm_e2e.py

Skips providers whose API keys are not configured.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

from api.context_budget import allocate_context_budget, PromptComponents
from api.llm_logger import LLMRequestLogger, create_request_log

# --- Helpers ---

passed = 0
total = 0
skipped = 0


def check(name, condition, detail=""):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"  PASS: {name}")
    else:
        print(f"  FAIL: {name} -- {detail}")


def skip(name, reason):
    global skipped
    skipped += 1
    print(f"  SKIP: {name} -- {reason}")


class MockDoc:
    """Minimal mock matching adalflow Document interface."""
    def __init__(self, text: str, file_path: str = "test.py"):
        self.text = text
        self.meta_data = {"file_path": file_path}


def _make_prompt_components(n_docs=5):
    """Create PromptComponents with a simple question and mock RAG docs."""
    docs = [
        MockDoc(
            f"# module{i}.py\ndef function_{i}():\n    '''Process data for step {i}.'''\n    return {i}",
            f"src/module{i}.py",
        )
        for i in range(n_docs)
    ]
    return docs, PromptComponents(
        system_prompt=(
            "You are a code assistant. Answer concisely based on the provided context. "
            "Respond in one short paragraph (2-3 sentences max)."
        ),
        conversation_history="",
        file_content="",
        file_path="",
        rag_context_docs=docs,
        query="What does function_0 do?",
        provider="google",  # will be overridden per test
    )


# --- Google (Gemini) E2E ---

def test_google_e2e():
    """Test full pipeline with Google Gemini API."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        skip("google_e2e", "GOOGLE_API_KEY not set")
        return

    import google.generativeai as genai
    genai.configure(api_key=api_key)

    docs, components = _make_prompt_components()
    components.provider = "google"

    # Budget allocation
    budgeted = allocate_context_budget(components, max_context_tokens=None)
    check("google: budget allocated", budgeted.total_tokens > 0)
    check("google: prompt not empty", len(budgeted.final_prompt) > 0)

    # LLM call
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        generation_config={"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    )

    session_id = "e2e-google-001"
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "llm_requests.jsonl"
        llm_logger = LLMRequestLogger(session_id, log_file=log_file)

        start_time = time.monotonic()
        completion_tokens = None
        response_text = ""

        try:
            response = model.generate_content(budgeted.final_prompt, stream=True)
            last_chunk = None
            for chunk in response:
                last_chunk = chunk
                if hasattr(chunk, "text"):
                    response_text += chunk.text

            # Extract usage
            if last_chunk:
                usage_meta = getattr(last_chunk, "usage_metadata", None)
                if usage_meta:
                    completion_tokens = getattr(usage_meta, "candidates_token_count", None)

            duration_ms = int((time.monotonic() - start_time) * 1000)

            check("google: got response", len(response_text) > 0, f"len={len(response_text)}")
            check("google: response mentions function", "function" in response_text.lower() or "process" in response_text.lower(),
                  f"response={response_text[:100]}")
            check("google: duration reasonable", duration_ms > 0 and duration_ms < 60000, f"duration={duration_ms}ms")

            # Log request
            llm_logger.log_request(create_request_log(
                request_id="e2e-google-req-1",
                session_id=session_id,
                provider="google",
                model="gemini-2.5-flash",
                prompt_tokens=budgeted.total_tokens,
                duration_ms=duration_ms,
                rag_docs_count=budgeted.rag_docs_used,
                prompt_components=budgeted.token_counts,
                completion_tokens=completion_tokens,
                budget_info=budgeted.truncation_applied,
            ))

            # Verify log file
            check("google: log file exists", log_file.exists())
            record = json.loads(log_file.read_text().strip())
            check("google: log has provider", record["provider"] == "google")
            check("google: log has duration", record["duration_ms"] > 0)
            check("google: completion_tokens extracted", completion_tokens is not None,
                  f"completion_tokens={completion_tokens}")

            summary = llm_logger.get_summary()
            check("google: summary correct", summary["total_requests"] == 1)
            print(f"    [info] response length={len(response_text)}, "
                  f"completion_tokens={completion_tokens}, duration={duration_ms}ms")

        except Exception as e:
            check("google: API call succeeded", False, str(e))


# --- Google with budget constraint ---

def test_google_budget_constrained():
    """Test Google Gemini with a tight budget to verify truncation works end-to-end."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        skip("google_budget", "GOOGLE_API_KEY not set")
        return

    import google.generativeai as genai
    genai.configure(api_key=api_key)

    docs, components = _make_prompt_components(n_docs=20)
    components.provider = "google"

    # Tight budget — should trigger RAG reduction
    budgeted = allocate_context_budget(components, max_context_tokens=500)
    check("google_budget: docs reduced", budgeted.rag_docs_used < 20,
          f"rag_docs_used={budgeted.rag_docs_used}")
    check("google_budget: fits in budget", budgeted.total_tokens <= 500,
          f"total={budgeted.total_tokens}")

    # Still works with LLM
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        generation_config={"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    )

    try:
        response = model.generate_content(budgeted.final_prompt, stream=True)
        response_text = ""
        for chunk in response:
            if hasattr(chunk, "text"):
                response_text += chunk.text
        check("google_budget: got response with truncated prompt", len(response_text) > 0)
        print(f"    [info] response length={len(response_text)}")
    except Exception as e:
        check("google_budget: API call succeeded", False, str(e))


# --- OpenAI E2E ---

def test_openai_e2e():
    """Test full pipeline with OpenAI API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        skip("openai_e2e", "OPENAI_API_KEY not set")
        return

    from openai import OpenAI

    docs, components = _make_prompt_components()
    components.provider = "openai"

    budgeted = allocate_context_budget(components, max_context_tokens=None)
    check("openai: budget allocated", budgeted.total_tokens > 0)

    client = OpenAI(api_key=api_key)
    session_id = "e2e-openai-001"

    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "llm_requests.jsonl"
        llm_logger = LLMRequestLogger(session_id, log_file=log_file)

        start_time = time.monotonic()
        completion_tokens = None
        response_text = ""

        try:
            stream = client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[{"role": "user", "content": budgeted.final_prompt}],
                stream=True,
                stream_options={"include_usage": True},
                temperature=0.7,
            )

            for chunk in stream:
                # Extract usage from final chunk
                usage = getattr(chunk, "usage", None)
                if usage:
                    completion_tokens = getattr(usage, "completion_tokens", None)

                choices = getattr(chunk, "choices", [])
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    if delta:
                        text = getattr(delta, "content", None)
                        if text:
                            response_text += text

            duration_ms = int((time.monotonic() - start_time) * 1000)

            check("openai: got response", len(response_text) > 0, f"len={len(response_text)}")
            check("openai: duration reasonable", 0 < duration_ms < 60000, f"duration={duration_ms}ms")

            # Log request
            llm_logger.log_request(create_request_log(
                request_id="e2e-openai-req-1",
                session_id=session_id,
                provider="openai",
                model="gpt-4.1-nano",
                prompt_tokens=budgeted.total_tokens,
                duration_ms=duration_ms,
                rag_docs_count=budgeted.rag_docs_used,
                prompt_components=budgeted.token_counts,
                completion_tokens=completion_tokens,
                budget_info=budgeted.truncation_applied,
            ))

            check("openai: log file exists", log_file.exists())
            record = json.loads(log_file.read_text().strip())
            check("openai: log has provider", record["provider"] == "openai")
            check("openai: completion_tokens extracted", completion_tokens is not None,
                  f"completion_tokens={completion_tokens}")

            summary = llm_logger.get_summary()
            check("openai: summary correct", summary["total_requests"] == 1)
            print(f"    [info] response length={len(response_text)}, "
                  f"completion_tokens={completion_tokens}, duration={duration_ms}ms")

        except Exception as e:
            check("openai: API call succeeded", False, str(e))


# --- Ollama E2E ---

def test_ollama_e2e():
    """Test full pipeline with Ollama (local) including budget constraint."""
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
    except Exception:
        skip("ollama_e2e", "Ollama not reachable at localhost:11434")
        return

    import urllib.request as req
    import json as json_mod

    docs, components = _make_prompt_components()
    components.provider = "ollama"

    # Use budget constraint (Ollama models have limited context)
    budgeted = allocate_context_budget(components, max_context_tokens=6000)
    check("ollama: budget allocated", budgeted.total_tokens > 0)
    check("ollama: fits in budget", budgeted.total_tokens <= 6000,
          f"total={budgeted.total_tokens}")
    check("ollama: prompt has /no_think suffix", budgeted.final_prompt.strip().endswith("/no_think"))

    session_id = "e2e-ollama-001"

    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "llm_requests.jsonl"
        llm_logger = LLMRequestLogger(session_id, log_file=log_file)

        start_time = time.monotonic()
        completion_tokens = None
        response_text = ""

        try:
            # Direct Ollama HTTP API call (no adalflow dependency)
            payload = json_mod.dumps({
                "model": "qwen3:1.7b",
                "prompt": budgeted.final_prompt,
                "stream": False,
                "options": {"temperature": 0.7, "top_p": 0.8, "num_ctx": 8000},
            }).encode()

            request = req.Request(
                "http://localhost:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with req.urlopen(request, timeout=60) as resp:
                result = json_mod.loads(resp.read().decode())

            response_text = result.get("response", "")
            completion_tokens = result.get("eval_count")
            duration_ms = int((time.monotonic() - start_time) * 1000)

            check("ollama: got response", len(response_text) > 0, f"len={len(response_text)}")
            check("ollama: duration reasonable", 0 < duration_ms < 120000, f"duration={duration_ms}ms")

            llm_logger.log_request(create_request_log(
                request_id="e2e-ollama-req-1",
                session_id=session_id,
                provider="ollama",
                model="qwen3:1.7b",
                prompt_tokens=budgeted.total_tokens,
                duration_ms=duration_ms,
                rag_docs_count=budgeted.rag_docs_used,
                prompt_components=budgeted.token_counts,
                completion_tokens=completion_tokens,
                budget_info=budgeted.truncation_applied,
            ))

            check("ollama: log file exists", log_file.exists())
            record = json_mod.loads(log_file.read_text().strip())
            check("ollama: log has provider", record["provider"] == "ollama")
            check("ollama: completion_tokens extracted", completion_tokens is not None,
                  f"completion_tokens={completion_tokens}")

            print(f"    [info] response length={len(response_text)}, "
                  f"completion_tokens={completion_tokens}, duration={duration_ms}ms")

        except Exception as e:
            check("ollama: API call succeeded", False, str(e))


# --- Multi-provider session logging ---

def test_multi_provider_session_logging():
    """Test that session logger correctly aggregates across providers."""
    api_key_google = os.getenv("GOOGLE_API_KEY")
    api_key_openai = os.getenv("OPENAI_API_KEY")

    if not api_key_google and not api_key_openai:
        skip("multi_session", "No API keys set")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "llm_requests.jsonl"
        llm_logger = LLMRequestLogger("e2e-multi-001", log_file=log_file)
        requests_logged = 0

        if api_key_google:
            import google.generativeai as genai
            genai.configure(api_key=api_key_google)

            _, components = _make_prompt_components(n_docs=3)
            components.provider = "google"
            budgeted = allocate_context_budget(components, max_context_tokens=None)

            model = genai.GenerativeModel(
                model_name="gemini-2.5-flash",
                generation_config={"temperature": 0.7},
            )
            start = time.monotonic()
            response = model.generate_content(budgeted.final_prompt, stream=True)
            for _ in response:
                pass
            duration = int((time.monotonic() - start) * 1000)

            llm_logger.log_request(create_request_log(
                request_id="multi-google", session_id="e2e-multi-001",
                provider="google", model="gemini-2.5-flash",
                prompt_tokens=budgeted.total_tokens, duration_ms=duration,
                rag_docs_count=budgeted.rag_docs_used,
            ))
            requests_logged += 1

        if api_key_openai:
            from openai import OpenAI
            client = OpenAI(api_key=api_key_openai)

            _, components = _make_prompt_components(n_docs=3)
            components.provider = "openai"
            budgeted = allocate_context_budget(components, max_context_tokens=None)

            start = time.monotonic()
            stream = client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[{"role": "user", "content": budgeted.final_prompt}],
                stream=True, temperature=0.7,
            )
            for _ in stream:
                pass
            duration = int((time.monotonic() - start) * 1000)

            llm_logger.log_request(create_request_log(
                request_id="multi-openai", session_id="e2e-multi-001",
                provider="openai", model="gpt-4.1-nano",
                prompt_tokens=budgeted.total_tokens, duration_ms=duration,
                rag_docs_count=budgeted.rag_docs_used,
            ))
            requests_logged += 1

        summary = llm_logger.get_summary()
        check("multi_session: correct request count", summary["total_requests"] == requests_logged,
              f"expected={requests_logged}, got={summary['total_requests']}")
        check("multi_session: total_duration > 0", summary["total_duration_ms"] > 0)
        check("multi_session: models_used populated", len(summary["models_used"]) == requests_logged,
              f"models={summary['models_used']}")

        # Verify JSONL has correct number of lines
        lines = log_file.read_text().strip().split("\n")
        check("multi_session: JSONL line count", len(lines) == requests_logged)

        print(f"    [info] summary={summary}")


# --- Run ---

if __name__ == "__main__":
    print("=== E2E LLM Pipeline Tests ===")
    print("(Providers without API keys will be skipped)\n")

    test_google_e2e()
    print()
    test_google_budget_constrained()
    print()
    test_openai_e2e()
    print()
    test_ollama_e2e()
    print()
    test_multi_provider_session_logging()

    print(f"\n=== Results: {passed}/{total} passed, {skipped} skipped ===")
    if passed == total:
        print("ALL TESTS PASSED")
        sys.exit(0)
    else:
        print(f"{total - passed} test(s) FAILED")
        sys.exit(1)
