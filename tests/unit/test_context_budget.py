#!/usr/bin/env python3
"""Unit tests for api/context_budget.py."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from api.context_budget import (
    allocate_context_budget,
    PromptComponents,
    _format_rag_context,
    _truncate_text_to_tokens,
    _split_history_turns,
    _default_count_tokens,
)


# --- Helpers ---

class MockDoc:
    """Minimal mock matching adalflow Document interface."""
    def __init__(self, text: str, file_path: str = "test.py"):
        self.text = text
        self.meta_data = {"file_path": file_path}


def _make_components(
    n_docs=20,
    history="<turn>\nUser: hello\n<turn>\nAssistant: hi\n",
    file_content="def foo(): pass",
    system_prompt="You are a helpful coding assistant.",
    query="How does auth work?",
    provider="ollama",
):
    """Create a PromptComponents with controllable parameters."""
    docs = [
        MockDoc(
            f"Document {i}: This file contains class definitions, function "
            f"signatures, and implementation details for module {i}.",
            f"src/module{i}.py",
        )
        for i in range(n_docs)
    ]
    return PromptComponents(
        system_prompt=system_prompt,
        conversation_history=history,
        file_content=file_content,
        file_path="src/auth.py",
        rag_context_docs=docs,
        query=query,
        provider=provider,
    )


count = _default_count_tokens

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


def test_no_limit():
    """max_context_tokens=None → no truncation, all docs included."""
    c = _make_components()
    r = allocate_context_budget(c, max_context_tokens=None, count_tokens_fn=count)
    check("no_limit: all docs included", r.rag_docs_used == 20)
    check("no_limit: no history truncation", not r.truncation_applied.get("history_truncated"))
    check("no_limit: no file truncation", not r.truncation_applied.get("file_content_truncated"))


def test_within_budget():
    """Total fits in budget → no truncation."""
    c = _make_components()
    r = allocate_context_budget(c, max_context_tokens=5000, count_tokens_fn=count)
    check("within_budget: fits", r.total_tokens <= 5000, f"total={r.total_tokens}")
    check("within_budget: all docs", r.rag_docs_used == 20)


def test_reduce_rag_docs():
    """Budget forces RAG reduction: 20 → fewer docs."""
    c = _make_components()
    r = allocate_context_budget(c, max_context_tokens=500, count_tokens_fn=count)
    check("reduce_rag: fits in budget", r.total_tokens <= 500, f"total={r.total_tokens}")
    check("reduce_rag: docs reduced", r.rag_docs_used < 20, f"rag={r.rag_docs_used}")


def test_min_rag_docs():
    """Budget very tight → keeps exactly min_rag_docs=3."""
    c = _make_components()
    r = allocate_context_budget(c, max_context_tokens=200, count_tokens_fn=count)
    check("min_rag: fits in budget", r.total_tokens <= 200, f"total={r.total_tokens}")
    check("min_rag: at most 3 docs", r.rag_docs_used <= 3, f"rag={r.rag_docs_used}")


def test_truncate_history():
    """After RAG reduction, history gets truncated."""
    long_history = "\n".join(
        [f"<turn>\nUser: question {i}\n<turn>\nAssistant: answer {i}" for i in range(10)]
    )
    c = _make_components(history=long_history)
    r = allocate_context_budget(c, max_context_tokens=300, count_tokens_fn=count)
    check("trunc_hist: fits in budget", r.total_tokens <= 300, f"total={r.total_tokens}")
    check("trunc_hist: history truncated", r.truncation_applied.get("history_truncated", False))


def test_truncate_file_content():
    """After history removed, file_content truncated."""
    big_file = "x " * 2000  # ~1000 tokens
    c = _make_components(file_content=big_file, history="")
    r = allocate_context_budget(c, max_context_tokens=300, count_tokens_fn=count)
    check("trunc_file: fits in budget", r.total_tokens <= 300, f"total={r.total_tokens}")
    check(
        "trunc_file: file truncated",
        r.truncation_applied.get("file_content_truncated", False)
        or r.token_counts["file_content_tokens"] < count(big_file),
    )


def test_extreme_small_budget():
    """Budget barely fits system_prompt + query → heavily truncated."""
    c = _make_components()
    r = allocate_context_budget(c, max_context_tokens=50, count_tokens_fn=count)
    check("extreme: fits in budget", r.total_tokens <= 50, f"total={r.total_tokens}")
    check("extreme: no rag docs", r.rag_docs_used == 0)


def test_empty_components():
    """No history, no file, no RAG docs → works without error."""
    c = PromptComponents(
        system_prompt="You are helpful.",
        conversation_history="",
        file_content="",
        file_path="",
        rag_context_docs=[],
        query="Hello?",
        provider="google",
    )
    r = allocate_context_budget(c, max_context_tokens=1000, count_tokens_fn=count)
    check("empty: no error", r.total_tokens > 0)
    check("empty: zero rag docs", r.rag_docs_used == 0)
    check("empty: fits in budget", r.total_tokens <= 1000, f"total={r.total_tokens}")


def test_prompt_format():
    """Output prompt format matches expected template."""
    c = _make_components(provider="ollama")
    r = allocate_context_budget(c, max_context_tokens=None, count_tokens_fn=count)
    p = r.final_prompt
    check("format: starts with /no_think", p.startswith("/no_think "))
    check("format: has conversation_history tags", "<conversation_history>" in p and "</conversation_history>" in p)
    check("format: has START_OF_CONTEXT", "<START_OF_CONTEXT>" in p and "<END_OF_CONTEXT>" in p)
    check("format: has query tags", "<query>" in p and "</query>" in p)
    check("format: ollama ends with /no_think", p.strip().endswith("/no_think"))

    # Google should NOT have trailing /no_think
    c2 = _make_components(provider="google")
    r2 = allocate_context_budget(c2, max_context_tokens=None, count_tokens_fn=count)
    check("format: google ends with 'Assistant: '", r2.final_prompt.rstrip().endswith("Assistant:"))


def test_no_rag_note():
    """When no RAG docs, prompt includes 'without retrieval augmentation' note."""
    c = PromptComponents(
        system_prompt="You are helpful.",
        conversation_history="",
        file_content="",
        file_path="",
        rag_context_docs=[],
        query="Hello?",
        provider="google",
    )
    r = allocate_context_budget(c, max_context_tokens=None, count_tokens_fn=count)
    check("no_rag_note: has note", "Answering without retrieval augmentation" in r.final_prompt)


def test_token_counts_breakdown():
    """BudgetedPrompt.token_counts has all expected keys."""
    c = _make_components()
    r = allocate_context_budget(c, max_context_tokens=None, count_tokens_fn=count)
    expected_keys = {
        "system_prompt_tokens", "query_tokens", "conversation_history_tokens",
        "rag_context_tokens", "rag_docs_count", "file_content_tokens", "overhead_tokens",
    }
    check("breakdown: all keys present", expected_keys.issubset(r.token_counts.keys()),
          f"missing={expected_keys - set(r.token_counts.keys())}")
    check("breakdown: system > 0", r.token_counts["system_prompt_tokens"] > 0)
    check("breakdown: query > 0", r.token_counts["query_tokens"] > 0)


def test_format_rag_context():
    """_format_rag_context groups by file path."""
    docs = [
        MockDoc("content A1", "a.py"),
        MockDoc("content A2", "a.py"),
        MockDoc("content B1", "b.py"),
    ]
    text = _format_rag_context(docs)
    check("rag_format: a.py header", "## File Path: a.py" in text)
    check("rag_format: b.py header", "## File Path: b.py" in text)
    check("rag_format: content present", "content A1" in text and "content B1" in text)
    check("rag_format: empty list → empty string", _format_rag_context([]) == "")


def test_truncate_text():
    """_truncate_text_to_tokens binary search works correctly."""
    text = "word " * 100  # ~100 tokens with char/4
    truncated = _truncate_text_to_tokens(text, 10, count)
    check("truncate: result fits", count(truncated) <= 10, f"tokens={count(truncated)}")
    check("truncate: not empty", len(truncated) > 0)
    check("truncate: empty input", _truncate_text_to_tokens("", 10, count) == "")
    check("truncate: zero budget", _truncate_text_to_tokens(text, 0, count) == "")


def test_split_history_turns():
    """_split_history_turns correctly splits on <turn> tags."""
    history = "<turn>\nUser: q1\n<turn>\nAssistant: a1\n<turn>\nUser: q2\n"
    turns = _split_history_turns(history)
    check("split: multiple turns", len(turns) >= 2, f"got {len(turns)}")
    check("split: empty", _split_history_turns("") == [])


# --- Run ---

if __name__ == "__main__":
    print("=== test_context_budget.py ===\n")
    test_no_limit()
    test_within_budget()
    test_reduce_rag_docs()
    test_min_rag_docs()
    test_truncate_history()
    test_truncate_file_content()
    test_extreme_small_budget()
    test_empty_components()
    test_prompt_format()
    test_no_rag_note()
    test_token_counts_breakdown()
    test_format_rag_context()
    test_truncate_text()
    test_split_history_turns()

    print(f"\n=== Results: {passed}/{total} passed ===")
    if passed == total:
        print("ALL TESTS PASSED")
        sys.exit(0)
    else:
        print(f"{total - passed} test(s) FAILED")
        sys.exit(1)
