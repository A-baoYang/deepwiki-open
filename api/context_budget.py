"""Context budget allocator for LLM prompt assembly.

Allocates token budget across prompt components to fit within a model's
context window, using progressive truncation that prioritizes RAG context
over conversation history and file content.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Callable

logger = logging.getLogger(__name__)


def _default_count_tokens(text: str) -> int:
    """Count tokens using tiktoken. Falls back to char/4 approximation."""
    try:
        import tiktoken
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        return len(text) // 4

# Thresholds for progressive RAG doc reduction
_RAG_REDUCTION_STEPS = [20, 10, 5, 3]


@dataclass
class PromptComponents:
    """Raw prompt components before budget allocation."""
    system_prompt: str
    conversation_history: str  # pre-formatted string with <turn> tags
    file_content: str          # pre-formatted string with <currentFileContent> wrapper
    file_path: str             # file path for the <currentFileContent> tag
    rag_context_docs: list     # list of Document objects, ordered by relevance
    query: str
    provider: str = "google"   # for Ollama-specific prompt suffix


@dataclass
class BudgetedPrompt:
    """Result of budget allocation."""
    final_prompt: str
    token_counts: dict         # per-component token counts
    total_tokens: int
    rag_docs_used: int         # how many RAG docs were included
    truncation_applied: dict   # what was truncated and how


def _format_rag_context(docs: list) -> str:
    """Format RAG documents into context text, grouped by file path.

    Matches the format in websocket_wiki.py:215-234.
    """
    if not docs:
        return ""

    docs_by_file: dict = {}
    for doc in docs:
        fp = doc.meta_data.get("file_path", "unknown")
        if fp not in docs_by_file:
            docs_by_file[fp] = []
        docs_by_file[fp].append(doc)

    context_parts = []
    for fp, file_docs in docs_by_file.items():
        header = f"## File Path: {fp}\n\n"
        content = "\n\n".join([doc.text for doc in file_docs])
        context_parts.append(f"{header}{content}")

    return "\n\n" + "-" * 10 + "\n\n".join(context_parts)


def _truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    count_fn: Callable[[str], int],
) -> str:
    """Truncate text to fit within max_tokens.

    Uses binary search for efficiency on large texts.
    """
    if not text or max_tokens <= 0:
        return ""

    current = count_fn(text)
    if current <= max_tokens:
        return text

    # Binary search for the right truncation point (by characters)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_fn(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1

    return text[:lo]


def _split_history_turns(history: str) -> List[str]:
    """Split formatted conversation history into individual turns."""
    if not history.strip():
        return []

    turns = []
    current = ""
    for line in history.split("\n"):
        if line.strip() == "<turn>" and current:
            turns.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        turns.append(current)

    return turns


def _join_history_turns(turns: List[str]) -> str:
    """Join conversation history turns back into a string."""
    return "".join(turns)


def allocate_context_budget(
    components: PromptComponents,
    max_context_tokens: Optional[int] = None,
    min_rag_docs: int = 3,
    count_tokens_fn: Optional[Callable[[str], int]] = None,
) -> BudgetedPrompt:
    """Allocate token budget across prompt components.

    If max_context_tokens is None, assembles all components without truncation
    (backward compatible with providers that have no context limit).

    Priority order (highest to lowest):
    1. system_prompt + query — never truncated
    2. RAG context — reduced progressively (20→10→5→3), minimum min_rag_docs
    3. conversation_history — truncated from oldest turns
    4. file_content — truncated from end

    Args:
        components: Raw prompt components.
        max_context_tokens: Maximum input tokens for the model.
            None means unlimited (no truncation).
        min_rag_docs: Minimum number of RAG docs to keep (default 3).
        count_tokens_fn: Token counting function. Defaults to count_tokens.

    Returns:
        BudgetedPrompt with the assembled prompt and metadata.
    """
    count_fn = count_tokens_fn or _default_count_tokens

    # --- Count each component ---
    system_tokens = count_fn(components.system_prompt)
    query_tokens = count_fn(components.query)
    history_tokens = count_fn(components.conversation_history) if components.conversation_history else 0
    file_tokens = count_fn(components.file_content) if components.file_content else 0

    all_docs = components.rag_context_docs or []
    total_rag_docs = len(all_docs)

    # Calculate actual formatting overhead from the assembly template.
    # Measure skeleton with a tiny placeholder to get the real XML wrapper cost.
    _ph = "x"
    _skeleton = _assemble_prompt(
        components.system_prompt, _ph, _ph, components.file_path,
        _ph, components.query, components.provider,
    )
    overhead_tokens = count_fn(_skeleton) - system_tokens - query_tokens - count_fn(_ph) * 3

    truncation = {
        "max_context_tokens": max_context_tokens,
        "rag_docs_original": total_rag_docs,
        "rag_docs_used": total_rag_docs,
        "history_truncated": False,
        "file_content_truncated": False,
    }

    # --- No limit: assemble everything ---
    if max_context_tokens is None:
        rag_text = _format_rag_context(all_docs)
        rag_tokens = count_fn(rag_text) if rag_text else 0

        prompt = _assemble_prompt(
            components.system_prompt,
            components.conversation_history,
            components.file_content,
            components.file_path,
            rag_text,
            components.query,
            components.provider,
        )

        token_counts = {
            "system_prompt_tokens": system_tokens,
            "query_tokens": query_tokens,
            "conversation_history_tokens": history_tokens,
            "rag_context_tokens": rag_tokens,
            "rag_docs_count": total_rag_docs,
            "file_content_tokens": file_tokens,
            "overhead_tokens": overhead_tokens,
        }
        total = count_fn(prompt)

        return BudgetedPrompt(
            final_prompt=prompt,
            token_counts=token_counts,
            total_tokens=total,
            rag_docs_used=total_rag_docs,
            truncation_applied=truncation,
        )

    # --- Budget-constrained path ---
    fixed_costs = system_tokens + query_tokens + overhead_tokens
    budget = max_context_tokens - fixed_costs

    if budget <= 0:
        logger.warning(
            f"Context budget exhausted by fixed costs alone "
            f"(system={system_tokens}, query={query_tokens}, overhead={overhead_tokens}, "
            f"max={max_context_tokens}). Assembling minimal prompt."
        )
        prompt = _assemble_prompt(
            components.system_prompt, "", "", "", "", components.query, components.provider,
        )
        total = count_fn(prompt)
        if total > max_context_tokens:
            prompt = _truncate_text_to_tokens(prompt, max_context_tokens, count_fn)
            total = count_fn(prompt)
        return BudgetedPrompt(
            final_prompt=prompt,
            token_counts={
                "system_prompt_tokens": system_tokens,
                "query_tokens": query_tokens,
                "conversation_history_tokens": 0,
                "rag_context_tokens": 0,
                "rag_docs_count": 0,
                "file_content_tokens": 0,
                "overhead_tokens": overhead_tokens,
            },
            total_tokens=total,
            rag_docs_used=0,
            truncation_applied={**truncation, "rag_docs_used": 0},
        )

    # Step 1: Try fitting everything
    rag_docs_to_use = all_docs
    rag_text = _format_rag_context(rag_docs_to_use)
    rag_tokens = count_fn(rag_text) if rag_text else 0
    used_tokens = rag_tokens + history_tokens + file_tokens

    # Step 2: Progressively reduce RAG docs if over budget
    if used_tokens > budget and total_rag_docs > 0:
        for step in _RAG_REDUCTION_STEPS:
            if step >= total_rag_docs:
                continue
            target = max(step, min_rag_docs)
            rag_docs_to_use = all_docs[:target]
            rag_text = _format_rag_context(rag_docs_to_use)
            rag_tokens = count_fn(rag_text) if rag_text else 0
            used_tokens = rag_tokens + history_tokens + file_tokens

            if used_tokens <= budget:
                break

        # Ensure minimum docs
        if len(rag_docs_to_use) > min_rag_docs and used_tokens > budget:
            rag_docs_to_use = all_docs[:min_rag_docs]
            rag_text = _format_rag_context(rag_docs_to_use)
            rag_tokens = count_fn(rag_text) if rag_text else 0
            used_tokens = rag_tokens + history_tokens + file_tokens

    truncation["rag_docs_used"] = len(rag_docs_to_use)

    # Step 3: Truncate conversation history if still over budget
    current_history = components.conversation_history or ""
    if used_tokens > budget and history_tokens > 0:
        turns = _split_history_turns(current_history)
        # Try keeping last N turns: 2, 1, 0
        for keep_n in [2, 1, 0]:
            if keep_n >= len(turns):
                continue
            kept = turns[-keep_n:] if keep_n > 0 else []
            current_history = _join_history_turns(kept)
            history_tokens = count_fn(current_history) if current_history else 0
            used_tokens = rag_tokens + history_tokens + file_tokens
            if used_tokens <= budget:
                break

        truncation["history_truncated"] = True

    # Step 4: Truncate file_content if still over budget
    current_file = components.file_content or ""
    if used_tokens > budget and file_tokens > 0:
        remaining_for_file = max(0, budget - rag_tokens - history_tokens)
        current_file = _truncate_text_to_tokens(current_file, remaining_for_file, count_fn)
        file_tokens = count_fn(current_file) if current_file else 0
        truncation["file_content_truncated"] = True

    # Step 5: Truncate RAG text itself if still over budget
    # (min_rag_docs are kept but their text is trimmed)
    used_tokens = rag_tokens + history_tokens + file_tokens
    if used_tokens > budget and rag_tokens > 0:
        remaining_for_rag = max(0, budget - history_tokens - file_tokens)
        rag_text = _truncate_text_to_tokens(rag_text, remaining_for_rag, count_fn)
        rag_tokens = count_fn(rag_text) if rag_text else 0
        truncation["rag_text_truncated"] = True

    # --- Assemble final prompt ---
    prompt = _assemble_prompt(
        components.system_prompt,
        current_history,
        current_file,
        components.file_path,
        rag_text,
        components.query,
        components.provider,
    )

    total = count_fn(prompt)

    # Post-assembly safety: if the actual prompt still exceeds the limit
    # (due to overhead mismatch), truncate the whole prompt as last resort.
    if total > max_context_tokens:
        prompt = _truncate_text_to_tokens(prompt, max_context_tokens, count_fn)
        total = count_fn(prompt)
        truncation["final_truncated"] = True

    token_counts = {
        "system_prompt_tokens": system_tokens,
        "query_tokens": query_tokens,
        "conversation_history_tokens": history_tokens,
        "rag_context_tokens": rag_tokens,
        "rag_docs_count": len(rag_docs_to_use),
        "file_content_tokens": file_tokens,
        "overhead_tokens": overhead_tokens,
    }

    logger.info(
        f"Context budget allocation: max={max_context_tokens}, total={total}, "
        f"rag_docs={len(rag_docs_to_use)}/{total_rag_docs}, "
        f"history_truncated={truncation['history_truncated']}, "
        f"file_truncated={truncation['file_content_truncated']}"
    )

    return BudgetedPrompt(
        final_prompt=prompt,
        token_counts=token_counts,
        total_tokens=total,
        rag_docs_used=len(rag_docs_to_use),
        truncation_applied=truncation,
    )


def _assemble_prompt(
    system_prompt: str,
    conversation_history: str,
    file_content: str,
    file_path: str,
    rag_context_text: str,
    query: str,
    provider: str,
) -> str:
    """Assemble the final prompt string.

    Matches the format in websocket_wiki.py:418-438.
    """
    prompt = f"/no_think {system_prompt}\n\n"

    if conversation_history and conversation_history.strip():
        prompt += f"<conversation_history>\n{conversation_history}</conversation_history>\n\n"

    if file_content and file_content.strip():
        prompt += f'<currentFileContent path="{file_path}">\n{file_content}\n</currentFileContent>\n\n'

    if rag_context_text and rag_context_text.strip():
        prompt += f"<START_OF_CONTEXT>\n{rag_context_text}\n<END_OF_CONTEXT>\n\n"
    else:
        prompt += "<note>Answering without retrieval augmentation.</note>\n\n"

    prompt += f"<query>\n{query}\n</query>\n\nAssistant: "

    if provider == "ollama":
        prompt += " /no_think"

    return prompt
