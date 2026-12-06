"""
Prompt construction and local Ollama inference pipeline for EN -> TR translation.
"""

import time
from typing import Optional

import ollama

from config import (
    GENERATION_SEED,
    MAX_TOKENS,
    MODEL_NAME,
    NUM_CTX,
    SYSTEM_PROMPT,
)


def build_messages(
    source_text: str,
    system_prompt: str = SYSTEM_PROMPT,
    few_shot_examples: Optional[list[tuple[str, str]]] = None,
) -> list[dict]:
    """Build chat-format messages for Ollama."""
    messages = [{"role": "system", "content": system_prompt}]
    if few_shot_examples:
        for en_ex, tr_ex in few_shot_examples:
            messages.append({"role": "user", "content": f"Translate to Turkish:\n{en_ex}"})
            messages.append({"role": "assistant", "content": tr_ex})
    messages.append({"role": "user", "content": f"Translate to Turkish:\n{source_text}"})
    return messages


def clean_translation(raw_text: str) -> str:
    """Strip whitespace, extra lines, and stray wrapping quotes from model output."""
    text = raw_text.strip()
    # Keep first non-empty line if the model adds trailing commentary
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        text = lines[0]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "“"):
        text = text[1:-1].strip()
    return text


def translate_sentence(
    source_text: str,
    temperature: float = 0.1,
    seed: Optional[int] = GENERATION_SEED,
    model: str = MODEL_NAME,
    system_prompt: str = SYSTEM_PROMPT,
    few_shot_examples: Optional[list[tuple[str, str]]] = None,
    num_ctx: int = NUM_CTX,
    max_tokens: int = MAX_TOKENS,
) -> dict:
    """Translate a single English sentence into Turkish using local Ollama."""
    messages = build_messages(
        source_text=source_text,
        system_prompt=system_prompt,
        few_shot_examples=few_shot_examples,
    )

    options = {
        "temperature": float(temperature),
        "num_ctx": int(num_ctx),
        "num_predict": int(max_tokens),
    }
    if seed is not None:
        options["seed"] = int(seed)

    t0 = time.perf_counter()
    response = ollama.chat(
        model=model,
        messages=messages,
        options=options,
    )
    elapsed = time.perf_counter() - t0

    raw_output = response["message"]["content"]
    prediction = clean_translation(raw_output)

    return {
        "prediction": prediction,
        "raw_output": raw_output,
        "latency_sec": round(elapsed, 4),
        "prompt_tokens": int(response.get("prompt_eval_count", 0) or 0),
        "output_tokens": int(response.get("eval_count", 0) or 0),
    }
