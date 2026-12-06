"""
Run the full EN -> TR translation experiment on all 150 WMT16 pairs
across three temperature settings (0.1, 0.7, 1.2) using local Ollama qwen2.5:7b.
Saves per-temperature translation outputs and timing/token stats to results/.
"""

import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DATASET_JSON,
    GENERATION_SEED,
    MAX_TOKENS,
    MODEL_NAME,
    NUM_CTX,
    OLLAMA_VERSION,
    QUANTIZATION,
    RESULTS_DIR,
    SYSTEM_PROMPT,
    TEMPERATURES,
)
from translator import translate_sentence


def run_for_temperature(dataset: list[dict], temperature: float) -> list[dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"translations_t{temperature}.json"

    existing_by_id = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
            for item in payload.get("items", []):
                existing_by_id[item["id"]] = item

    results = []
    t_start = time.perf_counter()

    for row in tqdm(dataset, desc=f"Translating (temp={temperature})", unit="sent"):
        sid = row["id"]
        if sid in existing_by_id:
            results.append(existing_by_id[sid])
            continue

        out = translate_sentence(
            source_text=row["en"],
            temperature=temperature,
            seed=GENERATION_SEED,
            model=MODEL_NAME,
            system_prompt=SYSTEM_PROMPT,
            num_ctx=NUM_CTX,
            max_tokens=MAX_TOKENS,
        )
        record = {
            "id": sid,
            "orig_index": row["orig_index"],
            "en": row["en"],
            "ref_tr": row["tr"],
            "pred_tr": out["prediction"],
            "latency_sec": out["latency_sec"],
            "prompt_tokens": out["prompt_tokens"],
            "output_tokens": out["output_tokens"],
        }
        results.append(record)

        # Save checkpoint every 15 sentences
        if len(results) % 15 == 0:
            _save_payload(out_path, temperature, results)

    _save_payload(out_path, temperature, results)
    total_sec = time.perf_counter() - t_start
    print(f"[temp={temperature}] Completed {len(results)} sentences in {total_sec:.1f}s -> {out_path}")
    return results


def _save_payload(out_path: Path, temperature: float, items: list[dict]) -> None:
    payload = {
        "metadata": {
            "model": MODEL_NAME,
            "quantization": QUANTIZATION,
            "ollama_version": OLLAMA_VERSION,
            "temperature": temperature,
            "seed": GENERATION_SEED,
            "num_ctx": NUM_CTX,
            "max_tokens": MAX_TOKENS,
            "system_prompt": SYSTEM_PROMPT,
            "num_samples": len(items),
        },
        "items": items,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    with open(DATASET_JSON, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} EN-TR pairs from {DATASET_JSON}")
    print(f"Model: {MODEL_NAME} ({QUANTIZATION}), seed={GENERATION_SEED}, num_ctx={NUM_CTX}")
    print(f"Temperatures: {TEMPERATURES}\n")

    # Warm-up call so model is loaded into Apple Silicon Metal memory
    print("Warming up model...")
    _ = translate_sentence("Hello world.", temperature=0.1)

    for temp in TEMPERATURES:
        run_for_temperature(dataset, temp)


if __name__ == "__main__":
    main()
