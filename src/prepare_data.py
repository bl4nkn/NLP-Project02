"""
Download wmt/wmt16 (tr-en, test split), sample 150 reproducible EN->TR pairs
with fixed seed=42, and save them locally inside data/ as JSON and CSV.
"""

import json
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from config import (
    DATA_DIR,
    DATASET_CONFIG,
    DATASET_CSV,
    DATASET_JSON,
    DATASET_NAME,
    DATASET_SPLIT,
    NUM_SAMPLES,
    SAMPLE_SEED,
)


def prepare_dataset() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATASET_NAME} ({DATASET_CONFIG}, split={DATASET_SPLIT})...")
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)
    print(f"Total pairs in {DATASET_SPLIT} split: {len(ds)}")

    # Filter out unusually short (<5 words) or overly long (>60 words) sentences
    # to ensure clean, representative news sentences for evaluation.
    candidates = []
    for idx, row in enumerate(ds):
        tr_pair = row["translation"]
        en_text = tr_pair["en"].strip()
        tr_text = tr_pair["tr"].strip()
        en_words = len(en_text.split())
        if 6 <= en_words <= 45 and len(tr_text.split()) >= 4:
            candidates.append(
                {
                    "orig_index": idx,
                    "en": en_text,
                    "tr": tr_text,
                }
            )

    print(f"Filtered candidates (6-45 EN words): {len(candidates)}")

    rng = random.Random(SAMPLE_SEED)
    sampled = rng.sample(candidates, NUM_SAMPLES)
    # Sort by original index for clean ordering and assign 0..149 ids
    sampled.sort(key=lambda x: x["orig_index"])
    for new_id, item in enumerate(sampled):
        item["id"] = new_id

    with open(DATASET_JSON, "w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)

    pd.DataFrame(sampled)[["id", "orig_index", "en", "tr"]].to_csv(
        DATASET_CSV, index=False, encoding="utf-8"
    )

    print(f"Saved {len(sampled)} EN-TR pairs to:")
    print(f"  - {DATASET_JSON}")
    print(f"  - {DATASET_CSV}")
    return sampled


if __name__ == "__main__":
    data = prepare_dataset()
    print("\nFirst 3 examples:")
    for ex in data[:3]:
        print(f"  [{ex['id']}] EN: {ex['en']}")
        print(f"       TR: {ex['tr']}")
