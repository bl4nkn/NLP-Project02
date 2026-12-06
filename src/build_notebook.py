"""
Generate a clean, well-documented Jupyter Notebook (NLP_Project02.ipynb)
covering the full translation pipeline, saved experiment results, plots,
disagreement analysis, interactive tests, and supplementary ablation studies.
"""

import nbformat as nbf
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # Title & Reproducibility
    md("""
# NLP Project II: English-to-Turkish Translation and Metric Evaluation

**Objective:** Evaluate a local open-source LLM (`qwen2.5:7b`, `Q4_K_M`) via **Ollama** on 150 English-to-Turkish (`EN→TR`) news sentences from `wmt/wmt16` (`tr-en`, `test` split), sweep three sampling temperatures (`0.1`, `0.7`, `1.2`), and scientifically compare **BLEU**, **METEOR**, **chrF**, and **BERTScore**.

### Reproducibility Summary
- **Model:** `qwen2.5:7b` (7.6B parameters, `Q4_K_M` quantization)
- **Ollama Version:** `0.40.19` (100% local inference on Apple M2 Metal GPU; no cloud APIs)
- **Fixed Generation Parameters:** `seed=42`, `num_ctx=2048`, `num_predict=256`
- **Temperatures Swept:** `0.1`, `0.7`, `1.2`
- **Dataset:** `wmt/wmt16` (`tr-en`, `test` split), 150 pairs sampled deterministically with `seed=42`
""")

    code("""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
from IPython.display import Image, display
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF

# Add src/ to import path
PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import (
    BERTSCORE_MODEL,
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

print(f"Python       : {sys.version.split()[0]}")
print(f"Model        : {MODEL_NAME} ({QUANTIZATION})")
print(f"Ollama       : {OLLAMA_VERSION}")
print(f"Fixed Params : seed={GENERATION_SEED}, num_ctx={NUM_CTX}, max_tokens={MAX_TOKENS}")
print(f"Temperatures : {TEMPERATURES}")
""")

    # Section 1: Data Loading
    md("""
## 1. Loading the WMT16 EN→TR Dataset (150 Pairs)

The 150 evaluation pairs were sampled once from Hugging Face `wmt/wmt16` (`tr-en`, `test` split) using `src/prepare_data.py` with `seed=42` (filtered to clean news sentences of 6–45 English words) and saved locally in `data/wmt16_en_tr_150.json`.
""")

    code("""
with open(DATASET_JSON, "r", encoding="utf-8") as f:
    dataset = json.load(f)

df_data = pd.DataFrame(dataset)
print(f"Loaded {len(df_data)} EN->TR sentence pairs.")
print(f"Mean EN words: {df_data['en'].str.split().str.len().mean():.2f} | "
      f"Mean TR words: {df_data['tr'].str.split().str.len().mean():.2f}")
df_data[["id", "orig_index", "en", "tr"]].head(5)
""")

    # Section 2: Prompt & Ollama Inference
    md("""
## 2. Prompt Construction & Local Ollama Inference

We use a concise, deterministic system prompt instructing `qwen2.5:7b` to act as a professional English-to-Turkish news translator and output **only** the Turkish translation (preventing conversational prefixes or explanations that would distort BLEU/chrF).
""")

    code("""
print("SYSTEM_PROMPT:\\n", SYSTEM_PROMPT)

def build_messages(source_text: str, system_prompt: str = SYSTEM_PROMPT, few_shot_examples=None):
    messages = [{"role": "system", "content": system_prompt}]
    if few_shot_examples:
        for en_ex, tr_ex in few_shot_examples:
            messages.append({"role": "user", "content": f"Translate to Turkish:\\n{en_ex}"})
            messages.append({"role": "assistant", "content": tr_ex})
    messages.append({"role": "user", "content": f"Translate to Turkish:\\n{source_text}"})
    return messages

def clean_translation(raw_text: str) -> str:
    text = raw_text.strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        text = lines[0]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "“"):
        text = text[1:-1].strip()
    return text

def translate_sentence(
    source_text: str,
    temperature: float = 0.1,
    seed: int | None = GENERATION_SEED,
    system_prompt: str = SYSTEM_PROMPT,
    few_shot_examples=None,
) -> dict:
    messages = build_messages(source_text, system_prompt, few_shot_examples)
    options = {
        "temperature": float(temperature),
        "num_ctx": int(NUM_CTX),
        "num_predict": int(MAX_TOKENS),
    }
    if seed is not None:
        options["seed"] = int(seed)

    t0 = time.perf_counter()
    resp = ollama.chat(model=MODEL_NAME, messages=messages, options=options)
    elapsed = time.perf_counter() - t0
    raw = resp["message"]["content"]
    return {
        "prediction": clean_translation(raw),
        "raw_output": raw,
        "latency_sec": round(elapsed, 3),
        "prompt_tokens": int(resp.get("prompt_eval_count", 0) or 0),
        "output_tokens": int(resp.get("eval_count", 0) or 0),
    }
""")

    # Section 3: Metric Computation
    md("""
## 3. Evaluation Metrics (BLEU, METEOR, chrF, BERTScore)

- **BLEU (`sacrebleu`)**: Corpus-level word n-gram precision (1-gram to 4-gram) with brevity penalty. Strict exact-token matching makes it harsh on Turkish suffixes.
- **METEOR (`nltk`)**: Unigram precision/recall harmonic mean with fragmentation penalty (averaged across sentences and scaled 0–100).
- **chrF (`sacrebleu`)**: Character n-gram F-score (`char_order=6, beta=2`), which naturally rewards shared Turkish roots/stems even when suffixes differ.
- **BERTScore (`bert-score`)**: Contextual semantic similarity using `bert-base-multilingual-cased` (`lang="tr"`).
""")

    code("""
def compute_quick_metrics(hypotheses: list[str], references: list[str]) -> dict:
    \"\"\"Fast corpus-level BLEU, chrF, and METEOR for live tests.\"\"\"
    bleu_m = BLEU()
    chrf_m = CHRF()
    c_bleu = bleu_m.corpus_score(hypotheses, [references]).score
    c_chrf = chrf_m.corpus_score(hypotheses, [references]).score
    meteor_scores = [
        single_meteor_score(word_tokenize(r.lower()), word_tokenize(h.lower())) * 100.0
        for h, r in zip(hypotheses, references)
    ]
    return {
        "BLEU": round(c_bleu, 2),
        "METEOR": round(float(np.mean(meteor_scores)), 2),
        "chrF": round(c_chrf, 2),
    }

# Load full 150-sentence corpus results generated by src/run_experiments.py & src/evaluate_results.py
with open(RESULTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)

rows = []
for t in TEMPERATURES:
    c = summary["by_temperature"][str(t)]["corpus"]
    r = summary["by_temperature"][str(t)]["runtime"]
    rows.append({
        "Temperature": t,
        "BLEU": c["bleu"],
        "METEOR (x100)": c["meteor"],
        "chrF": c["chrf"],
        "BERTScore F1 (x100)": c["bertscore_f1"],
        "Mean Latency (s)": r["mean_latency_sec"],
        "Mean Out Tokens": r["mean_output_tokens"],
    })

df_summary = pd.DataFrame(rows)
display(df_summary)

print("\\nMetric Signatures:")
for k, v in summary["signatures"].items():
    print(f"  {k:10s}: {v}")
""")

    # Section 4: Plots & Temperature Analysis
    md("""
## 4. Temperature Analysis & Visual Results

All four metrics decline monotonically as temperature rises from `0.1` to `1.2`, while average latency rises (`2.80s` → `3.68s`) due to occasional verbose or unstable generations at high temperature. Moreover, comparing `T=0.1` vs `T=0.7` and `T=1.2`, **94.0%** and **96.7%** of outputs differ at the surface level even with `seed=42`.
""")

    code("""
display(Image(filename=str(RESULTS_DIR / "temperature_metrics.png"), width=760))
display(Image(filename=str(RESULTS_DIR / "score_distributions.png"), width=760))
""")

    # Section 5: Disagreement Examples
    md("""
## 5. Metric vs. Human Judgment Disagreement Examples (T = 0.1)

Below are 6 concrete examples from our 150-sentence evaluation where automatic metrics strongly disagree with human quality judgment — covering both **false negatives** (good translations penalized by BLEU) and **false positives** (bad/reversed-meaning translations over-scored by chrF and BERTScore).
""")

    code("""
df_t01 = pd.read_csv(RESULTS_DIR / "scored_t0.1.csv").set_index("id")
disagreement_ids = [136, 135, 91, 129, 57, 35]

notes = {
    136: "False Negative (BLEU=8.64): Natural, accurate Turkish; penalized for word order & suffix (-miyor vs -maz).",
    135: "False Negative (BLEU=5.52, chrF=20.20): Accurate literal translation; reference uses a metaphor ('rüzgar kasıp kavuruyor').",
    91:  "False Negative (BLEU=6.92): Accurate medical translation; synonyms (Operasyon/Ameliyat) & '%9' vs 'yüzde 9' kill BLEU.",
    129: "BLEU vs chrF Gap (8.77 vs 58.25): Agglutinative Turkish suffixes break word n-grams, while chrF rewards shared stems.",
    57:  "False Positive (chrF=65.58, BERTScore=79.53): Meaning REVERSED ('ölen' -> 'öldüren'), yet char/semantic overlap stays high!",
    35:  "Cross-lingual Failure (BERTScore=62.65): Model code-switches to Chinese mid-sentence; BLEU/chrF catch it, BERTScore stays ~63.",
}

for sid in disagreement_ids:
    r = df_t01.loc[sid]
    print(f"=== Example ID {sid} | BLEU={r['bleu']} | METEOR={r['meteor']} | chrF={r['chrf']} | BERTScore={r['bertscore_f1']} ===")
    print(f"  EN   : {r['en']}")
    print(f"  REF  : {r['ref_tr']}")
    print(f"  PRED : {r['pred_tr']}")
    print(f"  NOTE : {notes[sid]}\\n")
""")

    # Section 6: Interactive Demonstration
    md("""
---
## 6. Interactive Demonstration & Qualitative Tests

### 6.1 Temperature Comparison (`T=0.1` vs `T=1.2` on 5 Sentences)
""")

    code("""
live_5 = dataset[:5]
live_refs = [x["tr"] for x in live_5]

for temp in [0.1, 1.2]:
    print(f"\\n================ LIVE RUN: temperature = {temp} ================")
    hyps = []
    for row in live_5:
        out = translate_sentence(row["en"], temperature=temp, seed=GENERATION_SEED)
        hyps.append(out["prediction"])
        print(f"[{row['id']}] EN  : {row['en']}")
        print(f"    REF : {row['tr']}")
        print(f"    PRED: {out['prediction']}  ({out['latency_sec']}s)")
    scores = compute_quick_metrics(hyps, live_refs)
    print(f"--> Live Corpus Metrics (5 sentences, T={temp}): {scores}")
""")

    md("""
### 6.2 Metric vs. Human Judgment Disagreement Case
Comparing `ID=136` (accurate translation penalized by BLEU) and `ID=57` (meaning reversal over-scored by chrF/BERTScore).
""")

    code("""
for sid in [136, 57]:
    r = df_t01.loc[sid]
    print(f"ID={sid}")
    print(f"  Source EN : {r['en']}")
    print(f"  Reference : {r['ref_tr']}")
    print(f"  Model TR  : {r['pred_tr']}")
    print(f"  Scores    : BLEU={r['bleu']}, METEOR={r['meteor']}, chrF={r['chrf']}, BERTScore={r['bertscore_f1']}\\n")
""")

    md("""
### 6.3 Out-of-Dataset Generalization Tests (News, Idiom, Technical)
""")

    code("""
new_sentences = [
    ("Standard News", "The central bank raised interest rates to curb rising inflation."),
    ("English Idiom (Expected Trap)", "After missing the deadline, the manager had to bite the bullet and face the music."),
    ("Technical NLP/ML Term", "Gradient vanishing occurs when backpropagated derivatives shrink exponentially across deep recurrent layers."),
]

for label, sent in new_sentences:
    out = translate_sentence(sent, temperature=0.1, seed=GENERATION_SEED)
    print(f"[{label}]")
    print(f"  EN   : {sent}")
    print(f"  PRED : {out['prediction']}  ({out['latency_sec']}s, {out['output_tokens']} tokens)\\n")
""")

    # Section 7: Supplementary Experiments
    md("""
---
## 7. Supplementary Ablation & Sensitivity Experiments

### 7.1 Prompt Constraint Ablation (A1)
Effect of removing the strict output-only constraint from `SYSTEM_PROMPT`.
""")

    code("""
relaxed_prompt = "You are a helpful assistant that translates English to Turkish."
test_sent = "After missing the deadline, the manager had to bite the bullet and face the music."

out_strict = translate_sentence(test_sent, temperature=0.1, seed=42, system_prompt=SYSTEM_PROMPT)
out_relaxed = translate_sentence(test_sent, temperature=0.1, seed=42, system_prompt=relaxed_prompt)

print("WITH strict constraint   :", repr(out_strict["raw_output"]))
print("WITHOUT strict constraint:", repr(out_relaxed["raw_output"]))
""")

    md("""
### 7.2 High-Temperature Sampling Variance (C2)
Comparing 5 unseeded runs at `T=1.2` against 3 seeded runs (`seed=42`) on the same sentence.
""")

    code("""
with open(RESULTS_DIR / "defense_experiments.json", "r", encoding="utf-8") as f:
    def_exp = json.load(f)

c2 = def_exp["c2_high_temp_variance"]
print(f"Source EN: {c2['en']}")
print(f"Ref TR   : {c2['ref_tr']}\\n")
print(f"Unseeded T=1.2 -> {c2['unique_unseeded_out_of_5']}/5 unique outputs:")
for r in c2["unseeded_T1.2"]:
    print(f"  Run {r['run']}: BLEU={r['bleu']:5.2f}, chrF={r['chrf']:5.2f} | {r['pred_tr']}")

print(f"\\nSeeded T=1.2 (seed=42) -> {c2['unique_seeded_out_of_3']}/3 unique outputs:")
for r in c2["seeded_T1.2_seed42"]:
    print(f"  Run {r['run']}: BLEU={r['bleu']:5.2f}, chrF={r['chrf']:5.2f} | {r['pred_tr']}")
""")

    md("""
### 7.3 Zero-Shot vs. 3-Shot Prompting (F1)
Comparing **0-shot** vs **3-shot** (using 3 disjoint WMT16 EN→TR examples) on a 10-sentence subset (`T=0.1, seed=42`).
""")

    code("""
with open(RESULTS_DIR / "defense_experiments.json", "r", encoding="utf-8") as f:
    def_exp = json.load(f)

f1 = def_exp["f1_few_shot"]
print(f"Subset size: {f1['subset_size']} sentences (T=0.1, seed=42)")
print(f"  0-shot -> BLEU={f1['zero_shot']['bleu']:.2f}, chrF={f1['zero_shot']['chrf']:.2f}")
print(f"  3-shot -> BLEU={f1['three_shot']['bleu']:.2f}, chrF={f1['three_shot']['chrf']:.2f}")
print(f"  Delta  -> BLEU=+{f1['three_shot']['bleu'] - f1['zero_shot']['bleu']:.2f}, "
      f"chrF=+{f1['three_shot']['chrf'] - f1['zero_shot']['chrf']:.2f}")
""")

    md("""
### 7.4 Translation Direction & Tokenization Asymmetry (E1 & G3)
Testing the exact same 2 dataset pairs (`ID 13` and `ID 110`) in both directions (**EN→TR** vs **TR→EN**) with `T=0.1, seed=42`, comparing translation quality (**G3**: BLEU, METEOR, chrF) as well as output token count and inference speed (**E1**).
""")

    code("""
e1_g3_pairs = [dataset[13], dataset[110]]  # 2 real WMT16 news sentences

en_to_tr_prompt = SYSTEM_PROMPT
tr_to_en_prompt = (
    "You are a professional Turkish-to-English news translator. "
    "Translate the given Turkish sentence accurately and naturally into English. "
    "Output ONLY the English translation without any explanations, notes, or quotation marks."
)

en_tr_hyps, en_tr_refs, en_tr_time, en_tr_tok = [], [], 0.0, 0
tr_en_hyps, tr_en_refs, tr_en_time, tr_en_tok = [], [], 0.0, 0

for row in e1_g3_pairs:
    # 1. EN -> TR
    out_tr = translate_sentence(row["en"], temperature=0.1, seed=42, system_prompt=en_to_tr_prompt)
    en_tr_hyps.append(out_tr["prediction"])
    en_tr_refs.append(row["tr"])
    en_tr_time += out_tr["latency_sec"]
    en_tr_tok += out_tr["output_tokens"]

    # 2. TR -> EN
    messages_en = [
        {"role": "system", "content": tr_to_en_prompt},
        {"role": "user", "content": f"Translate to English:\\n{row['tr']}"},
    ]
    t0 = time.perf_counter()
    resp_en = ollama.chat(
        model=MODEL_NAME,
        messages=messages_en,
        options={"temperature": 0.1, "seed": 42, "num_ctx": NUM_CTX, "num_predict": MAX_TOKENS},
    )
    dt_en = round(time.perf_counter() - t0, 3)
    pred_en = clean_translation(resp_en["message"]["content"])
    tok_en = int(resp_en.get("eval_count", 0) or 0)

    tr_en_hyps.append(pred_en)
    tr_en_refs.append(row["en"])
    tr_en_time += dt_en
    tr_en_tok += tok_en

    print(f"=== Pair ID {row['id']} ===")
    print(f"  [EN->TR] ({out_tr['latency_sec']:.2f}s, {out_tr['output_tokens']} tok): {out_tr['prediction']}")
    print(f"    Ref TR : {row['tr']}")
    print(f"  [TR->EN] ({dt_en:.2f}s, {tok_en} tok): {pred_en}")
    print(f"    Ref EN : {row['en']}\\n")

m_en_tr = compute_quick_metrics(en_tr_hyps, en_tr_refs)
m_tr_en = compute_quick_metrics(tr_en_hyps, tr_en_refs)
print(f"SUMMARY EN->TR : {m_en_tr} | Total time: {en_tr_time:.2f}s | Output tokens: {en_tr_tok}")
print(f"SUMMARY TR->EN : {m_tr_en} | Total time: {tr_en_time:.2f}s | Output tokens: {tr_en_tok}")
""")

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3.12 (NLP-Project02 .venv)",
            "language": "python",
            "name": "nlp-project02",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.10",
        },
    }
    return nb


if __name__ == "__main__":
    nb = make_notebook()
    out_path = PROJECT_ROOT / "NLP_Project02.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created notebook: {out_path}")
