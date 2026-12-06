"""
Compute corpus-level and sentence-level BLEU, chrF, METEOR, and BERTScore
across all three temperature runs, generate publication-quality plots,
and extract candidate metric-vs-human and BLEU-vs-chrF disagreement examples.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    BERTSCORE_MODEL,
    GENERATION_SEED,
    MODEL_NAME,
    NUM_CTX,
    OLLAMA_VERSION,
    QUANTIZATION,
    RESULTS_DIR,
    TEMPERATURES,
)
from metrics import compute_corpus_and_sentence_metrics


def evaluate_all() -> dict:
    summary = {
        "config": {
            "model": MODEL_NAME,
            "quantization": QUANTIZATION,
            "ollama_version": OLLAMA_VERSION,
            "seed": GENERATION_SEED,
            "num_ctx": NUM_CTX,
            "temperatures": TEMPERATURES,
            "bertscore_model": BERTSCORE_MODEL,
        },
        "by_temperature": {},
        "signatures": {},
    }

    per_temp_dfs = {}

    for temp in TEMPERATURES:
        path = RESULTS_DIR / f"translations_t{temp}.json"
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        items = payload["items"]
        hyps = [x["pred_tr"] for x in items]
        refs = [x["ref_tr"] for x in items]

        print(f"Evaluating temp={temp} ({len(items)} pairs)...")
        m = compute_corpus_and_sentence_metrics(
            hypotheses=hyps,
            references=refs,
            compute_bertscore=True,
            bertscore_model=BERTSCORE_MODEL,
        )

        latencies = [x["latency_sec"] for x in items]
        out_tokens = [x["output_tokens"] for x in items]
        in_tokens = [x["prompt_tokens"] for x in items]

        # Compare exact matches vs temp=0.1 later
        summary["by_temperature"][str(temp)] = {
            "corpus": m["corpus"],
            "runtime": {
                "mean_latency_sec": round(float(np.mean(latencies)), 3),
                "total_latency_sec": round(float(np.sum(latencies)), 1),
                "mean_prompt_tokens": round(float(np.mean(in_tokens)), 2),
                "mean_output_tokens": round(float(np.mean(out_tokens)), 2),
                "mean_en_words": round(float(np.mean([len(x["en"].split()) for x in items])), 2),
                "mean_pred_tr_words": round(float(np.mean([len(x["pred_tr"].split()) for x in items])), 2),
                "mean_ref_tr_words": round(float(np.mean([len(x["ref_tr"].split()) for x in items])), 2),
            },
        }
        summary["signatures"] = m["signatures"]

        # Build detailed per-sentence DataFrame
        df = pd.DataFrame(items)
        df["bleu"] = m["sentence"]["bleu"]
        df["chrf"] = m["sentence"]["chrf"]
        df["meteor"] = m["sentence"]["meteor"]
        df["bertscore_f1"] = m["sentence"]["bertscore_f1"]
        df["chrf_minus_bleu"] = (df["chrf"] - df["bleu"]).round(2)
        df["bert_minus_bleu"] = (df["bertscore_f1"] - df["bleu"]).round(2)
        df.to_csv(RESULTS_DIR / f"scored_t{temp}.csv", index=False, encoding="utf-8")
        per_temp_dfs[temp] = df

    # Pairwise prediction difference rates across temperatures
    base_preds = per_temp_dfs[TEMPERATURES[0]]["pred_tr"].tolist()
    diff_rates = {}
    for temp in TEMPERATURES[1:]:
        cur_preds = per_temp_dfs[temp]["pred_tr"].tolist()
        changed = sum(a != b for a, b in zip(base_preds, cur_preds))
        diff_rates[f"{TEMPERATURES[0]}_vs_{temp}"] = {
            "changed_count": changed,
            "changed_pct": round(100.0 * changed / len(base_preds), 1),
        }
    summary["prediction_divergence"] = diff_rates

    with open(RESULTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Print summary table
    print("\n=== CORPUS-LEVEL RESULTS (0-100 scale) ===")
    print(f"{'Temp':<6} {'BLEU':>8} {'METEOR':>8} {'chrF':>8} {'BERTScore':>10} {'Latency(s)':>11}")
    for temp in TEMPERATURES:
        c = summary["by_temperature"][str(temp)]["corpus"]
        r = summary["by_temperature"][str(temp)]["runtime"]
        print(
            f"{temp:<6} {c['bleu']:>8.2f} {c['meteor']:>8.2f} "
            f"{c['chrf']:>8.2f} {c['bertscore_f1']:>10.2f} {r['mean_latency_sec']:>11.3f}"
        )

    print("\n=== SIGNATURES ===")
    for k, v in summary["signatures"].items():
        print(f"  {k}: {v}")

    # Plot 1: Temperature vs Metrics
    plot_temperature_metrics(summary)
    # Plot 2: Sentence-level distributions (BLEU vs chrF vs METEOR vs BERTScore at T=0.1)
    plot_score_distributions(per_temp_dfs[0.1])

    # Extract top disagreement candidates (at T=0.1) for inspection
    df_low = per_temp_dfs[0.1].copy()
    # High BERTScore & chrF, low BLEU (classic Turkish suffix / valid paraphrase penalty)
    high_sem_low_bleu = df_low.sort_values(
        by=["bert_minus_bleu", "chrf_minus_bleu"], ascending=False
    ).head(12)
    # High BLEU/chrF but potentially lower BERTScore or interesting contrast
    low_chrf_cases = df_low.sort_values(by="chrf", ascending=True).head(10)

    candidates = {
        "high_semantic_low_bleu": high_sem_low_bleu[
            ["id", "en", "ref_tr", "pred_tr", "bleu", "meteor", "chrf", "bertscore_f1", "chrf_minus_bleu"]
        ].to_dict(orient="records"),
        "lowest_chrf_cases": low_chrf_cases[
            ["id", "en", "ref_tr", "pred_tr", "bleu", "meteor", "chrf", "bertscore_f1", "chrf_minus_bleu"]
        ].to_dict(orient="records"),
    }
    with open(RESULTS_DIR / "disagreement_candidates.json", "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)

    print(f"\nSaved plots and summary to {RESULTS_DIR}")
    return summary


def plot_temperature_metrics(summary: dict) -> None:
    temps = TEMPERATURES
    bleu = [summary["by_temperature"][str(t)]["corpus"]["bleu"] for t in temps]
    meteor = [summary["by_temperature"][str(t)]["corpus"]["meteor"] for t in temps]
    chrf = [summary["by_temperature"][str(t)]["corpus"]["chrf"] for t in temps]
    bert = [summary["by_temperature"][str(t)]["corpus"]["bertscore_f1"] for t in temps]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)

    ax.plot(temps, bleu, marker="o", linewidth=2.4, markersize=7, label="BLEU (sacrebleu)", color="#1f77b4")
    ax.plot(temps, meteor, marker="s", linewidth=2.4, markersize=7, label="METEOR (NLTK, ×100)", color="#ff7f0e")
    ax.plot(temps, chrf, marker="^", linewidth=2.4, markersize=7, label="chrF (sacrebleu)", color="#2ca02c")
    ax.plot(temps, bert, marker="D", linewidth=2.4, markersize=7, label="BERTScore F1 (mBERT, ×100)", color="#9467bd")

    for xs, ys, offset in [
        (temps, bleu, -3.2),
        (temps, meteor, 2.2),
        (temps, chrf, 2.2),
        (temps, bert, 2.2),
    ]:
        for x, y in zip(xs, ys):
            ax.annotate(
                f"{y:.2f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, offset * 2.5),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title(
        f"Effect of Temperature on EN→TR Translation Metrics ({MODEL_NAME}, n=150 WMT16)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Sampling Temperature", fontsize=10.5)
    ax.set_ylabel("Corpus Score (0–100 scale)", fontsize=10.5)
    ax.set_xticks(temps)
    ax.set_ylim(0, 100)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.72),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.8,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "temperature_metrics.png", dpi=200)
    plt.close(fig)


def plot_score_distributions(df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)

    data = [df["bleu"], df["meteor"], df["chrf"], df["bertscore_f1"]]
    labels = ["BLEU\n(word n-gram)", "METEOR\n(unigram+stem)", "chrF\n(char n-gram)", "BERTScore F1\n(semantic)"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)

    ax.set_title(
        "Sentence-Level Score Distribution at Temperature = 0.1 (n=150 EN→TR)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Sentence Score (0–100)", fontsize=10.5)
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "score_distributions.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    evaluate_all()
