"""
Supplementary ablation and sensitivity experiments:
  1. Prompt constraint ablation (A1).
  2. High-temperature sampling variance: 5 unseeded runs at T=1.2 vs. seeded runs (C2).
  3. Zero-shot vs. 3-shot prompting on a 10-sentence subset (F1).
"""

import json
import sys
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATASET_JSON, MODEL_NAME, RESULTS_DIR
from translator import translate_sentence


def experiment_c2_high_temp_variance() -> dict:
    """Run the same sentence 5 times at T=1.2 without seed vs 3 times with seed=42."""
    en_sent = "The Russian Prime Minister Dmitry Medvedev defined the oil price falling under 30 dollars as a \"dramatical development\" from Russia's viewpoint."
    ref_tr = "Rusya Başbakanı Dmitriy Medvedev, 30 doların altına inen petrol fiyatını Rusya açısından \"dramatik\" gelişme olarak tanımladı."

    sent_bleu = BLEU(effective_order=True)
    chrf = CHRF()

    unseeded_runs = []
    for i in range(5):
        out = translate_sentence(en_sent, temperature=1.2, seed=None)
        b = round(sent_bleu.sentence_score(out["prediction"], [ref_tr]).score, 2)
        c = round(chrf.sentence_score(out["prediction"], [ref_tr]).score, 2)
        unseeded_runs.append({"run": i + 1, "pred_tr": out["prediction"], "bleu": b, "chrf": c})

    seeded_runs = []
    for i in range(3):
        out = translate_sentence(en_sent, temperature=1.2, seed=42)
        b = round(sent_bleu.sentence_score(out["prediction"], [ref_tr]).score, 2)
        c = round(chrf.sentence_score(out["prediction"], [ref_tr]).score, 2)
        seeded_runs.append({"run": i + 1, "pred_tr": out["prediction"], "bleu": b, "chrf": c})

    unique_unseeded = len({r["pred_tr"] for r in unseeded_runs})
    unique_seeded = len({r["pred_tr"] for r in seeded_runs})

    return {
        "en": en_sent,
        "ref_tr": ref_tr,
        "unseeded_T1.2": unseeded_runs,
        "seeded_T1.2_seed42": seeded_runs,
        "unique_unseeded_out_of_5": unique_unseeded,
        "unique_seeded_out_of_3": unique_seeded,
    }


def experiment_f1_few_shot() -> dict:
    """Compare 0-shot vs 3-shot prompting on 10 sentences from our dataset (ids 10..19)."""
    with open(DATASET_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Use first 3 dataset items as few-shot examples (disjoint from test subset ids 10..19)
    few_shot_examples = [(data[i]["en"], data[i]["tr"]) for i in (0, 1, 3)]
    subset = data[10:20]
    refs = [x["tr"] for x in subset]

    zero_hyps, few_hyps = [], []
    for row in subset:
        z = translate_sentence(row["en"], temperature=0.1, seed=42)
        f3 = translate_sentence(
            row["en"], temperature=0.1, seed=42, few_shot_examples=few_shot_examples
        )
        zero_hyps.append(z["prediction"])
        few_hyps.append(f3["prediction"])

    bleu = BLEU()
    chrf = CHRF()

    return {
        "subset_size": len(subset),
        "zero_shot": {
            "bleu": round(bleu.corpus_score(zero_hyps, [refs]).score, 2),
            "chrf": round(chrf.corpus_score(zero_hyps, [refs]).score, 2),
        },
        "three_shot": {
            "bleu": round(bleu.corpus_score(few_hyps, [refs]).score, 2),
            "chrf": round(chrf.corpus_score(few_hyps, [refs]).score, 2),
        },
    }


def main():
    print(f"Running defense experiments on {MODEL_NAME}...")
    c2 = experiment_c2_high_temp_variance()
    print(
        f"\n[C2] Unique outputs at T=1.2 without seed: {c2['unique_unseeded_out_of_5']}/5 | "
        f"with seed=42: {c2['unique_seeded_out_of_3']}/3"
    )
    for r in c2["unseeded_T1.2"]:
        print(f"  Run {r['run']}: BLEU={r['bleu']:5.2f}, chrF={r['chrf']:5.2f} | {r['pred_tr']}")

    f1 = experiment_f1_few_shot()
    print("\n[F1] 0-shot vs 3-shot (n=10, T=0.1):")
    print(f"  0-shot: BLEU={f1['zero_shot']['bleu']}, chrF={f1['zero_shot']['chrf']}")
    print(f"  3-shot: BLEU={f1['three_shot']['bleu']}, chrF={f1['three_shot']['chrf']}")

    out_path = RESULTS_DIR / "defense_experiments.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"c2_high_temp_variance": c2, "f1_few_shot": f1}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
