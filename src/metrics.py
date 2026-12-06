"""
Evaluation metrics for EN -> TR machine translation:
  - Corpus & Sentence BLEU  (sacrebleu)
  - Corpus & Sentence chrF  (sacrebleu)
  - Corpus & Sentence METEOR (NLTK)
  - Corpus & Sentence BERTScore (bert-score, multilingual BERT)
"""

from typing import Optional

import nltk
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF


def compute_corpus_and_sentence_metrics(
    hypotheses: list[str],
    references: list[str],
    compute_bertscore: bool = True,
    bertscore_model: str = "bert-base-multilingual-cased",
) -> dict:
    """
    Compute corpus-level and sentence-level BLEU, chrF, METEOR, and optionally BERTScore.
    All main reported scores are on a 0-100 scale for consistent plotting and comparison.
    """
    assert len(hypotheses) == len(references), "Hypotheses and references must have equal length."

    bleu_metric = BLEU()
    chrf_metric = CHRF()
    sent_bleu_metric = BLEU(effective_order=True)

    # 1. Corpus-level BLEU and chrF via sacrebleu
    corpus_bleu = bleu_metric.corpus_score(hypotheses, [references])
    corpus_chrf = chrf_metric.corpus_score(hypotheses, [references])

    # 2. Sentence-level BLEU, chrF, and METEOR
    sent_bleu_scores = []
    sent_chrf_scores = []
    sent_meteor_scores = []

    for hyp, ref in zip(hypotheses, references):
        sb = sent_bleu_metric.sentence_score(hyp, [ref]).score
        sc = chrf_metric.sentence_score(hyp, [ref]).score

        hyp_tokens = word_tokenize(hyp.lower())
        ref_tokens = word_tokenize(ref.lower())
        sm = single_meteor_score(ref_tokens, hyp_tokens) * 100.0

        sent_bleu_scores.append(round(float(sb), 2))
        sent_chrf_scores.append(round(float(sc), 2))
        sent_meteor_scores.append(round(float(sm), 2))

    corpus_meteor = float(np.mean(sent_meteor_scores))

    result = {
        "corpus": {
            "bleu": round(float(corpus_bleu.score), 2),
            "chrf": round(float(corpus_chrf.score), 2),
            "meteor": round(corpus_meteor, 2),
            "meteor_0_1": round(corpus_meteor / 100.0, 4),
            "bleu_bp": round(float(corpus_bleu.bp), 4),
            "bleu_precisions": [round(float(p), 2) for p in corpus_bleu.precisions],
        },
        "signatures": {
            "bleu": str(bleu_metric.get_signature()),
            "chrf": str(chrf_metric.get_signature()),
            "meteor": "nltk.translate.meteor_score.single_meteor_score (lowercase word_tokenize, mean over corpus)",
        },
        "sentence": {
            "bleu": sent_bleu_scores,
            "chrf": sent_chrf_scores,
            "meteor": sent_meteor_scores,
        },
    }

    # 3. Optional BERTScore (semantic similarity using multilingual BERT)
    if compute_bertscore:
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(
            cands=hypotheses,
            refs=references,
            model_type=bertscore_model,
            lang="tr",
            verbose=False,
        )
        f1_list = [round(float(x) * 100.0, 2) for x in F1.tolist()]
        result["corpus"]["bertscore_f1"] = round(float(np.mean(f1_list)), 2)
        result["corpus"]["bertscore_f1_0_1"] = round(float(np.mean(f1_list)) / 100.0, 4)
        result["signatures"]["bertscore"] = (
            f"bert-score (model={bertscore_model}, lang=tr, rescale_with_baseline=False)"
        )
        result["sentence"]["bertscore_f1"] = f1_list

    return result
