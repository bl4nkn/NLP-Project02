"""
Generate a clean, academic, max-4-page technical report PDF (NLP_Project02_Report.pdf)
using ReportLab with DejaVuSans (full Turkish UTF-8 glyph support).
"""

import json
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_PDF = PROJECT_ROOT / "NLP_Project02_Report.pdf"

# Register DejaVuSans from matplotlib for full Turkish UTF-8 support
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Mono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVu-Bold",
    italic="DejaVu-Oblique",
    boldItalic="DejaVu-Bold",
)


def build_report():
    with open(RESULTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(RESULTS_DIR / "defense_experiments.json", "r", encoding="utf-8") as f:
        def_exp = json.load(f)
    df_t01 = pd.read_csv(RESULTS_DIR / "scored_t0.1.csv").set_index("id")

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="NLP Project II: EN-to-TR Translation and Metric Evaluation",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="DejaVu-Bold",
        fontSize=14.5,
        leading=18,
        textColor=colors.HexColor("#1B365D"),
        alignment=TA_CENTER,
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleCustom",
        parent=styles["Normal"],
        fontName="DejaVu-Oblique",
        fontSize=8.8,
        leading=11.5,
        textColor=colors.HexColor("#4A5568"),
        alignment=TA_CENTER,
        spaceAfter=8,
    )
    h1_style = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontName="DejaVu-Bold",
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor("#1B365D"),
        spaceBefore=7,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="DejaVu",
        fontSize=8.4,
        leading=11.4,
        alignment=TA_JUSTIFY,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=body_style,
        leftIndent=10,
        bulletIndent=3,
        spaceAfter=2.5,
    )
    code_style = ParagraphStyle(
        "CodeCustom",
        parent=styles["Normal"],
        fontName="DejaVu-Mono",
        fontSize=7.2,
        leading=9.6,
        backColor=colors.HexColor("#F4F6F8"),
        borderPadding=4,
        spaceAfter=4,
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="DejaVu",
        fontSize=7.4,
        leading=9.5,
        alignment=TA_LEFT,
    )
    table_head = ParagraphStyle(
        "TableHead",
        parent=table_cell,
        fontName="DejaVu-Bold",
        textColor=colors.white,
    )

    story = []

    # Header
    story.append(Paragraph("NLP Project II: English-to-Turkish Translation &amp; Metric Evaluation", title_style))
    story.append(
        Paragraph(
            "Local Open-Source LLM Evaluation via Ollama (qwen2.5:7b, Q4_K_M) on WMT16 (n = 150) | December 2026",
            subtitle_style,
        )
    )

    # 1. Objective & Reproducibility
    story.append(Paragraph("1. Objective &amp; Reproducibility Setup", h1_style))
    story.append(
        Paragraph(
            "This study scientifically evaluates the English-to-Turkish (EN→TR) translation capability of a local open-source "
            "Large Language Model without relying on cloud APIs or subjective human scoring alone. We sweep three sampling "
            "temperatures (0.1, 0.7, 1.2) on 150 news sentences from the WMT16 benchmark and compare four automatic metrics: "
            "word-level BLEU, unigram/alignment-based METEOR, character-level chrF, and contextual semantic BERTScore.",
            body_style,
        )
    )

    cfg = summary["config"]
    repro_data = [
        [Paragraph("Parameter", table_head), Paragraph("Value / Setting", table_head)],
        [Paragraph("Local LLM &amp; Quantization", table_cell), Paragraph(f"{cfg['model']} (7.6B params, {cfg['quantization']})", table_cell)],
        [Paragraph("Inference Runtime", table_cell), Paragraph(f"Ollama v{cfg['ollama_version']} (local Apple M2 Metal GPU, Python 3.12.10)", table_cell)],
        [Paragraph("Dataset", table_cell), Paragraph("wmt/wmt16 (tr-en, test split) — 150 pairs sampled deterministically (seed=42)", table_cell)],
        [Paragraph("Fixed Generation Params", table_cell), Paragraph(f"seed={cfg['seed']}, num_ctx={cfg['num_ctx']}, num_predict=256, identical system prompt", table_cell)],
        [Paragraph("Temperature Sweep", table_cell), Paragraph("0.1 (near-deterministic), 0.7 (balanced), 1.2 (high creativity / stochastic)", table_cell)],
    ]
    repro_table = Table(repro_data, colWidths=[46 * mm, 132 * mm])
    repro_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(repro_table)
    story.append(Spacer(1, 4))

    # 2. Methodology
    story.append(Paragraph("2. Methodology: Dataset, Prompting &amp; Evaluation Metrics", h1_style))
    story.append(
        Paragraph(
            "<b>Dataset Selection:</b> From the 3,000 test pairs in <i>wmt/wmt16 (tr-en)</i>, we filtered to clean news sentences "
            "between 6 and 45 English words (2,729 candidates) and sampled 150 pairs with <font face='DejaVu-Mono'>seed=42</font> "
            "(mean length: 19.71 English words vs. 14.77 Turkish reference words). The dataset is stored locally in "
            "<font face='DejaVu-Mono'>data/wmt16_en_tr_150.json</font>.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Prompt Design:</b> Each sentence is translated independently using a strict system prompt: "
            "<i>\"You are a professional English-to-Turkish news translator. Translate the given English sentence accurately and "
            "naturally into Turkish. Output ONLY the Turkish translation without any explanations, notes, or quotation marks.\"</i> "
            "Post-processing strips whitespace and stray wrapping quotes so conversational text cannot inflate or penalize n-gram metrics.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Evaluation Libraries &amp; Signatures:</b> All primary metrics are reported at the corpus level on a 0–100 scale "
            "(METEOR and BERTScore are multiplied by 100 for uniform visual comparison; 0–1 values are also logged in JSON):",
            body_style,
        )
    )
    sigs = summary["signatures"]
    story.append(
        Paragraph(
            f"BLEU      : {sigs['bleu']}<br/>"
            f"chrF      : {sigs['chrf']}<br/>"
            f"METEOR    : {sigs['meteor']}<br/>"
            f"BERTScore : {sigs['bertscore']}",
            code_style,
        )
    )

    # 3. Quantitative Results & Temperature Analysis
    story.append(Paragraph("3. Quantitative Results &amp; Temperature Trade-Off Analysis", h1_style))

    res_rows = [
        [
            Paragraph("Temp", table_head),
            Paragraph("BLEU", table_head),
            Paragraph("METEOR (×100)", table_head),
            Paragraph("chrF", table_head),
            Paragraph("BERTScore F1", table_head),
            Paragraph("Mean Latency", table_head),
            Paragraph("Mean Out Tokens", table_head),
            Paragraph("Changed vs T=0.1", table_head),
        ]
    ]
    div = summary["prediction_divergence"]
    for t in [0.1, 0.7, 1.2]:
        c = summary["by_temperature"][str(t)]["corpus"]
        r = summary["by_temperature"][str(t)]["runtime"]
        chg = "baseline" if t == 0.1 else f"{div[f'0.1_vs_{t}']['changed_pct']}%"
        res_rows.append(
            [
                Paragraph(f"{t:.1f}", table_cell),
                Paragraph(f"{c['bleu']:.2f}", table_cell),
                Paragraph(f"{c['meteor']:.2f}", table_cell),
                Paragraph(f"{c['chrf']:.2f}", table_cell),
                Paragraph(f"{c['bertscore_f1']:.2f}", table_cell),
                Paragraph(f"{r['mean_latency_sec']:.2f} s", table_cell),
                Paragraph(f"{r['mean_output_tokens']:.1f}", table_cell),
                Paragraph(chg, table_cell),
            ]
        )

    res_table = Table(res_rows, colWidths=[15 * mm, 18 * mm, 25 * mm, 18 * mm, 24 * mm, 24 * mm, 27 * mm, 27 * mm])
    res_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(res_table)
    story.append(Spacer(1, 5))

    # Embed Temperature Graph
    story.append(Image(str(RESULTS_DIR / "temperature_metrics.png"), width=155 * mm, height=90 * mm))
    story.append(Spacer(1, 3))

    story.append(
        Paragraph(
            "<b>Determinism vs. Creativity Trade-Off:</b> Every metric peaks at <b>T = 0.1</b> (BLEU 10.01, METEOR 32.79, "
            "chrF 43.25, BERTScore 80.04) and degrades monotonically as temperature rises to 0.7 and 1.2 (chrF drops by 3.60 "
            "points and METEOR by 3.01 points). Even with <font face='DejaVu-Mono'>seed=42</font>, increasing temperature alters "
            "94.0% of outputs at T=0.7 and 96.7% at T=1.2. At T=1.2, flattened logits increase lexical diversity but introduce "
            "morphological typos, dropped clauses, longer rambling generations (mean output tokens rise from 42.6 to 46.7; latency "
            "rises from 2.80s to 3.68s), and occasional cross-lingual drift. For news translation—where faithfulness outweighs "
            "stylistic novelty—low temperature (0.1) is clearly superior.",
            body_style,
        )
    )

    # 4. Turkish Agglutinative Morphology
    story.append(Paragraph("4. Impact of Turkish Agglutinative Morphology on Metrics", h1_style))
    story.append(
        Paragraph(
            "A striking finding is the large gap between word-level <b>BLEU (10.01)</b>, unigram-based <b>METEOR (32.79)</b>, "
            "character-level <b>chrF (43.25)</b>, and semantic <b>BERTScore (80.04)</b>. Turkish is an agglutinative language "
            "where tense, negation, case, possession, and plurality attach as rich suffix chains to a root stem (e.g., "
            "<i>Ağırlıklandırılmış</i> vs. <i>Ağırlıklı</i>; <i>katsayıları</i> vs. <i>katsayısına</i>; <i>çıkmıyor</i> vs. "
            "<i>ortaya çıkmaz</i>). Because BLEU requires exact surface-form token matches across 1- to 4-grams (our corpus "
            "precisions drop sharply from 37.9% unigram to 2.98% 4-gram), a single valid suffix difference yields zero n-gram "
            "credit. METEOR recovers partial credit via unigram recall, while <b>chrF</b> evaluates character 6-grams and "
            "naturally rewards shared stems despite inflectional variation. Furthermore, although Turkish averages fewer words "
            "than English (14.8 vs. 19.7), BPE tokenizers split Turkish suffixes into multiple subwords, averaging 42.6 output "
            "tokens per sentence.",
            body_style,
        )
    )

    story.append(Image(str(RESULTS_DIR / "score_distributions.png"), width=152 * mm, height=80 * mm))
    story.append(PageBreak())

    # 5. Metric vs Human Disagreement Analysis
    story.append(Paragraph("5. Metric vs. Human Judgment Disagreement Analysis (6 Examples at T = 0.1)", h1_style))
    story.append(
        Paragraph(
            "Automatic metrics can fail in two opposite directions: <b>false negatives</b> (penalizing accurate Turkish translations "
            "that use valid synonyms, word order, or suffixes) and <b>false positives</b> (over-scoring dangerous semantic errors "
            "or cross-lingual hallucinations due to character or embedding overlap). Below are six concrete examples from our run:",
            body_style,
        )
    )

    disagreement_meta = [
        (
            136,
            "False Negative (Word Order & Suffix)",
            "Accurate, natural Turkish. BLEU drops to 8.64 only because of valid word-order swap and tense suffix (-miyor vs -maz), while chrF (53.9) and BERTScore (88.1) stay high.",
        ),
        (
            135,
            "False Negative (Idiomatic Reference)",
            "Model gives a faithful literal translation, but the human reference uses a metaphor ('rüzgar kasıp kavuruyor'). Single-reference n-gram metrics (BLEU 5.52, chrF 20.2) harshly penalize a valid output.",
        ),
        (
            91,
            "False Negative (Synonyms & Format)",
            "Accurate medical translation (minor vowel harmony slip '%6'e'). Valid synonyms (Operasyon/Ameliyat, düştü/indi) and '%9' vs 'yüzde 9' collapse BLEU to 6.92.",
        ),
        (
            129,
            "BLEU vs. chrF Morphology Gap",
            "Fully intelligible translation. Agglutinative suffix differences (Ağırlıklandırılmış/Ağırlıklı, katsayıları/katsayısına) crush BLEU (8.77), while chrF (58.25) rewards shared stems.",
        ),
        (
            57,
            "False Positive (Meaning Reversal!)",
            "CATASTROPHIC error: 'ölen' (who died) becomes 'öldüren' (who killed), plus typos (Almaylar, otopsiyolar). Yet chrF (65.58) and BERTScore (79.53) score it high due to near-identical character/context overlap!",
        ),
        (
            35,
            "Cross-Lingual Hallucination",
            "Qwen2.5-7B spontaneously code-switches into Chinese mid-sentence. BLEU (0.09) and chrF (9.42) immediately catch the failure, whereas multilingual BERTScore still assigns 62.65.",
        ),
    ]

    ex_rows = [
        [
            Paragraph("ID &amp; Failure Type", table_head),
            Paragraph("Source (EN) / Reference (TR) / Model Output (TR)", table_head),
            Paragraph("Scores (0–100)", table_head),
            Paragraph("Human Judgment &amp; Metric Diagnosis", table_head),
        ]
    ]
    for sid, ftype, diag in disagreement_meta:
        r = df_t01.loc[sid]
        pred_clean = str(r["pred_tr"]).replace("<", "&lt;").replace(">", "&gt;")
        en_clean = str(r["en"]).replace("<", "&lt;").replace(">", "&gt;")
        ref_clean = str(r["ref_tr"]).replace("<", "&lt;").replace(">", "&gt;")
        ex_rows.append(
            [
                Paragraph(f"<b>ID {sid}</b><br/>{ftype}", table_cell),
                Paragraph(
                    f"<b>EN:</b> {en_clean}<br/><b>REF:</b> {ref_clean}<br/><b>PRED:</b> {pred_clean}",
                    table_cell,
                ),
                Paragraph(
                    f"BLEU: <b>{r['bleu']:.2f}</b><br/>"
                    f"MET: <b>{r['meteor']:.2f}</b><br/>"
                    f"chrF: <b>{r['chrf']:.2f}</b><br/>"
                    f"BERT: <b>{r['bertscore_f1']:.2f}</b>",
                    table_cell,
                ),
                Paragraph(diag, table_cell),
            ]
        )

    ex_table = Table(ex_rows, colWidths=[27 * mm, 76 * mm, 24 * mm, 51 * mm])
    ex_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(ex_table)
    story.append(Spacer(1, 5))

    # 6. Supplementary Experiments (Defense Validation)
    story.append(Paragraph("6. Supplementary Experiments &amp; Model Failure Modes", h1_style))

    c2 = def_exp["c2_high_temp_variance"]
    f1 = def_exp["f1_few_shot"]
    c2_bleus = [r["bleu"] for r in c2["unseeded_T1.2"]]
    c2_chrfs = [r["chrf"] for r in c2["unseeded_T1.2"]]

    story.append(
        Paragraph(
            f"• <b>High-Temperature Non-Determinism (Experiment C2):</b> Running the same sentence (ID 102) 5 times at "
            f"T=1.2 <i>without</i> a fixed seed yielded <b>{c2['unique_unseeded_out_of_5']}/5 completely distinct translations</b>, "
            f"with sentence BLEU swinging from {min(c2_bleus):.2f} to {max(c2_bleus):.2f} and chrF from {min(c2_chrfs):.2f} "
            f"to {max(c2_chrfs):.2f}, alongside token corruption (e.g., <i>'RUssiya'</i>, <i>'RUSSKIN'</i>). Fixing "
            f"<font face='DejaVu-Mono'>seed=42</font> produced <b>{c2['unique_seeded_out_of_3']}/3 identical outputs</b>, "
            f"confirming why fixed seeds are essential for reproducible comparisons.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            f"• <b>Few-Shot Prompting Effect (Experiment F1):</b> Adding 3 disjoint WMT16 EN→TR examples to the prompt on a "
            f"10-sentence subset (T=0.1, seed=42) increased corpus BLEU from <b>{f1['zero_shot']['bleu']:.2f} → "
            f"{f1['three_shot']['bleu']:.2f}</b> (+{f1['three_shot']['bleu'] - f1['zero_shot']['bleu']:.2f}) and chrF from "
            f"<b>{f1['zero_shot']['chrf']:.2f} → {f1['three_shot']['chrf']:.2f}</b> (+{f1['three_shot']['chrf'] - f1['zero_shot']['chrf']:.2f}), "
            f"showing that in-context examples steer the LLM closer to the reference news register.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Cross-Lingual Leakage in Qwen2.5-7B:</b> A surprising failure mode observed in 3 out of 150 sentences "
            "(IDs 35, 80, 87) was spontaneous mid-sentence code-switching into Chinese or Russian repetition loops. Because "
            "Qwen2.5 is heavily pre-trained on Chinese and English corpora, rare Turkish syntactic transitions under 4-bit "
            "quantization can trigger high-probability non-Turkish continuations.",
            bullet_style,
        )
    )

    # 7. Conclusion
    story.append(Paragraph("7. Conclusion", h1_style))
    story.append(
        Paragraph(
            "Evaluating local EN→TR translation with <font face='DejaVu-Mono'>qwen2.5:7b (Q4_K_M)</font> demonstrates two core "
            "lessons for applied NLP: (1) low sampling temperature (T=0.1) consistently maximizes translation faithfulness and "
            "stability across BLEU, METEOR, chrF, and BERTScore, whereas high temperature (T=1.2) degrades every metric and "
            "introduces morphological noise; and (2) no single metric suffices for agglutinative languages like Turkish. BLEU "
            "severely under-scores valid suffix/synonym variations, while chrF and BERTScore can mask catastrophic meaning "
            "reversals (e.g., <i>ölen</i> vs. <i>öldüren</i>). Combining character-level chrF, semantic BERTScore, and targeted "
            "human error inspection provides the most reliable evaluation workflow.",
            body_style,
        )
    )

    doc.build(story)
    print(f"Generated PDF report: {OUT_PDF}")


if __name__ == "__main__":
    build_report()
