# NLP Project II: EN→TR Translation and Metric Evaluation

Evaluation of local open-source LLM (`qwen2.5:7b`, `Q4_K_M`) translation quality from English to Turkish on 150 news sentences from `wmt/wmt16` (`tr-en`, `test` split) across three sampling temperatures (`0.1`, `0.7`, `1.2`).

## Reproducibility Environment
- **Model:** `qwen2.5:7b` (7.6B parameters, `Q4_K_M` quantization)
- **Ollama Version:** `0.40.19` (local inference, zero cloud APIs)
- **Python Version:** `3.12.10`
- **Dataset:** `wmt/wmt16` (`tr-en`, `test` split), 150 pairs sampled with `seed=42` (`data/wmt16_en_tr_150.json`)
- **Fixed Generation Parameters:** `seed=42`, `num_ctx=2048`, `num_predict=256`
- **Temperatures Swept:** `0.1`, `0.7`, `1.2`

## Project Structure
```text
NLP-Project02/
├── data/
│   ├── wmt16_en_tr_150.json       # Saved 150 EN-TR evaluation pairs
│   └── wmt16_en_tr_150.csv
├── src/
│   ├── config.py                  # Central reproducibility parameters
│   ├── prepare_data.py            # Dataset download & deterministic sampling
│   ├── translator.py              # Prompt builder & Ollama API wrapper
│   ├── metrics.py                 # BLEU, chrF (sacrebleu), METEOR (NLTK), BERTScore
│   ├── run_experiments.py         # Runs 150 pairs x 3 temperatures
│   └── evaluate_results.py        # Computes corpus/sentence metrics & plots
├── results/                       # Saved translations, metrics summary, and plots
├── NLP_Project02.ipynb            # Complete notebook with pipeline, analysis, and ablations
├── NLP_Project02_Report.pdf       # Concise technical report (4 pages)
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

## Quick Start
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Ensure Ollama is running and qwen2.5:7b is pulled:
ollama pull qwen2.5:7b

# 1. Prepare dataset (already included in data/)
python src/prepare_data.py

# 2. Run 150 x 3 translation experiments
python src/run_experiments.py

# 3. Evaluate BLEU, METEOR, chrF, BERTScore & generate plots
python src/evaluate_results.py

# 4. Open Jupyter Notebook for walkthrough & live tests
jupyter notebook NLP_Project02.ipynb
```
