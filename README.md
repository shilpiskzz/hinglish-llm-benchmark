# Evaluating LLMs on Hindi–English Code-Mixed (Hinglish) Text: A Benchmark and Failure Analysis

A small, low-compute benchmark that tests how well current language models understand
**Hinglish** sentiment, and a **failure taxonomy** that explains where they go wrong.
No model is fine-tuned; everything is evaluation, prompting, or a tiny linear probe.

## What's inside

```
data/hinglish_benchmark.csv   120 hand-labelled Hinglish sentences (40 pos / 40 neg / 40 neutral)
src/models.py                 model wrappers
run_eval.py                   runs the models -> results/predictions.csv, results/scores.csv
analyze.py                    failure analysis -> results/report.md + charts
```

### Benchmark columns
| column | meaning |
|---|---|
| `text` | the Hinglish sentence (mostly Roman script, some Devanagari) |
| `label` | positive / negative / neutral |
| `matrix` | base language of the sentence: `hi` (Hindi grammar) or `en` (English grammar) |
| `phenomena` | code-mixing phenomena present: `sarcasm`, `negation`, `contrast`, `devanagari`, `slang`, `spelling_var`, `intensifier` (or `none`) |

### Models compared
| key | model | how it is used |
|---|---|---|
| `lexicon` | word-list baseline | counts positive/negative English + Hindi words |
| `xlmr` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | off-the-shelf multilingual sentiment model, zero-shot |
| `muril` | `google/muril-base-cased` (MuRIL) | frozen embeddings + logistic regression, 5-fold CV |
| `indicbert` | `ai4bharat/IndicBERTv2-MLM-only` (IndicBERT v2; v1 is gated on Hugging Face) | frozen embeddings + logistic regression, 5-fold CV |
| `qwen` | `Qwen/Qwen2.5-1.5B-Instruct` | instruction-tuned LLM, zero-shot prompt, picks the most likely label |

### Failure taxonomy
Each wrong prediction is put in one category: **sarcasm, negation, contrast (but/lekin),
script mixing (Devanagari + Roman), slang, spelling variation, neutral confusion, polarity flip**.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_eval.py
python analyze.py
```

Then open `results/report.md` (tables + charts).

- First run downloads ~5 GB of models from Hugging Face; later runs are offline.
- Run only some models: `python run_eval.py --models lexicon xlmr`
- Works on CPU (a few minutes). A GPU is used automatically if PyTorch with CUDA is installed.

## Outputs (`results/`)
- `scores.csv` – accuracy and macro-F1 per model
- `predictions.csv` – every sentence with every model's prediction
- `accuracy_by_phenomenon.csv/.png` – where each model is weak
- `failure_taxonomy.csv/.png` – error counts per failure category
- `errors.csv` – every error with its category
- `confusion_matrices.png`
- `report.md` – everything above in one page

## Extending to the major project
- Grow the benchmark (e.g. add SemEval-2020 SentiMix / emotion data).
- Add few-shot and "translate-to-English-first" prompting and compare.
- Propose fixes for the top failure categories (transliteration normalisation,
  negation-aware prompts, fine-tuning on code-mixed data) and re-measure with this benchmark.
