# Ericsson

An AI-writing detector that shows its reasoning. Paste some text and it returns a probability, plus how much each measured trait of the writing pushed the verdict either way.

The classifier is logistic regression written from scratch in NumPy, over 18 hand-built features such as sentence-length variation, contraction rate and stock-phrase frequency. The web server uses only the Python standard library.

![Ericsson analysing a paragraph, with the signals behind the verdict](docs/images/analysis.png)

## How well it works

| Test | Samples | Result |
|---|---|---|
| Sources the model never saw (5-fold) | 379 human, 32 AI | 98.8% accuracy, 86.5% precision, 100% recall |
| Random 70/30 split | 122 held out | 100% accuracy |

The first row is the one to trust. A random split puts passages from the same book in both training and test, so the model can score well by recognising an author. The first test keeps every source entirely on one side.

Always answering "human" would score 92% on this corpus, so accuracy alone flatters the model. Precision and recall say more.

**Limits**

- The corpus is small, and all 32 AI samples were written by Claude. Other models are untested.
- The human samples are public-domain books, mostly from the 19th century. Modern writing may behave differently.
- Paraphrasing defeats it. Treat a verdict as a hint, never as evidence against someone.

The app reflects this: it refuses text under 60 words and labels mid-range scores "unclear".

## Run it

```bash
pip install -r requirements.txt
python server.py        # http://localhost:8000
python evaluate.py      # retrain and regenerate data/eval_report.json
```

A trained model is included. To check the code:

```bash
pip install pytest ruff
python -m pytest
ruff check .
```

## Code map

| File | What it does |
|---|---|
| `features.py` | Turns text into the 18 measurements |
| `model.py` | Training, prediction and per-feature explanations |
| `evaluate.py` | Splits, cross-validation and the report |
| `corpus.py` | Adds, deduplicates and validates samples |
| `server.py`, `web/` | HTTP API and interface |
| `get_human_data.py` | Downloads the Project Gutenberg texts |
| `import_essays.py` | Adds your own writing from a gitignored file |
| `agent.py` | Optional tool-use loop that asks Claude for more AI samples (needs an API key) |
