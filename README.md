# MLP vs. AI Aggregator for IMDb Movie Review Sentiment

FSE 560 term project (Topic T2, sentiment analysis) by **Abhinav Hemmady** (ASU ID 1228285257).

Two programs classify IMDb movie reviews as positive or negative:

| Program | File | What it is |
|---|---|---|
| AI model | `mlp_sentiment.py` | TF-IDF (10,000 unigrams + bigrams) → MLP (128 → 64 ReLU, dropout 0.5) → sigmoid, trained with Adam and early stopping |
| AI aggregator + UI | `aggregator_app.py` | Streamlit app that merges pretrained engines (VADER, TextBlob, AFINN, optional GPT-4o) into a **movie review rater**, plus an **AI Resume Creator** |

The paper (`Hemmady_1228285257_FSE560_Final_Report.pdf`) explains both systems and compares them on accuracy, precision, recall, F1, ROC-AUC, latency and throughput.

## Setup

```bash
pip install tensorflow scikit-learn pandas numpy joblib scipy \
            streamlit vaderSentiment textblob afinn openai
```

## Data

The IMDb Large Movie Review dataset (Maas et al., 2011), 50,000 labeled reviews. Use either file and put it in `data/`:

- Kaggle: [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) → `data/IMDB Dataset.csv`
- npm: `npm pack imdb-data && tar xzf imdb-data-1.0.0.tgz && mv package/reviews.json data/` → `data/reviews.json`

## Reproduce the results

```bash
# Program 1: tuning, final model, ablations, baselines (about 10 minutes on 2 CPU cores)
python mlp_sentiment.py --data data/reviews.json          # writes results/mlp_results.json
python mlp_sentiment.py --predict "Not bad at all, actually."

# Program 2: benchmark on the same 1,000 test reviews (+ full test set)
python aggregator_app.py --evaluate --full --data data/reviews.json   # writes results/aggregator_results.json

# Optional: add GPT-4o as a fourth engine (ASU CreateAI or OpenAI)
export CREATEAI_SERVICE_TOKEN=...        # or OPENAI_API_KEY=...
python aggregator_app.py --evaluate --llm --data data/reviews.json

# The web app
streamlit run aggregator_app.py
```

Both programs use the same de-duplicated, stratified 50/50 split (seed 42) and the same random sample of 1,000 test reviews, so their numbers are directly comparable.

## Results (shared 1,000-review test sample)

See `results/` for every number, and the paper for the analysis.
