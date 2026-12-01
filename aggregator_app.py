"""
FSE 560 Term Project - Program 2: AI aggregator with a user interface
Topic T2: Movie review rating + AI Resume Creator
Author: Abhinav Hemmady (ASU ID 1228285257)

What this program does
----------------------
The aggregator does not train a network of its own. It combines existing,
pretrained AI sentiment services ("engines") behind one interface and merges
their opinions into a single answer:

  * VADER    - rule-based model with a human-rated lexicon (Hutto & Gilbert, 2014)
  * TextBlob - pattern-based model with an adjective lexicon (Loria, 2018)
  * AFINN    - word-list model with valence scores -5..+5 (Nielsen, 2011)
  * GPT-4o   - large language model through ASU CreateAI's OpenAI-compatible API
               (optional; used only when an API token is set)

Each engine returns a polarity score in [-1, 1]. The aggregator turns these
into one decision with one of three strategies:
  vote        - majority vote of the engines' labels
  mean        - average of the engines' scores
  calibrated  - logistic-regression weights learned on 500 labeled
                training reviews (a small "stacking" layer)

User interface (Streamlit), two tools:
  1. Movie review rater - paste a review, get positive/negative, a 1-10 rating,
     a confidence, each engine's vote and the sentences that drove the score.
  2. AI Resume Creator - enter your background, get a formatted resume draft
     from GPT-4o (a plain template is used when no API token is set).

Run
---
  pip install streamlit vaderSentiment textblob afinn openai scikit-learn pandas numpy
  streamlit run aggregator_app.py                         # the web app
  python aggregator_app.py --evaluate --data data/reviews.json        # benchmark
  python aggregator_app.py --evaluate --data data/reviews.json --llm  # + GPT-4o

LLM access (optional): set CREATEAI_SERVICE_TOKEN (ASU CreateAI, as in the
course's project 6) or OPENAI_API_KEY. LLM_MODEL and LLM_BASE_URL override
the defaults.
"""

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd

SEED = 42
RESULTS_DIR = "results"
WEIGHTS_PATH = os.path.join(RESULTS_DIR, "aggregator_weights.json")
SHARED_SAMPLE_SIZE = 1000
CALIBRATION_SIZE = 500


# ---------------------------------------------------------------------------
# Data (identical split logic to mlp_sentiment.py, so both programs are
# scored on exactly the same 1,000 test reviews)
# ---------------------------------------------------------------------------
def load_imdb(path):
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        df = pd.DataFrame({"text": [r["t"] for r in raw], "label": [int(r["s"]) for r in raw]})
    else:
        raw = pd.read_csv(path)
        df = pd.DataFrame({"text": raw["review"].astype(str),
                           "label": (raw["sentiment"].str.lower() == "positive").astype(int)})
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def split_imdb(df):
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(df, test_size=0.5, stratify=df["label"], random_state=SEED)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def strip_html(text):
    # Engines like VADER use capitals, "!!!" and emoticons as signals,
    # so only HTML is removed here (unlike the MLP's heavier cleaning).
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


# ---------------------------------------------------------------------------
# Engines: each returns a polarity score in [-1, 1] (> 0 means positive)
# ---------------------------------------------------------------------------
_vader = _afinn = None


def score_vader(text):
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return float(_vader.polarity_scores(text)["compound"])


def score_textblob(text):
    from textblob import TextBlob
    return float(TextBlob(text).sentiment.polarity)


def score_afinn(text):
    global _afinn
    if _afinn is None:
        from afinn import Afinn
        _afinn = Afinn(emoticons=True)
    # AFINN sums word valences, which grows with review length; tanh squashes
    # the sum into [-1, 1] without changing its sign.
    return float(math.tanh(_afinn.score(text) / 10.0))


LEXICON_ENGINES = {"VADER": score_vader, "TextBlob": score_textblob, "AFINN": score_afinn}


# ---- Large language model engine (OpenAI-compatible API) ----
def llm_settings():
    if os.getenv("CREATEAI_SERVICE_TOKEN"):
        return {"api_key": os.environ["CREATEAI_SERVICE_TOKEN"],
                "base_url": os.getenv("LLM_BASE_URL", "https://api-main.aiml.asu.edu/v1"),
                "model": os.getenv("LLM_MODEL", "openai/gpt4o")}
    if os.getenv("OPENAI_API_KEY"):
        return {"api_key": os.environ["OPENAI_API_KEY"],
                "base_url": os.getenv("LLM_BASE_URL") or None,
                "model": os.getenv("LLM_MODEL", "gpt-4o-mini")}
    return None


_llm_client = None


def llm_chat(system, user, max_tokens=300, temperature=0.0):
    global _llm_client
    cfg = llm_settings()
    if cfg is None:
        raise RuntimeError("No LLM token set (CREATEAI_SERVICE_TOKEN or OPENAI_API_KEY).")
    if _llm_client is None:
        from openai import OpenAI
        _llm_client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
    resp = _llm_client.chat.completions.create(
        model=cfg["model"], temperature=temperature, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return resp.choices[0].message.content


RATER_SYSTEM = ("You are a film critic who rates the sentiment of IMDb user reviews. "
                "Reply with JSON only.")
RATER_PROMPT = """Read the movie review and decide whether the reviewer liked the movie.
Return exactly this JSON object and nothing else:
{{"label": "positive" or "negative", "rating": integer 1-10, "confidence": number 0-1, "reason": "one short sentence"}}

Examples:
Review: "A beautiful, moving story with superb acting. I cried twice."
{{"label": "positive", "rating": 9, "confidence": 0.95, "reason": "Praises story and acting."}}
Review: "Not even the cast could save this dull, endless mess."
{{"label": "negative", "rating": 2, "confidence": 0.93, "reason": "Calls the film dull and a mess."}}

Review: \"\"\"{review}\"\"\""""


def parse_llm_json(reply):
    """Pull the JSON object out of the model's reply (it sometimes adds prose
    or code fences) and turn it into a score in [-1, 1]."""
    m = re.search(r"\{.*\}", reply, flags=re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {reply[:80]!r}")
    obj = json.loads(m.group(0))
    rating = float(obj.get("rating", 5.5))
    label = str(obj.get("label", "")).lower()
    score = max(-1.0, min(1.0, (rating - 5.5) / 4.5))
    if label.startswith("pos") and score <= 0:
        score = 0.05
    if label.startswith("neg") and score > 0:
        score = -0.05
    return score, obj


def score_llm(text, return_details=False):
    reply = llm_chat(RATER_SYSTEM, RATER_PROMPT.format(review=text[:6000]))
    score, obj = parse_llm_json(reply)
    return (score, obj) if return_details else score


def active_engines(use_llm=None):
    engines = dict(LEXICON_ENGINES)
    if use_llm is None:
        use_llm = llm_settings() is not None
    if use_llm:
        engines["GPT-4o"] = score_llm
    return engines


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def to_prob(score):
    return (np.asarray(score, dtype=float) + 1.0) / 2.0


def aggregate(scores, strategy="calibrated", weights=None):
    """scores: dict engine -> score in [-1, 1] (or arrays). Returns P(positive)."""
    names = list(scores)
    S = np.column_stack([np.atleast_1d(scores[n]) for n in names])
    if strategy == "vote":
        return (S > 0).mean(axis=1)
    if strategy == "mean":
        return to_prob(S.mean(axis=1))
    if strategy == "calibrated":
        if not weights or any(n not in weights["coef"] for n in names):
            return to_prob(S.mean(axis=1))  # no weights learned for this engine set yet
        w = np.array([weights["coef"][n] for n in names])
        z = S @ w + weights["intercept"]
        return 1.0 / (1.0 + np.exp(-z))
    raise ValueError(strategy)


def fit_calibration(score_table, labels):
    """Logistic regression on the engines' raw scores = learned trust weights."""
    from sklearn.linear_model import LogisticRegression
    names = list(score_table)
    X = np.column_stack([score_table[n] for n in names])
    lr = LogisticRegression(C=10.0, max_iter=1000).fit(X, labels)
    return {"coef": dict(zip(names, map(float, lr.coef_[0]))), "intercept": float(lr.intercept_[0])}


def load_weights():
    try:
        with open(WEIGHTS_PATH) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def rate_review(text, strategy="calibrated", use_llm=None):
    """Everything the UI shows for one review."""
    text = strip_html(text)
    engines = active_engines(use_llm)
    scores, timings, llm_details, errors = {}, {}, None, {}
    for name, fn in engines.items():
        t0 = time.perf_counter()
        try:
            if name == "GPT-4o":
                scores[name], llm_details = score_llm(text, return_details=True)
            else:
                scores[name] = fn(text)
        except Exception as e:  # one failing service must not break the answer
            errors[name] = str(e)
        timings[name] = (time.perf_counter() - t0) * 1000
    p = float(aggregate(scores, strategy, load_weights())[0]) if scores else 0.5
    return {
        "label": "positive" if p >= 0.5 else "negative",
        "p_positive": p,
        "confidence": abs(p - 0.5) * 2,
        "rating": int(round(1 + 9 * p)),
        "scores": scores, "latency_ms": timings, "errors": errors,
        "llm": llm_details, "evidence": key_sentences(text),
    }


def key_sentences(text, k=1):
    """The most positive and most negative sentences (by VADER), shown as evidence."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]
    if not sents:
        return {"positive": [], "negative": []}
    sc = sorted(((score_vader(s), s) for s in sents), key=lambda x: x[0])
    return {"positive": [s for v, s in sc[::-1][:k] if v > 0.05],
            "negative": [s for v, s in sc[:k] if v < -0.05]}


# ---------------------------------------------------------------------------
# AI Resume Creator
# ---------------------------------------------------------------------------
RESUME_SYSTEM = ("You are an expert resume writer and recruiter. Write concise, truthful, "
                 "ATS-friendly resumes in Markdown. Never invent employers, degrees or numbers.")


def create_resume(info):
    prompt = f"""Write a one-page resume in Markdown for the person below, targeted at the role "{info['role']}".
Use sections: Summary, Skills, Experience, Projects, Education. Start bullets with strong verbs.
Keep every fact from the input and add nothing that is not supported by it.

Name: {info['name']}
Contact: {info['contact']}
Skills: {info['skills']}
Experience: {info['experience']}
Projects: {info['projects']}
Education: {info['education']}"""
    if llm_settings():
        return llm_chat(RESUME_SYSTEM, prompt, max_tokens=1200, temperature=0.4), "GPT-4o"
    return template_resume(info), "template (no LLM token set)"


def template_resume(info):
    def bullets(s):
        items = [x.strip(" -•\t") for x in re.split(r"[\n;]+", s or "") if x.strip(" -•\t")]
        return "\n".join(f"- {x[0].upper() + x[1:]}" for x in items) or "-"
    return (f"# {info['name']}\n{info['contact']}\n\n## Summary\n"
            f"Candidate for {info['role']} with skills in {info['skills'].strip() or '-'}.\n\n"
            f"## Skills\n{bullets(info['skills'].replace(',', ';'))}\n\n"
            f"## Experience\n{bullets(info['experience'])}\n\n"
            f"## Projects\n{bullets(info['projects'])}\n\n"
            f"## Education\n{bullets(info['education'])}\n")


# ---------------------------------------------------------------------------
# Benchmark (python aggregator_app.py --evaluate)
# ---------------------------------------------------------------------------
def metrics(y, p):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    yhat = (np.asarray(p) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, yhat)),
            "precision": float(precision_score(y, yhat, zero_division=0)),
            "recall": float(recall_score(y, yhat, zero_division=0)),
            "f1": float(f1_score(y, yhat, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def score_all(engines, texts, label=""):
    out, secs = {}, {}
    for name, fn in engines.items():
        t0 = time.perf_counter()
        vals = []
        for i, t in enumerate(texts):
            try:
                vals.append(fn(t))
            except Exception as e:  # LLM: count a failed call as "no opinion"
                print(f"  {name} failed on review {i}: {e}")
                vals.append(0.0)
        secs[name] = time.perf_counter() - t0
        out[name] = np.array(vals)
        print(f"  {label} {name}: {len(texts)} reviews in {secs[name]:.1f}s")
    return out, secs


def evaluate(args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_imdb(args.data)
    train_df, test_df = split_imdb(df)
    sample = test_df.sample(n=SHARED_SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    calib = train_df.sample(n=CALIBRATION_SIZE, random_state=SEED).reset_index(drop=True)
    engines = active_engines(use_llm=args.llm)
    print("Engines:", list(engines))
    res = {"engines": list(engines), "calibration_reviews": CALIBRATION_SIZE}

    # 1. Learn the calibrated weights on 500 training reviews (never on test data).
    cal_scores, _ = score_all(engines, [strip_html(t) for t in calib.text], "calibration")
    weights = fit_calibration(cal_scores, calib.label.values)
    res["weights"] = weights
    with open(WEIGHTS_PATH, "w") as f:
        json.dump(weights, f, indent=2)

    # 2. Score the shared 1,000-review test sample.
    texts = [strip_html(t) for t in sample.text]
    y = sample.label.values
    S, secs = score_all(engines, texts, "test sample")
    rows = {}
    for name in engines:
        rows[name] = metrics(y, to_prob(S[name]))
        rows[name]["seconds_total"] = secs[name]
    for strat in ("vote", "mean", "calibrated"):
        rows[f"Aggregator ({strat})"] = metrics(y, aggregate(S, strat, weights))
    # Leave-one-engine-out ablation of the calibrated aggregator.
    if len(engines) > 1:
        for drop in engines:
            sub = {k: v for k, v in S.items() if k != drop}
            sub_cal = {k: v for k, v in cal_scores.items() if k != drop}
            rows[f"Calibrated without {drop}"] = metrics(y, aggregate(sub, "calibrated",
                                                                      fit_calibration(sub_cal, calib.label.values)))
    res["test_shared_sample"] = rows

    # 3. Execution time of the whole aggregator (all engines + merge), per review.
    singles = []
    for t in texts[:200]:
        t0 = time.perf_counter()
        sc = {n: fn(t) for n, fn in engines.items()}
        aggregate(sc, "calibrated", weights)
        singles.append(time.perf_counter() - t0)
    total_secs = sum(secs.values())
    res["timing"] = {"latency_ms_median": float(np.median(singles) * 1000),
                     "latency_ms_p95": float(np.percentile(singles, 95) * 1000),
                     "batch_seconds": total_secs,
                     "throughput_reviews_per_s": len(texts) / total_secs,
                     "per_engine_ms_per_review": {n: secs[n] / len(texts) * 1000 for n in engines},
                     "n_reviews_timed": len(texts)}

    # 4. Lexicon engines are cheap enough to also score the full test set.
    if args.full and not args.llm:
        full_texts = [strip_html(t) for t in test_df.text]
        F, _ = score_all(engines, full_texts, "full test")
        res["test_full"] = {**{n: metrics(test_df.label.values, to_prob(F[n])) for n in engines},
                            "Aggregator (calibrated)": metrics(test_df.label.values,
                                                               aggregate(F, "calibrated", weights))}

    pd.DataFrame({"text": sample.text, "label": y, **{f"s_{n}": S[n] for n in engines},
                  "p_aggregator": aggregate(S, "calibrated", weights)}).to_csv(
        os.path.join(RESULTS_DIR, "aggregator_shared_sample_predictions.csv"), index=False)
    out = os.path.join(RESULTS_DIR, "aggregator_results_llm.json" if args.llm else "aggregator_results.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    for k, v in rows.items():
        print(f"{k:34s} acc={v['accuracy']:.3f} f1={v['f1']:.3f} auc={v['roc_auc']:.3f}")
    print("Timing:", res["timing"])
    print("Saved", out)


# ---------------------------------------------------------------------------
# Streamlit user interface (streamlit run aggregator_app.py)
# ---------------------------------------------------------------------------
SAMPLE_REVIEWS = {
    "Enthusiastic": "One of the best films I have seen in years. The acting is superb, the score is "
                    "beautiful and the ending left the whole theater in tears. Go see it!",
    "Sarcastic": "Oh great, another two hours of my life I will never get back. Truly a masterpiece "
                 "of how not to make a movie.",
    "Mixed": "The first half drags and some dialogue is clumsy, but the final act is so gripping "
             "that I left the cinema smiling. Not bad at all.",
}


def ui():
    import streamlit as st

    st.set_page_config(page_title="Review Rater & Resume Creator", page_icon="🎬", layout="centered")

    @st.cache_resource
    def warm_up():
        # Load each engine's lexicon once, so the first rating is not slowed by imports.
        for fn in LEXICON_ENGINES.values():
            fn("A good warm-up sentence.")
        return True
    warm_up()
    st.title("AI Aggregator")
    st.caption("FSE 560 term project · Abhinav Hemmady · Topic T2")

    cfg = llm_settings()
    with st.sidebar:
        st.subheader("Engines")
        for n in LEXICON_ENGINES:
            st.write(f"✅ {n}")
        st.write(f"{'✅' if cfg else '⬜'} GPT-4o " + ("" if cfg else "(set CREATEAI_SERVICE_TOKEN to enable)"))
        strategy = st.radio("Aggregation strategy", ["calibrated", "mean", "vote"],
                            help="calibrated = weights learned on 500 labeled reviews")
        if load_weights() is None:
            st.info("Run `python aggregator_app.py --evaluate` once to learn calibrated weights; "
                    "until then 'calibrated' falls back to the mean.")

    tab_rate, tab_resume = st.tabs(["🎬 Movie review rater", "📄 AI Resume Creator"])

    with tab_rate:
        choice = st.selectbox("Try an example", ["(write your own)"] + list(SAMPLE_REVIEWS))
        default = SAMPLE_REVIEWS.get(choice, "")
        review = st.text_area("Movie review", value=default, height=180,
                              placeholder="Paste an IMDb-style review here…")
        if st.button("Rate review", type="primary") and review.strip():
            t0 = time.perf_counter()
            r = rate_review(review, strategy)
            total_ms = (time.perf_counter() - t0) * 1000
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", r["label"].capitalize())
            c2.metric("Rating", f"{r['rating']} / 10")
            c3.metric("Confidence", f"{r['confidence']:.0%}")
            st.caption(f"Answered in {total_ms:.0f} ms using {len(r['scores'])} engines ({strategy}).")

            st.subheader("What each engine thinks")
            table = pd.DataFrame({
                "Engine": list(r["scores"]),
                "Score (-1 to 1)": [round(v, 3) for v in r["scores"].values()],
                "Vote": ["positive" if v > 0 else "negative" for v in r["scores"].values()],
                "Time (ms)": [round(r["latency_ms"][n], 1) for n in r["scores"]],
            })
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.bar_chart(table.set_index("Engine")["Score (-1 to 1)"])
            for n, e in r["errors"].items():
                st.warning(f"{n} was skipped: {e}")
            if r["llm"]:
                st.info(f"GPT-4o: {r['llm'].get('reason', '')}")
            ev = r["evidence"]
            if ev["positive"] or ev["negative"]:
                st.subheader("Sentences that drove the score")
                for s in ev["positive"]:
                    st.success(s)
                for s in ev["negative"]:
                    st.error(s)

    with tab_resume:
        st.write("Describe your background and get a formatted resume draft.")
        with st.form("resume"):
            name = st.text_input("Full name")
            contact = st.text_input("Email · phone · LinkedIn / GitHub")
            role = st.text_input("Target role", "Machine Learning Engineer Intern")
            skills = st.text_area("Skills (comma separated)", "Python, TensorFlow, scikit-learn, SQL")
            experience = st.text_area("Experience (one item per line)")
            projects = st.text_area("Projects (one item per line)",
                                    "Built an MLP sentiment classifier on 50,000 IMDb reviews")
            education = st.text_area("Education", "M.S., Arizona State University")
            go = st.form_submit_button("Create resume", type="primary")
        if go:
            if not name.strip():
                st.warning("Please enter your name.")
            else:
                with st.spinner("Writing your resume…"):
                    md, source = create_resume(dict(name=name, contact=contact, role=role, skills=skills,
                                                    experience=experience, projects=projects,
                                                    education=education))
                st.caption(f"Generated by: {source}")
                st.markdown(md)
                st.download_button("Download resume (.md)", md, file_name="resume.md")


def _running_in_streamlit():
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        ui()
    else:
        ap = argparse.ArgumentParser(description="AI aggregator: benchmark or launch the UI")
        ap.add_argument("--evaluate", action="store_true", help="benchmark on the IMDb test sample")
        ap.add_argument("--data", default="data/reviews.json")
        ap.add_argument("--llm", action="store_true", help="include GPT-4o (needs an API token)")
        ap.add_argument("--full", action="store_true", help="also score the full test set")
        ap.add_argument("--rate", help="rate one review from the command line")
        a = ap.parse_args()
        if a.evaluate:
            evaluate(a)
        elif a.rate:
            print(json.dumps(rate_review(a.rate), indent=2, default=float))
        else:
            print("Launch the UI with:  streamlit run aggregator_app.py")
