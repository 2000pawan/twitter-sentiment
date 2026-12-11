<<<<<<< HEAD
# Twitter Sentiment Analysis (Positive / Negative / Neutral)

End-to-end sentiment classifier for tweets: data → preprocessing → TF-IDF → model → evaluation → REST API.

## Quick start

```bash
pip install -r requirements.txt
python src/train.py          # trains, evaluates, saves models/sentiment_model.joblib
python src/app.py            # FastAPI + demo page on http://localhost:8000 (docs at /docs)
pytest -q tests              # API/preprocessing tests
```

Docker: `docker build -t tweet-sentiment . && docker run -p 8000:8000 tweet-sentiment`

## 1. Data collection
Dataset: **Twitter US Airline Sentiment** (Crowdflower/Kaggle), 14,640 real tweets labeled
positive / negative / neutral, stored in `data/Tweets.csv`
(negative 9,178 · neutral 3,099 · positive 2,363). No Twitter API keys needed, since X's API is now paid.
Source copy: https://github.com/likarajo/usairline_sentiment

## 2. Preprocessing (`src/preprocess.py`)
Lowercase → remove URLs, @mentions, HTML entities, `#` → expand `n't` → remove punctuation/digits/special
characters → tokenize → remove stop words and 1-character tokens.
Design choice: **negations (not, no, never…) are kept**, because "not good" ≠ "good".

## 3. Feature extraction
`TfidfVectorizer` with unigrams + bigrams, `min_df=2`, sublinear TF scaling.

## 4. Models
Three models compared, each tuned with 5-fold stratified CV (macro-F1) on the training set only:
Complement Naive Bayes, Linear SVM, Logistic Regression (class-weight balanced to handle the skew toward negative).
**Linear SVM won** and is the deployed model.

## 5. Evaluation (20% stratified held-out test set, 2,919 tweets)

| Model | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Complement NB | 0.696 | 0.779 | 0.704 |
| **Linear SVM** | **0.731** | **0.792** | **0.726** |
| Logistic Regression | 0.724 | 0.769 | 0.716 |

Selected model, per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.847 | 0.896 | 0.871 | 1834 |
| neutral | 0.644 | 0.549 | 0.593 | 614 |
| positive | 0.726 | 0.703 | 0.714 | 471 |

Neutral is the hardest class (short, informational tweets overlap with mild opinions). Full output in
`models/metrics.json`, `models/classification_report.txt`, `models/confusion_matrix.png`.

## 6. Deployment (`src/app.py`, FastAPI + uvicorn, async)

| Endpoint | Description |
|---|---|
| `GET /` | Small demo web page |
| `GET /docs` | Interactive Swagger UI (auto-generated) |
| `GET /health` | Liveness check |
| `POST /predict` | `{"text": "..."}` or `{"texts": ["...", "..."]}` (max 100 per call, 1000 chars each) |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"text": "My flight was delayed 3 hours, awful service"}'
# {"sentiment":"negative","confidence":0.8737,"scores":{...},"text":"..."}
```
Handlers are `async`; the CPU-bound model call runs via `await asyncio.to_thread(...)` so the event loop is never blocked.
Invalid input returns HTTP 422 with details. `confidence` is a softmax over SVM margins, so it works
as a relative score, not a calibrated probability.

## Limitations / next steps
- Trained on airline tweets, so accuracy will drop on other domains. Retrain on `data/` of your own for other topics.
- Ideas: lemmatization, emoji handling, fine-tuning a transformer (e.g. DistilBERT/RoBERTa) for better neutral-class F1.
=======
# twitter-sentiment
twitter-sentiment
>>>>>>> 0ae846246a403b81bb68d53e6240e7b35173c95f
