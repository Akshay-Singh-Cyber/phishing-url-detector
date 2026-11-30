# Phishing URL Detector

A machine learning service that classifies a URL as **phishing** or **legitimate** from the URL text alone, served through a **FastAPI REST API**.

It extracts 28 lexical and host-based features (length, IP host, subdomains, suspicious words, entropy, and more). It trains and compares Logistic Regression and Random Forest, and returns a probability plus human-readable red flags for each URL.

**Stack:** Python, Pandas, NumPy, scikit-learn, FastAPI, Pydantic, pytest, Docker, Git

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 99.39% | 99.93% | 98.65% | 0.9928 | 0.9965 |
| **Random Forest** (saved) | **99.58%** | 99.88% | **99.14%** | **0.9951** | **0.9978** |

Test set: 47,074 URLs. Random Forest missed 172 phishing URLs (false negatives) and wrongly flagged 24 legitimate ones (false positives).

Dataset: PhiUSIIL Phishing URL Dataset (UCI, id 967), 80/20 stratified split, duplicate URLs removed before splitting.

![Confusion matrix](reports/confusion_matrix.png)
![Feature importance](reports/feature_importance.png)

## Quick start

```bash
# 1. Set up
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Get the data (see data/README.md), then train
python -m phishdetect.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv
#    faster first run on a laptop:
python -m phishdetect.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv --sample 50000

# 3. Try it from the command line
python -m phishdetect.predictor "http://paypal-login.verify-account.xyz/signin" "https://www.github.com"

# 4. Run the API
uvicorn app.main:app --reload
#    open http://127.0.0.1:8000/docs for the Swagger UI

# 5. Run the tests
pytest -q
```

## API

| Method | Endpoint | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | | Model name and its test metrics |
| POST | `/predict` | `{"url": "..."}` | One prediction |
| POST | `/predict/batch` | `{"urls": ["...", "..."]}` (max 100) | List of predictions |

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"url": "http://192.168.4.20/paypal/login.php"}'
```

```json
{
  "url": "http://192.168.4.20/paypal/login.php",
  "prediction": "phishing",
  "phishing_probability": 0.97,
  "red_flags": [
    "Uses a raw IP address instead of a domain name",
    "Contains words often used in phishing (login, verify, account...)",
    "Does not use HTTPS"
  ]
}
```

(Exact probability depends on your trained model.)

## Project structure

```
phishing-url-detector/
├── phishdetect/
│   ├── features.py     # 28 URL features + red-flag explanations
│   ├── data.py         # loads PhiUSIIL / Kaggle / custom CSVs, flips labels, removes duplicates
│   ├── train.py        # trains LR + RF, evaluates, saves best model and reports
│   └── predictor.py    # loads the model, predicts single or batch URLs, CLI
├── app/main.py         # FastAPI service
├── tests/              # pytest: features, data loading, training, predictor, API
├── data/               # put the dataset CSV here (git-ignored)
├── models/             # trained model.joblib (git-ignored)
├── reports/            # metrics.json, confusion_matrix.png, feature_importance.png
├── Dockerfile
└── requirements.txt
```

## Design decisions

- **URL-only features.** The model never downloads the page or runs WHOIS lookups, so the API answers in milliseconds and never visits a malicious site. Training and the API use the same `extract_features()` function, so the features always match.
- **Duplicates removed before the split.** The same URL in train and test would inflate scores.
- **Stratified split and class weights.** These keep both classes represented and stop the model from favouring the majority class.
- **Recall matters most.** A missed phishing URL (false negative) costs more than a false alarm, so I report recall and check the confusion matrix, not just accuracy.
- **Two models compared.** Logistic Regression is a scaled, interpretable baseline. Random Forest captures non-linear feature interactions. The best one by F1 is saved.
- **Explainable output.** Every prediction includes rule-based red flags, so a user or SOC analyst can see *why* a URL looks risky.

### Check for shortcut learning

If scores come out near 99.9%, look at `reports/feature_importance.png` before celebrating. Some datasets have formatting differences between classes; for example, legitimate URLs may all be bare homepages starting with `https://www.`. A model can learn that format instead of real phishing signals. To check:

1. Retrain without the top feature, or test on URLs you collect yourself (recent phishing feeds vs. sites you use daily).
2. Report the honest number and explain the check. Interviewers value this more than a perfect score.

## Future work

- Character n-gram TF-IDF on the raw URL, and gradient boosting (XGBoost/LightGBM)
- LLM-generated plain-English explanation endpoint (`/explain`)
- Threshold tuning on the precision-recall curve for a target recall
- Deploy the Docker image on AWS or Azure; add request logging and rate limiting

## Docker

```bash
python -m phishdetect.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv   # creates models/model.joblib
docker build -t phishing-detector .
docker run -p 8000:8000 phishing-detector
```

## Dataset credit

Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)*. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545
