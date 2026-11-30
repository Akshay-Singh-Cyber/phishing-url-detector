"""Load the saved model and score URLs. Used by the API and the command line.

Command line:
    python -m phishdetect.predictor "http://paypal-login.verify-account.xyz/signin"
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np

from .features import FEATURE_NAMES, extract_features, red_flags

DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))


class PhishingDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"No model at {model_path}. Train one first: "
                "python -m phishdetect.train --data <your.csv>"
            )
        bundle = joblib.load(model_path)
        if bundle["feature_names"] != FEATURE_NAMES:
            raise ValueError("Model was trained with different features. Retrain it.")
        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.threshold = bundle.get("threshold", 0.5)
        self.metrics = bundle.get("metrics", {})

    def predict(self, url: str) -> dict:
        return self.predict_many([url])[0]

    def predict_many(self, urls: list[str]) -> list[dict]:
        feats = [extract_features(u) for u in urls]
        X = np.array([[f[n] for n in FEATURE_NAMES] for f in feats], dtype=float)
        probas = self.model.predict_proba(X)[:, 1]
        results = []
        for url, f, p in zip(urls, feats, probas):
            is_phish = bool(p >= self.threshold)
            results.append({
                "url": url,
                "prediction": "phishing" if is_phish else "legitimate",
                "phishing_probability": round(float(p), 4),
                "red_flags": red_flags(url, f),
            })
        return results


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m phishdetect.predictor "<url>" ["<url>" ...]')
        sys.exit(1)
    detector = PhishingDetector()
    for r in detector.predict_many(sys.argv[1:]):
        print(f"\n{r['url']}\n  -> {r['prediction'].upper()} "
              f"(phishing probability {r['phishing_probability']:.2%})")
        for flag in r["red_flags"]:
            print(f"     - {flag}")


if __name__ == "__main__":
    main()
