"""Shared test fixtures: a small toy dataset and a model trained on it.

The toy data only checks that the pipeline runs end to end. Real results
come from training on the real dataset (see README).
"""

import random

import pandas as pd
import pytest

from phishdetect.train import main as train_main

LEGIT_DOMAINS = ["google.com", "github.com", "wikipedia.org", "nitrkl.ac.in", "statestreet.com",
                 "microsoft.com", "python.org", "amazon.in", "stackoverflow.com", "bbc.co.uk"]
PATHS = ["", "/", "/about", "/docs/index.html", "/search?q=java", "/careers", "/wiki/Java"]
BAIT = ["login", "verify", "account", "secure-update", "signin", "billing"]


def make_toy_dataset(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        rows.append({"URL": f"https://www.{rng.choice(LEGIT_DOMAINS)}{rng.choice(PATHS)}", "label": 1})
        brand = rng.choice(["paypal", "sbi", "amazon", "netflix", "hdfc"])
        style = rng.randint(0, 2)
        if style == 0:
            url = (f"http://{brand}-{rng.choice(BAIT)}.{rng.choice(['xyz', 'top', 'info'])}"
                   f"/{rng.choice(BAIT)}?id={rng.randint(1000, 99999)}")
        elif style == 1:
            url = f"http://{rng.randint(10, 250)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}/{brand}/{rng.choice(BAIT)}.php"
        else:
            url = f"http://{brand}.com.{rng.choice(BAIT)}.secure-{rng.randint(1, 99)}.net/{rng.choice(BAIT)}"
        rows.append({"URL": url, "label": 0})  # PhiUSIIL convention: 0 = phishing
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def toy_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "toy.csv"
    make_toy_dataset().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_model(toy_csv, tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    model_path = out / "model.joblib"
    summary = train_main(["--data", str(toy_csv), "--model-out", str(model_path),
                          "--reports-dir", str(out / "reports")])
    return model_path, summary
