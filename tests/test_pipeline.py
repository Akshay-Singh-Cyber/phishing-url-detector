import json

import pandas as pd
import pytest

from phishdetect.data import load_dataset
from phishdetect.predictor import PhishingDetector


def test_phiusiil_labels_are_flipped(toy_csv):
    df = load_dataset(str(toy_csv))
    raw = pd.read_csv(toy_csv)
    # PhiUSIIL: 0 = phishing  ->  our is_phishing must be 1 for those rows
    phishing_urls = set(raw.loc[raw["label"] == 0, "URL"])
    assert df.loc[df["url"].isin(phishing_urls), "is_phishing"].eq(1).all()
    assert df["url"].is_unique


def test_custom_columns(tmp_path):
    path = tmp_path / "custom.csv"
    pd.DataFrame({"link": ["http://a.com", "http://b.xyz/login"], "y": ["ok", "phish"]}).to_csv(path, index=False)
    df = load_dataset(str(path), url_col="link", label_col="y", phishing_value="phish")
    assert df["is_phishing"].tolist() == [0, 1]


def test_unknown_format_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(str(path))


def test_training_writes_model_and_reports(trained_model):
    model_path, summary = trained_model
    assert model_path.exists()
    reports = model_path.parent / "reports"
    assert (reports / "metrics.json").exists()
    assert (reports / "confusion_matrix.png").exists()
    assert (reports / "feature_importance.png").exists()
    saved = json.loads((reports / "metrics.json").read_text())
    assert saved["best_model"] in {"logistic_regression", "random_forest"}
    assert 0.0 <= summary["models"][saved["best_model"]]["f1"] <= 1.0


def test_predictor(trained_model):
    model_path, _ = trained_model
    detector = PhishingDetector(model_path)
    phish = detector.predict("http://192.168.4.20/paypal/login.php")
    legit = detector.predict("https://www.github.com/about")
    assert phish["prediction"] == "phishing"
    assert legit["prediction"] == "legitimate"
    assert 0.0 <= phish["phishing_probability"] <= 1.0
    assert isinstance(phish["red_flags"], list)


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PhishingDetector(tmp_path / "nope.joblib")
