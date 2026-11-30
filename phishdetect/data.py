"""Load a phishing URL dataset and normalise it to two columns: url, is_phishing (1/0).

Known formats are detected automatically:

* PhiUSIIL (UCI id 967): columns URL, label.  NOTE: label 1 = legitimate,
  0 = phishing, so it is flipped here.
* Kaggle "Malicious URLs dataset": columns url, type (benign / phishing /
  defacement / malware). Only benign and phishing rows are kept.
* Kaggle "Phishing Site URLs": columns URL, Label (good / bad).

Any other CSV works by passing url_col, label_col and phishing_value.
"""

from __future__ import annotations

import pandas as pd

KNOWN_FORMATS = [
    # (url column, label column, value meaning phishing, values to keep or None)
    ("URL", "label", 0, None),                       # PhiUSIIL
    ("url", "type", "phishing", {"benign", "phishing"}),  # Kaggle malicious_phish
    ("URL", "Label", "bad", None),                   # Kaggle phishing_site_urls
]


def _coerce(value, series: pd.Series):
    """Match the type of phishing_value to the column (CLI args arrive as strings)."""
    if pd.api.types.is_numeric_dtype(series):
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    return str(value)


def load_dataset(
    path: str,
    url_col: str | None = None,
    label_col: str | None = None,
    phishing_value=None,
    sample: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    keep = None

    if url_col and label_col:
        if phishing_value is None:
            raise ValueError("Pass phishing_value: the label value that means 'phishing'.")
    else:
        for u, l, p, k in KNOWN_FORMATS:
            if u in df.columns and l in df.columns:
                url_col, label_col, phishing_value, keep = u, l, p, k
                break
        else:
            raise ValueError(
                f"Unknown dataset format. Columns: {list(df.columns)[:15]}. "
                "Pass --url-col, --label-col and --phishing-value."
            )

    missing = {url_col, label_col} - set(df.columns)
    if missing:
        raise ValueError(f"Columns not found in CSV: {missing}")

    df = df[[url_col, label_col]].dropna()
    if keep is not None:
        df = df[df[label_col].isin(keep)]

    phishing_value = _coerce(phishing_value, df[label_col])
    out = pd.DataFrame({
        "url": df[url_col].astype(str).str.strip(),
        "is_phishing": (df[label_col] == phishing_value).astype(int),
    })

    # The same URL appearing in both train and test would inflate scores.
    out = out[out["url"] != ""].drop_duplicates(subset="url").reset_index(drop=True)

    if out["is_phishing"].nunique() < 2:
        raise ValueError(
            f"Only one class found after loading. Check that '{phishing_value}' "
            f"is the phishing value in column '{label_col}'."
        )

    if sample and sample < len(out):
        # Stratified sample so both classes keep their proportions
        frac = sample / len(out)
        parts = [g.sample(frac=frac, random_state=seed) for _, g in out.groupby("is_phishing")]
        out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out
