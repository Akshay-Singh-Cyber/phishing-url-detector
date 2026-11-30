# Dataset

Put the dataset CSV in this folder. It is not committed to Git (see `.gitignore`).

Recommended: **PhiUSIIL Phishing URL Dataset** (UCI ML Repository, id 967)

- Page: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- File: `PhiUSIIL_Phishing_URL_Dataset.csv` (about 54 MB, about 235k URLs)
- Labels: **1 = legitimate, 0 = phishing** (the loader flips this automatically)

Download the zip from the page, extract it, and place the CSV here:

```
data/PhiUSIIL_Phishing_URL_Dataset.csv
```

Other formats detected automatically: the Kaggle "Malicious URLs dataset"
(`url`, `type`) and the Kaggle "Phishing Site URLs" dataset (`URL`, `Label`).
For any other CSV, pass `--url-col`, `--label-col` and `--phishing-value` to the trainer.
