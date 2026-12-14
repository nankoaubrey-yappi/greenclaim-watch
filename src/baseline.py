"""TF-IDF + Logistic Regression baseline.
Usage:
  python src/baseline.py            # evaluates on VALIDATION
  python src/baseline.py --final    # evaluates on TEST (run once, at the end)
"""
import argparse, numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import config
from utils import compute_all, save_json, save_errors

ap = argparse.ArgumentParser()
ap.add_argument("--final", action="store_true")
args = ap.parse_args()

np.random.seed(config.SEED)
ds = load_dataset(config.DATASET)
split = "test" if args.final else "validation"

pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True),
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=config.SEED),
)
pipe.fit(ds["train"]["text"], ds["train"]["label"])
pred = pipe.predict(ds[split]["text"])

m = compute_all(ds[split]["label"], pred)
print(split, m)
save_json(m, f"outputs/baseline_{split}.json")
save_errors(ds[split]["text"], ds[split]["label"], pred, f"outputs/baseline_errors_{split}.csv")
