import json, os
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

def compute_all(y_true, y_pred):
    return {
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "precision": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def save_errors(texts, y_true, y_pred, path):
    """CSV of misclassified examples for the error-analysis taxonomy."""
    import pandas as pd
    df = pd.DataFrame({"text": texts, "true": y_true, "pred": y_pred})
    df = df[df.true != df.pred].copy()
    df["error_type"] = ""   # fill by hand: forward-looking target, financial 'sustainable', negation, ...
    df.to_csv(path, index=False)
