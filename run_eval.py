"""Run every model on the Hinglish benchmark and save predictions + scores.

Usage:
    python run_eval.py                       # all models
    python run_eval.py --models lexicon xlmr # only some
"""
import argparse
import os
import sys
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from models import get_models  # noqa: E402

DATA = "data/hinglish_benchmark.csv"
OUT = "results"


def main():
    all_models = get_models()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(all_models), choices=list(all_models))
    args = ap.parse_args()

    df = pd.read_csv(DATA)
    os.makedirs(OUT, exist_ok=True)
    pred_path = os.path.join(OUT, "predictions.csv")
    # keep earlier predictions so models can be run one at a time
    preds = pd.read_csv(pred_path) if os.path.exists(pred_path) else df.copy()

    for key in args.models:
        model = all_models[key]
        print(f"\n=== {model.name} ===")
        t0 = time.time()
        try:
            preds["pred_" + model.name] = model.predict(df["text"].tolist(), df["label"].tolist())
        except Exception as e:  # one broken model should not stop the rest
            print(f"  FAILED: {e}")
            continue
        acc = accuracy_score(df["label"], preds["pred_" + model.name])
        f1 = f1_score(df["label"], preds["pred_" + model.name], average="macro")
        print(f"  accuracy={acc:.3f}  macro-F1={f1:.3f}  ({time.time() - t0:.0f}s)")
        preds.to_csv(pred_path, index=False)

    # summary table for all models that have predictions
    rows = []
    for col in [c for c in preds.columns if c.startswith("pred_")]:
        rows.append({
            "model": col[5:],
            "accuracy": round(accuracy_score(df["label"], preds[col]), 3),
            "macro_f1": round(f1_score(df["label"], preds[col], average="macro"), 3),
        })
    scores = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    scores.to_csv(os.path.join(OUT, "scores.csv"), index=False)
    print("\n" + scores.to_string(index=False))
    print(f"\nSaved {pred_path}. Now run: python analyze.py")


if __name__ == "__main__":
    main()
