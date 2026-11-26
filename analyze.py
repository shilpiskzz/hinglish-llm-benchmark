"""Failure analysis: turns results/predictions.csv into a report + charts.

Failure taxonomy (each wrong prediction gets ONE category, first match wins):
  1. sarcasm           - literal words are positive, meaning is negative
  2. negation          - "nahi"/"nhi"/"not" flips or cancels sentiment
  3. contrast          - "but"/"lekin" clause decides the sentiment
  4. script_mixing     - Devanagari + Roman script in one sentence
  5. slang             - informal Hinglish slang (mast, faltu, jhakaas, bakwas...)
  6. spelling_variation- non-standard Romanization (bht, nhi, acha, yr, gr8)
  7. neutral_confusion - neutral sentence read as opinion, or vice versa
  8. polarity_flip     - plain positive <-> negative error with none of the above

Usage:  python analyze.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

OUT = "results"
LABELS = ["positive", "negative", "neutral"]
PHENOMENA = ["sarcasm", "negation", "contrast", "devanagari", "slang", "spelling_var", "intensifier"]
TAXONOMY_ORDER = [("sarcasm", "sarcasm"), ("negation", "negation"), ("contrast", "contrast"),
                  ("devanagari", "script_mixing"), ("slang", "slang"),
                  ("spelling_var", "spelling_variation")]


def failure_category(row, pred):
    tags = str(row["phenomena"]).split("|")
    for tag, cat in TAXONOMY_ORDER:
        if tag in tags:
            return cat
    if "neutral" in (row["label"], pred):
        return "neutral_confusion"
    return "polarity_flip"


def main():
    df = pd.read_csv(os.path.join(OUT, "predictions.csv"))
    models = [c[5:] for c in df.columns if c.startswith("pred_")]
    df["tags"] = df["phenomena"].fillna("none").str.split("|")

    # ---- 1. accuracy per phenomenon (+ per matrix language) -------------
    slice_rows = []
    slices = {"ALL": pd.Series(True, index=df.index)}
    slices.update({p: df["tags"].apply(lambda t, p=p: p in t) for p in PHENOMENA})
    slices["no_phenomenon"] = df["phenomena"] == "none"
    slices["hindi_matrix"] = df["matrix"] == "hi"
    slices["english_matrix"] = df["matrix"] == "en"
    for name, mask in slices.items():
        row = {"slice": name, "n": int(mask.sum())}
        for m in models:
            row[m] = round((df.loc[mask, "pred_" + m] == df.loc[mask, "label"]).mean(), 2)
        slice_rows.append(row)
    by_slice = pd.DataFrame(slice_rows)
    by_slice.to_csv(os.path.join(OUT, "accuracy_by_phenomenon.csv"), index=False)

    # ---- 2. failure taxonomy counts -------------------------------------
    errors = []
    for m in models:
        for _, r in df[df["pred_" + m] != df["label"]].iterrows():
            errors.append({"model": m, "id": r["id"], "text": r["text"], "gold": r["label"],
                           "pred": r["pred_" + m], "category": failure_category(r, r["pred_" + m])})
    err = pd.DataFrame(errors)
    err.to_csv(os.path.join(OUT, "errors.csv"), index=False)
    taxonomy = err.pivot_table(index="category", columns="model", values="id",
                               aggfunc="count", fill_value=0) if len(err) else pd.DataFrame()
    taxonomy.to_csv(os.path.join(OUT, "failure_taxonomy.csv"))

    # ---- 3. charts ------------------------------------------------------
    plot_df = by_slice.set_index("slice")[models]
    ax = plot_df.plot(kind="bar", figsize=(12, 5), width=0.8)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy by Hinglish phenomenon")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "accuracy_by_phenomenon.png"), dpi=120); plt.close()

    if len(taxonomy):
        ax = taxonomy.T.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="tab10")
        ax.set_ylabel("# errors"); ax.set_title("Failure taxonomy per model")
        plt.xticks(rotation=20, ha="right"); plt.tight_layout()
        plt.savefig(os.path.join(OUT, "failure_taxonomy.png"), dpi=120); plt.close()

    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
    axes = [axes] if len(models) == 1 else axes
    for ax, m in zip(axes, models):
        cm = confusion_matrix(df["label"], df["pred_" + m], labels=LABELS)
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_xticks(range(3), [l[:3] for l in LABELS]); ax.set_yticks(range(3), [l[:3] for l in LABELS])
        ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title(m, fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=120); plt.close()

    # ---- 4. markdown report ---------------------------------------------
    overall = [{"model": m,
                "accuracy": round((df["pred_" + m] == df["label"]).mean(), 3),
                "macro_f1": round(f1_score(df["label"], df["pred_" + m], average="macro"), 3)}
               for m in models]
    overall = pd.DataFrame(overall).sort_values("macro_f1", ascending=False)

    lines = ["# Hinglish Sentiment Benchmark: Results & Failure Analysis", "",
             f"Benchmark size: {len(df)} sentences "
             f"({', '.join(f'{k}={v}' for k, v in df['label'].value_counts().items())})", "",
             "## 1. Overall scores", "", overall.to_markdown(index=False), "",
             "## 2. Accuracy by phenomenon", "", by_slice.to_markdown(index=False), "",
             "![](accuracy_by_phenomenon.png)", "",
             "## 3. Failure taxonomy (number of errors per category)", "",
             taxonomy.to_markdown() if len(taxonomy) else "_no errors_", "",
             "![](failure_taxonomy.png)", "", "![](confusion_matrices.png)", "",
             "## 4. Hardest sentences (wrong for most models)", ""]
    wrong = sum((df["pred_" + m] != df["label"]).astype(int) for m in models)
    hard = df.assign(n_wrong=wrong).sort_values("n_wrong", ascending=False).head(10)
    lines.append(hard[["text", "label", "phenomena", "n_wrong"]].to_markdown(index=False))
    lines += ["", "## 5. Example errors per category (best model)", ""]
    best = overall.iloc[0]["model"]
    for cat, grp in err[err["model"] == best].groupby("category") if len(err) else []:
        lines.append(f"**{cat}**")
        for _, r in grp.head(3).iterrows():
            lines.append(f"- `{r['text']}` - gold: {r['gold']}, predicted: {r['pred']}")
        lines.append("")
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(overall.to_string(index=False))
    print("\n", by_slice.to_string(index=False))
    print("\nReport written to results/report.md")


if __name__ == "__main__":
    main()
