"""Error counts and train/test overlap for the frozen system."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.evaluate import binary_scores


def diagnostics(train, test, bundle, probs, predicted, folder):
    root = Path(folder)
    alarm = probs >= bundle["threshold"]
    pd.crosstab(test.label, alarm, rownames=["actual"], colnames=["alarm"]).to_csv(root / "confusion.csv")
    normal = test.label == 0
    for column in ("sttl", "service"):
        frame = test.loc[normal, [column]].assign(alert=alarm[normal])
        counts = frame.groupby(column).alert.agg(["size", "sum", "mean"])
        counts.columns = ["normal", "false_alarms", "rate"]
        counts["normal_train_share"] = train.loc[train.label == 0, column].value_counts(normalize=True)
        counts["normal_test_share"] = counts.normal / normal.sum()
        counts.fillna(0).sort_values("false_alarms", ascending=False).to_csv(root / f"errors_{column}.csv")
    all_inputs = bundle["features"]
    def fingerprints(df):
        return pd.util.hash_pandas_object(df[all_inputs], index=False)
    seen = fingerprints(test).isin(fingerprints(train))
    rows = []
    for name, subset in (("all", np.ones(len(test), bool)), ("seen", seen), ("unseen", ~seen)):
        y = test.loc[subset, "label"]
        row = dict(profile=name, n=len(y), attacks=int(y.sum()), normal=int((y == 0).sum()))
        if y.nunique() == 2:
            row.update(binary_scores(y, probs[subset], bundle["threshold"]))
        row["macro_f1_10"] = f1_score(test.loc[subset, "attack_cat"], predicted[subset],
                                       labels=sorted(train.attack_cat.unique()), average="macro", zero_division=0)
        rows.append(row)
    pd.DataFrame(rows).to_csv(root / "profile_overlap.csv", index=False)
    pd.crosstab(test.attack_cat, predicted, rownames=["actual"], colnames=["predicted"]).to_csv(root / "system_confusion.csv")

