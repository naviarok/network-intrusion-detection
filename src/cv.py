"""Five-fold comparison and refitting. No evaluation-file reads in this module."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from src.data import feature_columns, remove_duplicates, download_data
from src.model import build_model
from src.evaluate import binary_scores
from src.train import choose_threshold


def development(cfg):
    path = Path(cfg["data"]["raw_dir"]) / cfg["data"]["train_file"]
    if not path.exists():
        download_data(cfg)
    df = pd.read_csv(path)
    nums, cats = feature_columns(df)
    if df[nums + cats + ["attack_cat", "label"]].isna().any().any():
        raise ValueError("Expected the complete UNSW-NB15 training file. Check missing values.")
    if not df.label.eq(df.attack_cat.ne("Normal").astype(int)).all():
        raise ValueError("Inconsistent binary and family labels")
    return remove_duplicates(df, nums + cats).reset_index(drop=True)


def assign_folds(df, cfg):
    num, cat = feature_columns(df)
    # Use the intersection of the candidate inputs, including the no-TTL variant.
    excluded = {f for stage in ("binary", "multiclass") for spec in cfg["cv"][stage].values()
                for f in spec.get("drop", [])}
    shared = [c for c in num + cat if c not in excluded]
    groups = pd.util.hash_pandas_object(df[shared], index=False)
    k = cfg["cv"]["folds"]
    split = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg["seed"])
    fold = np.zeros(len(df), dtype=int)
    for i, (train, valid) in enumerate(split.split(df, df.attack_cat, groups), 1):
        assert not np.intersect1d(groups.iloc[train], groups.iloc[valid]).size
        assert not fold[valid].any()
        fold[valid] = i
    assert fold.min() == 1
    if (pd.crosstab(df.attack_cat, fold) == 0).any().any():
        raise ValueError("At least one class is absent from a fold")
    return fold


def pipeline(spec, df, cfg):
    num, cat = feature_columns(df, spec.get("drop", []))
    prep = dict(cfg["preprocessing"])
    if "frequency" in spec:
        prep["min_frequency"] = spec["frequency"]
    model = build_model(spec["model"], spec["params"], SimpleNamespace(numeric=num, categorical=cat),
                        dict(cfg, preprocessing=prep), scaling=spec.get("scaling"))
    if "impute" in spec:
        numeric = model.named_steps["prep"].transformers[0][1]
        steps = make_pipeline(SimpleImputer(strategy=spec["impute"]), numeric)
        model.named_steps["prep"].set_params(num=steps)
    return model


def compare(df, fold, specs, stage, cfg):
    """Compute one held-out prediction per row, then aggregate at one pooled threshold."""
    numeric, cats = feature_columns(df)
    X = df[numeric + cats]
    binary = stage != "multiclass"
    y = df["label" if binary else "attack_cat"].to_numpy()
    if stage == "missing":
        # Use precisely the same missing cells for both imputation policies.
        X = X.copy()
        mask = np.random.default_rng(cfg["seed"]).random((len(X), len(numeric))) < cfg["cv"]["mask_rate"]
        X[numeric] = X[numeric].mask(mask)
    scores, summaries = [], []
    for key, spec in specs.items():
        print(stage, key, flush=True)
        pred = np.empty(len(y), dtype=float if binary else object)
        for i in np.unique(fold):
            valid = fold == i
            model = pipeline(spec, df, cfg)
            model.fit(X.loc[~valid], y[~valid])
            pred[valid] = (model.predict_proba(X.loc[valid])[:, 1] if binary
                           else model.predict(X.loc[valid]))
        details = []
        summary = {"candidate": key}
        if binary:
            t = choose_threshold(y, pred, **cfg["threshold"])
            if t is None:
                raise ValueError(f"{key} has no feasible threshold")
            summary.update(threshold=t, pooled_far=float(np.mean(pred[y == 0] >= t)))
        for i in np.unique(fold):
            valid = fold == i
            a, b = y[valid], pred[valid]
            if binary:
                m = binary_scores(a, b, t)
            else:
                m = {"macro_f1": f1_score(a, b, average="macro", zero_division=0),
                     "accuracy": accuracy_score(a, b)}
            details.append(m)
            scores.append(dict(candidate=key, fold=i, n=len(a), **m))
        frame = pd.DataFrame(details)
        for col in frame:
            summary[col + "_mean"] = frame[col].mean()
            summary[col + "_sd"] = frame[col].std(ddof=1)
        summaries.append(summary)
        print(summary, flush=True)
    rank = "detection rate_mean" if binary else "macro_f1_mean"
    return pd.DataFrame(summaries).sort_values(rank, ascending=False, kind="stable"), pd.DataFrame(scores)


def experiment(cfg, stages):
    df = development(cfg)
    numeric, cats = feature_columns(df)
    fold = assign_folds(df, cfg)
    out = Path(cfg["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.crosstab(df.attack_cat, fold).to_csv(out / "fold_balance.csv")
    df[["id"]].assign(fold=fold).to_csv(out / "fold_assignments.csv", index=False)
    models = {"features": numeric + cats}
    for stage in stages:
        specs = cfg["cv"][stage]
        keep = df.label.eq(1).to_numpy() if stage == "multiclass" else np.ones(len(df), bool)
        part = df.loc[keep].reset_index(drop=True)
        summary, detail = compare(part, fold[keep], specs, stage, cfg)
        summary.to_csv(out / f"cv_{stage}.csv", index=False)
        detail.to_csv(out / f"folds_{stage}.csv", index=False)
        if stage == "missing":
            continue
        best = summary.iloc[0]
        name = best["candidate"]
        final = pipeline(specs[name], part, cfg)
        models[stage] = final.fit(part[numeric + cats], part["label" if stage == "binary" else "attack_cat"])
        models[stage + "_name"] = name
        if stage == "binary":
            models["threshold"] = float(best["threshold"])
    return models


