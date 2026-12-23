"""Loading UNSW-NB15 and building the development and test sets."""
import io
import os
import urllib.request
import zipfile


import pandas as pd


CATEGORICAL = ["proto", "service", "state"]
NOT_FEATURES = ["id", "label", "attack_cat"]


def download_data(cfg):
    """Download the official partition CSVs (about 12 MB zipped) into the raw data folder."""
    raw_dir, wanted = cfg["data"]["raw_dir"], [cfg["data"]["train_file"], cfg["data"]["test_file"]]
    os.makedirs(raw_dir, exist_ok=True)
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(cfg["data"]["url"]).read()))
    for name in archive.namelist():
        if os.path.basename(name) in wanted:
            with open(os.path.join(raw_dir, os.path.basename(name)), "wb") as f:
                f.write(archive.read(name))


def load_raw(cfg):
    """Return the raw (train file, test file) DataFrames, downloading them first if needed."""
    paths = [os.path.join(cfg["data"]["raw_dir"], cfg["data"][key]) for key in ("train_file", "test_file")]
    if not all(os.path.exists(p) for p in paths):
        download_data(cfg)
    return pd.read_csv(paths[0]), pd.read_csv(paths[1])


def feature_columns(df, drop=()):
    """Return (numeric, categorical) feature names, leaving out `drop`, the targets and `id` (a row number)."""
    numeric = [c for c in df.columns if c not in NOT_FEATURES + CATEGORICAL + list(drop)]
    categorical = [c for c in CATEGORICAL if c not in drop]
    return numeric, categorical


def remove_duplicates(df, features):
    """Drop rows whose features and attack category repeat an earlier row.

    Copies would end up on both sides of the train/validation split and make the
    validation score look better than it is.
    """
    return df.drop_duplicates(subset=features + ["attack_cat"])
