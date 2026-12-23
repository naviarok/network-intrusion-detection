"""Repeat the controlled CV comparisons without replacing the saved model."""
import argparse
from src.cv import experiment
from src.utils import load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    cfg = load_config(parser.parse_args().config)
    experiment(cfg, ["binary", "multiclass", "missing"])

