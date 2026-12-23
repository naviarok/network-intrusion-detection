"""Select both models by five-fold CV and refit on all development rows."""
import argparse
from src.cv import experiment
from src.utils import load_config, save_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--imputation-study", action="store_true", help="Also run the separate missingness stress test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    stages = ["binary", "multiclass"]
    if args.imputation_study:
        stages.append("missing")
    result = experiment(cfg, stages)
    save_model(result, cfg["output"]["model_path"])
    print("Selected", result["binary_name"], result["threshold"], result["multiclass_name"])

