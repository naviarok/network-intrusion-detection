# Network intrusion detection on UNSW-NB15

International University of Rabat, 2026–2027. Machine Learning, Subject 13. Prof. Youness Moukafih.

Walid El Haimer, Ayman Ezzougari, Ahmed Ilyas Elmoussi and Ahmed Graoui.

This revision builds on [the GitHub project at ffe5ed4](https://github.com/naviarok/network-intrusion-detection/tree/ffe5ed4e4e0e171a8d63e58a2871bb18041d855a). It uses both CSVs from ML_PRJ.zip. The included model was fitted from scratch. The earlier uploaded pickle is unnecessary.

## Quick start

Extract the whole folder and run commands from the directory containing main.py. Use 64-bit Python 3.12. These commands use Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test.py
.\.venv\Scripts\python.exe -m unittest -v verify
.\.venv\Scripts\python.exe webapp/manage.py runserver
```

Open http://127.0.0.1:8000/ for the local demo. Press Ctrl+C to stop. On Linux or macOS, create the environment with python3.12 and use .venv/bin/python. The demonstration menu favors correct examples. Only the full evaluation measures error rates. Treat the score as a classifier output, not a calibrated risk estimate. Load serialized models only from a trusted source.

## Reproduction

After activating that environment, run the following commands in order. Training overwrites the model and cross-validation tables. Test evaluation overwrites the test tables. Restart the web server after retraining.

```
python explore.py
python main.py --imputation-study
python test.py
python -m unittest -v verify
cd webapp
python manage.py test
```

The optional --imputation-study flag runs the controlled missing-value comparison. Running main.py alone still selects and fits both classifiers. The preprocessing_study.py entry point reruns the same controlled experiments without saving the model. The notebook intr_det.ipynb reads saved tables and shows how to reproduce the experiment. Install Jupyter separately only if using the notebook.

For a separate CSV use `python test.py --input flows.csv --output predictions.csv`. Supply all 42 features with the original names. Omit id, label and attack_cat. The saved threshold is applied before rounding the score for display.

## Experimental design

* File roles follow row counts. The mirror's testing-set file contains 175,341 development rows. The training-set file contains 82,332 evaluation rows. Training reads only the development file.
* Remove repeats of all inputs and attack_cat, preserving conflicting labels. Group the 107,740 retained rows by the 39 inputs shared across model variants and stratify by category with seed 42. Every candidate uses the same five held-out folds. Matching groups cannot cross folds.
* Fit transformations on four folds and score the fifth. Each row receives one out-of-fold prediction. Pool the binary scores and choose the lowest cutoff on the 0.01 grid that flags at most 5% of normal development flows. This constraint applies to the aggregate. Rank candidates by the mean fold recall at that cutoff. These are model selection scores, not a nested estimate.
* Rank family classifiers by the mean of five macro F1 scores on attack rows only. Report sample SD with divisor four. Refit the selected pipelines on all eligible rows.
* All model settings live in configs/config.yaml. The full experiment contains nine binary, five family and two imputation settings. Comparisons include log scaling, standardization, rare-level pooling, TTL removal, leaf size and class weighting. The missingness study uses one identical 5% random numeric mask for both policies. Both original CSVs have zero nulls.
* The selected detector uses 100 trees, depth 20, minimum leaf size 1, and omits sttl, dttl and ct_state_ttl. The family model uses all 42 fields, 100 trees, depth 20, minimum leaf size 5 and balanced_subsample. Each model uses the log and standardization pipeline. The detector threshold is 0.64.

## Evidence

| Measure | Five-fold mean | Test |
|---|---:|---:|
| Attack detection | 90.58% | 95.95% |
| False alarm rate | 4.94% | 16.87% |
| Attack-only macro F1 | 0.6283 | 0.5263 |

The end-to-end model has macro F1 of 0.5066 over ten labels. The 5% target did not transfer to the separate test file. The revised protocol documents uncertainty and trade-offs. The original repository reports slightly better test results.

- results/fold_assignments.csv and fold_balance.csv audit the per-ID assignment and class counts.
- results/folds_*.csv and cv_*.csv contain every fold and the aggregated scores.
- results/test_*.csv, confusion.csv and system_confusion.csv describe the frozen system.
- results/errors_*.csv and profile_overlap.csv identify false alarms and overlap on all 42 original inputs. The two groups have different prevalence. A new 42-field profile may still match on the 39 detector fields.
- baseline/ preserves selected upstream CSVs for comparison. They use an older single holdout and are excluded from training.
- figures/ contains output from explore.py and test.py.

## Sources

N. Moustafa and J. Slay, UNSW-NB15, MilCIS 2015. See [UNSW dataset terms and citation](https://research.unsw.edu.au/projects/unsw-nb15-dataset). The included partitions are for this academic project. The fallback downloader uses [Mireu-Lab's copy](https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15).

