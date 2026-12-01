# CS 412 Final Project · SMS Spam Detection

Amir Syrtlanov and Artur Mun · Fall 2026

Compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM with
word, character, and combined TF-IDF features. A majority-label baseline
shows why accuracy is insufficient on the imbalanced SMS corpus.

## Reproduce

Use Python 3.12. Install the pinned dependencies in a virtual environment.
The dataset and archived split are included, and the experiment runs offline
after the dependencies are available.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python src/run_final.py --output reproduced

MPLCONFIGDIR=/tmp/cs412-matplotlib python src/make_figures.py reproduced --output reproduced/figures
```

Use a new output directory on each run. The output written during final
development is preserved in `results/`. `reference/intermediate_metrics.csv`
preserves the previous word/character benchmark. Software versions and
elapsed search times are logged. Timings depend on the machine and load.

## Evaluation

The original 5,574 messages yield 5,159 after deduplication. The same archived
split has 4,127 training messages and 1,032 test messages. Each model family's
TF-IDF representation is fitted separately inside each of five training folds.
Each classifier searches the same three parameter values. The training
cross-validation F1 of the spam class determines the settings and primary
model. Combined features concatenate word and character TF-IDF blocks
with equal weights. All nine searches finish before the test predictions.

The test split is reused for direct comparison with the intermediate stage.
It has already been inspected, so this comparison is descriptive.
Paired bootstrap intervals describe sampling variability on those test
predictions, conditional on the fitted models and class counts. They
do not account for retraining or changes in the SMS population.

## Outputs

- `summary.json` contains the data counts, protocol and model results.
- `metrics.csv`, `predictions.csv`, and `cv_candidates.csv` give the detailed
  metrics, labels for each test ID, and all 27 candidates with five fold scores.
- `train_selection.json` records the training-fold ranking before test evaluation.
- `paired_bootstrap.csv` contains within-SVM test F1 differences and intervals.
- `errors.csv` lists the selected model's error IDs and text traits.
  `error_profiles.csv` gives their denominators by true label and text trait.
- `figures/` contains PDF and PNG charts recreated from the same results.

See [data attribution and checksums](data/README.md).
