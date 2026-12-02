# CS 412 Final Project · SMS Spam Detection

Amir Syrtlanov and Artur Mun · Fall 2026

Analyze Multinomial Naive Bayes, Logistic Regression, and Linear SVM by utilizing word, character, and current TF-IDF elements. Majority label baseline shows how accuracy is not adequate because of imbalance in SMS dataset.

## Reproduce

Install Python version 3.12 and create a virtual environment to set up the available packages. The split dataset will also be provided, and the experiment gets executed offline after the packages are installed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python src/run_final.py --output reproduced

MPLCONFIGDIR=/tmp/cs412-matplotlib python src/make_figures.py reproduced --output reproduced/figures
```

Use different output folders for every run. Output produced during the final phase remains intact in `results/`. The previous level of words/characters is stored in `reference/intermediate_metrics.csv`. Software versions and elapsed times of the search are mentioned. Times depend on the machine and the corresponding load.

## Evaluation

After de-duplication, the original number of messages of 5,574 becomes 5,159. The same archived set contains 4,127 training messages and 1,032 test messages. Each of the model family’s TF-IDF representations is fitted independently in five training folds. In every one of the three searches for each of the model families, the same parameters are utilized. The deciding factor when it comes to the selection of models is the training’s classification F1 for the spam class.

The testing division is applied again for comparing with the mid-result. It was already checked, and hence this comparison is a description. Paired bootstrap intervals provide an idea of the variability in sampling of the test predictions relying on the class counts and the fitted models. It does not consider retraining and changes in the SMS population.

## Outputs

- The data counts, protocols, and model results are listed in summary.json.
- The detailed metrics, labels for every test ID, and all 27 candidates with five-fold scores are included in metrics.csv, predictions.csv and cv_candidates.csv.
- The training-fold ranking prior to the test is recorded in train_selection.json.
- The results of tests within SVM on F1 score with intervals are included in paired_bootstrap.csv.
- The errors of the selected model are included in errors.csv, while the denominators of those errors according to the true label and text traits can be found in error_profiles.csv.
- The figures are available in figures/, including PDF and PNG charts.

See [data attribution and checksums](data/README.md).
