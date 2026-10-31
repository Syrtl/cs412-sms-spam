# CS 412 SMS Spam Detection

The various approaches to processing words and characters for our data were compared by using Multinomial Naive Bayes model, logistic regression, and linear SVM technique. The local intermediate experiment report has been prepared on October 29, 2026.

**Team:** Amir Syrtlanov and Artur Mun  
**Course:** CS 412, Fall 2026

## Report and evidence

- [Intermediate report PDF](docs/CS412_Intermediate_Report_Syrtlanov_Mun.pdf)
- [Editable report source](report/main.tex)
- [Reviewed report prose](report/prose.json)
- [Report prose for review](docs/CS412_Intermediate_Report_Text.txt)
- [Full numeric comparison](results/intermediate_2026-10-29/metrics.csv)
- [Data audit and split checks](results/intermediate_2026-10-29/dataset_audit.json)
- [Locked experiment configuration](results/intermediate_2026-10-29/config.json)
- [Original proposal PDF](docs/CS412_Project_Proposal_Syrtlanov_Mun.pdf)

## Experiment

The UCI data contained 5,574 messages initially. All the repeat messages getting normalized using lower case and white space processes resulted into 415 messages getting cleared with no conflicting groups containing conflicting labels are left with exactly 5,159 messages. The stratified split remained as 4,127 messages for the training set and 1,032 for the testing set using a fixed seed value of 412.

The other significant aspect is about the use of same five folds throughout the process for the suitable spam F1 score selection to use the right alpha and C value at 0.1, 1, and 10.  The folds select TF-IDF fitting and word features constituted of unigrams and bigrams while character features have lengths of 3-5.

The Character SVM has achieved an F1 score amounting to 0.9474 while performing a spam test correctly categorizing 117 from the total of 128 spam messages and incorrectly categorizing 2 ham messages from 904 ham messages. This was the best score achieved among all the six models on the test data. It is also important to note that this score does not promise the successful performance of the model in practice as well as under other circumstances. All input predictions, types of errors, scores of models used, and 90 cross-validation scores are included in the results folder.

## Reproduce locally

Use Python 3.12.14 for this run and the required version of packages listed in the requirements.txt and results/intermediate_2026-10-29/environment.json.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/fetch_data.py --output data/raw
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python src/run_experiments.py --data data/raw/SMSSpamCollection --output results/reproduction --seed 412
```

The experiment output folder must be empty or newly created. The downloader verifies the source checksum and can reuse a verified local copy.

## Rebuild the report

```bash
python src/build_report.py --results results/intermediate_2026-10-29 --report-dir report --text-output docs/CS412_Intermediate_Report_Text.txt
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=report report/main.tex
```

Comparison of the report/main.pdf file created with the reviewed PDF in docs folder can be undertaken. The report generator creates the document using only Python’s standard library. The report builder reads report/prose.json and updates the LaTeX source and exported text when rebuilt.

## Data attribution

T. Almeida, J. Hidalgo. SMS Spam Collection. UCI Machine Learning Repository, 2011. https://doi.org/10.24432/C5CC84. Current UCI license: CC BY 4.0. All original data, README document and anything else from this archive are stored in the ignored data/raw folder. For more information please refer to data notes

## Team responsibilities

The tasks of Amir include data verification, preprocessing and the Naive Bayes models. Artur is responsible for logistic regression, SVM modeling and creating comparison tables. Both participants share evaluation, error processing, checking the results and report preparation. This is the team's division of responsibilities.

## Next steps

- Go through the report closely and make sure that the results are interpreted correctly.
- Prove that the actual contributions by the participants took place before submitting. Any planned responsibilities will not work as proved contribution logs.
- Go through thorough error taxonomy process and discuss the remaining almost the same templates and uncertainty.

The intermediate report must be submitted by November 1 at 11:59 p.m. The course announcement dated October 30 sets the final report deadline to December 1 at 11:59 p.m. The October 2 announcement sets the project presentation length to ten minutes.
