# CS 412: SMS Spam Detection

Comparing word and character features for SMS spam detection.

**Team:** Amir Syrtlanov and Artur Mun  
**Course:** CS 412, Fall 2026  
**Status:** Proposal prepared for team review. Experiments have not been run.

## Proposal

- [PDF for submission](docs/CS412_Project_Proposal_Syrtlanov_Mun.pdf)
- [Editable proposal](docs/proposal.md)
- [References](references.bib)

The proposal compares Multinomial Naive Bayes, logistic regression, and linear SVM using word and character TF-IDF features. Planned evaluation includes a duplicate check, a fixed train-test split, training-only cross-validation, and analysis of false positives.

## Data

UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

T. Almeida and J. Hidalgo (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. The dataset is licensed under CC BY 4.0. The dataset is not included in this repository.

## Milestones

| Date | Deliverable |
| --- | --- |
| Oct 1, 2026, 11:59 p.m. Chicago time | Project proposal |
| Nov 1, 2026 | Intermediate report |
| From mid-November, tentative | Project presentation |
| Dec 1, 2026 | Final report |

Course submission is through the Google Drive folder linked in the course announcement. This repository currently holds the proposal for team review; no course submission has been made.

## Planned responsibilities

- Amir: data checks, preprocessing, Naive Bayes baseline.
- Artur: logistic regression, linear SVM, comparison table.
- Both: evaluation review, error analysis, reports, presentation.

These are starting assignments. Each person should commit their own completed work and document the actual contributions in the reports.

## Implementation

Implementation is planned in Python with scikit-learn. Reproducible scripts, exact dependencies, split information, and experiment results will be added when the experiments are completed.
