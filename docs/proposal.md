# Comparing Word and Character Features for SMS Spam Detection

CS 412 - Project Proposal

Amir Syrtlanov and Artur Mun

September 28, 2026

## Problem and goal

Unwanted ads, scams, or phishing are examples of what can come via SMS spam. An effective filter should distinguish between spam and ham messages without interfering with the latter. This project aims to compare three common machine learning classifiers and two types of text representation in order to explore such a trade-off. In particular, we will try to understand whether character-based features help identify spam as compared to word-based features, and whether this is achieved at the cost of additional ham messages identified as spam.

For that purpose, we will use the publicly available UCI SMS Spam Collection [1], which consists of about 5,600 messages marked as spam or ham. It is possible to use the dataset under the CC BY 4.0 license with attribution. We will record the actual counts of labels after importing and preprocessing the data. This English-language benchmark is old, and our results will refer specifically to it.

## Previous work and project focus

Almeida et al. [2] created the SMS Spam Collection and compared various classifiers. Their study also considered repeated messages. Cormack et al. [3] investigated the problem of spam filtering for short messages and considered word and character features. Finally, Delany et al. [4] reviewed SMS spam filtering methods and the choice of evaluation data.

It can be seen from these papers that not only a classifier but also a way to represent texts plays a role. In our project, we would like to repeat the small and controlled experiment with the use of the same splits and tuning of parameters for all models. The focus of our project will be on how word and character features influence false positives and errors.

This is a course project using existing methods, rather than a new classification algorithm.

## Planned methods and evaluation

The Multinomial Naive Bayes, logistic regression, and the linear support vector machine models will be trained in Python using scikit-learn. Each algorithm will be tested on word TF-IDF features for unigrams and bigrams as well as on character TF-IDF features for 3- to 5-character n-grams. So, there are six combinations to test. The majority class prediction will serve as a baseline.

First, prior to splitting, duplicates will be detected based on the lower case representation of texts with any number of white spaces reduced to a single white space. One instance will be kept from each duplicated set, while all duplicated sets with conflicting labels will be removed. The number of removed instances will be counted. All punctuation will stay in the model input. This is required to filter out identical normalized texts, but not necessarily all similar text patterns.

A fixed stratified 80/20 train/test split will be used after preprocessing. Stratified 5-fold cross validation will be used on the training split for hyperparameter selection using spam class F1 score. Various smoothing values of 0.1, 1 and 10 will be tested in Naive Bayes while various C values of 0.1, 1 and 10 will be used for the linear classifiers. The vectorizer will be fit using only the training folds during cross-validation such that no data from validation and testing folds leak into vocabulary/TF-IDF of the vectorizer.

After making all the decisions, we will evaluate the six models on the holdout test set with no hyperparameter optimization. We will report spam class precision, recall, F1 scores, ham class false positive rates, confusion matrices and training times. Selected representative errors will be analyzed for understanding the reasons behind failure of certain word or character features.

## Work plan and team roles

First, Amir Syrtlanov will check and preprocess the data and build the Naive Bayes baseline. Next, Artur Mun will implement logistic regression and linear SVM and prepare the comparison table. In this way, we are planning to divide our work. We will both review the evaluation, analyze errors, and prepare the reports and presentation. We will record our actual contributions as we do the work.

During September 28–October 1, we will complete the writing of the proposal and the references, and the setup of the repository. Next, from October 2 to October 11, we will inspect the data, count labels, check duplicate messages, and create the fixed train-test split. Finally, from October 12 to October 24, we will implement the six pipelines and perform cross-validation. We will also check the evaluation code together in this period.

Between October 25 and November 1, we will finalize the model settings and then run the held-out test comparison. The intermediate report is scheduled to be submitted by November 1. In the following period from November 2 to November 10, we will complete the review of the errors and make sure that our experiments are reproducible. We will also prepare a 5-8 minute presentation. The course tentatively schedules presentations from mid-November.

From November 11 to December 1, we plan on using the feedback, completing the final report, and writing down the code documentation. Our submission of the final report will be done by December 1.

## Repository and expected outcome

The proposal, reports, and code will all be stored at https://github.com/Syrtl/cs412-sms-spam. We will each make our commits on our separate work to maintain a history of our contribution to the project. We will document the package versions, the random seed, the preprocessing used, and the commands needed to reproduce the experiment.

Ultimately, we would like to have a comparison that could be reproduced by other people. We would also like to have the number of spam messages caught by each technique and the rate at which it misclassifies legitimate messages. We do not know which model and which feature type would perform the best yet. We will compare their results using the evaluation described above.

## References

[1] T. Almeida and J. Hidalgo. SMS Spam Collection. UCI Machine Learning Repository, 2011. Dataset. https://doi.org/10.24432/C5CC84

[2] T. A. Almeida, J. M. Gomez Hidalgo, and A. Yamakami. Contributions to the study of SMS spam filtering: new collection and results. Proceedings of DocEng, pp. 259-262, 2011. https://doi.org/10.1145/2034691.2034742

[3] G. V. Cormack, J. M. Gomez Hidalgo, and E. Puertas Sanz. Spam filtering for short messages. Proceedings of CIKM, pp. 313-320, 2007. https://doi.org/10.1145/1321440.1321486

[4] S. J. Delany, M. Buckley, and D. Greene. SMS spam filtering: Methods and data. Expert Systems with Applications, 39(10), pp. 9899-9908, 2012. https://doi.org/10.1016/j.eswa.2012.02.053
