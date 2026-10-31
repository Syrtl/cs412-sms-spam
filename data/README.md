# SMS Spam Collection data

Source of the data is UCI Machine Learning Repository, dataset number 228. The dataset was created by T. Almeida and J. Hidalgo in 2011 and can be accessed through DOI https://doi.org/10.24432/C5CC84. You can view it on the dataset page https://archive.ics.uci.edu/dataset/228/sms+spam+collection. The UCI dataset page specifies a CC BY 4.0 license for this collection.

The dataset was downloaded on October 29, 2026 from https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip. The original archive, its SMSSpamCollection data file and its readme has been downloaded and stored in the folder raw that has been excluded by the Git ignore rule.

This official file comprises 5,574 lines of tab-separated text where the messages have been labelled as ham and spam, reporting 4,827 messages as ham and 747 messages as spam.

SMSSpamCollection SHA-256: 7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d.

Preprocessing employs lowercase letters and space reduction in order to find groups of precise duplicates. Hence, one representative from each unconflicting group is selected, while rows that belong to conflicting groups are taken out. All punctuation marks are kept in the original format, even though they are treated differently by word and character tokenizers afterwards. The amount of removed duplicate rows is equal to 415 and no conflicts are present. CSVs are those which are left after the removal of duplicates not another independent database.
