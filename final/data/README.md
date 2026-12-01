# SMS Spam Collection

The dataset is from the UCI Machine Learning Repository (dataset 228), by
Tiago A. Almeida and José María Gómez Hidalgo, 2011. The repository lists
a Creative Commons Attribution 4.0 license.

- DOI: https://doi.org/10.24432/C5CC84
- Dataset landing page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Original archive: https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip
- License: https://creativecommons.org/licenses/by/4.0/

`SMSSpamCollection` is the unmodified text file from the original archive.
The accompanying original README is included. Each record contains a label
and message separated by a tab. This is a historical corpus of real messages.
Avoid treating example message contact details as active destinations.

SHA-256: `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`

`split_manifest.csv` is the archived intermediate-stage partition of all
5,159 unique records. Each row identifies one physical line in the original
data file, the label, its position in the train or test partition, its
validation fold if training, and the normalized-text hash.

SHA-256: `1bb18ec75655aaf27899edc2de878e6c2323d172da37c192aec29cee3d9491c5`
