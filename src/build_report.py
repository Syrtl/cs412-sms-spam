"""Build the local intermediate report from saved experiment evidence."""
import argparse
import csv
import json
import re
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=Path("results/intermediate_2026-10-29"))
parser.add_argument("--report-dir", type=Path, default=Path("report"))
parser.add_argument("--text-output", type=Path, default=Path("docs/CS412_Intermediate_Report_Text.txt"))
parser.add_argument("--prose", type=Path, default=Path("report/prose.json"))
args = parser.parse_args()
RESULTS = args.results.resolve()
REPORT = args.report_dir.resolve()
REPORT.mkdir(parents=True, exist_ok=True)
audit = json.loads((RESULTS / "dataset_audit.json").read_text())
run = json.loads((RESULTS / "results.json").read_text())
methods = run["methods"]
by_id = {m["method"]: m for m in methods}
short_names = {
    "majority_baseline": "Majority baseline",
    "multinomial_nb_word": "Naive Bayes word",
    "multinomial_nb_character": "Naive Bayes character",
    "logistic_regression_word": "Logistic regression word",
    "logistic_regression_character": "Logistic regression character",
    "linear_svm_word": "Linear SVM word",
    "linear_svm_character": "Linear SVM character",
}

def esc(text):
    text = str(text).translate(str.maketrans({"–":"-", "—":"-", "’":"\'", "“":'"', "”":'"'}))
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in str(text))

blocks = []
reviewed_prose = json.loads(args.prose.read_text(encoding="utf-8"))
paragraph_index = 0

def reproducibility_table():
    rows = [
        ("Runtime", "Python 3.12.14; NumPy 2.3.5; SciPy 1.16.3; scikit-learn 1.7.2"),
        ("Saved evidence", "Source checksum; seed; configuration; split and folds; 18 candidate scores; 90 fold scores; predictions; errors; package versions"),
        ("Identical-settings rerun", "Same split, parameters, metrics and predictions; not an independent test sample"),
    ]
    blocks.append("Reproducibility evidence")
    for label, value in rows:
        blocks.append(label + ": " + value)
    return (r"\begin{center}\small\begin{tabularx}{\linewidth}{lX}\toprule" + "\n" +
            "\n".join(esc(label) + " & " + esc(value) + r" \\" for label, value in rows) +
            "\n" + r"\bottomrule\end{tabularx}\end{center}" + "\n")

def p(text=None):
    global paragraph_index
    if reviewed_prose is not None:
        text = reviewed_prose["paragraphs"][paragraph_index]
        paragraph_index += 1
        if text is None:
            return reproducibility_table()
    blocks.append(text)
    return esc(text) + "\n\n"

def section(title):
    blocks.append("\n" + title + "\n")
    return r"\section{" + esc(title) + "}\n"

tex = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[margin=0.78in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{booktabs,array,tabularx}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}
\setlength{\emergencystretch}{2em}
\renewcommand{\arraystretch}{1.10}
\setcounter{secnumdepth}{1}
\title{\vspace{-1.7em}Comparing Word and Character Features\\for SMS Spam Detection}
\author{Amir Syrtlanov \quad Artur Mun\\CS 412 Machine Learning}
\date{Intermediate Project Report\\October 29, 2026}
\begin{document}
\maketitle
\vspace{-1.4em}
"""
tex += section("Problem and project focus")
tex += p()
tex += p()
tex += p()
tex += section("Data and preparation")
tex += p()
tex += p()
tex += r"""\begin{center}\small
\begin{tabular}{lrrr}\toprule
Partition & Ham & Spam & Total\\\midrule
Original UCI file & 4,827 & 747 & 5,574\\
After deduplication & 4,517 & 642 & 5,159\\
Training & 3,613 & 514 & 4,127\\
Held-out test & 904 & 128 & 1,032\\\bottomrule
\end{tabular}
\end{center}
"""
tex += p()
tex += r"\newpage" + "\n"
tex += section("Completed methods and evaluation")
tex += p()
tex += p()
tex += p()
tex += r"""\begin{center}\small
\begin{tabularx}{\linewidth}{lX}\toprule
Component & Fixed choice or training-only search\\\midrule
Word features & TF-IDF unigrams and bigrams\\
Character features & TF-IDF character n-grams of lengths 3 to 5\\
Naive Bayes smoothing & $\alpha\in\{0.1,1,10\}$\\
Logistic regression and SVM & $C\in\{0.1,1,10\}$\\
Model selection & Five stratified folds; mean spam-class F1\\
Reference baseline & Predict the most frequent training label, ham\\\bottomrule
\end{tabularx}
\end{center}
"""
tex += p()
tex += p()
tex += p()
tex += r"\newpage" + "\n"
tex += section("Initial experimental results")
tex += p()
tex += r"\begin{center}\small\setlength{\tabcolsep}{5pt}\begin{tabular}{lrrrrr}\toprule Method & CV F1 & Precision & Recall & Test F1 & Ham FPR\\\midrule" + "\n"
for m in methods:
    cv = "--" if m["best_cv_f1_spam"] is None else f"{m['best_cv_f1_spam']:.3f}"
    tex += f"{short_names[m['method']]} & {cv} & {m['precision_spam']:.3f} & {m['recall_spam']:.3f} & {m['f1_spam']:.3f} & {100*m['ham_false_positive_rate']:.2f}\\% \\\\\n"
tex += r"\bottomrule\end{tabular}\end{center}" + "\n"
tex += p()
tex += p()
tex += r"\begin{center}\small\setlength{\tabcolsep}{7pt}\begin{tabular}{lrrrr}\toprule Method & TN & FP & FN & TP\\\midrule" + "\n"
for m in methods:
    tex += f"{short_names[m['method']]} & {m['ham_predicted_ham']} & {m['ham_predicted_spam']} & {m['spam_predicted_ham']} & {m['spam_predicted_spam']} \\\\\n"
tex += r"\bottomrule\end{tabular}\end{center}" + "\n"
tex += p()
tex += p()
tex += r"\newpage" + "\n"
tex += section("Error review and limitations")
tex += p()
tex += p()
tex += p()
tex += section("Reproducibility and remaining work")
tex += p()
tex += p()
tex += p()
tex += r"\vspace{-0.5em}\section*{References}\small\raggedright" + "\n"
references = reviewed_prose["references"]
if reviewed_prose is not None:
    assert paragraph_index == len(reviewed_prose["paragraphs"]), (paragraph_index, len(reviewed_prose["paragraphs"]))
    references = reviewed_prose["references"]
blocks.append("\nReferences\n")
for ref in references:
    blocks.append(ref)
    ref = re.sub(r"(?<!doi.org/)(10\.\d{4,9}/[A-Za-z0-9./_-]+)", lambda m: "https://doi.org/" + m.group(1).rstrip(".") + ("." if m.group(1).endswith(".") else ""), ref)
    parts = re.split(r"(https?://[^\s]+)", ref)
    tex += "".join(r"\url{" + s.rstrip(".") + "}" + ("." if s.endswith(".") else "") if s.startswith(("https://", "http://")) else esc(s) for s in parts) + r"\par\vspace{2pt}" + "\n"
tex += "\\end{document}\n"
(REPORT / "main.tex").write_text(tex, encoding="utf-8")
text = "Comparing Word and Character Features for SMS Spam Detection\nCS 412 Intermediate Project Report\nAmir Syrtlanov and Artur Mun\nOctober 29, 2026\n\n" + "\n\n".join(blocks)
args.text_output.parent.mkdir(parents=True, exist_ok=True)
args.text_output.write_text(text + "\n", encoding="utf-8")
print("Report prose words:", len(text.split()))
