"""Compare word and character features in saved experiment metrics.

All deltas are character minus word. Columns ending in _pp use percentage
points; F1 differences remain on the 0-1 scale. This script does not train
models or select new settings from held-out results.
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def compare(metrics_path):
    pairs = {}
    with metrics_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "majority_baseline":
                continue
            feature = row["features"]
            if feature not in ("word", "character"):
                raise ValueError("Unexpected feature type: " + feature)
            group = pairs.setdefault(row["model"], {})
            if feature in group:
                raise ValueError("Duplicate metrics for " + row["model"] + ": " + feature)
            group[feature] = row
    if not pairs:
        raise ValueError("No classifier pairs found")
    for model, pair in sorted(pairs.items()):
        if set(pair) != {"word", "character"}:
            raise ValueError("Missing word or character metrics for " + model)
        word, character = pair["word"], pair["character"]
        denominators = []
        for row in (word, character):
            tn, fp, fn, tp = [int(row[key]) for key in (
                "ham_predicted_ham", "ham_predicted_spam",
                "spam_predicted_ham", "spam_predicted_spam")]
            if min(tn, fp, fn, tp) < 0 or tn + fp + fn + tp != int(row["test_records"]):
                raise ValueError("Invalid confusion counts for " + row["method"])
            denominators.append((tn + fp, fn + tp))
        if denominators[0] != denominators[1]:
            raise ValueError("Mismatched test label counts for " + model)
        out = {"model": model}
        for prefix, row in (("word", word), ("character", character)):
            out[prefix + "_best_parameters"] = json.dumps(
                json.loads(row["best_parameters"]), sort_keys=True)
            for source, target in (("best_cv_f1_spam", "cv_f1"),
                                   ("precision_spam", "precision"),
                                   ("recall_spam", "recall"),
                                   ("f1_spam", "f1"),
                                   ("ham_false_positive_rate", "ham_fpr")):
                out[prefix + "_" + target] = format(float(row[source]), ".9f")
            out[prefix + "_tp"] = int(row["spam_predicted_spam"])
            out[prefix + "_fp"] = int(row["ham_predicted_spam"])
        for source, target, scale in (("f1_spam", "f1_delta", 1),
                                      ("recall_spam", "recall_delta_pp", 100),
                                      ("ham_false_positive_rate", "ham_fpr_delta_pp", 100)):
            out[target] = format((float(character[source]) - float(word[source])) * scale, ".9f")
        out["tp_delta"] = out["character_tp"] - out["word_tp"]
        out["fp_delta"] = out["character_fp"] - out["word_fp"]
        yield out


def main():
    default = Path(__file__).resolve().parents[1] / "results/intermediate_2026-10-29/metrics.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=default)
    parser.add_argument("--output", type=Path, help="New CSV path; defaults to stdout")
    args = parser.parse_args()
    try:
        rows = list(compare(args.metrics))
        output = args.output.open("x", encoding="utf-8", newline="") if args.output else sys.stdout
        try:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        finally:
            if args.output:
                output.close()
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, "Comparison failed: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
