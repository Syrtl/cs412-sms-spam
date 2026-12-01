#!/usr/bin/env python3
"""Make charts directly from the saved experiment results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = (("multinomial_nb", "Naive Bayes"),
            ("logistic_regression", "Logistic regression"),
            ("linear_svm", "Linear SVM"))
FEATURES = (("word", "Word", "#0072B2", "o"),
            ("character", "Character", "#009E73", "s"),
            ("combined", "Combined", "#D55E00", "D"))


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def make_comparison(rows, out):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 4.0), layout="constrained")
    for ax, metric, title in zip(
        axes, ("mean_cv_f1", "f1"), ("Training cross-validation", "Reused test split"),
        strict=True,
    ):
        for i, (feature, label, color, marker) in enumerate(FEATURES):
            positions = np.arange(len(FAMILIES)) + (i - 1) * 0.17
            scores = [rows[family + "_" + feature][metric] for family, _ in FAMILIES]
            ax.scatter(scores, positions, label=label, color=color, marker=marker, s=47, zorder=3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_yticks(range(len(FAMILIES)), [label for _, label in FAMILIES])
        ax.set_xlabel("Spam F1")
        ax.set_xlim(0.88, 0.97)
        ax.set_xticks([0.88, 0.90, 0.92, 0.94, 0.96])
        ax.grid(axis="x", alpha=0.27)
        tidy(ax)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=3)
    fig.suptitle("SMS spam detection by classifier and representation", fontsize=14, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"model_comparison.{ext}", dpi=220)
    plt.close(fig)


def make_svm_tradeoff(rows, out):
    fig, ax = plt.subplots(figsize=(7.6, 3.7), layout="constrained")
    index = np.arange(len(FEATURES))
    for offset, key, label, color in (
        (-0.18, "false_negatives", "Spam missed (FN)", "#0072B2"),
        (0.18, "false_positives", "Ham flagged (FP)", "#D55E00"),
    ):
        bars = ax.bar(index + offset, [rows["linear_svm_" + feature][key]
                                       for feature, _, _, _ in FEATURES],
                      width=0.35, label=label, color=color)
        ax.bar_label(bars, padding=3, fontsize=10)
    ax.set_xticks(index, [label for _, label, _, _ in FEATURES])
    ax.set_ylabel("Number of messages")
    ax.set_ylim(0, 20)
    ax.set_yticks(range(0, 21, 5))
    ax.set_title("Linear SVM errors on the same 1,032 messages", loc="left",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.27)
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"svm_tradeoff.{ext}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    rows = {row["name"]: row for row in summary["models"]}
    args.output.mkdir(parents=True, exist_ok=True)
    make_comparison(rows, args.output)
    make_svm_tradeoff(rows, args.output)


if __name__ == "__main__":
    main()
