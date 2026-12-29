"""Collect the score saved in every checkpoint into results/fold_scores.csv."""

import re
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).parent
NAME = re.compile(
    r"cnn_(?:(?P<setup>phase2|subj)_)?(?P<task>3class|PD_vs_HC|PD_vs_DD)"
    r"(?:_(?P<model>.+?))?_fold(?P<fold>\d)(?:_seed(?P<seed>\d))?"
)


def main():
    rows = []
    for path in sorted((ROOT / "artifacts").glob("*_checkpoints/*.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        row = NAME.fullmatch(path.stem).groupdict()
        row["setup"] = row["setup"] or "per_recording"
        row["balanced_accuracy"] = checkpoint.get(
            "best_sub_bacc", checkpoint.get("best_bacc")
        )
        rows.append(row)

    scores = pd.DataFrame(rows).fillna("")
    output = ROOT / "results" / "fold_scores.csv"
    output.parent.mkdir(exist_ok=True)
    scores.to_csv(output, index=False, float_format="%.4f")

    groups = ["setup", "task", "model", "seed"]
    summary = scores.groupby(groups)["balanced_accuracy"].agg(["mean", "std", "count"])
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
