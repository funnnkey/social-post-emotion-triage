"""Score one or more prediction files against the gold labels and write a report.

    python -m src.evaluate --split data/validation.parquet \
        --pred rules=results/rules_val.jsonl llm=results/llm_val.jsonl

Each prediction file is JSONL with one object per post: {"i": index, "pred": label}.
"""
import argparse
import json

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ["anger", "joy", "optimism", "sadness"]


def load_preds(path: str, n_rows: int):
    by_index = {}
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            by_index[row["i"]] = row["pred"]
    # posts the tagger failed to label count as a miss on the majority class
    return [LABELS.index(by_index.get(i)) if by_index.get(i) in LABELS else 1 for i in range(n_rows)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--pred", nargs="+", required=True, help="name=path pairs")
    args = parser.parse_args()

    gold = pd.read_parquet(args.split).label.values
    for item in args.pred:
        name, path = item.split("=", 1)
        preds = load_preds(path, len(gold))
        print(f"\n== {name}  (n={len(gold)})")
        print(f"accuracy {accuracy_score(gold, preds):.3f}   macro-F1 {f1_score(gold, preds, average='macro'):.3f}")
        print(classification_report(gold, preds, target_names=LABELS, digits=3, zero_division=0))
        print(confusion_matrix(gold, preds))


if __name__ == "__main__":
    main()
