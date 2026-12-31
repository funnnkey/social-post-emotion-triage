"""Download the tweet_eval emotion split (CardiffNLP) as parquet files.

Public dataset, no login or API key: https://huggingface.co/datasets/cardiffnlp/tweet_eval
Labels: 0=anger, 1=joy, 2=optimism, 3=sadness.
"""
import pathlib
import urllib.request

BASE = "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/main/emotion"
FILES = {"train": "train-00000-of-00001.parquet",
         "validation": "validation-00000-of-00001.parquet",
         "test": "test-00000-of-00001.parquet"}


def main():
    out = pathlib.Path(__file__).parent
    for split, name in FILES.items():
        target = out / f"{split}.parquet"
        if target.exists():
            print(f"{target} exists")
            continue
        print(f"downloading {split} ...")
        urllib.request.urlretrieve(f"{BASE}/{name}", target)
    print("done")


if __name__ == "__main__":
    main()
