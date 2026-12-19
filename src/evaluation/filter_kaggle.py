"""Filter the Kaggle support-ticket CSV to English IT Support tickets.

Purpose
    Reads data/tickets/external/ext_v2_kaggle.csv (columns: subject, body, answer, type, queue, priority, language,
    version, tag_1 ... tag_8), keeps rows where language == 'en' and queue == 'IT Support', and saves them to
    data/tickets/external/ext_v2_it_support.csv.

Run from the project root:
    python src/evaluation/filter_kaggle.py
    python src/evaluation/filter_kaggle.py --src other.csv --out filtered.csv
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Keep the English IT-support rows of the Kaggle csv and save them to the output csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/tickets/external/ext_v2_kaggle.csv")
    ap.add_argument("--out", default="data/tickets/external/ext_v2_it_support.csv")
    a = ap.parse_args()
    df = pd.read_csv(ROOT / a.src)
    print(f"read {len(df)} rows, columns {list(df.columns)}")
    lang = df["language"].astype(str).str.strip().str.lower()
    queue = df["queue"].astype(str).str.strip().str.lower()
    tag_4 = df["tag_4"].astype(str).str.strip().str.lower()
    tag_3 = df["tag_3"].astype(str).str.strip().str.lower()

    out = df[(lang == "en") & (queue == "it support") &(tag_3 == "it") & (tag_4 == "tech support")]
    print(f"language == 'en': {int((lang == 'en').sum())} | queue == 'IT Support': {int((queue == 'it support').sum())}"
          f" | both: {len(out)}")
    out.to_csv(ROOT / a.out, index=False, encoding="utf-8-sig")
    print(f"saved {ROOT / a.out}")


if __name__ == "__main__":
    main()
