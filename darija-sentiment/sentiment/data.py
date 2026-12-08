"""MAC: Moroccan Arabic Corpus (Garouani & Kharroubi, 2021), 18,087 annotated tweets.
https://github.com/LeMGarouani/MAC

Labels: positive / negative / neutral / mixed. Each tweet is also tagged as Modern
Standard Arabic ("standard") or Moroccan dialect ("dialectal").
"""
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .normalize import normalize

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://raw.githubusercontent.com/LeMGarouani/MAC/main/MAC%20corpus.csv"
LABELS = ["negative", "neutral", "positive", "mixed"]


def load_raw():
    path = DATA / "mac.csv"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    df = pd.read_csv(path).rename(columns={"tweets": "text", "type": "label", "class": "variety"})
    df["variety"] = df["variety"].replace({"diatectal": "dialectal"})
    return df.dropna(subset=["text"]).reset_index(drop=True)


def dedupe(df):
    """5,755 of the 18,084 MAC rows (32%) repeat another row once the text is normalised.
    Keep one copy per text; drop the 56 texts whose copies carry different labels."""
    key = df["text"].map(normalize)
    df = df.assign(_key=key)
    n_labels = df.groupby("_key")["label"].transform("nunique")
    df = df[n_labels == 1].drop_duplicates("_key")
    return df.drop(columns="_key").reset_index(drop=True)


def split(df, test_size=0.2, seed=42):
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df["label"])
