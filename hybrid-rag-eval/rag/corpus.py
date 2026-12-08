"""SQuAD v2 as a retrieval benchmark.

Every unique paragraph from train + dev becomes a passage (~20k). Queries are the
dev questions; for an answerable question the relevant passage is the paragraph it
was written against. Unanswerable dev questions are kept apart: they are used to
test whether the generator abstains, not to score retrieval.
"""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/{}-v2.0.json"


@dataclass
class Passage:
    pid: str
    title: str
    text: str


@dataclass
class Query:
    qid: str
    text: str
    pid: str
    answers: list = field(default_factory=list)
    answerable: bool = True


def _pid(text):
    return hashlib.md5(text.encode()).hexdigest()[:12]


def download(split):
    path = DATA / f"{split}-v2.0.json"
    if not path.exists():
        import urllib.request
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(split), path)
    return json.loads(path.read_text())["data"]


def load(distractors=True, query_split="dev"):
    passages, queries = {}, []
    splits = ["dev", "train"] if distractors else [query_split]
    for split in splits:
        for article in download(split):
            title = article["title"].replace("_", " ")
            for para in article["paragraphs"]:
                pid = _pid(para["context"])
                passages.setdefault(pid, Passage(pid, title, para["context"]))
                if split != query_split:
                    continue
                for qa in para["qas"]:
                    answers = sorted({a["text"] for a in qa["answers"]})
                    queries.append(Query(qa["id"], qa["question"], pid, answers, not qa["is_impossible"]))
    return list(passages.values()), queries
