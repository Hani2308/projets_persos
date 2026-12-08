"""Classical baselines on MAC, done carefully: deduplicated split, macro-F1, bootstrap CIs,
breakdown by language variety (MSA vs Darija).

    python scripts/benchmark.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentiment import data, models
from sentiment.normalize import normalize

OUT = ROOT / "results"


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def bootstrap(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(macro_f1(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    raw = data.load_raw()
    clean = data.dedupe(raw)
    report = {"rows_raw": len(raw), "rows_deduped": len(clean)}
    print(f"{len(raw)} tweets, {len(clean)} after dedup")

    # 1. what duplicates do to the score: same model, naive split vs dedup split
    tr, te = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["label"])
    leaked = te["text"].map(normalize).isin(set(tr["text"].map(normalize))).mean()
    m = models.make("word_char_lr").fit(tr["text"].map(normalize), tr["label"])
    naive = macro_f1(te["label"], m.predict(te["text"].map(normalize)))
    report["naive_split"] = {"test_rows_also_in_train": round(float(leaked), 3), "macro_f1": round(naive, 3)}

    train, test = data.split(clean)
    Xtr, Xte = train["text"].map(normalize), test["text"].map(normalize)
    report["train_rows"], report["test_rows"] = len(train), len(test)
    report["test_label_counts"] = test["label"].value_counts().to_dict()

    # 2. model comparison on the clean split
    report["models"] = {}
    preds = {}
    for name in models.NAMES:
        t0 = time.perf_counter()
        m = models.make(name).fit(Xtr, train["label"])
        fit_s = time.perf_counter() - t0
        p = m.predict(Xte)
        preds[name] = p
        by_variety = {v: round(macro_f1(test["label"][test["variety"] == v], p[(test["variety"] == v).values]), 3)
                      for v in ("standard", "dialectal")}
        report["models"][name] = {
            "macro_f1": round(macro_f1(test["label"], p), 3), "ci95": bootstrap(test["label"], p),
            "accuracy": round(accuracy_score(test["label"], p), 3),
            "macro_f1_msa": by_variety["standard"], "macro_f1_darija": by_variety["dialectal"],
            "fit_seconds": round(fit_s, 1),
        }
        print(f"{name:15s} macro-F1 {report['models'][name]['macro_f1']:.3f}  acc {report['models'][name]['accuracy']:.3f}  "
              f"MSA {by_variety['standard']:.3f}  Darija {by_variety['dialectal']:.3f}")
        if name == "word_char_lr":
            joblib.dump(m, OUT / "model.joblib", compress=3)

    best = max((n for n in models.NAMES), key=lambda n: report["models"][n]["macro_f1"])
    report["best"] = best
    report["per_class_best"] = classification_report(test["label"], preds[best], output_dict=True, digits=3)
    test.assign(pred=preds[best]).to_csv(OUT / "test_predictions.csv", index=False)  # not committed: tweet text
    OUT.mkdir(exist_ok=True)
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("naive_split", "best")}, indent=2))


if __name__ == "__main__":
    main()
