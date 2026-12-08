"""Which normalisation steps actually help? 3-fold CV macro-F1 on the training split,
char n-gram logistic regression, removing one step at a time. Word n-grams are run
on raw vs fully normalised text for comparison."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentiment import data, models
from sentiment.normalize import STEPS, normalize


def cv(texts, labels, model="char_lr"):
    folds = StratifiedKFold(3, shuffle=True, random_state=0)
    s = cross_val_score(models.make(model), texts, labels, cv=folds, scoring="f1_macro", n_jobs=3)
    return round(float(np.mean(s)), 4), round(float(np.std(s)), 4)


def main():
    train, _ = data.split(data.dedupe(data.load_raw()))
    y = train["label"].values
    configs = {"raw text": (), "all steps": tuple(STEPS)}
    configs.update({f"all but {s}": tuple(x for x in STEPS if x != s) for s in STEPS})
    out = {}
    for name, steps in configs.items():
        out[name] = cv(train["text"].map(lambda t: normalize(t, steps)), y)
        print(f"{name:20s} {out[name][0]:.4f} ± {out[name][1]:.4f}")
    for steps, name in (((), "word_lr, raw text"), (tuple(STEPS), "word_lr, all steps")):
        out[name] = cv(train["text"].map(lambda t: normalize(t, steps)), y, "word_lr")
        print(f"{name:20s} {out[name][0]:.4f} ± {out[name][1]:.4f}")
    (ROOT / "results" / "ablation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
