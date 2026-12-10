"""Train baseline and LightGBM, pick a cost-based threshold, save artefacts to models/."""

import json
import logging
import time
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.explain import global_importance
from src.data import FEATURES, ID_COL, ROOT, TARGET, clean, load_raw, make_preprocessor
from src.score import COST_CAMPAIGN, COST_LOSS, SUCCESS_RATE, best_threshold

SEED = 42
FINAL_MODEL: Literal["logreg", "lgbm"] = "logreg"
MODELS_DIR = ROOT / "models"
log = logging.getLogger(__name__)


def build_model(kind: Literal["logreg", "lgbm"]) -> Pipeline:
    if kind == "logreg":
        return Pipeline([("prep", make_preprocessor("linear")), ("clf", LogisticRegression(max_iter=1000))])
    # Compared in CV only. Small, regularised trees: 7k rows do not need more, and no tuning keeps the story simple.
    clf = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=40,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
    )
    return Pipeline([("prep", make_preprocessor("tree")), ("clf", clf)])


def cross_validate(kind: str, X: pd.DataFrame, y: pd.Series) -> tuple[dict, np.ndarray]:
    """Stratified 5-fold CV: per-fold ROC-AUC / PR-AUC and out-of-fold probabilities."""
    oof = np.zeros(len(y))
    scores: dict[str, list[float]] = {"roc_auc": [], "pr_auc": []}
    for fit_idx, val_idx in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        model = build_model(kind).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
        scores["roc_auc"].append(roc_auc_score(y.iloc[val_idx], oof[val_idx]))
        scores["pr_auc"].append(average_precision_score(y.iloc[val_idx], oof[val_idx]))
    return {k: [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)] for k, v in scores.items()}, oof


def main() -> None:
    start = time.perf_counter()
    MODELS_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    raw_train, raw_test = train_test_split(raw, test_size=0.2, stratify=raw[TARGET], random_state=SEED)
    train, test = clean(raw_train), clean(raw_test)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    cv, oofs = {}, {}
    for kind in ("logreg", "lgbm"):
        cv[kind], oofs[kind] = cross_validate(kind, X_train, y_train)
        log.info("CV %s: %s", kind, cv[kind])
    # LightGBM does not beat the baseline in CV, so the simpler, more readable model ships.
    oof = oofs[FINAL_MODEL]
    # Out-of-fold probabilities only: the threshold never sees the test set.
    threshold = best_threshold(y_train.to_numpy(), oof)
    for kind in cv:
        cv[kind]["recall"] = round(float(recall_score(y_train, oofs[kind] >= threshold)), 4)
    log.info("Cost-based threshold: %.2f", threshold)

    model = build_model(FINAL_MODEL).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    keep = np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int)
    metrics = {
        "final_model": FINAL_MODEL,
        "cv": cv,
        "threshold": threshold,
        "costs": {"campaign": COST_CAMPAIGN, "loss": COST_LOSS, "success_rate": SUCCESS_RATE},
        "test": {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "recall": round(float(recall_score(y_test, proba >= threshold)), 4),
            "targeted_share": round(float((proba >= threshold).mean()), 4),
        },
        "confusion": confusion_matrix(y_test, proba >= threshold).tolist(),
        "roc": {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()},
    }
    log.info("Test: %s", metrics["test"])

    joblib.dump(model, MODELS_DIR / "model.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"y": y_train.to_numpy(), "proba": oof}).to_csv(MODELS_DIR / "oof.csv", index=False)
    pd.DataFrame({"y": y_test.to_numpy(), "proba": proba}).to_csv(MODELS_DIR / "test_pred.csv", index=False)
    global_importance(model, X_train).rename("mean_abs_shap").to_csv(MODELS_DIR / "shap_global.csv")
    raw_test.drop(columns=TARGET).head(50).to_csv(MODELS_DIR / "test_sample.csv", index=False)
    log.info("Done in %.1fs", time.perf_counter() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
