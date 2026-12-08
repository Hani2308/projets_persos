"""Train and evaluate an expected-goals (xG) model on Serie A 2015/16 open-play and set-piece shots.

Train on matchweeks 1-28, test on matchweeks 29-38 (time-based split, no leakage between matches).
Penalties get a fixed value (their empirical conversion rate on the training set).
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

NUM = ["distance", "angle", "defenders_in_cone", "gk_distance", "gk_off_line", "x", "y_abs"]
BOOL = ["under_pressure", "first_time", "one_on_one", "is_header"]
CAT = ["shot_type", "play_pattern", "assist_type", "technique"]


def prepare(df):
    df = df.copy()
    df["y_abs"] = (df["y"] - 40).abs()
    df["is_header"] = (df["body_part"] == "Head").astype(int)
    for c in ["under_pressure", "first_time", "one_on_one"]:
        df[c] = df[c].astype(int)
    df["gk_distance"] = df["gk_distance"].fillna(df["distance"])
    df["gk_off_line"] = df["gk_off_line"].fillna(0)
    return df


def build(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM + BOOL),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT),
    ])
    return Pipeline([("pre", pre), ("clf", model)])


def metrics(y, p):
    return {"log_loss": round(log_loss(y, p), 4), "brier": round(brier_score_loss(y, p), 4),
            "auc": round(roc_auc_score(y, p), 4), "xg_sum": round(float(p.sum()), 1), "goals": int(y.sum())}


def main():
    shots = prepare(pd.read_parquet(OUT / "shots.parquet"))
    pens = shots[shots.shot_type == "Penalty"]
    np_shots = shots[shots.shot_type != "Penalty"]
    train, test = np_shots[np_shots.week <= 28], np_shots[np_shots.week > 28]
    X_cols = NUM + BOOL + CAT

    models = {
        "Logistic regression": build(LogisticRegression(max_iter=2000, C=1.0)),
        "Gradient boosting": build(HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, random_state=42)),
    }
    results, preds = {}, {}
    for name, m in models.items():
        m.fit(train[X_cols], train.goal)
        p = m.predict_proba(test[X_cols])[:, 1]
        preds[name] = p
        results[name] = metrics(test.goal.values, p)
    results["StatsBomb xG (benchmark)"] = metrics(test.goal.values, test.statsbomb_xg.values)
    base = np.full(len(test), train.goal.mean())
    results["Baseline (constant rate)"] = metrics(test.goal.values, base)
    pen_rate = pens[pens.week <= 28].goal.mean()
    results["penalty_xg"] = round(float(pen_rate), 3)
    results["n_train"], results["n_test"] = len(train), len(test)

    # Keep the model with the best test log loss, refit on the whole season for the scouting layer
    best_name = min(models, key=lambda k: results[k]["log_loss"])
    results["selected_model"] = best_name
    best = Pipeline(models[best_name].steps)
    best.fit(np_shots[X_cols], np_shots.goal)
    shots["xg"] = np.where(shots.shot_type == "Penalty", pen_rate,
                           best.predict_proba(shots[X_cols])[:, 1])
    shots.to_parquet(OUT / "shots_xg.parquet")

    # Permutation importance on the test set (model trained on train only)
    gb = Pipeline(models[best_name].steps)
    gb.fit(train[X_cols], train.goal)
    imp = permutation_importance(gb, test[X_cols], test.goal, scoring="neg_log_loss", n_repeats=5, random_state=0)
    importance = pd.Series(imp.importances_mean, index=X_cols).sort_values(ascending=False)
    results["feature_importance_logloss"] = importance.round(4).to_dict()

    json.dump(results, open(OUT / "xg_metrics.json", "w"), indent=2)
    print(json.dumps(results, indent=2))

    # Calibration plot
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in list(preds.items()) + [("StatsBomb xG", test.statsbomb_xg.values)]:
        frac, mean = calibration_curve(test.goal, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.plot([0, 0.7], [0, 0.7], "k--", lw=1)
    ax.set_xlabel("Predicted xG"); ax.set_ylabel("Observed goal rate")
    ax.set_title("xG calibration, Serie A 2015/16 (matchweeks 29-38)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "xg_calibration.png", dpi=150)

    # Shot map of xG surface (open play, foot, no pressure)
    xs, ys = np.meshgrid(np.linspace(90, 119.5, 60), np.linspace(18, 62, 80))
    grid = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel()})
    goal = np.array([120, 40])
    grid["distance"] = np.hypot(goal[0] - grid.x, goal[1] - grid.y)
    from extract import shot_angle
    grid["angle"] = [shot_angle(a, b) for a, b in zip(grid.x, grid.y)]
    grid = grid.assign(defenders_in_cone=1, gk_distance=grid.distance, gk_off_line=1.0,
                       under_pressure=0, first_time=0, one_on_one=0, is_header=0,
                       shot_type="Open Play", play_pattern="Regular Play", assist_type="Other pass",
                       technique="Normal")
    grid["y_abs"] = (grid.y - 40).abs()
    z = best.predict_proba(grid[X_cols])[:, 1].reshape(xs.shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    cs = ax.contourf(ys, xs, z, levels=15, cmap="viridis")
    ax.set_xlabel("Pitch width (StatsBomb y)"); ax.set_ylabel("Distance from own goal line (x)")
    ax.set_title("Modelled xG, open-play foot shot, 1 defender in cone")
    fig.colorbar(cs, label="xG"); fig.tight_layout(); fig.savefig(OUT / "xg_surface.png", dpi=150)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
