"""Streamlit app: score a customer or a CSV, see why, and check the model's performance."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import CATEGORIES, ROOT  # noqa: E402
from src.explain import LABELS, VALUES_FR, format_reason  # noqa: E402
from src.score import (  # noqa: E402
    COST_CAMPAIGN,
    COST_LOSS,
    SUCCESS_RATE,
    best_threshold,
    load_model,
    score_frame,
    score_one,
)
from src.train import main as train_model  # noqa: E402

MODELS = ROOT / "models"
INK, GREY, LIGHT, BAND, WARM = "#1F2933", "#9AA5B1", "#E4E7EB", "#CBD2D9", "#C2410C"
PLOT = dict(margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", paper_bgcolor="white", font_color=INK)

st.set_page_config(page_title="Churn explainer", layout="wide")


@st.cache_resource
def model():
    return load_model()


@st.cache_data
def artefacts() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.Series]:
    metrics = json.loads((MODELS / "metrics.json").read_text())
    oof = pd.read_csv(MODELS / "oof.csv")
    test = pd.read_csv(MODELS / "test_pred.csv")
    shap_global = pd.read_csv(MODELS / "shap_global.csv", index_col=0)["mean_abs_shap"]
    return metrics, oof, test, shap_global


# Artefacts are not versioned: train on first launch (a few seconds), e.g. on Streamlit Cloud.
if not (MODELS / "model.joblib").exists():
    with st.spinner("Premier lancement : entraînement du modèle…"):
        train_model()

metrics, oof, test_pred, shap_global = artefacts()

# --- Sidebar: business costs drive the decision threshold ----------------------
with st.sidebar:
    st.subheader("Coût métier")
    cost_campaign = st.number_input("Coût d'une campagne (€)", 1.0, 10_000.0, COST_CAMPAIGN, step=10.0)
    cost_loss = st.number_input("Coût d'un client perdu (€)", 1.0, 100_000.0, COST_LOSS, step=50.0)
    success = st.slider(
        "Taux de succès de la campagne", 0.05, 1.0, SUCCESS_RATE, step=0.05, format="%.2f",
        help="Part des clients ciblés qui seraient partis et que la campagne retient.",
    )
    threshold = best_threshold(oof["y"].to_numpy(), oof["proba"].to_numpy(), cost_campaign, cost_loss, success)
    st.metric(
        "Seuil de décision", f"{threshold:.0%}",
        help="Risque à partir duquel une campagne coûte moins cher que le départ attendu. "
        "Calculé sur les prédictions hors-pli de la validation croisée.",
    )
    st.caption(f"{(oof['proba'] >= threshold).mean():.0%} des clients seraient ciblés.")

tab_one, tab_csv, tab_perf = st.tabs(["Un client", "Fichier CSV", "Performance du modèle"])


# --- Tab 1: one customer ---------------------------------------------------------
def bullet(proba: float) -> go.Figure:
    """Bullet graph: probability bar, threshold line, grey bands below/above threshold."""
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, x1=threshold, y0=-0.5, y1=0.5, fillcolor=LIGHT, line_width=0, layer="below")
    fig.add_shape(type="rect", x0=threshold, x1=1, y0=-0.5, y1=0.5, fillcolor=BAND, line_width=0, layer="below")
    fig.add_bar(x=[proba], y=[0], orientation="h", width=0.35, marker_color=WARM if proba >= threshold else INK,
                hovertemplate="Risque %{x:.0%}<extra></extra>")
    fig.add_shape(type="line", x0=threshold, x1=threshold, y0=-0.45, y1=0.45, line=dict(color=INK, width=3))
    fig.update_xaxes(range=[-0.005, 1.005], tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%", showgrid=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=110, showlegend=False, **{**PLOT, "margin": dict(l=0, r=10, t=10, b=30)})
    return fig


def reasons_chart(reasons) -> go.Figure:
    """Diverging bars in probability points: warm raises the risk, grey lowers it."""
    labels = [format_reason(r).rsplit(" (", 1)[0] for r in reasons][::-1]
    points = [r.points * 100 for r in reasons][::-1]
    fig = go.Figure(go.Bar(
        x=points, y=labels, orientation="h", marker_color=[WARM if p > 0 else GREY for p in points],
        text=[f"{p:+.0f} pts" for p in points], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:+.1f} points de risque<extra></extra>",
    ))
    pad = max(abs(p) for p in points) * 0.35
    fig.update_xaxes(range=[min(0, *points) - pad, max(0, *points) + pad], zeroline=True, zerolinecolor=INK,
                     showticklabels=False, showgrid=False)
    fig.update_yaxes(tickfont=dict(size=14))
    fig.update_layout(height=180, font_size=14, **PLOT)
    return fig


def pick(label: str, col: str, default: str):
    values = CATEGORIES[col]
    return st.selectbox(label, values, index=values.index(default), format_func=lambda v: VALUES_FR.get(v, v), key=col)


with tab_one:
    form, result = st.columns([2, 3], gap="large")
    with form:
        fr = LABELS["fr"]
        with st.expander("Compte", expanded=True):
            row = {
                "tenure": st.number_input(fr["tenure"], 0, 120, 5),
                "Contract": pick(fr["Contract"], "Contract", "Month-to-month"),
                "PaymentMethod": pick(fr["PaymentMethod"], "PaymentMethod", "Electronic check"),
                "PaperlessBilling": pick(fr["PaperlessBilling"], "PaperlessBilling", "Yes"),
                "MonthlyCharges": st.number_input(fr["MonthlyCharges"] + " ($)", 0.0, 200.0, 80.0, step=5.0),
            }
        with st.expander("Services"):
            row |= {
                "InternetService": pick(fr["InternetService"], "InternetService", "Fiber optic"),
                "PhoneService": pick(fr["PhoneService"], "PhoneService", "Yes"),
                "MultipleLines": pick(fr["MultipleLines"], "MultipleLines", "No"),
            }
            for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
                row[col] = pick(fr[col], col, "No")
        with st.expander("Profil"):
            row |= {col: pick(fr[col], col, d) for col, d in
                    [("gender", "Female"), ("SeniorCitizen", "0"), ("Partner", "No"), ("Dependents", "No")]}

    with result:
        out = score_one(model(), row, threshold)
        st.metric(
            "Probabilité de départ", f"{out['proba']:.0%}",
            delta=f"{(out['proba'] - threshold) * 100:+.0f} pts vs seuil", delta_color="inverse",
            help="Probabilité estimée que ce client parte. Le trait vertical du graphique est le seuil de décision.",
        )
        st.plotly_chart(bullet(out["proba"]), config={"displayModeBar": False})
        st.markdown("**Ce qui pèse sur ce risque**")
        st.plotly_chart(reasons_chart(out["reasons"]), config={"displayModeBar": False})
        with st.container(border=True):
            st.markdown(f"**Action suggérée** : {out['action']}")


# --- Tab 2: CSV scoring ----------------------------------------------------------
with tab_csv:
    upload = st.file_uploader("Fichier clients au format du dataset Telco", type="csv")
    use_sample = st.button("Essayer avec 50 clients de test")
    if use_sample:
        st.session_state["sample"] = True
    raw = pd.read_csv(upload) if upload else (
        pd.read_csv(MODELS / "test_sample.csv") if st.session_state.get("sample") else None
    )
    if raw is None:
        st.info("Déposez un CSV ou essayez l'échantillon pour classer les clients par risque.")
    else:
        try:
            scored = score_frame(model(), raw, threshold)
        except ValueError as err:
            st.error(f"Fichier incomplet. {err}. Le fichier doit reprendre les colonnes du dataset Telco.")
        else:
            n_risk = int(scored["at_risk"].sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Clients", len(scored))
            c2.metric("Au-dessus du seuil", n_risk)
            c3.metric("Budget de campagne", f"{n_risk * cost_campaign:,.0f} €".replace(",", " "))
            st.dataframe(
                scored, hide_index=True,
                column_config={
                    "customerID": "Client",
                    "churn_proba": st.column_config.ProgressColumn("Risque", format="percent", min_value=0, max_value=1),
                    "at_risk": st.column_config.CheckboxColumn("À cibler"),
                    "reason_1": "Raison principale",
                    "action": "Action",
                },
            )
            st.download_button("Exporter en CSV", scored.to_csv(index=False).encode(), "churn_scores.csv", "text/csv")


# --- Tab 3: model performance ------------------------------------------------------
with tab_perf:
    y, p = test_pred["y"].to_numpy(), test_pred["proba"].to_numpy()
    pred = p >= threshold
    tp, fp, fn, tn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    k1, k2, k3 = st.columns(3)
    k1.metric("ROC-AUC", f"{metrics['test']['roc_auc']:.3f}", help="Capacité à classer un partant avant un fidèle (0,5 = hasard).")
    k2.metric("PR-AUC", f"{metrics['test']['pr_auc']:.3f}", help="Précision moyenne sur la classe churn (26,5 % de base).")
    k3.metric("Recall churn", f"{tp / (tp + fn):.0%}", help="Part des partants réellement ciblés au seuil courant.")
    st.caption(f"Jeu de test : {len(y):,} clients jamais vus à l'entraînement. Modèle : régression logistique.".replace(",", " "))

    left, mid, right = st.columns(3, gap="large")
    with left:
        st.markdown("**Courbe ROC**")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=LIGHT, dash="dot"), hoverinfo="skip")
        fig.add_scatter(x=metrics["roc"]["fpr"], y=metrics["roc"]["tpr"], mode="lines", line=dict(color=INK, width=2),
                        hovertemplate="Faux positifs %{x:.0%}<br>Vrais positifs %{y:.0%}<extra></extra>")
        fig.update_xaxes(title="Taux de faux positifs", tickformat=".0%", tickvals=[0, 0.5, 1], range=[-0.01, 1.02], showgrid=False)
        fig.update_yaxes(title="Taux de vrais positifs", tickformat=".0%", tickvals=[0, 0.5, 1], range=[-0.01, 1.02], showgrid=False)
        fig.update_layout(height=300, showlegend=False, **PLOT)
        st.plotly_chart(fig, config={"displayModeBar": False})
    with mid:
        st.markdown(f"**Matrice de confusion au seuil {threshold:.0%}**")
        cm = np.array([[tn, fp], [fn, tp]])
        fig = go.Figure(go.Heatmap(
            # Only the missed churners (the costly error) get the warm tint.
            z=[[0, 0], [1, 0]], x=["Non ciblé", "Ciblé"], y=["Reste", "Part"], colorscale=[[0, "#F5F7FA"], [1, "#FBE1D3"]],
            xgap=2, ygap=2,
            showscale=False, text=cm, texttemplate="%{text}", textfont=dict(size=18, color=INK), hoverinfo="skip",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=300, **PLOT)
        st.plotly_chart(fig, config={"displayModeBar": False})
        st.caption(f"{fn} partants manqués, {fp} campagnes envoyées à des clients fidèles.")
    with right:
        st.markdown("**Variables les plus influentes**")
        top = shap_global.head(10)[::-1]
        fig = go.Figure(go.Bar(
            x=top.to_numpy(), y=[LABELS["fr"].get(f, f) for f in top.index], orientation="h", marker_color=GREY,
            hovertemplate="%{y}<br>Impact moyen %{x:.2f} (log-odds)<extra></extra>",
        ))
        fig.update_xaxes(showticklabels=False, showgrid=False)
        fig.update_layout(height=300, **PLOT)
        st.plotly_chart(fig, config={"displayModeBar": False})

    cv = pd.DataFrame({
        "Modèle": ["Régression logistique (retenue)", "LightGBM"],
        "ROC-AUC (CV)": [f"{metrics['cv'][k]['roc_auc'][0]:.3f} ± {metrics['cv'][k]['roc_auc'][1]:.3f}" for k in ("logreg", "lgbm")],
        "PR-AUC (CV)": [f"{metrics['cv'][k]['pr_auc'][0]:.3f} ± {metrics['cv'][k]['pr_auc'][1]:.3f}" for k in ("logreg", "lgbm")],
    })
    with st.expander("Pourquoi une régression logistique ?"):
        st.write("LightGBM ne fait pas mieux en validation croisée 5 plis : on garde le modèle le plus simple et le plus lisible.")
        st.dataframe(cv, hide_index=True)
