# churn-explainer

**Live demo / Démo en ligne : [open the app / ouvrir l'app](https://churn-explainer-z7znascunlmzuxdxvzqz3c.streamlit.app/)**

[English](#english) · [Français](#français)

![App demo](docs/app.gif)

## English

**Which telecom customers are about to leave, why, and is it worth calling them?**
For each customer, the model gives a churn probability, the three factors that drive it
(SHAP, in probability points) and a retention action. A decision threshold set by a simple business cost
decides who gets a retention campaign.

### Results (test set, 1,409 customers never seen in training)

| Metric | Value |
|---|---|
| ROC-AUC | 0.839 |
| PR-AUC (base rate 26.5 %) | 0.630 |
| Churn recall at the cost-based threshold (33 %) | 71 % |
| Customers targeted | 35 % |
| Expected cost vs. no campaign | 171,750 € vs. 187,000 € (−8 %) |

Costs: a campaign costs 50 €, a lost customer 500 €, and a campaign retains 30 % of targeted churners.
All three are adjustable in the app, and the threshold updates live.

### Modelling choices

- **Logistic regression ships, LightGBM does not.** In 5-fold stratified cross-validation, LightGBM
  (ROC-AUC 0.843 ± 0.011) does not beat the baseline (0.845 ± 0.012), so the simpler, more readable model wins.
- **Threshold from a business cost, not 0.5.** It minimises expected cost on out-of-fold predictions,
  so the test set is never used to tune it. It lands near the break-even risk: 50 / (0.3 × 500) = 33 %.
- **No resampling.** The 26.5 % imbalance is handled by the threshold, not by distorting the data.
- **Explanations per original column.** SHAP values of one-hot columns are summed back to their variable
  and shown as probability points: `p − sigmoid(logit − φ)`.
- **`TotalCharges` is cleaned but not used.** It is ≈ tenure × monthly charges; keeping it split explanations
  into opposite signs (one customer: tenure +42 pts, total charges −14 pts) for −0.001 ROC-AUC.

### Run it

Python 3.11+, ideally in a virtual environment:

```bash
make install   # pinned dependencies
make train     # ~2 s: cross-validation, threshold, model and artefacts in models/
make app       # Streamlit on http://localhost:8501
```

`make test` runs the 24 tests (data cleaning, cost and threshold, explanations, scoring).
The app also trains the model on first launch if `models/` is empty, so `make train` is optional.

Windows, without `make`:

```powershell
py -3.12 -m venv .venv; .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app/app.py
```

### Project layout

```
data/raw/telco_churn.csv   IBM sample dataset (fictional customers)
notebooks/01_eda.ipynb     exploration: 6 charts, one finding each
src/data.py                loading, cleaning, preprocessing
src/train.py               cross-validation, threshold, final model
src/explain.py             SHAP, global and per customer
src/score.py               business cost, scoring, retention rules
app/app.py                 Streamlit app: one customer, CSV scoring, model performance
tests/                     pytest
```

### Limits

- **Fictional data**: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), 7,043 customers of an imaginary Californian operator.
- **Assumed costs and success rate**: in real life they come from past campaigns, ideally an A/B test.
- **Retention actions are hand-written rules**, not a measured uplift: the data holds no campaign history.
- **Explanations are associations, not causes**: a monthly contract raises the risk; switching it does not guarantee the customer stays.
- **No probability calibration check, no monitoring, no API**: out of scope for this version.

---

## Français

**Quels clients télécom vont partir, pourquoi, et est-ce rentable de les appeler ?**
Pour chaque client, le modèle donne une probabilité de départ, les trois facteurs qui la portent
(SHAP, en points de probabilité) et une action de rétention. Un seuil de décision fixé par un coût métier simple
décide qui reçoit une campagne.

### Résultats (jeu de test, 1 409 clients jamais vus à l'entraînement)

| Métrique | Valeur |
|---|---|
| ROC-AUC | 0,839 |
| PR-AUC (taux de base 26,5 %) | 0,630 |
| Recall churn au seuil métier (33 %) | 71 % |
| Clients ciblés | 35 % |
| Coût attendu vs sans campagne | 171 750 € vs 187 000 € (−8 %) |

Coûts : une campagne coûte 50 €, un client perdu 500 €, et la campagne retient 30 % des partants ciblés.
Les trois se règlent dans l'app, et le seuil se met à jour en direct.

### Choix de modélisation

- **La régression logistique est retenue, pas LightGBM.** En validation croisée stratifiée 5 plis, LightGBM
  (ROC-AUC 0,843 ± 0,011) ne bat pas la baseline (0,845 ± 0,012) : le modèle le plus simple et le plus lisible gagne.
- **Seuil fixé par un coût métier, pas à 0,5.** Il minimise le coût attendu sur les prédictions hors-pli :
  le test ne sert jamais à le régler. Il tombe près du risque d'équilibre : 50 / (0,3 × 500) = 33 %.
- **Pas de rééchantillonnage.** Le déséquilibre (26,5 %) est géré par le seuil, sans déformer les données.
- **Explications par variable d'origine.** Les valeurs SHAP des colonnes one-hot sont regroupées par variable
  et affichées en points de probabilité : `p − sigmoid(logit − φ)`.
- **`TotalCharges` est nettoyée mais pas utilisée.** Elle vaut ≈ ancienneté × facture mensuelle ; la garder
  donnait des explications de signes opposés (pour un client : ancienneté +42 pts, total facturé −14 pts) pour −0,001 de ROC-AUC.

### Lancer le projet

Python 3.11+, idéalement dans un environnement virtuel :

```bash
make install   # dépendances épinglées
make train     # ~2 s : validation croisée, seuil, modèle et artefacts dans models/
make app       # Streamlit sur http://localhost:8501
```

`make test` lance les 24 tests (nettoyage, coût et seuil, explications, scoring).
L'app entraîne aussi le modèle au premier lancement si `models/` est vide : `make train` est donc facultatif.

Sous Windows, sans `make` :

```powershell
py -3.12 -m venv .venv; .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app/app.py
```

### Limites

- **Données fictives** : [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), 7 043 clients d'un opérateur californien imaginaire.
- **Coûts et taux de succès supposés** : en réalité, ils viennent de campagnes passées, idéalement d'un test A/B.
- **Les actions de rétention sont des règles écrites à la main**, pas un uplift mesuré : les données ne contiennent aucun historique de campagne.
- **Les explications sont des associations, pas des causes** : un contrat mensuel augmente le risque, mais changer de contrat ne garantit pas que le client reste.
- **Pas de vérification de calibration, pas de suivi en production, pas d'API** : hors périmètre de cette version.
