# Serie A 2015/16: expected-goals model and recruitment profiling

A personal football analytics project built on [StatsBomb open data](https://github.com/statsbomb/open-data) (event data and shot freeze frames, all 380 matches of Serie A 2015/16).

It has two layers:

1. **An expected-goals (xG) model** built from scratch, with spatial features taken from the shot freeze frames.
2. **A recruitment layer** that turns event data into per-90 player profiles, position-group percentiles and role-based shortlists.

## 1. xG model

**Data:** 9,998 shots (951 goals). Penalties are given a fixed value: their conversion rate on the training set, 0.77.

**Features**
- Distance and shot angle (the opening between both posts).
- Number of defenders inside the shot cone (the triangle formed by the shot location and the two posts), from the freeze frame.
- Goalkeeper distance to the shooter, and how far the goalkeeper is off the line.
- Header flag, shot type, technique, play pattern, assist type (cross, through ball, cut-back), first time, one-on-one, under pressure.

**Validation:** time-based split. The model is trained on matchweeks 1-28 (7,267 shots) and tested on matchweeks 29-38 (2,610 shots, 230 goals). This mirrors how a club would use the model: train on the past, predict the rest of the season.

| Model (test set) | Log loss | Brier | ROC AUC | Sum of xG (230 goals) |
|---|---|---|---|---|
| Constant-rate baseline | 0.298 | 0.080 | 0.50 | 225.6 |
| Gradient boosting | 0.244 | 0.069 | 0.809 | 232.5 |
| **Logistic regression (selected)** | **0.234** | **0.066** | **0.825** | 235.9 |
| StatsBomb xG (industry benchmark) | 0.229 | 0.064 | 0.832 | 225.7 |

- Logistic regression beat gradient boosting on held-out data. With fewer than 10k shots, a well-specified linear model generalises better than a more flexible one.
- The model ends up close to StatsBomb's commercial xG. The gap is expected, because their model also uses information this one does not, such as body shape and shot height.
- Permutation importance (drop in test log loss): distance 0.092, angle 0.035, defenders in cone 0.012, header 0.012, goalkeeper off the line 0.008.
- Calibration is good across the range (`output/xg_calibration.png`).

## 2. Recruitment layer

Every outfield player with at least 900 minutes (314 players) gets per-90 metrics. Minutes are computed from lineup position spells, so substitutions are counted correctly.

**Per-90 metrics**
- Non-penalty xG, plus finishing (non-penalty goals minus npxG).
- xA: the xG of the shots a player sets up.
- Progressive passes and carries: actions that move the ball at least 25% closer to goal, starting outside the defensive third.
- Passes and carries into the box.
- Pressures in the opponent half.
- Ball recoveries and interceptions.

Percentiles are computed **within position groups** (CB, FB, CM, W, AM, FW), so a full-back is compared with full-backs. Four role scores (each the mean of four percentiles) produce shortlists: creative winger/AM, ball-progressing CM, pressing forward, attacking full-back.

**Sanity check:** the shortlists surface players who went on to bigger roles or transfers. Creative wingers: Mertens, Insigne, Keita Baldé. Ball-progressing CMs: Brozović, Pogba. Attacking full-backs: Alex Sandro, Lulić, Florenzi. At team level, the xG-difference table ranks Napoli and Juventus clearly first, as the real table did.

![Player profile example](output/player_profile_example.png)

## Files

| Path | Content |
|---|---|
| `src/extract.py` | Parses events, freeze frames and lineups: shots, progressive actions, minutes |
| `src/xg_model.py` | Training, time-based evaluation, calibration, xG surface |
| `src/scouting.py` | Per-90 profiles, percentiles, role shortlists, team xG table |
| `output/xg_metrics.json` | All model metrics |
| `output/player_profiles_seriea_1516.csv` | Full player table |
| `output/shortlists.json` | Top 8 per role |
| `output/team_xg_table.csv` | xG for/against per team |

## Run it

```bash
# download StatsBomb open data for competition 12, season 27 into data/ (matches, events, lineups)
pip install pandas numpy scikit-learn matplotlib pyarrow
python src/extract.py && python src/xg_model.py && python src/scouting.py
```

## Limits and next steps

- **Single season.** Percentiles describe 2015/16 Serie A only. The next step is several seasons, plus league-strength adjustment before comparing players across leagues.
- **No tracking data.** Pressing and off-ball movement are only approximated from on-ball events. With tracking data (for example SkillCorner) I would add pitch control and off-ball runs.
- **Simple xG.** Next: add a post-shot xG model to separate shot quality from finishing, and a possession-value model (xT or VAEP) to credit actions that do not end in a shot.
- **No age data.** For recruitment, the role scores should be combined with age, contract and minutes trend.

Data: StatsBomb open data, used under their [user agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
