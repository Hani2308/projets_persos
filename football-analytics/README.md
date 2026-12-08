# Serie A 2015/16: an xG model and a recruitment shortlist

I wanted to see how far you can get with free event data alone. [StatsBomb](https://github.com/statsbomb/open-data) released every match of Serie A 2015/16 (380 games, with freeze frames on every shot), so I built two things on top of it: an expected-goals model from scratch, and a scouting layer that ranks players by role.

## The xG model

There are 9,998 shots in the season, 951 of them goals. Penalties get a flat value (0.77, their conversion rate in the training weeks) because there's nothing to model there.

Features:
- distance to goal and the shot angle (how much of the goal mouth the shooter can see)
- how many defenders stand inside the triangle between the ball and the two posts, taken from the freeze frame
- where the keeper is: distance to the shooter, and how far off the line
- header or not, shot type, technique, play pattern, assist type (cross, through ball, cut-back), first time, one-on-one, under pressure

I split by time. The model trains on matchweeks 1-28 (7,267 shots) and is tested on 29-38 (2,610 shots, 230 goals). A random split would put shots from the same match on both sides, and a club only ever has the past to train on anyway.

| Model (test set) | Log loss | Brier | ROC AUC | Total xG (230 goals) |
|---|---|---|---|---|
| Constant rate | 0.298 | 0.080 | 0.50 | 225.6 |
| Gradient boosting | 0.244 | 0.069 | 0.809 | 232.5 |
| Logistic regression (kept) | 0.234 | 0.066 | 0.825 | 235.9 |
| StatsBomb's own xG | 0.229 | 0.064 | 0.832 | 225.7 |

I expected gradient boosting to win. It didn't. With under 10k shots, a logistic regression with sensible features generalises better than a model flexible enough to memorise. The gap to StatsBomb's commercial model is small, and most of it is explainable: their model knows body shape and shot height, mine doesn't.

Permutation importance (increase in test log loss when a feature is shuffled): distance 0.092, angle 0.035, defenders in the cone 0.012, header 0.012, keeper off the line 0.008. Calibration holds across the whole range, see `output/xg_calibration.png`.

## The recruitment layer

Every outfield player with 900+ minutes gets per-90 numbers, which leaves 314 players. Minutes are rebuilt from the lineup data with substitutions counted, so a player who comes on at 70' isn't credited with a full match.

The metrics:
- non-penalty xG, and finishing (non-penalty goals minus npxG)
- xA, the xG of the shots a player sets up
- progressive passes and carries (moving the ball at least 25% closer to goal, starting outside the defensive third)
- passes and carries into the box
- pressures in the opponent half
- ball recoveries and interceptions

Percentiles are computed inside position groups (CB, FB, CM, W, AM, FW). Comparing a full-back's progressive passes with a centre-forward's tells you nothing. Four role scores, each the average of four percentiles, give shortlists for a creative winger/AM, a ball-progressing midfielder, a pressing forward and an attacking full-back.

Did it pick sensible names? Creative wingers: Mertens, Insigne, Keita Baldé. Progressing midfielders: Brozović, Pogba. Attacking full-backs: Alex Sandro, Lulić, Florenzi. Several of them went on to bigger roles or transfers. At team level, the xG difference table puts Napoli and Juventus well clear of everyone else, which is how the season actually went.

![Player profile example](output/player_profile_example.png)

## Files

| Path | |
|---|---|
| `src/extract.py` | parses events, freeze frames and lineups: shots, progressive actions, minutes |
| `src/xg_model.py` | training, time-based evaluation, calibration, xG surface |
| `src/scouting.py` | per-90 profiles, percentiles, role shortlists, team xG table |
| `output/xg_metrics.json` | every model metric |
| `output/player_profiles_seriea_1516.csv` | the full player table |
| `output/shortlists.json` | top 8 per role |
| `output/team_xg_table.csv` | xG for and against, per team |

## Running it

```bash
# put StatsBomb open data for competition 12, season 27 into data/ (matches, events, lineups)
pip install pandas numpy scikit-learn matplotlib pyarrow
python src/extract.py && python src/xg_model.py && python src/scouting.py
```

## What's missing

One season only, so the percentiles describe 2015/16 Serie A and nothing else. Comparing players across leagues would need several seasons and a league-strength adjustment.

No tracking data either. Pressing and off-ball movement are inferred from on-ball events. With something like SkillCorner I'd add pitch control and off-ball runs.

The xG model stops at the shot. A post-shot model would separate chance quality from finishing, and a possession-value model (xT or VAEP) would give credit for passes that never end in a shot.

No ages or contracts. A real shortlist would weigh the role scores against those, and against the minutes trend.

Data: StatsBomb open data, under their [user agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
