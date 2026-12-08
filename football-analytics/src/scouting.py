"""Player profiling for recruitment: per-90 metrics, position-group percentiles and a shortlist.

Uses the xG model from xg_model.py (shots_xg.parquet). Players need >= 900 minutes.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
MIN_MINUTES = 900

GROUPS = {
    "Goalkeeper": "GK",
    "Center Back": "CB", "Left Center Back": "CB", "Right Center Back": "CB",
    "Left Back": "FB", "Right Back": "FB", "Left Wing Back": "FB", "Right Wing Back": "FB",
    "Center Defensive Midfield": "CM", "Left Defensive Midfield": "CM", "Right Defensive Midfield": "CM",
    "Center Midfield": "CM", "Left Center Midfield": "CM", "Right Center Midfield": "CM",
    "Left Midfield": "W", "Right Midfield": "W", "Left Wing": "W", "Right Wing": "W",
    "Center Attacking Midfield": "AM", "Left Attacking Midfield": "AM", "Right Attacking Midfield": "AM",
    "Center Forward": "FW", "Left Center Forward": "FW", "Right Center Forward": "FW", "Secondary Striker": "FW",
}

METRICS = {
    "npxG_90": "Non-penalty xG",
    "np_goals_minus_xG_90": "Finishing (np goals - npxG)",
    "xA_90": "xA (xG of shots assisted)",
    "prog_passes_90": "Progressive passes",
    "prog_carries_90": "Progressive carries",
    "box_entries_90": "Passes/carries into the box",
    "pressures_opp_half_90": "Pressures in opp. half",
    "recoveries_90": "Ball recoveries + interceptions",
}


def main():
    shots = pd.read_parquet(OUT / "shots_xg.parquet")
    acts = pd.read_parquet(OUT / "actions.parquet")
    mins = pd.read_parquet(OUT / "minutes.parquet")

    played = mins.groupby(["player_id", "player"]).agg(minutes=("minutes", "sum"), team=("team", lambda s: s.mode()[0]),
                                                       matches=("match_id", "nunique")).reset_index()
    pos = mins.dropna(subset=["first_position"]).groupby("player_id").first_position.agg(lambda s: s.mode()[0])
    played["position"] = played.player_id.map(pos)
    played["group"] = played.position.map(GROUPS)

    np_shots = shots[shots.shot_type != "Penalty"]
    per = pd.DataFrame({
        "npxG": np_shots.groupby("player_id").xg.sum(),
        "np_goals": np_shots.groupby("player_id").goal.sum(),
        "shots": np_shots.groupby("player_id").size(),
        "xA": shots.dropna(subset=["key_pass_player_id"]).groupby("key_pass_player_id").xg.sum(),
    })
    op = acts[~acts.set_piece.fillna(False)]
    per["prog_passes"] = op[(op.type == "Pass") & op.progressive].groupby("player_id").size()
    per["prog_carries"] = op[(op.type == "Carry") & op.progressive].groupby("player_id").size()
    per["box_entries"] = op[op.type.isin(["Pass", "Carry"]) & op.into_box].groupby("player_id").size()
    per["pressures_opp_half"] = acts[(acts.type == "Pressure") & (acts.x >= 60)].groupby("player_id").size()
    per["recoveries"] = acts[acts.type.isin(["Ball Recovery", "Interception"]) & acts.won.fillna(True).astype(bool)].groupby("player_id").size()
    df = played.merge(per.fillna(0), left_on="player_id", right_index=True, how="left").fillna(0)
    df = df[(df.minutes >= MIN_MINUTES) & (df.group != "GK") & df.group.notna()].copy()

    f = 90 / df.minutes
    for c in ["npxG", "xA", "prog_passes", "prog_carries", "box_entries", "pressures_opp_half", "recoveries"]:
        df[f"{c}_90"] = df[c] * f
    df["np_goals_minus_xG_90"] = (df.np_goals - df.npxG) * f
    for m in METRICS:
        df[f"{m}_pct"] = df.groupby("group")[m].rank(pct=True) * 100

    # Role-based scores (mean of percentiles), used to build shortlists
    roles = {
        "Creative winger / AM": ["xA_90", "prog_carries_90", "box_entries_90", "npxG_90"],
        "Ball-progressing CM": ["prog_passes_90", "prog_carries_90", "recoveries_90", "pressures_opp_half_90"],
        "Pressing forward": ["npxG_90", "pressures_opp_half_90", "box_entries_90", "xA_90"],
        "Attacking full-back": ["prog_passes_90", "box_entries_90", "xA_90", "recoveries_90"],
    }
    role_groups = {"Creative winger / AM": ["W", "AM"], "Ball-progressing CM": ["CM"],
                   "Pressing forward": ["FW"], "Attacking full-back": ["FB"]}
    shortlists = {}
    for role, ms in roles.items():
        sub = df[df.group.isin(role_groups[role])].copy()
        sub["role_score"] = sub[[f"{m}_pct" for m in ms]].mean(axis=1)
        top = sub.sort_values("role_score", ascending=False).head(8)
        shortlists[role] = top[["player", "team", "minutes", "role_score"] + ms].round(2).to_dict("records")

    df.round(3).to_csv(OUT / "player_profiles_seriea_1516.csv", index=False)
    json.dump(shortlists, open(OUT / "shortlists.json", "w"), indent=2, ensure_ascii=False)

    # Team view: Atalanta 2015/16 xG for/against vs actual
    sh = shots.merge(pd.read_json(ROOT / "data" / "matches_seriea_1516.json")[["match_id"]], on="match_id")
    teams = shots.team.unique()
    team_rows = []
    for t in teams:
        mids = shots[shots.team == t].match_id.unique()
        s = shots[shots.match_id.isin(mids)]
        team_rows.append({"team": t, "xG_for": s[s.team == t].xg.sum(), "goals_for": s[s.team == t].goal.sum(),
                          "xG_against": s[s.team != t].xg.sum(), "goals_against": s[s.team != t].goal.sum()})
    teams_df = pd.DataFrame(team_rows)
    teams_df["xG_diff"] = teams_df.xG_for - teams_df.xG_against
    teams_df["goal_diff"] = teams_df.goals_for - teams_df.goals_against
    teams_df.sort_values("xG_diff", ascending=False).round(1).to_csv(OUT / "team_xg_table.csv", index=False)

    # Percentile bar chart for the top creative winger (one-page profile example)
    star = shortlists["Creative winger / AM"][0]["player"]
    row = df[df.player == star].iloc[0]
    vals = [row[f"{m}_pct"] for m in METRICS]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(list(METRICS.values())[::-1], vals[::-1], color="#1f4e9c")
    ax.set_xlim(0, 100); ax.set_xlabel(f"Percentile vs {row.group} with >= {MIN_MINUTES} min")
    ax.set_title(f"{star} ({row.team}), Serie A 2015/16")
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "player_profile_example.png", dpi=150)

    print(f"{len(df)} outfield players with >= {MIN_MINUTES} min")
    for role, rows in shortlists.items():
        print("\n" + role)
        for r in rows[:5]:
            print(f"  {r['player']:<35} {r['team']:<14} score={r['role_score']:.1f}")
    print(teams_df.sort_values("xG_diff", ascending=False).round(1).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
