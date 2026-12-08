"""Extract shots, progressive actions and minutes played from StatsBomb open data (Serie A 2015/16)."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)

GOAL = np.array([120.0, 40.0])
POST_L, POST_R = np.array([120.0, 36.0]), np.array([120.0, 44.0])


def shot_angle(x, y):
    """Opening angle (radians) between the two posts seen from the shot location."""
    a = np.array([x, y])
    v1, v2 = POST_L - a, POST_R - a
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.arccos(np.clip(cos, -1, 1)))


def in_triangle(p, a, b, c):
    """True if point p lies inside triangle abc (shot location + both posts)."""
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (neg and pos)


def minutes_from_lineups(match_id):
    """Minutes played per player using lineup position spells (from/to timestamps)."""
    rows = []
    for team in json.load(open(DATA / "lineups" / f"{match_id}.json")):
        for p in team["lineup"]:
            mins = 0.0
            for spell in p.get("positions", []):
                start = _ts(spell["from"])
                end = _ts(spell["to"]) if spell.get("to") else None
                if end is None:
                    end = 90.0 if spell.get("from_period", 1) <= 2 else 120.0
                mins += max(0.0, end - start)
            if mins > 0:
                pos = p["positions"][0]["position"] if p.get("positions") else None
                rows.append({"match_id": match_id, "team": team["team_name"], "player_id": p["player_id"],
                             "player": p["player_name"], "minutes": min(mins, 120.0), "first_position": pos})
    return rows


def _ts(t):
    """Lineup clocks are "MM:SS" (match clock, second half starts at 45:00)."""
    parts = [float(v) for v in t.split(":")]
    if len(parts) == 3:
        return parts[0] * 60 + parts[1] + parts[2] / 60
    return parts[0] + parts[1] / 60


def progressive(start, end):
    """Moves the ball at least 25% closer to the goal centre, starting outside the defensive third."""
    if start is None or end is None:
        return False
    d0 = math.dist(start[:2], GOAL)
    d1 = math.dist(end[:2], GOAL)
    return start[0] >= 40 and d1 <= 0.75 * d0 and end[0] > start[0]


def main():
    matches = json.load(open(DATA / "matches_seriea_1516.json"))
    meta = {m["match_id"]: {"match_date": m["match_date"], "week": m.get("match_week"),
                            "home": m["home_team"]["home_team_name"], "away": m["away_team"]["away_team_name"]}
            for m in matches}
    shots, actions, minutes = [], [], []
    for mid in meta:
        ev = json.load(open(DATA / "events" / f"{mid}.json"))
        by_id = {e["id"]: e for e in ev}
        minutes += minutes_from_lineups(mid)
        for e in ev:
            t = e["type"]["name"]
            if t == "Shot":
                s = e["shot"]
                x, y = e["location"]
                ff = s.get("freeze_frame", [])
                opp = [f for f in ff if not f["teammate"]]
                gk = [f for f in opp if f.get("position", {}).get("name") == "Goalkeeper"]
                tri = (np.array([x, y]), POST_L, POST_R)
                kp = by_id.get(s.get("key_pass_id")) if s.get("key_pass_id") else None
                shots.append({
                    "match_id": mid, "shot_id": e["id"], "team": e["team"]["name"],
                    "player_id": e["player"]["id"], "player": e["player"]["name"],
                    "minute": e["minute"], "x": x, "y": y,
                    "distance": float(np.linalg.norm(GOAL - np.array([x, y]))),
                    "angle": shot_angle(x, y),
                    "body_part": s["body_part"]["name"], "shot_type": s["type"]["name"],
                    "technique": s.get("technique", {}).get("name"),
                    "play_pattern": e["play_pattern"]["name"],
                    "under_pressure": bool(e.get("under_pressure", False)),
                    "first_time": bool(s.get("first_time", False)),
                    "one_on_one": bool(s.get("one_on_one", False)),
                    "defenders_in_cone": sum(in_triangle(f["location"], *tri) for f in opp if f not in gk),
                    "gk_distance": float(np.linalg.norm(np.array(gk[0]["location"]) - np.array([x, y]))) if gk else np.nan,
                    "gk_off_line": float(120 - gk[0]["location"][0]) if gk else np.nan,
                    "assist_type": (kp["pass"].get("cross") and "Cross") or (kp["pass"].get("through_ball") and "Through ball")
                    or (kp["pass"].get("cut_back") and "Cut back") or "Other pass" if kp and "pass" in kp else "None",
                    "key_pass_player_id": kp["player"]["id"] if kp else None,
                    "goal": int(s["outcome"]["name"] == "Goal"),
                    "statsbomb_xg": s["statsbomb_xg"],
                })
            elif t in ("Pass", "Carry"):
                if t == "Pass" and e["pass"].get("outcome"):
                    continue  # incomplete pass
                end = e["pass"]["end_location"] if t == "Pass" else e["carry"]["end_location"]
                actions.append({
                    "match_id": mid, "team": e["team"]["name"], "player_id": e["player"]["id"],
                    "player": e["player"]["name"], "type": t,
                    "progressive": progressive(e["location"], end),
                    "into_box": (end[0] >= 102 and 18 <= end[1] <= 62) and not (e["location"][0] >= 102 and 18 <= e["location"][1] <= 62),
                    "final_third_entry": end[0] >= 80 and e["location"][0] < 80,
                    "set_piece": t == "Pass" and e["pass"].get("type", {}).get("name") in ("Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"),
                })
            elif t in ("Pressure", "Ball Recovery", "Interception", "Duel"):
                actions.append({
                    "match_id": mid, "team": e["team"]["name"], "player_id": e["player"]["id"],
                    "player": e["player"]["name"], "type": t,
                    "progressive": False, "into_box": False, "final_third_entry": False, "set_piece": False,
                    "x": e["location"][0],
                    "won": t != "Duel" or e.get("duel", {}).get("outcome", {}).get("name") in ("Won", "Success In Play", "Success Out"),
                })
    shots = pd.DataFrame(shots)
    for k in ("match_date", "week"):
        shots[k] = shots.match_id.map(lambda m: meta[m][k])
    shots.to_parquet(OUT / "shots.parquet")
    pd.DataFrame(actions).to_parquet(OUT / "actions.parquet")
    pd.DataFrame(minutes).to_parquet(OUT / "minutes.parquet")
    print(f"{len(shots)} shots, {len(actions)} actions, {len(minutes)} player-match rows")


if __name__ == "__main__":
    main()
