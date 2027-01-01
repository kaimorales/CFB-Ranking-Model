"""Observed special-teams contributions in points, home minus away. See special.md."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from math import exp, fsum, tanh
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
PUNTS = {"Punt", "Punt Return", "Punt Return Touchdown", "Blocked Punt", "Blocked Punt Touchdown"}
KICKOFFS = {"Kickoff", "Kickoff Return (Offense)", "Kickoff Return Touchdown"}
FIELD_GOALS = {"Field Goal Good", "Field Goal Missed", "Blocked Field Goal",
               "Blocked Field Goal Touchdown", "Missed Field Goal Return",
               "Missed Field Goal Return Touchdown"}
FLAGS = ["penalty_flag", "penalty_no_play", "penalty_negated_play", "kickoff_onside", "fake_fg", "fake_punt"]
FIELDS = ["game_id", "type.text", "start.team.id", "end.team.id", "start.yardsToEndzone",
          "end.yardsToEndzone", "yds_fg"]
COLUMNS = FIELDS + ["period", "game_play_number"] + FLAGS


def value(kind, start, end, distance):
    """Contribution from the kicking team's perspective. All benchmarks are fixed."""
    if kind in FIELD_GOALS:
        if not 15 <= distance <= 75:
            return None
        expected = 1 / (1 + exp((distance - 48) / 8))
        return 1.5 * ((kind == "Field Goal Good") - expected)
    # The endpoint on a return TD can be reset to the ensuing PAT or kickoff.
    if kind.endswith("Touchdown"):
        end = 0
    elif not 1 <= end <= 99:
        return None
    if kind in KICKOFFS and start == 65:
        yards = end - 75
    elif kind in PUNTS and 25 <= start <= 99:
        yards = start + end - 100 - min(38, start - 12)
    else:
        return None
    return 0.045 * 25 * tanh(yards / 25)


def aggregate(raw, season):
    """Calculate only games listed in season, which must contain completed games only."""
    import pandas as pd
    ids = {name: int(team["id"]) for name, team in season["teams"].items()}
    fixtures = {int(g["id"]): (ids[g["home"]], ids[g["away"]])
                for week in season["weeks"] for g in week["games"]}
    selected = (raw.game_id.isin(fixtures) & raw.period.between(1, 4)
                & raw["type.text"].isin(PUNTS | KICKOFFS | FIELD_GOALS))
    kicks = raw.loc[selected]
    kicks = kicks.loc[~kicks[FLAGS].eq(True).any(axis=1)].copy()
    # In 2016 the feed uses string team IDs.
    for col in ("start.team.id", "end.team.id"):
        kicks[col] = pd.to_numeric(kicks[col], errors="coerce")
    if kicks.duplicated(["game_id", "game_play_number"]).any():
        raise ValueError("Duplicate special-teams play")
    totals = defaultdict(lambda: ([], []))
    for gid, kind, kicking, receiving, start, end, distance in kicks[FIELDS].itertuples(index=False, name=None):
        home, away = fixtures[gid]
        if kicking not in (home, away):
            continue
        if kind not in FIELD_GOALS and receiving != (away if kicking == home else home):
            continue
        points = value(kind, start, end, distance)
        if points is not None:
            totals[gid][int(kicking == away)].append(points)
    # Require observations from both teams. A missing feed is not a tie.
    return {str(gid): round(6 * tanh((fsum(h) - fsum(a)) / 6), 6)
            for gid, (h, a) in sorted(totals.items()) if min(len(h), len(a)) >= 2}


def read(path, season):
    """Extract from a local season or partial-season SportsDataverse Parquet."""
    import pyarrow.parquet as pq
    raw = pq.read_table(path, columns=COLUMNS).to_pandas()
    return aggregate(raw, season)


@lru_cache(maxsize=16)
def load(year):
    """Observed signed game values. Select only completed prior weeks when fitting."""
    return json.loads((DATA / "special" / f"{year}.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="*")
    parser.add_argument("--cache", type=Path, required=True, help="Directory of YEAR.parquet files")
    args = parser.parse_args()
    (DATA / "special").mkdir(parents=True, exist_ok=True)
    for y in args.years or range(2015, 2027):
        schedule = json.loads((DATA / "seasons" / f"{y}.json").read_text())
        values = read(args.cache / f"{y}.parquet", schedule)
        if not values:
            raise ValueError(f"No observations for {y}")
        (DATA / "special" / f"{y}.json").write_text(json.dumps(values, separators=(",", ":")) + "\n")
        print(y, len(values), "games")
