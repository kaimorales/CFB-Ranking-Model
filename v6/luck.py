"""Shrink volatile scoring events in an observed margin. See luck.md."""
import argparse
import csv
from functools import lru_cache
from math import exp, fsum, tanh
from pathlib import Path

from v2.evaluate import DATA, read

OUT = DATA / "luck"
OWN = {"Fumble Recovery (Own)", "Fumble Recovery (Own) Touchdown"}
LOST = {"Fumble Recovery (Opponent)", "Fumble Recovery (Opponent) Touchdown",
        "Fumble Return Touchdown"}
RETURNS = {"Interception Return Touchdown", "Fumble Recovery (Opponent) Touchdown",
           "Fumble Return Touchdown", "Punt Return Touchdown", "Kickoff Return Touchdown"}
KICKS = {"Field Goal Good", "Field Goal Missed"}
FLAGS = ["penalty_flag", "penalty_no_play", "penalty_negated_play", "two_point_attempt",
         "fake_fg", "fake_punt", "kickoff_onside"]
EVENT = ["game_id", "type.text", "start.team.id", "end.team.id", "scrimmage_play",
         "down", "yds_fg"]
COLUMNS = EVENT + FLAGS + ["period", "game_play_number"]
HEADER = ("game_id", "recovery", "returns", "kicking", "net")


def aggregate(raw, fixtures):
    """Return tuples of home-minus-away contributions for eligible games."""
    import pandas as pd

    clean = raw.loc[raw.game_id.isin(fixtures) & raw.period.between(1, 4)]
    clean = clean.loc[~clean[FLAGS].eq(True).any(axis=1)].copy()
    if clean.duplicated(["game_id", "game_play_number"]).any():
        raise ValueError("Duplicate play in event feed")
    # Some feeds store identifiers as strings.
    for key in ("start.team.id", "end.team.id"):
        clean[key] = pd.to_numeric(clean[key], errors="coerce")
    snaps = clean.loc[clean.scrimmage_play.eq(True) & clean.down.between(1, 4)]
    counts = snaps.groupby(["game_id", "start.team.id"]).size().to_dict()
    totals = {gid: [[], [], []] for gid, pair in fixtures.items()
              if all(counts.get((gid, tid), 0) >= 20 for tid in pair)}
    events = clean.loc[clean["type.text"].isin(OWN | LOST | RETURNS | KICKS), EVENT]
    for gid, kind, start, end, snap, down, distance in events.itertuples(index=False, name=None):
        if gid not in totals or pd.isna(start):
            continue
        home, away = fixtures[gid]
        if start not in (home, away):
            continue
        side = 1 if start == home else -1
        recoveries, returns, kicks = totals[gid]
        if kind in KICKS:
            if pd.notna(distance) and 15 <= distance <= 75:
                baseline = 1 / (1 + exp((distance - 48) / 8))
                kicks.append(side * 1.5 * ((kind == "Field Goal Good") - baseline))
            continue
        # Require the final possession to corroborate who recovered or returned.
        if pd.isna(end) or end != (start if kind in OWN else away if start == home else home):
            continue
        if kind in RETURNS:
            returns.append(-3 * side)
        if (kind in OWN | LOST and pd.notna(snap) and snap
                and pd.notna(down) and 1 <= down <= 3):
            recoveries.append(side * (1.5 if kind in OWN else -1.5))
    result = {}
    for gid, groups in sorted(totals.items()):
        parts = [round(fsum(values), 6) for values in groups]
        result[str(gid)] = (*parts, round(9 * tanh(fsum(parts) / 9), 6))
    return result


def _extract(path, games, teams):
    import pyarrow.parquet as pq

    fixtures = {int(g["id"]): tuple(int(teams[g[k]]["id"]) for k in ("home", "away"))
                for g in games}
    if not fixtures:
        return {}
    table = pq.read_table(path, columns=COLUMNS, filters=[("game_id", "in", list(fixtures))])
    return aggregate(table.to_pandas(), fixtures)


def from_games(path, games, teams):
    """Use only completed prior games in the supplied in-season schedule."""
    return {gid: parts[-1] for gid, parts in _extract(path, games, teams).items()}


@lru_cache(maxsize=16)
def load(year):
    """Game ID string to compressed points to subtract from the home margin."""
    with (OUT / f"{year}.csv").open(newline="") as f:
        return {row["game_id"]: float(row["net"]) for row in csv.DictReader(f)}


def build(year, cache):
    season = read(year)
    games = [g for week in season["weeks"] for g in week["games"]]
    rows = _extract(cache / f"{year}.parquet", games, season["teams"])
    if not rows:
        raise ValueError(f"No coverage for {year}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{year}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows((gid, *parts) for gid, parts in rows.items())
    load.cache_clear()
    print(year, len(rows), "of", len(games), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="*")
    parser.add_argument("--cache", type=Path, required=True, help="Directory of YEAR.parquet files")
    args = parser.parse_args()
    for y in args.years or range(2015, 2027):
        build(y, args.cache)
