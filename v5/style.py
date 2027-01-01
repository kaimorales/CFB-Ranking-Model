"""Observed rush/dropback splits by game. Rebuild with python -m v5.style."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from shutil import copyfileobj

from v2.evaluate import read
from v3.plays import DATA, SOURCE, COLUMNS as BASE

COLUMNS = BASE + ["rush", "pass", "sack", "pos_score_diff_start"]
OUT = DATA / "style"
KEY = ["game_id", "pos_team_id"]


def aggregate(raw, expected):
    """Only use observed regulation snaps against scheduled FBS opponents."""
    eligible = (
        raw.game_id.isin(expected) & raw.period.between(1, 4) & raw.scrimmage_play &
        raw.down.between(1, 4) & (raw.distance > 0) & raw.statYardage.notna() &
        raw["start.yardsToEndzone"].between(1, 99) &
        ~raw.penalty_no_play.eq(True) & ~raw.penalty_negated_play.eq(True) &
        ~raw.kneel_down.eq(True) & raw.qb_spike.eq(0) & ~raw.two_point_attempt.eq(True) &
        ~raw["type.text"].str.contains("Punt|Penalty|Two Point|2pt|Unknown", na=True))
    # A sack or interception belongs to the passing game even when marked as a rush.
    passing = raw[["pass", "sack", "int"]].eq(True).any(axis=1)
    x = raw.loc[eligible & (raw.rush.eq(True) | passing)].copy()
    drop = passing.loc[x.index]
    run = ~drop
    turnover = x[["is_pos_team_turnover", "int", "fumble_lost"]].eq(True).any(axis=1)
    # Turnover statYardage can represent the opponent's return.
    gain = x.statYardage.mask(turnover, 0)
    capped = gain.clip(-10, 20)
    threshold = x.down.map({1: 5, 2: 7, 3: 10, 4: 10})
    success = ~turnover & (10 * gain >= threshold * x.distance)
    early = (x.down <= 2) & (x.pos_score_diff_start.abs() <= 14)
    late = x.down >= 3
    stats = x[KEY].assign(
        rushes=run, dropbacks=drop, sacks=x.sack.eq(True),
        early_plays=early, early_runs=run & early, late_plays=late, late_runs=run & late,
        rush_yards=capped * run, pass_yards=capped * drop,
        rush_wins=success & run, pass_wins=success & drop,
        rush_big=run & (gain >= 12), pass_big=drop & (gain >= 20))
    # As in v3, a drive shared by both offenses is ambiguous.
    single = x.groupby(["game_id", "drive.id"]).pos_team_id.transform("nunique").eq(1)
    valid = single & x["drive.yards"].between(-99, 99) & x["drive.result"].notna()
    valid &= ~x["drive.result"].isin(["UNKNOWN", "Not provided", "KICKOFF"])
    drives = x.loc[valid].groupby(KEY)["drive.id"].nunique().rename("drives")
    totals = stats.groupby(KEY).sum().join(drives, how="inner").reset_index().astype(int)
    enough = ((totals.rushes + totals.dropbacks >= 20) & (totals.drives >= 4) &
              (totals[["rushes", "dropbacks", "early_plays", "late_plays"]] > 0).all(axis=1))
    valid = totals.loc[enough]
    pair = valid.groupby("game_id").pos_team_id.agg(set)
    keep = [gid for gid, teams in pair.items() if teams == expected[gid]]
    return valid.loc[valid.game_id.isin(keep)]


def _rates(rows):
    result = {}
    for row in rows:
        gid, tid = str(row["game_id"]), str(row["pos_team_id"])
        pair = result.setdefault(gid, {})
        if tid in pair:
            raise ValueError(f"Duplicate offense: {gid} / {tid}")
        s = {k: int(v) for k, v in row.items() if k not in KEY}
        r, p = s["rushes"], s["dropbacks"]
        pair[tid] = dict(
            plays=r + p, drives=s["drives"], rushes=r, dropbacks=p,
            early_plays=s["early_plays"], late_plays=s["late_plays"],
            rush_rate=s["early_runs"] / s["early_plays"],
            late_rush_rate=s["late_runs"] / s["late_plays"],
            rush_ypp=s["rush_yards"] / r, pass_ypp=s["pass_yards"] / p,
            rush_success=s["rush_wins"] / r, pass_success=s["pass_wins"] / p,
            sack_rate=s["sacks"] / p, rush_explosive=s["rush_big"] / r,
            pass_explosive=s["pass_big"] / p)
    if any(len(t) != 2 for t in result.values()):
        raise ValueError("Expected two offenses per game")
    return result


@lru_cache(maxsize=16)
def load(year):
    """Game ID -> team ID -> observed offense. Treat the cached mapping as read-only."""
    with (OUT / f"{year}.csv").open(newline="") as file:
        return _rates(csv.DictReader(file))


def _extract(path, games, teams):
    import pyarrow.parquet as pq

    expected = {int(g["id"]): {int(teams[g[side]]["id"]) for side in ("home", "away")}
                for g in games}
    table = pq.read_table(path, columns=COLUMNS, filters=[("game_id", "in", list(expected))])
    return aggregate(table.to_pandas(), expected)


def from_games(path, games, teams):
    """In-season API. Pass the Parquet path, prior completed games, and team mapping."""
    games = list(games)
    if not games:
        return {}
    return _rates(_extract(path, games, teams).to_dict("records"))


def build(year, cache):
    season = read(year)
    games = [g for week in season["weeks"] for g in week["games"]]
    path = cache / f"{year}.parquet"
    if not path.exists():
        with urlopen(SOURCE.format(year), timeout=120) as source, path.with_suffix(".part").open("wb") as out:
            copyfileobj(source, out)
        path.with_suffix(".part").replace(path)
    result = _extract(path, games, season["teams"])
    OUT.mkdir(exist_ok=True, parents=True)
    result.to_csv(OUT / f"{year}.csv", index=False, lineterminator="\n")
    load.cache_clear()
    print(year, len(result) // 2, "of", len(games), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="*")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        cache.mkdir(parents=True, exist_ok=True)
        for year in args.years or range(2015, 2027):
            build(year, cache)
