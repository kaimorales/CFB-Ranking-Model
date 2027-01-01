"""One archived spread per game from SportsDataverse. See lines.md."""
import argparse
import csv
from functools import lru_cache
from math import isfinite
from pathlib import Path

from v2.evaluate import DATA, read

OUT = DATA / "lines"
COLUMNS = ["game_id", "homeTeamId", "awayTeamId", "gameSpreadAvailable",
           "homeFavorite", "gameSpread", "homeTeamSpread"]


def from_games(path, games, teams):
    """Positive margins favor the designated home team. Missing quotes are absent."""
    import pandas as pd
    import pyarrow.parquet as pq

    ids = {}
    for game in games:
        gid = int(game["id"])
        if gid in ids:
            raise ValueError(f"Repeated game {gid}")
        ids[gid] = tuple(int(teams[game[k]]["id"]) for k in ("home", "away"))
    if not ids:
        return {}
    table = pq.read_table(path, columns=COLUMNS, filters=[("game_id", "in", list(ids))])
    rows = table.to_pandas().drop_duplicates()
    if rows.game_id.duplicated().any():
        raise ValueError("Inconsistent per-game line metadata")
    result = {}
    for gid, h, a, available, favorite, magnitude, margin in rows.itertuples(index=False, name=None):
        if available is not True or pd.isna(h) or pd.isna(a):
            continue
        if (h, a) != ids[gid]:
            raise ValueError(f"Line team mismatch for {gid}")
        if (not isinstance(favorite, bool) or pd.isna(margin) or pd.isna(magnitude) or not isfinite(margin)
                or margin != (magnitude if favorite else -magnitude) or magnitude < 0):
            raise ValueError(f"Inconsistent spread for {gid}")
        result[str(gid)] = float(margin)
    return result


@lru_cache(maxsize=16)
def load(year):
    with (OUT / f"{year}.csv").open(newline="") as f:
        return {r["game"]: float(r["margin"]) for r in csv.DictReader(f)}


def build(year, cache):
    s = read(year)
    games = [g for w in s["weeks"] for g in w["games"]]
    values = from_games(cache / f"{year}.parquet", games, s["teams"])
    if not values:
        raise ValueError(f"No available spreads for {year}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{year}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["game", "margin"])
        writer.writerows(sorted(values.items()))
    load.cache_clear()
    print(year, len(values), "of", len(games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True, help="Directory with YEAR.parquet files")
    args = parser.parse_args()
    for y in range(2015, 2027):
        build(y, args.cache)
