# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==27.0.0"]
# ///
"""Extract observed offensive player stats by game. See players.md."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/"
          "download/espn_cfb_player_box/player_box_{}.parquet")
COLUMNS = ["season", "game_id", "team_id", "athlete_id", "category",
           "completions/passingAttempts", "passingYards", "passingTouchdowns",
           "interceptions", "rushingAttempts", "receptions"]
STATS = ("attempts", "completions", "pass_yards", "pass_td", "interceptions",
         "rush_attempts", "receptions")
HEADER = ("game_id", "team_id", "athlete_id", *STATS)


def _complete(pair):
    # A run-only offense is possible. Receptions without pass attempts
    # indicate missing passers. Do not invent a QB or a team mean.
    if len(pair) != 2:
        return False
    for players in pair.values():
        att = sum(p["attempts"] for p in players.values())
        rush = sum(p["rush_attempts"] for p in players.values())
        if not att + rush or att < sum(p["receptions"] for p in players.values()):
            return False
    return True


def _validate(stats):
    return (all(stats[k] >= 0 for k in STATS if k != "pass_yards") and
            stats["completions"] + stats["interceptions"] <= stats["attempts"] and
            stats["pass_td"] <= stats["completions"])


def aggregate(year, rows, expected):
    """Merge passing, rushing and receiving lines for an explicit set of games."""
    result, seen = {}, set()
    for row in rows:
        game, team = str(row["game_id"]), str(row["team_id"])
        kind = row["category"]
        if game not in expected or kind not in {"passing", "rushing", "receiving"}:
            continue
        if int(row["season"]) != year or team not in expected[game]:
            raise ValueError(f"Unexpected participant in {year} game {game}")
        if not row["athlete_id"] or int(row["athlete_id"]) <= 0:
            continue  # Team totals and unattributed plays are not individuals.
        athlete = str(row["athlete_id"])
        key = (game, athlete, kind)
        if key in seen:
            raise ValueError(f"Repeated stat line: {key}")
        seen.add(key)
        pair = result.setdefault(game, {})
        players = pair.setdefault(team, {})
        stats = players.setdefault(athlete, dict.fromkeys(STATS, 0))
        if kind == "passing":
            made, attempts = map(int, row["completions/passingAttempts"].split("/"))
            stats.update(attempts=attempts, completions=made, pass_yards=int(row["passingYards"]),
                         pass_td=int(row["passingTouchdowns"]), interceptions=int(row["interceptions"]))
        elif kind == "rushing":
            stats["rush_attempts"] = int(row["rushingAttempts"])
        else:
            stats["receptions"] = int(row["receptions"])
        if not _validate(stats):
            raise ValueError(f"Invalid counts: {key}")
    for game, pair in result.items():
        if len(pair) == 2:
            left, right = pair.values()
            if left.keys() & right.keys():
                raise ValueError(f"Athlete appears on both sides of {game}")
    # Match the CSV reader's order, including deterministic ties for most attempts.
    return {gid: {team: dict(sorted(players.items())) for team, players in sorted(pair.items())}
            for gid, pair in sorted(result.items()) if _complete(pair)}


def from_games(year, games, teams, cache=None):
    """Build in memory for completed FBS games only. The caller supplies the cutoff."""
    import pyarrow.parquet as pq

    expected = {}
    for game in games:
        gid = str(game["id"])
        if gid in expected:
            raise ValueError(f"Duplicate game: {gid}")
        expected[gid] = {str(teams[game[side]]["id"]) for side in ("home", "away")}
    if not expected:
        return {}
    with TemporaryDirectory() as temp:
        directory = Path(cache or temp)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{year}.parquet"
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urlopen(SOURCE.format(year), timeout=60) as source, tmp.open("wb") as output:
                copyfileobj(source, output)
            tmp.replace(path)
        # Keep names and QBR out of the extraction. Filter to the permitted
        # schedule before conversion to Python objects.
        table = pq.read_table(path, columns=COLUMNS, filters=[
            ("game_id", "in", [int(g) for g in expected]),
            ("category", "in", ["passing", "rushing", "receiving"])])
        return aggregate(year, table.to_pylist(), expected)


def save(games, path):
    """Canonical row order with no embedded file name or time stamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as dest, gzip.GzipFile(
        filename="", mode="wb", fileobj=dest, mtime=0, compresslevel=9
    ) as zipped, TextIOWrapper(zipped, encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for game, pair in sorted(games.items()):
            for team, players in sorted(pair.items()):
                for athlete, stats in sorted(players.items()):
                    writer.writerow([game, team, athlete, *(stats[k] for k in STATS)])
    load.cache_clear()


@lru_cache(maxsize=16)
def load(year):
    """Return read-only-by-convention game -> team -> athlete -> integer statistics."""
    result = {}
    with gzip.open(DATA / "players" / f"{year}.csv.gz", "rt", encoding="ascii", newline="") as source:
        reader = csv.reader(source)
        if tuple(next(reader)) != HEADER:
            raise ValueError(f"Unexpected player columns for {year}")
        for game, team, athlete, *values in reader:
            players = result.setdefault(game, {}).setdefault(team, {})
            stats = dict(zip(STATS, map(int, values), strict=True))
            if athlete in players or int(athlete) <= 0 or not _validate(stats):
                raise ValueError(f"Bad player row in {year} game {game}")
            players[athlete] = stats
    if any(not _complete(pair) for pair in result.values()):
        raise ValueError(f"Incomplete player game in {year}")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="*", type=int)
    parser.add_argument("--cache", type=Path, help="Optional directory for raw annual player boxes")
    args = parser.parse_args()
    for year in args.years or range(2014, 2027):
        folder = "prior" if year == 2014 else "seasons"
        season = json.loads((DATA / folder / f"{year}.json").read_text())
        games = [g for w in season["weeks"] for g in w["games"]]
        boxes = from_games(year, games, season["teams"], args.cache)
        save(boxes, DATA / "players" / f"{year}.csv.gz")
        print(year, len(boxes), "of", len(games), "games", flush=True)
