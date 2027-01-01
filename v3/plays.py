# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==27.0.0", "pandas==3.1.2"]
# ///
"""Observed regular-season offense by ESPN game and team. See plays.md."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/"
          "download/espn_cfb_pbp/play_by_play_{}.parquet")
COLUMNS = [
    "game_id", "pos_team_id", "game_play_number", "period", "down", "distance",
    "start.yardsToEndzone", "statYardage", "type.text", "scrimmage_play",
    "penalty_no_play", "penalty_negated_play", "kneel_down", "qb_spike",
    "two_point_attempt", "is_pos_team_turnover", "int", "fumble_lost",
    "drive.id", "drive.yards", "drive.result",
]
KEYS = ["game_id", "pos_team_id"]


def aggregate(raw, teams_by_game):
    """Return integer numerators for both offenses or omit the game."""

    # Use a narrow allowlist of observed fields. No model-derived values.
    selected = (
        raw.game_id.isin(teams_by_game) & raw.period.between(1, 4) &
        raw.scrimmage_play & raw.down.between(1, 4) & (raw.distance > 0) &
        raw["start.yardsToEndzone"].between(1, 99) & raw.statYardage.notna() &
        ~raw.penalty_no_play.eq(True) & ~raw.penalty_negated_play.eq(True) &
        ~raw.kneel_down.eq(True) & raw.qb_spike.eq(0) & ~raw.two_point_attempt.eq(True) &
        ~raw["type.text"].str.contains("Punt|Penalty|Two Point|2pt|Unknown", na=True)
    )
    plays = raw.loc[selected].sort_values(["game_id", "game_play_number"]).copy()
    # ESPN's statYardage on a turnover can include *return* yards.
    lost = plays[["is_pos_team_turnover", "int", "fumble_lost"]].eq(True).any(axis=1)
    yards = plays.statYardage.mask(lost, 0)
    threshold = plays.down.map({1: 5, 2: 7, 3: 10, 4: 10})
    plays["success"] = (~lost) & (10 * yards >= threshold * plays.distance)
    plays["capped"] = yards.clip(-10, 20)
    plays["opportunity"] = plays["start.yardsToEndzone"] <= 40
    counts = plays.groupby(KEYS).agg(plays=("success", "size"), successes=("success", "sum"),
                                    cappedYards=("capped", "sum"))
    # Each drive repeats on every snap. Count it once and avoid awarding
    # defensive touchdowns (e.g., INT TD) to the team that turned it over.
    # A few feed IDs span both offenses. Keep the individually attributed
    # snaps, but omit those ambiguous possessions from all drive averages.
    single = plays.groupby(["game_id", "drive.id"]).pos_team_id.transform("nunique").eq(1)
    drives = plays.loc[single].groupby(KEYS + ["drive.id"]).agg(
        start=("start.yardsToEndzone", "first"), yards=("drive.yards", "first"),
        result=("drive.result", "first"), opportunity=("opportunity", "any"))
    drives = drives.loc[~drives.result.isin(["UNKNOWN", "Not provided", "KICKOFF"]) &
                        drives.yards.between(-99, 99) & drives.result.notna()].copy()
    drives["points"] = drives.result.map({"TD": 7, "FG": 3}).fillna(0).astype(int)
    drives["opportunity"] |= drives.points > 0
    totals = drives.groupby(level=KEYS).agg(
        drives=("start", "size"), driveYards=("yards", "sum"), starts=("start", "sum"),
        opportunities=("opportunity", "sum"), points=("points", "sum"))
    rows = counts.join(totals, how="inner").astype(int).reset_index()
    # Skip partial feeds and require the two ESPN team IDs to match exactly.
    rows = rows.loc[(rows.plays >= 20) & (rows.drives >= 4)]
    pairs = rows.groupby("game_id").pos_team_id.agg(set)
    complete = [gid for gid, ids in pairs.items() if teams_by_game[gid] == ids]
    return rows.loc[rows.game_id.isin(complete)].astype(int)


def build(year, cache):
    import pyarrow.parquet as pq

    path = cache / f"{year}.parquet"
    if not path.exists():
        with urlopen(SOURCE.format(year), timeout=120) as response, path.with_suffix(".tmp").open("wb") as out:
            copyfileobj(response, out)
        path.with_suffix(".tmp").replace(path)
    season = json.loads((DATA / "seasons" / f"{year}.json").read_text())
    ids = {t: int(v["id"]) for t, v in season["teams"].items()}
    games = {int(g["id"]): {ids[g["home"]], ids[g["away"]]}
             for w in season["weeks"] for g in w["games"]}
    result = aggregate(pq.read_table(path, columns=COLUMNS).to_pandas(), games)
    destination = DATA / "plays" / f"{year}.csv"
    destination.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(destination, index=False, lineterminator="\n")
    load.cache_clear()
    print(year, len(result) // 2, "of", len(games), "games,", result.plays.sum(),
          "plays,", result.drives.sum(), "drives", flush=True)


@lru_cache(maxsize=16)
def load(year):
    """Observed statistics by game ID then team ID (strings). Treat as read-only."""
    with (DATA / "plays" / f"{year}.csv").open(newline="") as file:
        return read_csv(file)


def read_csv(file):
    result = {}
    for row in csv.DictReader(file):
        pair = result.setdefault(row["game_id"], {})
        team = row["pos_team_id"]
        if team in pair:
            raise ValueError(f"Duplicate offense in play data: {row}")
        n, d = int(row["plays"]), int(row["drives"])
        pair[team] = dict(
            plays=n, success=int(row["successes"]) / n, capped_ypp=int(row["cappedYards"]) / n,
            drives=d, yards_per_drive=int(row["driveYards"]) / d,
            opportunities=int(row["opportunities"]) / d,
            points_per_drive=int(row["points"]) / d,
            start_yards_to_goal=int(row["starts"]) / d)
    if any(len(pair) != 2 for pair in result.values()):
        raise ValueError("Incomplete game in play data")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="*")
    parser.add_argument("--cache", type=Path, help="optional directory to keep raw season files")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        cache.mkdir(parents=True, exist_ok=True)
        for year in args.years or range(2015, 2027):
            build(year, cache)
