"""Opponent-adjusted net yards per play. See efficiency.md for data and design."""
import argparse
import csv
from functools import lru_cache
from io import StringIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/"
          "download/espn_cfb_team_box/team_box_{}.csv")
# Official school box scores for empty ESPN rows (yards, plays). See efficiency.md.
CORRECTIONS = {
    "400868914": {"150": (189, 66), "349": (214, 54)},
    "401762521": {"2426": (272, 66), "349": (202, 44)},
}


def _compact(season, rows):
    boxes = {}
    for row in rows:
        key = row["game_id"], row["team_id"]
        if int(row["season"]) != season["year"] or key in boxes:
            raise ValueError(f"Wrong season or duplicate team box: {key}")
        boxes[key] = row
    for week in season["weeks"]:
        for game in week["games"]:
            gid = game["id"]
            result = [gid]
            for side in ("home", "away"):
                tid = season["teams"][game[side]]["id"]
                row = boxes[gid, tid]
                if row["home_away"] != side:
                    raise ValueError(f"Wrong team side: {gid}, {tid}")
                if gid in CORRECTIONS:
                    yards, plays = CORRECTIONS[gid][tid]
                else:
                    yards = int(row["totalYards"])
                    passes = int(row["completionAttempts"].split("/")[1])
                    plays = int(row["rushingAttempts"]) + passes
                if plays <= 0:
                    raise ValueError(f"No plays: {gid}, {tid}")
                result.extend((tid, yards, plays))
            yield result


def _path(year):
    return DATA / "efficiency" / f"{year}.csv"


def download(year):
    season = json.loads((DATA / "seasons" / f"{year}.json").read_text())
    with urlopen(SOURCE.format(year), timeout=45) as response:
        rows = csv.DictReader(StringIO(response.read().decode("utf-8-sig")))
        games = list(_compact(season, rows))
    path = _path(year)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["game", "home", "homeYards", "homePlays", "away", "awayYards", "awayPlays"])
        writer.writerows(games)
    _boxes.cache_clear()
    print(year, len(games), "FBS games")


@lru_cache(maxsize=16)
def _boxes(year):
    result = {}
    with _path(year).open(newline="") as file:
        rows = csv.reader(file)
        next(rows)
        for gid, home, hy, hp, away, ay, ap in rows:
            if gid in result or min(int(hp), int(ap)) <= 0:
                raise ValueError(f"Duplicate game or invalid play count: {gid}")
            result[gid] = home, away, int(hy) / int(hp) - int(ay) / int(ap)
    return result


def _net(boxes, teams, game):
    home, away, net = boxes[game["id"]]
    if (home, away) != (teams[game["home"]]["id"], teams[game["away"]]["id"]):
        raise ValueError(f"Mismatched box score: {game['id']}")
    return net


def enabled(season):
    """Coverage check only. ratings() independently selects its training weeks."""
    if not _path(season["year"]).exists():
        return False
    boxes = _boxes(season["year"])
    for week in season["weeks"]:
        for game in week["games"]:
            if game["id"] not in boxes:
                return False
            _net(boxes, season["teams"], game)
    return True


def ratings(season, through):
    """Neutral ratings in yards per play. Neither points nor polls enter the fit."""
    teams = season["teams"]
    index = {team: i for i, team in enumerate(sorted(teams, key=lambda t: teams[t]['id']))}
    boxes = _boxes(season["year"])
    # One team coefficient per school, plus one shared home-field coefficient.
    rows, targets = [], []
    for week in season["weeks"]:
        if week["week"] > through:
            continue
        for game in week["games"]:
            x = np.zeros(len(index) + 1)
            x[index[game["home"]]] = 1
            x[index[game["away"]]] = -1
            x[-1] = 0 if game["neutral"] else 1
            rows.append(x)
            targets.append(_net(boxes, teams, game))
    if not rows:
        return dict.fromkeys(index, 0.0)
    design = np.array(rows)
    matrix = design.T @ design + 3.0 * np.eye(design.shape[1])
    fit = np.linalg.solve(matrix, design.T @ targets)
    return {t: float(fit[index[t]]) for t in sorted(index, key=lambda t: -fit[index[t]])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download one team box CSV per season")
    parser.add_argument("years", nargs="*", type=int)
    args = parser.parse_args()
    for year in args.years or range(2016, 2027):
        download(year)
