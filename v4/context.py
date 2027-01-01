"""Down-and-distance success above expectation valued with earlier drives."""

import argparse
import csv
from functools import lru_cache
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from urllib.request import urlopen

from v3.plays import DATA, SOURCE

OUT = DATA / "context"
COLUMNS = ["game_id", "pos_team_id", "period", "down", "distance", "start.yardsToEndzone",
           "statYardage", "type.text", "scrimmage_play", "penalty_no_play", "penalty_negated_play",
           "kneel_down", "qb_spike", "two_point_attempt", "is_pos_team_turnover", "int",
           "fumble_lost", "drive.id", "drive.result"]
# Inclusive upper ends of the first nine bins. The tenth is open-ended.
DISTANCE = [1, 2, 3, 5, 7, 9, 10, 14, 19]
FIELD = [5, 10, 20, 30, 40, 50, 60, 70, 85]
PACE, HOME = 65, 3.0


@lru_cache(maxsize=16)
def load(year):
    """Neutralized home-minus-away points by ESPN game ID. Omitted means unavailable."""
    values = {}
    with (OUT / f"{year}.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key, val = row["game_id"], float(row["context"])
            if key in values or not isfinite(val):
                raise ValueError(f"Invalid context row: {row}")
            values[key] = val
    return values


def load_next():
    """Return the frozen 2027 (probability, leverage) arrays accepted by score."""
    import numpy as np

    data = json.loads((OUT / "next.json").read_text())
    if data["year"] != 2027 or data["trained"] != list(range(2014, 2027)):
        raise ValueError("Unexpected training years in the 2027 context table")
    values = np.asarray(data["states"], dtype=float)
    if (values.shape != (400, 2) or not np.isfinite(values).all()
            or (values < 0).any() or (values[:, 0] > 1).any() or (values[:, 1] > 7).any()):
        raise ValueError("Invalid contextual probability or leverage")
    return values[:, 0], values[:, 1]


def games_for(year):
    directory = "prior" if year == 2014 else "seasons"
    season = json.loads((DATA / directory / f"{year}.json").read_text())
    ids = {name: int(team["id"]) for name, team in season["teams"].items()}
    return {int(g["id"]): (ids[g["home"]], ids[g["away"]], g["neutral"])
            for week in season["weeks"] for g in week["games"]}


def read_raw(year, cache):
    import pyarrow.parquet as pq

    src = cache / f"{year}.parquet"
    if not src.exists():
        with urlopen(SOURCE.format(year), timeout=120) as stream:
            src = BytesIO(stream.read())
    return pq.read_table(src, columns=COLUMNS).to_pandas()


def snaps(raw, games):
    """Build pre-snap states and observed success, without consulting drive results."""
    import numpy as np

    eligible = (raw.game_id.isin(games) & raw.period.between(1, 4) & raw.scrimmage_play &
                raw.down.between(1, 4) & (raw.distance > 0) &
                raw["start.yardsToEndzone"].between(1, 99) & raw.statYardage.notna() &
                ~raw.penalty_no_play.eq(True) & ~raw.penalty_negated_play.eq(True) &
                ~raw.kneel_down.eq(True) & raw.qb_spike.eq(0) & ~raw.two_point_attempt.eq(True) &
                ~raw["type.text"].str.contains("Punt|Penalty|Two Point|2pt|Unknown", na=True))
    rows = raw.loc[eligible].copy()
    counts = rows.groupby(["game_id", "pos_team_id"]).size()
    complete = [gid for gid, (home, away, _) in games.items()
                if counts.get((gid, home), 0) >= 20 and counts.get((gid, away), 0) >= 20]
    rows = rows.loc[rows.game_id.isin(complete)].copy()
    expected_home = rows.game_id.map({k: v[0] for k, v in games.items()})
    expected_away = rows.game_id.map({k: v[1] for k, v in games.items()})
    bad = rows.loc[~(rows.pos_team_id.eq(expected_home) | rows.pos_team_id.eq(expected_away)), "game_id"]
    rows = rows.loc[~rows.game_id.isin(bad)].copy()
    lost = rows[["is_pos_team_turnover", "int", "fumble_lost"]].eq(True).any(axis=1)
    fraction = rows.down.map({1: 5, 2: 7, 3: 10, 4: 10})
    rows["success"] = ((~lost) & (10 * rows.statYardage >= fraction * rows.distance)).astype(int)
    rows["state"] = ((rows.down.astype(int) - 1) * 100 +
                     np.searchsorted(DISTANCE, rows.distance) * 10 +
                     np.searchsorted(FIELD, rows["start.yardsToEndzone"]))
    return rows


def training(rows):
    """Sufficient statistics from a completed season only."""
    import numpy as np

    single = rows.groupby(["game_id", "drive.id"]).pos_team_id.transform("nunique").eq(1)
    result = rows["drive.result"]
    known = single & result.notna() & ~result.isin(["Not provided", "UNKNOWN", "KICKOFF"])
    points = result.loc[known].map({"TD": 7, "FG": 3}).fillna(0)
    key = rows.loc[known, "state"] * 2 + rows.loc[known, "success"]
    return np.stack([np.bincount(key, minlength=800),
                     np.bincount(key, weights=points, minlength=800)]).reshape(2, 400, 2)


def fit(history, year):
    """Learn a success probability and a drive-point contrast per state."""
    import numpy as np

    if not history or max(history) >= year:
        raise ValueError("Expected only complete, earlier seasons")
    n, points = np.sum(list(history.values()), axis=0)
    by_down = n.reshape(4, 100, 2).sum(axis=1)
    if (by_down == 0).any():
        raise ValueError("Missing prior outcomes for a down")
    mean_points = points.reshape(4, 100, 2).sum(axis=1) / by_down
    rate = by_down[:, 1] / by_down.sum(axis=1)
    probability = (n[:, 1] + 40 * rate.repeat(100)) / (n.sum(axis=1) + 40)
    conditioned = (points + 20 * mean_points.repeat(100, axis=0)) / (n + 20)
    leverage = np.maximum(0, conditioned[:, 1] - conditioned[:, 0])
    return probability, leverage


def score(rows, games, table):
    probability, leverage = table
    value = (rows.success - probability[rows.state]) * leverage[rows.state]
    offense = value.groupby([rows.game_id, rows.pos_team_id]).agg(["mean", "size"])
    out = []
    for gid in sorted(games):
        home, away, neutral = games[gid]
        if (gid, home) not in offense.index or (gid, away) not in offense.index:
            continue
        h, a = offense.loc[(gid, home)], offense.loc[(gid, away)]
        margin = PACE * (h["mean"] - a["mean"]) - (0 if neutral else HOME)
        out.append((gid, int(h["size"]), int(a["size"]), float(margin)))
    return out


def build(cache):
    history = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for year in range(2014, 2027):
        games = games_for(year)
        rows = snaps(read_raw(year, cache), games)
        if year > 2014:
            result = score(rows, games, fit(history, year))
            with (OUT / f"{year}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("game_id", "home_snaps", "away_snaps", "context"))
                writer.writerows(result)
            print(year, len(result), "of", len(games), "games,", len(rows), "snaps", flush=True)
        # Never expose the current year's drive labels to its own scoring table.
        history[year] = training(rows)
    probability, leverage = fit(history, 2027)
    frozen = dict(year=2027, trained=sorted(history),
                  states=list(zip(probability.tolist(), leverage.tolist(), strict=True)))
    (OUT / "next.json").write_text(json.dumps(frozen, allow_nan=False, separators=(",", ":")) + "\n")
    load.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Annual input parquet directory")
    build(parser.parse_args().cache)
