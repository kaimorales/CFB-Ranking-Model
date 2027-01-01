"""First- and second-down production with reduced weight on decided games."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from v2.evaluate import read, DATA
from v3.plays import SOURCE, COLUMNS

OUT = DATA / "control"
FIELDS = list(dict.fromkeys(COLUMNS + ["pos_score_diff_start"]))


def extract(raw, games, teams):
    import numpy as np
    ids = {int(g["id"]): (int(teams[g["home"]]["id"]), int(teams[g["away"]]["id"])) for g in games}
    good = (raw.game_id.isin(ids) & raw.period.between(1,4) & raw.down.between(1,2)
            & raw.distance.gt(0) & raw.scrimmage_play & raw.statYardage.notna()
            & raw["start.yardsToEndzone"].between(1,99) & raw.pos_score_diff_start.notna()
            & ~raw["type.text"].str.contains("Punt|Penalty|Two Point|2pt|Unknown",na=True))
    for k in ("penalty_no_play","penalty_negated_play","kneel_down","qb_spike","two_point_attempt"):
        good &= ~raw[k].eq(True)
    p = raw.loc[good].copy()
    # Four, three and two scores. Keep the play that creates a large lead.
    threshold = p.period.map({1:28, 2:28, 3:21, 4:14})
    p["weight"] = np.where(p.pos_score_diff_start.abs() <= threshold, 1., .20)
    lost = p[["is_pos_team_turnover","int","fumble_lost"]].eq(True).any(axis=1)
    gains = p.statYardage.mask(lost, 0).clip(-10,30)
    # A touchdown near the goal line has a low yardage ceiling.
    p["value"] = p.weight * (gains + 3 * ((gains >= p.distance) & ~lost))
    stats = p.groupby(["game_id","pos_team_id"])[["weight","value"]].sum()
    observed = {tuple(map(int,key)): val.value/val.weight
                for key,val in stats.iterrows() if val.weight >= 12}
    return {str(g): round(8 * (observed[g,h] - observed[g,a]),6)
            for g,(h,a) in ids.items() if (g,h) in observed and (g,a) in observed}


def load(year):
    with (OUT/f"{year}.csv").open() as f:
        return {r["game"]:float(r["control"]) for r in csv.DictReader(f)}


def build(year, cache):
    import pyarrow.parquet as pq
    from urllib.request import urlretrieve
    path = cache / f"{year}.parquet"
    if not path.exists():
        urlretrieve(SOURCE.format(year), path)
    season = read(year)
    games = [g for w in season["weeks"] for g in w["games"]]
    rows = extract(pq.read_table(path, columns=FIELDS).to_pandas(), games, season["teams"])
    with (OUT / f"{year}.csv").open("w",newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["game","control"])
        writer.writerows(rows.items())
    print(year,len(rows),len(games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        cache.mkdir(exist_ok=True,parents=True)
        for year in range(2015,2027):
            build(year,cache)
