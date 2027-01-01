"""Lagged ESPN Football Power Index benchmark. See fpi.md for date caveats."""
import csv
from datetime import date, datetime
from functools import lru_cache
from io import BytesIO
from math import isfinite
from urllib.request import urlopen

from v2.evaluate import DATA, read

REV = "029d6c93086ae90aaf3d9310137ee3d2b8dfdad9"
SOURCE = (f"https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-data/{REV}/"
          "cfb/fpi_weekly/parquet/cfb_fpi_weekly_{}.parquet")
OUT = DATA / "fpi"
FIELDS = ("through", "team", "fpi", "last_updated", "run_date_time_key")
COLUMNS = ("season", "season_type", "week", "team_id", "fpi", "last_updated",
           "run_date_time_key", "snapshot_is_contemporaneous", "snapshot_out_of_sequence")


def dates(s):
    return {w["week"]-1: min(datetime.fromisoformat(g["date"]) for g in w["games"])
            for w in s["weeks"] if 6 <= w["week"] <= 14}


def validate(rows, s):
    cutoff = dates(s)
    ids = {t["id"] for t in s["teams"].values()}
    values = {}
    for row in rows:
        week, team = int(row["through"]), str(row["team"])
        key = (week, team)
        points = float(row["fpi"])
        when = datetime.fromisoformat(row["last_updated"])
        # The YYYYMMDD prefix is a date. The suffix may be a sequence counter.
        run = date.fromisoformat(str(row["run_date_time_key"])[:8])
        if (week not in cutoff or team not in ids or key in values or not isfinite(points)
                or when.year != s["year"] or run.year != s["year"]
                or when >= cutoff[week] or run >= cutoff[week].date()):
            raise ValueError(f"Unusable FPI row for {s['year']} {key}")
        values[key] = points
    for block in s["weeks"]:
        w = block["week"]-1
        if w in cutoff:
            for game in block["games"]:
                for side in ("home", "away"):
                    if (w, s["teams"][game[side]]["id"]) not in values:
                        raise ValueError(f"Missing FPI for {game['id']} {side}")
    return values


@lru_cache(maxsize=16)
def load(year):
    with (OUT / f"{year}.csv").open(newline="") as f:
        return validate(csv.DictReader(f), read(year))


def build(year):
    import pyarrow.parquet as pq
    with urlopen(SOURCE.format(year),timeout=60) as response:
        table = pq.read_table(BytesIO(response.read()), columns=list(COLUMNS))
    rows = []
    for r in table.to_pylist():
        if r["season_type"] != 2 or not 5 <= r["week"] <= 13:
            continue
        if (r["season"] != year or r["snapshot_is_contemporaneous"] is not True
                or r["snapshot_out_of_sequence"] is not False):
            raise ValueError(f"Untrusted FPI snapshot {year} {r['week']}")
        rows.append(dict(through=r["week"], team=str(r["team_id"]), fpi=r["fpi"],
                         last_updated=r["last_updated"], run_date_time_key=r["run_date_time_key"]))
    validate(rows,read(year))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/f"{year}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:(r["through"],r["team"])))
    load.cache_clear()
    print(year,len(load(year)))


if __name__=="__main__":
    for season in range(2015,2027):
        build(season)
