"""Four prior recruiting classes, aggregated by ESPN program ID. See talent.md."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean, pstdev
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "data"
DATA = ROOT / "talent"
REV = "41e610025cedb5a3dcfdc5eec4b20f09177c562e"  # 2026-08-27, before the opener
SOURCE = f"https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-data/{REV}/cfb/cfb_recruits/parquet"
CLASSES = range(2011, 2027)
# Only repair exact program names when the pinned source's ESPN ID is null.
MISSING_IDS = {"Hawaii Rainbow Warriors": "62", "FIU Panthers": "2229", "UTSA Roadrunners": "2636"}


def _class(year):
    data = json.loads((DATA / f"{year}.json").read_text())
    if data["year"] != year:
        raise ValueError(f"Wrong recruiting year in {year}.json")
    return data["teams"]


def load(year, team_ids=None):
    """Z-scores keyed by string ESPN ID. No current-season class or player stats."""
    if year - 4 not in CLASSES or year - 1 not in CLASSES:
        raise ValueError(f"Recruiting history unavailable for {year}")
    if team_ids is None:
        field = json.loads((ROOT / "seasons" / f"{year}.json").read_text())["teams"]
        team_ids = (team["id"] for team in field.values())
    ids = sorted({str(t) for t in team_ids})
    counts = dict.fromkeys(ids, 0)
    excess = dict.fromkeys(ids, 0.)
    for signing_year in range(year - 4, year):
        grades = _class(signing_year)
        active = {team: grades[team] for team in ids if team in grades}
        if not active:
            raise ValueError(f"No matching recruiting field for {signing_year}")
        # Center each vintage against recruits joining this season's field.
        average = fsum(s for n, s in active.values()) / sum(n for n, s in active.values())
        for team, (n, total) in active.items():
            counts[team] += n
            excess[team] += total - n * average
    # Ten mean-grade observations dampen small samples. Missing teams are neutral.
    raw = {team: excess[team] / (counts[team] + 10) for team in ids if counts[team]}
    center = fmean(raw.values())
    shifted = {team: raw.get(team, center) - center for team in ids}
    spread = pstdev(shifted.values()) or 1.
    return {team: x / spread for team, x in shifted.items()}


def aggregate(year, rows):
    grades = defaultdict(list)
    seen = set()
    for row in rows:
        if row["season"] != year or row["recruit_id"] in seen:
            raise ValueError(f"Unexpected season or duplicate in {year}")
        seen.add(row["recruit_id"])
        team = row["team_id"] or MISSING_IDS.get(row["team"])
        value = row["grade"]
        if team and value is not None and isfinite(value) and 60 <= value <= 105:
            grades[str(team)].append(value)
    return {team: [len(g), round(fsum(g), 8)] for team, g in sorted(grades.items())}


def rebuild(year):
    import pyarrow.parquet as pq  # Needed only to regenerate the aggregate files.
    with urlopen(f"{SOURCE}/cfb_recruits_{year}.parquet", timeout=45) as response:
        table = pq.read_table(io.BytesIO(response.read()), use_threads=False,
                              columns=["season", "team", "team_id", "recruit_id", "grade"])
    teams = aggregate(year, table.to_pylist())
    if len(teams) < 120:
        raise ValueError(f"Partial recruiting feed for {year}")
    out = dict(year=year, teams=teams)
    (DATA / f"{year}.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    return year, len(teams)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for y, n in pool.map(rebuild, CLASSES):
            print(f"{y}: {n} programs with graded recruits")
