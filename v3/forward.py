"""Optional manual v3 companion to an existing 2027 v2 lock. See forward.md."""
import argparse
import hashlib
from io import StringIO
import json
from math import isclose
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryFile
from urllib.request import urlopen

from v2 import forward as v2
from v2.evaluate import DATA, ROOT, read
from . import model, plays
from .metrics import metrics, home_probability

REPORT = DATA / "v3" / "report.json"
OUT = DATA / "v3" / "forward" / "2027"
SOURCE = plays.SOURCE.format(2027)


def inputs(week):
    raw = (v2.OUT / f"week-{week:02}.json").read_bytes()
    base = json.loads(raw)
    if (base["year"], base["week"], base["through"]) != (2027, week, week - 1):
        raise ValueError("Wrong v2 snapshot")
    if [w["week"] for w in base["prior"]] != list(range(1, week)):
        raise ValueError("Invalid prior weeks")
    kickoff = min(v2.stamp(g["date"]) for g in base["games"])
    if kickoff != v2.stamp(base["firstKickoff"]) or v2.stamp(base["created"]) >= kickoff:
        raise ValueError("Invalid v2 deadline")
    return base, hashlib.sha256(raw).hexdigest(), kickoff


def download():
    import pyarrow.parquet as pq
    with TemporaryFile() as file:
        with urlopen(SOURCE, timeout=120) as response:
            copyfileobj(response, file)
        file.seek(0)
        return pq.read_table(file, columns=plays.COLUMNS).to_pandas()


def evidence(base, raw):
    ids = {name: int(t["id"]) for name, t in base["teams"].items()}
    prior = {int(g["id"]): {ids[g["home"]], ids[g["away"]]}
             for w in base["prior"] for g in w["games"]}
    if not prior or any(int(g["id"]) in prior for g in base["games"]):
        raise ValueError("Empty or overlapping game IDs")
    raw = raw.loc[raw.game_id.isin(prior), plays.COLUMNS]
    stats = plays.aggregate(raw, prior)
    matched = set(stats.game_id)
    seen = raw.groupby("game_id").pos_team_id.agg(lambda s: set(s.dropna()))
    missing = sorted(set(prior) - matched)
    mismatches = {str(g): sorted(map(int, seen[g])) for g in missing
                  if g in seen and seen[g] != prior[g]}
    return dict(csv=stats.to_csv(index=False, lineterminator="\n"),
                coverage=dict(matched=len(matched), prior=len(prior),
                              omitted=missing, mismatchedTeamIds=mismatches))


def predict(base, csv, weights):
    season = dict(year=2027, teams=base["teams"], weeks=base["prior"])
    programs = {y: model.program(read(y)) for y in range(2024, 2027)}
    boxes = plays.read_csv(StringIO(csv))
    x = model.features(season, base["through"], boxes, programs)
    scores = {t: float(row @ weights) for t, row in x.items()}
    games = {}
    for g in base["games"]:
        h, a = g["home"], g["away"]
        gap = scores[h] - scores[a]
        adjusted = gap + (0 if g["neutral"] else model.HOME)
        games[g["id"]] = dict(home=h, away=a, v3=gap, pick=v2.pick(h, a, gap),
                              homeMargin=adjusted, homeProbability=home_probability(adjusted))
    return scores, games


def lock(week):
    path = OUT / f"week-{week:02}.json"
    if path.exists():
        raise FileExistsError(path)
    base, digest, kickoff = inputs(week)
    if not v2.stamp(base["created"]) <= v2.now() < kickoff:
        raise ValueError("Outside the pregame window")
    revision = v2.revision()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "v3", "data/v3/report.json",
                                *[f"data/seasons/{y}.json" for y in range(2024, 2027)]], cwd=ROOT):
        raise ValueError("Commit the v3 model, report and prior seasons first")
    stats = evidence(base, download())
    weights = json.loads(REPORT.read_text())["nextWeights"]
    ratings, games = predict(base, stats["csv"], weights)
    result = dict(year=2027, week=week, through=week-1, source=SOURCE, revision=revision,
                  created=v2.now().isoformat(), firstKickoff=base["firstKickoff"],
                  v2Sha256=digest, weights=weights, ratings=ratings, games=games, **stats)
    payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if v2.revision() != revision or v2.now() >= kickoff:
        raise ValueError("Source changed or kickoff deadline missed")
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(payload)
    return path


def grade(week):
    saved = json.loads((OUT / f"week-{week:02}.json").read_text())
    base, digest, kickoff = inputs(week)
    if (saved["v2Sha256"] != digest or saved["firstKickoff"] != base["firstKickoff"] or
            not v2.stamp(base["created"]) <= v2.stamp(saved["created"]) < kickoff):
        raise ValueError("Late lock or changed v2 file")
    ratings, games = predict(base, saved["csv"], saved["weights"])
    if (games.keys() != saved["games"].keys() or ratings.keys() != saved["ratings"].keys()
            or any(not isclose(saved["ratings"][t], r, abs_tol=1e-10, rel_tol=0)
                   for t, r in ratings.items())):
        raise ValueError("Incomplete lock or changed ratings")
    rows = v2.grade(week)["games"]
    for row in rows:
        gid = row["id"]
        pick = saved["games"][gid]
        if (pick["pick"] != games[gid]["pick"] or
                not isclose(pick["v3"], games[gid]["v3"], abs_tol=1e-10, rel_tol=0)):
            raise ValueError("Forecast changed")
        row["v3"] = pick["v3"]
    primary = [r for r in rows if r["ap"] is not None]
    return dict(week=week, coverage=saved["coverage"], primary=metrics(primary, "v3"),
                v2Correct=sum(r["strength"] for r in primary), apCorrect=sum(r["ap"] for r in primary),
                fbs=metrics(rows, "v3"), games=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "grade"])
    parser.add_argument("week", type=int, choices=v2.WEEKS)
    args = parser.parse_args()
    print(lock(args.week) if args.command == "lock" else json.dumps(grade(args.week), indent=2))
