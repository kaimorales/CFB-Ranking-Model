"""Manual V6 pregame submission for 2027. See forward.md for timestamp requirements."""
import argparse
import hashlib
from io import StringIO
import json
from math import fsum, isfinite
from pathlib import Path
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from v2 import forward as v2
from v2.evaluate import DATA, ROOT
from v3 import forward as v3
from v4 import forward as v4
from v5 import forward as v5
from . import luck, metrics, model

OUT = DATA / "v6" / "forward" / "2027"
REPORT = DATA / "v6" / "report.json"


def inputs(week):
    """Verify the locked V2–V5 chain without fetching new evidence or scores."""
    base, prior, fourth, digest, kickoff = v5.inputs(week)
    raw = (v5.OUT / f"week-{week:02}.json").read_bytes()
    fifth = json.loads(raw)
    if ((fifth["year"], fifth["week"], fifth["through"]) != (2027, week, week-1)
            or fifth["v4Sha256"] != digest or fifth["v3Sha256"] != fourth["v3Sha256"]
            or fifth["v2Sha256"] != fourth["v2Sha256"] or fifth["firstKickoff"] != base["firstKickoff"]
            or not v2.stamp(fourth["created"]) <= v2.stamp(fifth["created"]) < kickoff):
        raise ValueError("Late or inconsistent baseline locks")
    params = v5.coefficients(prior)
    check = v5.forecast(base, prior, fourth["features"], params, fifth["style"], fifth["special"])
    if fifth["coefficients"] != params or any(fifth[k] != v for k, v in check.items()):
        raise ValueError("Changed V5 forecast")
    return base, prior, fourth, fifth, hashlib.sha256(raw).hexdigest(), kickoff


def scalar_ratings(season, through, fourth, fifth):
    """Recover V5's underlying point scale before head-to-head interactions."""
    weights = fifth["coefficients"]
    anchor = {}
    for team, row in fourth["features"].items():
        reduced = fsum(x*w for x, w in zip(row, weights["noPlayers"], strict=True))
        old = fsum(x*w for x, w in zip(row[:8], weights["v3Weights"], strict=True))
        anchor[team] = (old + reduced) / 2
    profiles = v5.model.profiles(season, through, fifth["style"], fifth["special"], anchor)
    names = sorted(profiles)
    _, x, _ = v5.model.vectors([profiles[t] for t in names])
    return dict(zip(names, (x @ weights["weights"][0][:8]).tolist(), strict=True))


def download(base):
    games = [g for w in base["prior"] for g in w["games"]]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "2027.parquet"
        with urlopen(v3.SOURCE, timeout=120) as response, path.open("wb") as out:
            copyfileobj(response, out)
        return luck.from_games(path, games, base["teams"])


def forecast(base, prior, fourth, fifth, adjustments, params):
    season = dict(year=2027, teams=base["teams"], weeks=base["prior"])
    expected = {g["id"] for w in base["prior"] for g in w["games"]}
    stats = v3.plays.read_csv(StringIO(prior["csv"]))
    context = {str(gid): value for gid, _, _, value in fourth["context"]}
    control = fourth["control"]
    for data in (stats, context, control, adjustments):
        if not data.keys() <= expected:
            raise ValueError("Evidence contains an out-of-sample game")
    coverage = dict(matched=len(adjustments), prior=len(expected), omitted=sorted(expected-adjustments.keys()))
    programs = {year: v3.model.program(v3.read(year)) for year in range(2024, 2027)}
    recruits = v4.talent.load(2027, team_ids=[t["id"] for t in base["teams"].values()])
    scalar = scalar_ratings(season, base["through"], fourth, fifth)
    rows = model.predict(season, base["through"], programs, recruits, stats, context,
                         control, adjustments, scalar, params)
    if rows.keys() != base["teams"].keys():
        raise ValueError("Incomplete V6 field")
    ratings = {t: float(row["rating"]) for t, row in rows.items()}
    sd = {t: float(row["sd"]) for t, row in rows.items()}
    if any(not isfinite(ratings[t]) or not 0 < sd[t] < float("inf") for t in rows):
        raise ValueError("Invalid team estimate")
    games = {}
    for g in base["games"]:
        h, a = g["home"], g["away"]
        gap = ratings[h] - ratings[a]
        p, spread = model.forecast(rows, h, a, g["neutral"], params)
        if not 0 <= p <= 1 or not 0 < spread < float("inf"):
            raise ValueError("Invalid game estimate")
        games[g["id"]] = dict(home=h, away=a, v6=gap, pick=v2.pick(h, a, gap),
                              scalar=scalar[h]-scalar[a], win6=float(p), sd6=float(spread))
    return dict(coverage=coverage, teams=rows, games=games,
                order=sorted(ratings, key=ratings.get, reverse=True))


def revision():
    source = v5.revision()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "v6", "data/v6/report.json"], cwd=ROOT):
        raise ValueError("Commit the model and frozen inputs first")
    return source


def lock(week):
    path = OUT / f"week-{week:02}.json"
    if path.exists():
        raise FileExistsError(path)
    base, prior, fourth, fifth, digest, kickoff = inputs(week)
    if not v2.stamp(fifth["created"]) <= v2.now() < kickoff:
        raise ValueError("Outside the pregame window")
    source = revision()
    params = json.loads(REPORT.read_text())["next"]
    adjustments = download(base)
    picks = forecast(base, prior, fourth, fifth, adjustments, params)
    saved = dict(year=2027, week=week, through=week-1, created=v2.now().isoformat(),
                 firstKickoff=base["firstKickoff"], revision=source, v5Sha256=digest,
                 params=params, luck=adjustments, **picks)
    payload = json.dumps(saved, allow_nan=False, separators=(",", ":")) + "\n"
    if (revision() != source or inputs(week)[4] != digest or
            not v2.stamp(fifth["created"]) <= v2.stamp(saved["created"]) <= v2.now() < kickoff):
        raise ValueError("Changed inputs or missed kickoff")
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(payload)
    return path


def grade(week):
    saved = json.loads((OUT / f"week-{week:02}.json").read_text())
    base, prior, fourth, fifth, digest, kickoff = inputs(week)
    if ((saved["year"], saved["week"], saved["through"]) != (2027, week, week-1)
            or saved["v5Sha256"] != digest or saved["firstKickoff"] != base["firstKickoff"]
            or not v2.stamp(fifth["created"]) <= v2.stamp(saved["created"]) < kickoff):
        raise ValueError("Late submission or changed baselines")
    params = json.loads(REPORT.read_text())["next"]
    check = forecast(base, prior, fourth, fifth, saved["luck"], params)
    if saved["params"] != params or any(saved[k] != v for k, v in check.items()):
        raise ValueError("Changed forecast")
    report = v5.grade(week)
    report["luckCoverage"] = saved["coverage"]
    ranks = {team: i for i, team in enumerate(saved["order"], 1)}
    for row in report["games"]:
        game = saved["games"][row["id"]]
        row.update({k: game[k] for k in ("v6", "win6", "sd6", "scalar")})
        row["v6Pick"] = game["pick"]
        row["v6HomeRank"], row["v6AwayRank"] = ranks[row["home"]], ranks[row["away"]]
    for group, rows in (("primary", [r for r in report["games"] if r["ap"] is not None]),
                        ("fbs", report["games"])):
        report[group]["v6"] = dict(metrics.score(rows), intervals=metrics.coverage(rows))
        report[group]["scalarCorrect"] = sum(metrics.credit(g, "scalar") for g in rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "grade"])
    parser.add_argument("week", type=int, choices=v2.WEEKS)
    args = parser.parse_args()
    print(lock(args.week) if args.command == "lock" else json.dumps(grade(args.week), indent=2))
