"""Manual 2027 V7 submission. Read forward.md for publication requirements."""
import argparse
import hashlib
from io import StringIO
import json
from math import fsum, isfinite, log
from pathlib import Path
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from v2 import forward as v2
from v2.evaluate import DATA, ROOT, decision
from v3 import forward as v3
from v3.metrics import metrics
from v6 import forward as v6
from . import lines, model

OUT = DATA / "v7" / "forward" / "2027"
LOCAL = DATA / "lines" / "forward" / "2027"


def canonical(quotes):
    return (json.dumps(quotes, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def inputs(week):
    """Authenticate the sequence of frozen predictions before using V6's ratings."""
    base, third, fourth, fifth, digest, kickoff = v6.inputs(week)
    raw = (v6.OUT / f"week-{week:02}.json").read_bytes()
    sixth = json.loads(raw)
    if ((sixth["year"], sixth["week"], sixth["through"]) != (2027, week, week-1)
            or sixth["firstKickoff"] != base["firstKickoff"] or sixth["v5Sha256"] != digest
            or not v2.stamp(fifth["created"]) <= v2.stamp(sixth["created"]) < kickoff):
        raise ValueError("Late or inconsistent baseline locks")
    params = json.loads(v6.REPORT.read_text())["next"]
    check = v6.forecast(base, third, fourth, fifth, sixth["luck"], params)
    if sixth["params"] != params or any(sixth[k] != v for k, v in check.items()):
        raise ValueError("Changed V6 forecast")
    return base, third, fourth, sixth, hashlib.sha256(raw).hexdigest(), kickoff


def completed(base):
    past = [g for w in base["prior"] for g in w["games"]]
    ids = {g["id"] for g in past}
    if ([w["week"] for w in base["prior"]] != list(range(1, base["through"]+1))
            or not ids or len(ids) != len(past) or any(g["id"] in ids for g in base["games"])
            or any(g["hp"] == g["ap"] for g in past)):
        raise ValueError("Invalid or overlapping prior schedule")
    return past


def download(base):
    prior = completed(base)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "2027.parquet"
        with urlopen(v3.SOURCE, timeout=120) as response, path.open("wb") as out:
            copyfileobj(response, out)
        return lines.from_games(path, prior, base["teams"])


def forecast(base, third, fourth, sixth, quotes):
    expected = {g["id"] for g in completed(base)}
    plays = v3.plays.read_csv(StringIO(third["csv"]))
    context = {str(gid): value for gid, _, _, value in fourth["context"]}
    control = fourth["control"]
    if any(not data.keys() <= expected for data in (plays, context, control, quotes)):
        raise ValueError("Evidence contains an out-of-sample game")
    if any(isinstance(q, bool) or not isfinite(q) for q in quotes.values()):
        raise ValueError("Invalid prior spread")
    prior = {t: row["rating"] for t, row in sixth["teams"].items()}
    season = dict(year=2027, teams=base["teams"], weeks=base["prior"])
    teams = model.predict(season, base["through"], prior, plays, context, control, quotes)
    if teams.keys() != prior.keys() or any(not isfinite(row[k]) for row in teams.values()
                                          for k in ("rating", "blind", "frozen", "prior")):
        raise ValueError("Invalid V7 field")
    games = {}
    for g in base["games"]:
        h, a = g["home"], g["away"]
        home, away = teams[h], teams[a]
        gap = home["rating"] - away["rating"]
        p = float(model.probability(gap + (0 if g["neutral"] else 3)))
        if not 0 <= p <= 1:
            raise ValueError("Invalid forecast probability")
        games[g["id"]] = dict(home=h, away=a, v7=gap, win7=p, pick=v2.pick(h, a, gap),
                              blind=home["blind"]-away["blind"], frozen=home["frozen"]-away["frozen"])
    coverage = dict(matched=len(quotes), prior=len(expected), omitted=sorted(expected-quotes.keys()))
    return dict(teams=teams, games=games, coverage=coverage,
                order=sorted(teams, key=lambda t: (-teams[t]["rating"], t)))


def revision():
    source = v6.revision()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "v7"], cwd=ROOT):
        raise ValueError("Commit the V7 model first")
    return source


def lock(week):
    path = OUT / f"week-{week:02}.json"
    if path.exists():
        raise FileExistsError(path)
    base, third, fourth, sixth, digest, kickoff = inputs(week)
    if not v2.stamp(sixth["created"]) <= v2.now() < kickoff:
        raise ValueError("Outside the pregame window")
    source = revision()
    local = LOCAL / path.name
    quotes = json.loads(local.read_bytes()) if local.exists() else download(base)
    evidence = canonical(quotes)
    picks = forecast(base, third, fourth, sixth, quotes)
    saved = dict(year=2027, week=week, through=week-1, created=v2.now().isoformat(),
                 firstKickoff=base["firstKickoff"], revision=source, v6Sha256=digest,
                 linesSha256=hashlib.sha256(evidence).hexdigest(), **picks)
    payload = json.dumps(saved, allow_nan=False, separators=(",", ":")) + "\n"
    if (revision() != source or inputs(week)[4] != digest or
            not v2.stamp(sixth["created"]) <= v2.stamp(saved["created"]) <= v2.now() < kickoff):
        raise ValueError("Changed inputs or missed kickoff")
    LOCAL.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        with local.open("xb") as file:
            file.write(evidence)
    if canonical(json.loads(local.read_bytes())) != evidence or v2.now() >= kickoff:
        raise ValueError("Changed evidence or missed kickoff")
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(payload)
    return path


def score(rows):
    result = metrics(rows, "v7")
    if rows:
        ps = [g["win7"] if g["homePoints"] > g["awayPoints"] else 1-g["win7"] for g in rows]
        result.update(brier=fsum((1-p)**2 for p in ps)/len(ps),
                      log_loss=-fsum(log(max(1e-15, p)) for p in ps)/len(ps))
    for key in ("blind", "frozen"):
        result[key] = sum(decision(g[key], g["homePoints"]-g["awayPoints"]) for g in rows)
    return result


def grade(week):
    saved = json.loads((OUT / f"week-{week:02}.json").read_text())
    base, third, fourth, sixth, digest, kickoff = inputs(week)
    if ((saved["year"], saved["week"], saved["through"]) != (2027, week, week-1)
            or saved["firstKickoff"] != base["firstKickoff"] or saved["v6Sha256"] != digest
            or not v2.stamp(sixth["created"]) <= v2.stamp(saved["created"]) < kickoff):
        raise ValueError("Late submission or changed baselines")
    quotes = json.loads((LOCAL / f"week-{week:02}.json").read_bytes())
    if hashlib.sha256(canonical(quotes)).hexdigest() != saved["linesSha256"]:
        raise ValueError("Changed prior spreads")
    check = forecast(base, third, fourth, sixth, quotes)
    if any(saved[k] != v for k, v in check.items()):
        raise ValueError("Changed forecast")
    report = v6.grade(week)
    report["lineCoverage"] = saved["coverage"]
    ranks = {team: i for i, team in enumerate(saved["order"], 1)}
    for row in report["games"]:
        game = saved["games"][row["id"]]
        row.update({k: game[k] for k in ("v7", "win7", "blind", "frozen")})
        row["v7Pick"] = game["pick"]
        row["v7HomeRank"], row["v7AwayRank"] = ranks[row["home"]], ranks[row["away"]]
    report["primary"]["v7"] = score([r for r in report["games"] if r["ap"] is not None])
    report["fbs"]["v7"] = score(report["games"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "grade"])
    parser.add_argument("week", type=int, choices=v2.WEEKS)
    args = parser.parse_args()
    print(lock(args.week) if args.command == "lock" else json.dumps(grade(args.week), indent=2))
