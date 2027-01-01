"""Manual 2027 companion. See forward.md for the external publication requirement."""

import argparse
import hashlib
from io import StringIO
import json
from math import fsum, isclose
import subprocess
from tempfile import TemporaryFile
from shutil import copyfileobj
from urllib.request import urlopen

from v2 import forward as v2
from v2.evaluate import DATA, ROOT, read
from v3 import forward as v3, plays
from v3.metrics import metrics, home_probability
from . import context, control, model, players, roster, talent

OUT = DATA / "v4" / "forward" / "2027"
REPORT = DATA / "v4" / "report.json"


def inputs(week):
    base, digest, kickoff = v3.inputs(week)
    raw = (v3.OUT / f"week-{week:02}.json").read_bytes()
    prior = json.loads(raw)
    if (week not in v2.WEEKS or prior["v2Sha256"] != digest or
            (prior["year"], prior["week"], prior["through"]) != (2027, week, week - 1) or
            prior["firstKickoff"] != base["firstKickoff"] or
            not v2.stamp(base["created"]) <= v2.stamp(prior["created"]) < kickoff):
        raise ValueError("Late or inconsistent baseline locks")
    if (prior["ratings"].keys() != base["teams"].keys() or
            {g["id"] for g in base["games"]} != prior["games"].keys() or
            any(prior["games"][g["id"]][side] != g[side]
                for g in base["games"] for side in ("home", "away"))):
        raise ValueError("Mismatched baseline fixtures")
    return base, prior, hashlib.sha256(raw).hexdigest(), kickoff


def download(ids):
    import pyarrow.parquet as pq
    with TemporaryFile() as file:
        with urlopen(v3.SOURCE, timeout=120) as stream:
            copyfileobj(stream, file)
        file.seek(0)
        return pq.read_table(file, columns=control.FIELDS,
                             filters=[("game_id", "in", list(ids))]).to_pandas()


def evidence(base, prior):
    teams = base["teams"]
    games = [g for block in base["prior"] for g in block["games"]]
    ids = {name: int(t["id"]) for name, t in teams.items()}
    pairs = {int(g["id"]): (ids[g["home"]], ids[g["away"]], g["neutral"]) for g in games}
    if len(pairs) != len(games) or not games or any(int(g["id"]) in pairs for g in base["games"]):
        raise ValueError("Empty, repeated or overlapping fixtures")
    raw = download(pairs)
    ctx = context.score(context.snaps(raw, pairs), pairs, context.load_next())
    values = {str(gid): value for gid, _, _, value in ctx}
    controls = control.extract(raw, games, teams)
    boxes = players.from_games(2027, games, teams)
    stats = plays.read_csv(StringIO(prior["csv"]))
    expected = {g["id"] for g in games}
    coverage = {}
    for key, gameset in (("plays", stats), ("context", values), ("control", controls), ("players", boxes)):
        if not gameset.keys() <= expected:
            raise ValueError(f"{key} contains an out-of-sample game")
        coverage[key] = dict(matched=len(gameset), prior=len(expected), omitted=sorted(expected-gameset.keys()))
    if len(stats) != prior["coverage"]["matched"]:
        raise ValueError("Inconsistent v3 coverage")
    programs = {y: v3.model.program(read(y)) for y in range(2024, 2027)}
    recruits = talent.load(2027, team_ids=ids.values())
    history = roster.previous(players.load(2026))
    season = dict(year=2027, teams=teams, weeks=base["prior"])
    x, profiles = model.features(season, base["through"], programs, stats, values, controls,
                                 recruits, boxes, history)
    return dict(coverage=coverage, context=ctx, control=controls,
                features={t: v.tolist() for t, v in x.items()},
                playerGames={t: p["observed"] for t, p in profiles.items()})


def forecast(base, features, weights):
    if features.keys() != base["teams"].keys() or len(weights) != len(model.NAMES):
        raise ValueError("Incomplete v4 field or weights")
    scores = {t: fsum(a*b for a, b in zip(row, weights, strict=True)) for t, row in features.items()}
    games = {}
    for g in base["games"]:
        h, a = g["home"], g["away"]
        gap = scores[h] - scores[a]
        margin = gap + (0 if g["neutral"] else 3)
        games[g["id"]] = dict(home=h, away=a, v4=gap, pick=v2.pick(h, a, gap),
                              homeMargin=margin, homeProbability=home_probability(margin))
    return dict(ratings=scores, games=games)


def revision():
    source = v2.revision()
    paths = ["v3", "v4", "data/context/next.json", "data/v4/report.json", "data/players/2026.csv.gz",
             "data/talent", *[f"data/seasons/{y}.json" for y in range(2024, 2027)]]
    if subprocess.check_output(["git", "status", "--porcelain", "--", *paths], cwd=ROOT):
        raise ValueError("Commit the model and frozen inputs first")
    return source


def lock(week):
    path = OUT / f"week-{week:02}.json"
    if path.exists():
        raise FileExistsError(path)
    base, prior, digest, kickoff = inputs(week)
    if not v2.stamp(prior["created"]) <= v2.now() < kickoff:
        raise ValueError("Outside the pregame window")
    source = revision()
    weights = json.loads(REPORT.read_text())["nextWeights"]
    stats = evidence(base, prior)
    picks = forecast(base, stats["features"], weights)
    saved = dict(year=2027, week=week, through=week-1, created=v2.now().isoformat(),
                 firstKickoff=base["firstKickoff"], revision=source, v2Sha256=prior["v2Sha256"],
                 v3Sha256=digest, weights=weights, columns=model.NAMES, **stats, **picks)
    payload = json.dumps(saved, allow_nan=False, separators=(",", ":")) + "\n"
    if (revision() != source or inputs(week)[2] != digest or
            not v2.stamp(prior["created"]) <= v2.stamp(saved["created"]) <= v2.now() < kickoff):
        raise ValueError("Changed inputs or missed kickoff")
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(payload)
    return path


def grade(week):
    saved = json.loads((OUT / f"week-{week:02}.json").read_text())
    base, prior, digest, kickoff = inputs(week)
    if ((saved["year"], saved["week"], saved["through"]) != (2027, week, week-1) or
            saved["v3Sha256"] != digest or saved["v2Sha256"] != prior["v2Sha256"] or
            saved["firstKickoff"] != base["firstKickoff"] or
            not v2.stamp(prior["created"]) <= v2.stamp(saved["created"]) < kickoff):
        raise ValueError("Late submission or changed baselines")
    check = forecast(base, saved["features"], saved["weights"])
    if saved["ratings"] != check["ratings"] or saved["games"] != check["games"]:
        raise ValueError("Changed forecast")
    rows = v2.grade(week)["games"]
    for row in rows:
        for name, submission in (("v3", prior), ("v4", saved)):
            game = submission["games"][row["id"]]
            h, a = row["home"], row["away"]
            gap = submission["ratings"][h] - submission["ratings"][a]
            if ((game["home"], game["away"]) != (h, a) or game["pick"] != v2.pick(h, a, gap)
                    or not isclose(gap, game[name], abs_tol=1e-10, rel_tol=0)):
                raise ValueError("Inconsistent locked game")
            row[name] = game[name]
    primary = [r for r in rows if r["ap"] is not None]
    return dict(week=week, coverage=saved["coverage"],
                primary={k: metrics(primary, k) for k in ("v3", "v4")},
                apCorrect=sum(r["ap"] for r in primary), v2Correct=sum(r["strength"] for r in primary),
                fbs={k: metrics(rows, k) for k in ("v3", "v4")}, games=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "grade"])
    parser.add_argument("week", type=int, choices=v2.WEEKS)
    args = parser.parse_args()
    print(lock(args.week) if args.command == "lock" else json.dumps(grade(args.week), indent=2))
