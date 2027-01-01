"""Optional 2027 V5 companion. See forward.md for independent publication evidence."""
import argparse
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from v2 import forward as v2
from v2.evaluate import DATA, ROOT
from v3 import forward as v3
from v4 import forward as v4
from . import model, replay, special, style

OUT = DATA / "v5" / "forward" / "2027"
REPORT = DATA / "v5" / "report.json"


def inputs(week):
    base, prior, digest, kickoff = v4.inputs(week)
    raw = (v4.OUT / f"week-{week:02}.json").read_bytes()
    saved = json.loads(raw)
    if ((saved["year"], saved["week"], saved["through"]) != (2027, week, week-1)
            or saved["v3Sha256"] != digest or saved["v2Sha256"] != prior["v2Sha256"]
            or saved["firstKickoff"] != base["firstKickoff"]
            or not v2.stamp(prior["created"]) <= v2.stamp(saved["created"]) < kickoff):
        raise ValueError("Late or inconsistent baseline locks")
    check = v4.forecast(base, saved["features"], saved["weights"])
    if (saved["columns"] != list(v4.model.NAMES)
            or any(saved[key] != value for key, value in check.items())):
        raise ValueError("Changed V4 inputs")
    return base, prior, saved, hashlib.sha256(raw).hexdigest(), kickoff


def coefficients(prior):
    v3weights = json.loads(v3.REPORT.read_text())["nextWeights"]
    report = json.loads(REPORT.read_text())
    no_players = report["nextNoPlayers"]
    weights = report["nextWeights"]
    if (prior["weights"] != v3weights or len(v3weights) != 8 or
            len(no_players) != len(v4.model.NAMES) or any(no_players[11:]) or
            list(map(len, weights)) != [len(model.START), len(model.TOTAL_START)]):
        raise ValueError("Inconsistent frozen weights")
    return dict(v3Weights=v3weights, noPlayers=no_players, weights=weights)


def download(season):
    games = [g for block in season["weeks"] for g in block["games"]]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "2027.parquet"
        with urlopen(v3.SOURCE, timeout=120) as response, path.open("wb") as out:
            copyfileobj(response, out)
        return style.from_games(path, games, season["teams"]), special.read(path, season)


def forecast(base, prior, features, coefficients, splits, kicks):
    ids = [g["id"] for w in base["prior"] for g in w["games"]]
    expected = set(ids)
    if not ids or len(expected) != len(ids) or any(g["id"] in expected for g in base["games"]):
        raise ValueError("Empty, repeated or overlapping fixtures")
    coverage = {}
    for key, data in (("style", splits), ("special", kicks)):
        if not data.keys() <= expected:
            raise ValueError(f"{key} contains an out-of-sample game")
        coverage[key] = dict(matched=len(data), prior=len(ids), omitted=sorted(expected-data.keys()))
    anchor = {}
    for team, row in features.items():
        old = fsum(x*w for x, w in zip(row[:8], coefficients["v3Weights"], strict=True))
        if not isclose(old, prior["ratings"][team], abs_tol=1e-8, rel_tol=0):
            raise ValueError("V3 and V4 features disagree")
        reduced = fsum(x*w for x, w in zip(row, coefficients["noPlayers"], strict=True))
        anchor[team] = (old + reduced) / 2
    season = dict(year=2027, teams=base["teams"], weeks=base["prior"])
    profiles = model.profiles(season, base["through"], splits, kicks, anchor)
    state = model.snapshot(profiles, coefficients["weights"])
    ratings = dict(zip(state["teams"], state["mean"].tolist(), strict=True))
    idx = {t: i for i, t in enumerate(state["teams"])}
    games = {}
    for game in base["games"]:
        h, a = game["home"], game["away"]
        i, j = idx[h], idx[a]
        gap = ratings[h] - ratings[a]
        margin, total, drives, volatility = (float(state[k][i, j]) for k in
                                             ("margin", "total", "drives", "volatility"))
        adjusted = margin + (0 if game["neutral"] else 3)
        home_win = float(model.probability(adjusted, total, drives, volatility))
        games[game["id"]] = dict(home=h, away=a, v5=gap, pick=v2.pick(h, a, gap),
                                 direct=float(state["matrix"][i, j]-.5), margin=margin,
                                 total=total, drives=drives, volatility=volatility,
                                 homeMargin=adjusted, homeWin=home_win)
    return dict(coverage=coverage, ratings=ratings, order=sorted(ratings, key=ratings.get, reverse=True),
                games=games)


def revision():
    source = v4.revision()
    paths = ["v5", "data/v3/report.json", "data/v5/report.json"]
    if subprocess.check_output(["git", "status", "--porcelain", "--", *paths], cwd=ROOT):
        raise ValueError("Commit the model and frozen inputs first")
    return source


def lock(week):
    path = OUT / f"week-{week:02}.json"
    if path.exists():
        raise FileExistsError(path)
    base, prior, last, digest, kickoff = inputs(week)
    if not v2.stamp(last["created"]) <= v2.now() < kickoff:
        raise ValueError("Outside the pregame window")
    source = revision()
    params = coefficients(prior)
    splits, kicks = download(dict(year=2027, teams=base["teams"], weeks=base["prior"]))
    picks = forecast(base, prior, last["features"], params, splits, kicks)
    saved = dict(year=2027, week=week, through=week-1, created=v2.now().isoformat(),
                 firstKickoff=base["firstKickoff"], revision=source, v2Sha256=last["v2Sha256"],
                 v3Sha256=last["v3Sha256"], v4Sha256=digest, coefficients=params,
                 style=splits, special=kicks, **picks)
    payload = json.dumps(saved, allow_nan=False, separators=(",", ":")) + "\n"
    if (revision() != source or inputs(week)[3] != digest or
            not v2.stamp(last["created"]) <= v2.stamp(saved["created"]) <= v2.now() < kickoff):
        raise ValueError("Changed inputs or missed kickoff")
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(payload)
    return path


def score(rows):
    if not rows:
        return dict(n=0, higher=0, direct=0, venue=0, mae=None, rmse=None, brier=None, log_loss=None)
    result = replay.forecasts(rows)["v5"]
    result["direct"] = result["higher"]
    result["higher"] = sum(replay.credit(r, "v5") for r in rows)
    return result


def grade(week):
    saved = json.loads((OUT / f"week-{week:02}.json").read_text())
    base, prior, last, digest, kickoff = inputs(week)
    if ((saved["year"], saved["week"], saved["through"]) != (2027, week, week-1)
            or saved["v4Sha256"] != digest or saved["v3Sha256"] != last["v3Sha256"]
            or saved["v2Sha256"] != last["v2Sha256"] or saved["firstKickoff"] != base["firstKickoff"]
            or not v2.stamp(last["created"]) <= v2.stamp(saved["created"]) < kickoff):
        raise ValueError("Late submission or changed baselines")
    params = coefficients(prior)
    check = forecast(base, prior, last["features"], params, saved["style"], saved["special"])
    if saved["coefficients"] != params or any(saved[k] != v for k, v in check.items()):
        raise ValueError("Changed forecast")
    report = v4.grade(week)
    report["coverage"] = saved["coverage"]
    for row in report["games"]:
        game = saved["games"][row["id"]]
        row.update({k: v for k, v in game.items() if k not in ("home", "away", "pick")})
        row["v5Pick"] = game["pick"]
    report["primary"]["v5"] = score([r for r in report["games"] if r["ap"] is not None])
    report["fbs"]["v5"] = score(report["games"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "grade"])
    parser.add_argument("week", type=int, choices=v2.WEEKS)
    args = parser.parse_args()
    print(lock(args.week) if args.command == "lock" else json.dumps(grade(args.week), indent=2))
