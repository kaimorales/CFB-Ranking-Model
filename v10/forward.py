"""Manual V10.1 prospective test. Publication and host verification are external."""

import argparse
import csv
import hashlib
import json
import subprocess
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import numpy as np

from audit.trials import Adaptive, evidence
from v2 import forward as v2
from v2.evaluate import DATA, ROOT, write_results
from v3 import plays
from v3.metrics import home_probability, metrics
from v4.forward import inputs
from v9.model import HOME

from .calibration import combine

OUT = DATA / "v10/forward/2027"
# Frozen using scales on data/v10/games.csv through 2026. See forward.md.
FACTORS = (1.0153230467299177, 1.4558235934412906)
FINALS = {
    "v9": "3f1d6eca3c05e7643d518a3ff02555df06db92bceaf1eed3a52b16937039a083",
    "v10": "7a5c044b8a715b053741b915a19811ea0dcf2d88a4077105b8a8b5a8e05a7458",
}


def finals(version):
    raw = (DATA / version / "ratings.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FINALS[version]:
        raise ValueError("Historical ratings changed")
    return {
        r["id"]: float(r["rating"])
        for r in csv.DictReader(StringIO(raw.decode()))
        if r["year"] == "2026" and r["final"] == "True"
    }


def forecast(base, third):
    """Use only earlier weekly blocks, matching the archived score and play solvers."""
    ids = {t: i["id"] for t, i in base["teams"].items()}
    past = [g for w in base["prior"] for g in w["games"]]
    prior = {g["id"] for g in past}
    future = {g["id"] for g in base["games"]}
    boxes = plays.read_csv(StringIO(third["csv"]))
    if (
        not past
        or any(not w["games"] for w in base["prior"])
        or len(prior) != len(past)
        or len(future) != len(base["games"])
        or prior & future
        or not boxes.keys() <= prior
        or any(
            g["hp"] == g["ap"] or v2.stamp(g["date"]) >= v2.stamp(base["created"])
            for g in past
        )
        or any("hp" in g or "ap" in g for g in base["games"])
    ):
        raise ValueError("Invalid prior games or target-week evidence")
    score, mixed = finals("v9"), finals("v10")
    if score.keys() != mixed.keys():
        raise ValueError("Different opening fields")
    # V10 is the unscaled mean of the score and efficiency ratings.
    initial = np.array([score.get(i, 0.0) for i in ids.values()])
    efficiency = 2 * np.array([mixed.get(i, 0.0) for i in ids.values()]) - initial
    opening = 0.75 * combine(initial, efficiency, FACTORS)
    reference, challenger = Adaptive(opening), Adaptive(opening)
    index = {team: i for i, team in enumerate(ids)}
    for block in base["prior"]:
        games = block["games"]
        design = np.zeros((len(games), len(ids)))
        points = np.empty(len(games))
        for i, g in enumerate(games):
            design[i, index[g["home"]]] = 1
            design[i, index[g["away"]]] = -1
            score_gap, play_gap, _ = evidence(g, ids, boxes, FACTORS)
            points[i] = combine(score_gap, play_gap, FACTORS)
        # Without drift the weekly update equals the V10.1 simultaneous average.
        reference.observe(design, points, drift=False)
        challenger.observe(design, points)
    field = dict(zip(ids, reference.rating.tolist(), strict=True))
    adaptive = dict(zip(ids, challenger.rating.tolist(), strict=True))
    picks = {}
    for g in base["games"]:
        h, away = g["home"], g["away"]
        gap = field[h] - field[away]
        alt = adaptive[h] - adaptive[away]
        venue = 0 if g["neutral"] else HOME
        adjusted = gap + venue
        picks[g["id"]] = {
            "home": h,
            "away": away,
            "date": g["date"],
            "neutralSite": g["neutral"],
            "v101": gap,
            "pick": v2.pick(h, away, gap),
            "homeMargin": adjusted,
            "homeProbability": home_probability(adjusted),
            "adaptive": alt,
            "adaptivePick": v2.pick(h, away, alt),
            "adaptiveHomeMargin": alt + venue,
            "adaptiveHomeProbability": home_probability(alt + venue),
        }
    return {
        "ratings": field,
        "adaptiveRatings": adaptive,
        "adaptiveOrder": sorted(adaptive, key=lambda t: (-adaptive[t], t)),
        "order": sorted(field, key=lambda t: (-field[t], t)),
        "games": picks,
        "coverage": {
            "prior": len(past),
            "matched": len(boxes),
            "omitted": sorted(prior - boxes.keys()),
        },
    }


def revision():
    source = v2.revision()
    if subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "v3",
            "v4/forward.py",
            "audit/trials.py",
            "v9/model.py",
            "v10",
        ],
        cwd=ROOT,
    ):
        raise ValueError("Commit the prospective model before locking")
    return source


def path(week, name="week"):
    if week not in v2.WEEKS:
        raise ValueError("Only 2027 weeks 6–14")
    return OUT / f"{name}-{week:02}.json"


def write(file, data):
    payload = json.dumps(data, allow_nan=False, indent=2) + "\n"
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x") as out:
        out.write(payload)


def lock(week):
    file = path(week)
    if file.exists():
        raise FileExistsError(file)
    base, third, digest, kickoff = inputs(week)
    if not v2.stamp(third["created"]) <= v2.now() < kickoff:
        raise ValueError("Outside pregame window")
    source = revision()
    saved = forecast(base, third)
    saved.update(
        year=2027,
        week=week,
        through=week - 1,
        revision=source,
        created=v2.now().isoformat(),
        firstKickoff=base["firstKickoff"],
        v3Sha256=digest,
        factors=FACTORS,
    )
    if (
        source != revision()
        or inputs(week)[2] != digest
        or not v2.stamp(third["created"])
        <= v2.stamp(saved["created"])
        <= v2.now()
        < kickoff
    ):
        raise ValueError("Changed inputs or missed kickoff")
    write(file, saved)
    return file


def verified(week):
    raw = path(week).read_bytes()
    saved = json.loads(raw)
    base, third, digest, kickoff = inputs(week)
    if (
        (saved["year"], saved["week"], saved["through"]) != (2027, week, week - 1)
        or saved["firstKickoff"] != base["firstKickoff"]
        or saved["v3Sha256"] != digest
        or saved["factors"] != list(FACTORS)
        or not v2.stamp(third["created"]) <= v2.stamp(saved["created"]) < kickoff
        or any(saved[k] != v for k, v in forecast(base, third).items())
    ):
        raise ValueError("Late prediction or changed inputs or picks")
    return saved, hashlib.sha256(raw).hexdigest()


def receipt(saved, url, received):
    # The human operator verifies the external receipt against the published files.
    link = urlsplit(url)
    if (
        link.scheme != "https"
        or not link.hostname
        or not v2.stamp(saved["created"])
        <= v2.stamp(received)
        < v2.stamp(saved["firstKickoff"])
        or v2.stamp(received) > v2.now()
    ):
        raise ValueError("Expected an HTTPS publication receipt before kickoff")
    return {"receipt": url, "received": received}


def record(week, url, received):
    saved, digest = verified(week)
    write(
        path(week, "receipt"), dict(lockSha256=digest, **receipt(saved, url, received))
    )
    return tracker()


def grade(week, v7_receipt=None):
    if path(week, "result").exists():
        raise FileExistsError(path(week, "result"))
    saved, digest = verified(week)
    proof = json.loads(path(week, "receipt").read_text())
    if proof["lockSha256"] != digest or v2.now() < v2.stamp(saved["firstKickoff"]):
        raise ValueError("Changed submission or no kickoff yet")
    receipt(saved, proof["receipt"], proof["received"])
    comparison = None
    if v7_receipt:
        from v7 import forward as v7

        seventh = json.loads((v7.OUT / path(week).name).read_text())
        comparison = receipt(seventh, *v7_receipt)
        rows = v7.grade(week)["games"]
    else:
        rows = v2.grade(week)["games"]
    report = score(saved, digest, proof, comparison, rows)
    write(path(week, "result"), report)
    tracker()
    return report


def score(saved, digest, proof, comparison, rows):
    if (
        len(rows) != len(saved["games"])
        or {r["id"] for r in rows} != saved["games"].keys()
    ):
        raise ValueError("Different fixtures")
    for r in rows:
        g = saved["games"][r["id"]]
        if any(r[k] != g[k] for k in ("home", "away", "neutralSite")):
            raise ValueError("Changed sides or venue")
        for key in ("v101", "adaptive"):
            if r.get(key, g[key]) != g[key]:
                raise ValueError("Changed weekly prediction")
            r[key] = g[key]
    primary = [r for r in rows if r["ap"] is not None]
    keys = ["v101", "adaptive"] + (["v7"] if comparison else [])
    return {
        "lockSha256": digest,
        "proof": proof,
        "v7Proof": comparison,
        "ap": sum(r["ap"] for r in primary),
        "primary": {k: metrics(primary, k) for k in keys},
        "fbs": {k: metrics(rows, k) for k in keys},
        "games": rows,
    }


def tracker():
    weeks = []
    for week in v2.WEEKS:
        if not path(week, "receipt").exists():
            continue
        saved, digest = verified(week)
        proof = json.loads(path(week, "receipt").read_text())
        receipt(saved, proof["receipt"], proof["received"])
        if proof["lockSha256"] != digest:
            raise ValueError("Publication no longer matches the lock")
        row = dict(
            week=week,
            created=saved["created"],
            firstKickoff=saved["firstKickoff"],
            lock=f"data/v10/forward/2027/{path(week).name}",
            publicLock=f"data/forward/2027/{path(week).name}",
            strength=None,
            status="locked",
            n=None,
            ap=None,
            v101=None,
            adaptive=None,
            adaptiveFbs=None,
            v7=None,
            fbsN=None,
            fbsCorrect=None,
            **proof,
        )
        if path(week, "result").exists():
            result = json.loads(path(week, "result").read_text())
            if result != score(
                saved, digest, proof, result["v7Proof"], result["games"]
            ):
                raise ValueError("Changed grade or publication evidence")
            ap = result["primary"]
            all_games = result["fbs"]["v101"]
            # Publish the official picks independently of the research comparisons.
            games = result["games"]
            public = f"results-{week:02}.csv"
            write_results(OUT / public, (dict(g, year=2027) for g in games))
            row.update(
                strength=sum(g["strength"] for g in games if g["ap"] is not None),
                publicResult=f"data/v10/forward/2027/{public}",
                status="graded",
                n=ap["v101"]["n"],
                ap=result["ap"],
                v101=ap["v101"]["higher"],
                adaptive=ap["adaptive"]["higher"],
                adaptiveFbs=result["fbs"]["adaptive"]["higher"],
                v7=ap.get("v7", {}).get("higher"),
                fbsN=all_games["n"],
                fbsCorrect=all_games["higher"],
                result=f"data/v10/forward/2027/{path(week, 'result').name}",
            )
        weeks.append(row)
    OUT.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=OUT, delete=False) as out:
        out.write(
            "window.cfb2027 = "
            + json.dumps({"year": 2027, "weeks": weeks}, allow_nan=False)
            + ";\n"
        )
    Path(out.name).replace(OUT / "tracker.js")
    return OUT / "tracker.js"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tracker")
    for name in ("lock", "record", "grade"):
        sub = commands.add_parser(name)
        sub.add_argument("week", type=int, choices=v2.WEEKS)
        if name == "record":
            sub.add_argument("url")
            sub.add_argument("received")
        if name == "grade":
            sub.add_argument("--v7-receipt", nargs=2, metavar=("URL", "RECEIVED"))
    args = parser.parse_args()
    if args.command == "lock":
        print(lock(args.week))
    elif args.command == "record":
        print(record(args.week, args.url, args.received))
    elif args.command == "grade":
        print(json.dumps(grade(args.week, args.v7_receipt), indent=2))
    else:
        print(tracker())
