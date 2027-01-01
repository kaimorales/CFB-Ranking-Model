"""Manually lock and grade 2027 weekly forecasts. See forward.md before use."""

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re
import subprocess

from . import data
from .evaluate import ROOT, breakdown
from .ratings import HOME, SCALE, PENALTY, ratings

YEAR = 2027
WEEKS = range(6, 15)
OUT = ROOT / "data" / "forward" / str(YEAR)


def now():
    return datetime.now(UTC)


def stamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.year != YEAR:
        raise ValueError(f"Expected a dated {YEAR} event with a timezone: {value}")
    return dt


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()

    if git("status", "--porcelain", "--", "v2"):
        raise ValueError("Commit the v2 source and protocol before locking")
    return git("rev-parse", "HEAD")


def field(expected):
    result = data.fetch(f"{data.SITE}/v2/sports/football/college-football/standings?season={YEAR}&group=80")
    teams = {e["team"]["location"]: {"id": e["team"]["id"]}
             for c in result["children"] for d in c.get("children", [c])
             for e in d["standings"]["entries"]}
    if len(teams) != expected or len({v["id"] for v in teams.values()}) != expected:
        raise ValueError("Incomplete or duplicate FBS field")
    return teams


def slate(week, names, pregame=False):
    board = data.fetch(f"{data.SITE}/site/v2/sports/football/college-football/scoreboard"
                       f"?dates={YEAR}&groups=80&limit=300&seasontype=2&week={week}")
    games = []
    for event in board["events"]:
        if (event["season"]["year"], event["season"]["type"], event["week"]["number"]) != (YEAR, 2, week):
            raise ValueError(f"Unexpected season or week for {event['id']}")
        competition = event["competitions"][0]
        sides = {t["homeAway"]: t["id"] for t in competition["competitors"]}
        if sides["home"] not in names or sides["away"] not in names:
            continue
        status = event["status"]["type"]["name"]
        if status == "STATUS_CANCELED":
            continue
        if status != ("STATUS_SCHEDULED" if pregame else "STATUS_FINAL"):
            raise ValueError(f"Unexpected game status for {event['id']}: {status}")
        game = dict(id=event["id"], date=event["date"], home=names[sides["home"]],
                    away=names[sides["away"]], neutral=competition["neutralSite"])
        if not pregame:
            final = data.normalize(event, YEAR, week, names)
            if final["hp"] == final["ap"] or stamp(final["date"]) >= now():
                raise ValueError(f"Invalid final score or date for {event['id']}")
            game = final
        games.append(game)
    if not games or len(board["events"]) >= 300 or len({g["id"] for g in games}) != len(games):
        raise ValueError(f"Empty, truncated or duplicate schedule in week {week}")
    return sorted(games, key=lambda g: (stamp(g["date"]), g["id"]))


def pick(home, away, diff):
    return None if abs(diff) < 1e-9 else (home if diff > 0 else away)


def forecast(week, teams, prior, schedule, ap, ap_date, created, source):
    """Validate the common cutoff and materialize picks without any target scores."""
    if (HOME, SCALE, PENALTY) != (3, 28, 3) or week not in WEEKS or not re.fullmatch("[a-f0-9]{40}", source):
        raise ValueError("Unexpected specification, week or source revision")
    if [w["week"] for w in prior] != list(range(1, week)) or not all(w["games"] for w in prior):
        raise ValueError("Incomplete training weeks")
    seen = [g["id"] for w in prior for g in w["games"]] + [g["id"] for g in schedule]
    if len(set(seen)) != len(seen) or not schedule:
        raise ValueError("Duplicate or empty schedule")
    if len(ap) < 25 or not ap.keys() <= teams.keys() or max(ap.values()) > 25:
        raise ValueError("Incomplete AP poll")
    ranks = sorted(ap.values())
    if any(r != i + 1 and (i == 0 or r != ranks[i-1]) for i, r in enumerate(ranks)):
        raise ValueError("Inconsistent AP ranks")
    start = min(stamp(g["date"]) for g in schedule)
    if not stamp(ap_date) <= created < start:
        raise ValueError("Lock must follow AP publication and precede the first kickoff")
    if max(stamp(g["date"]) for w in prior for g in w["games"]) >= created:
        raise ValueError("Training data include a future kickoff")
    scores = ratings(dict(teams=teams, weeks=prior), week - 1, "strength")
    if scores.keys() != teams.keys() or not all(map(math.isfinite, scores.values())):
        raise ValueError("Incomplete model order")
    games = []
    for g in schedule:
        home, away = g["home"], g["away"]
        games.append(dict(g, modelPick=pick(home, away, scores[home] - scores[away]),
                          apPick=pick(home, away, ap.get(away, 26) - ap.get(home, 26))))
    return dict(year=YEAR, week=week, through=week - 1, revision=source,
                created=created.isoformat(), firstKickoff=start.isoformat(),
                teams=teams, prior=prior, ap=ap, apDate=ap_date,
                order=list(scores), ratings=scores, games=games)


def lock(week, expected):
    if week not in WEEKS or now().year != YEAR:
        raise ValueError("Locks are only available in 2027, weeks 6–14")
    path = OUT / f"week-{week:02}.json"
    if path.exists():
        raise FileExistsError(f"Week {week} already locked")
    source = revision()
    teams = field(expected)
    names = {t["id"]: name for name, t in teams.items()}
    prior = [dict(week=w, games=slate(w, names)) for w in range(1, week)]
    ap, date = data.rankings(YEAR, week, 1, names)
    schedule = slate(week, names, pregame=True)
    snapshot = forecast(week, teams, prior, schedule, ap, date, now(), source)
    payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if revision() != source or now() >= stamp(snapshot["firstKickoff"]):
        raise ValueError("Revision changed or kickoff deadline missed")
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(payload)
    return path


def grade(week):
    saved = json.loads((OUT / f"week-{week:02}.json").read_text())
    teams = field(len(saved["teams"]))
    names = {t["id"]: name for name, t in teams.items()}
    ap, date = data.rankings(YEAR, week, 1, names)
    finals = slate(week, names)
    schedule = [{k: v for k, v in game.items() if k not in ("hp", "ap")} for game in finals]
    # Verify the published inputs and picks. Never rebuild them with revised prior scores.
    check = forecast(week, teams, saved["prior"], schedule, ap, date,
                     stamp(saved["created"]), saved["revision"])
    expected = check.pop("ratings")
    locked = saved["ratings"]
    if (locked.keys() != expected.keys() or
            any(not math.isclose(locked[t], expected[t], abs_tol=1e-10, rel_tol=0) for t in expected) or
            check != {k: v for k, v in saved.items() if k != "ratings"}):
        raise ValueError("Snapshot differs from the frozen forecast, AP or final schedule")
    active = {g[k] for w in saved["prior"] for g in w["games"] for k in ("home","away")}
    ranks = {t:i for i,t in enumerate((name for name in saved["order"] if name in active),1)}
    rows = []
    for g, result in zip(saved["games"], finals, strict=True):
        h, a = g["home"], g["away"]
        winner = h if result["hp"] > result["ap"] else a
        rows.append(dict(id=g["id"], date=g["date"], home=h, away=a, week=week, winner=winner,
                         homePoints=result["hp"], awayPoints=result["ap"], neutralSite=g["neutral"],
                         modelPick=g["modelPick"], apPick=g["apPick"],
                         higher=1 if g["modelPick"] == h else -1 if g["modelPick"] == a else 0,
                         homeRank=ranks.get(h), awayRank=ranks.get(a),
                         homeAP=ap.get(h), awayAP=ap.get(a),
                         strength=0.5 if g["modelPick"] is None else int(g["modelPick"] == winner),
                         ap=None if g["apPick"] is None else int(g["apPick"] == winner)))
    summary = breakdown(rows)
    return dict(year=YEAR, week=week, revision=saved["revision"], created=saved["created"],
                summary={k: v for k, v in summary.items() if v["n"]}, games=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("lock", "grade"):
        sub = commands.add_parser(command)
        sub.add_argument("week", type=int, choices=WEEKS)
        if command == "lock":
            sub.add_argument("--teams", required=True, type=int, help="Verified 2027 FBS membership count")
    args = parser.parse_args()
    if args.command == "lock":
        print(lock(args.week, args.teams))
    else:
        print(json.dumps(grade(args.week), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
