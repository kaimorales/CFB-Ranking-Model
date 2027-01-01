"""Rebuild compact snapshots with python -m v2.data [year ...] (Python 3.12).

Sources: ESPN FBS standings (IDs, conferences), regular-season scoreboards
(results, venue) and weekly AP and AFCA Coaches polls (rank, vote points).
Only retain minimal fields used by the replay. Datetimes are UTC. Poll
timestamps identify issue dates, not the exact minute of release. Use
the pre-week poll for the entire week, including delayed Sunday games
(2020 weeks 11 and 14, 2026 week 11).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data" / "seasons"
SITE = "https://site.api.espn.com/apis"
CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football"
# Pinned field and completed FBS matchup counts keep partial responses out.
TEAM_COUNTS = dict(enumerate((128, 128, 130, 130, 130, 128, 130, 131, 133, 134, 136, 138), 2015))
GAME_COUNTS = dict(enumerate((724, 719, 736, 733, 734, 508, 732, 734, 750, 752, 762, 775), 2015))
# In 2020 the regular season continued beyond Army–Navy due to COVID rescheduling.
WEEKS = {y: 16 if y in (2019, 2020, 2024, 2025) else 15 for y in TEAM_COUNTS}


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                return json.load(response)
        except (URLError, TimeoutError) as err:
            if (isinstance(err, HTTPError) and err.code < 500 and err.code != 429) or attempt == 3:
                raise
            sleep(2 ** attempt)


def field(year):
    standings = fetch(f"{SITE}/v2/sports/football/college-football/standings?season={year}&group=80")
    teams = {entry["team"]["location"]: dict(id=entry["team"]["id"], conference=c["shortName"])
             for c in standings["children"]
             for div in c.get("children", [c])
             for entry in div["standings"]["entries"]}
    if len(teams) != TEAM_COUNTS[year] or len({t["id"] for t in teams.values()}) != len(teams):
        raise ValueError(f"Unexpected FBS field in {year}")
    return dict(sorted(teams.items()))


def rankings(year, week, kind, names):
    # ESPN moved the preseason entry from regular W1 to preseason W1 in 2025.
    # The next 2020 ballots came out Sept 13, after Week 2 ended.
    if year == 2020 and week == 2:
        week = 1
    phase = 1 if year >= 2025 and week == 1 else 2
    url = f"{CORE}/seasons/{year}/types/{phase}/weeks/{week}/rankings/{kind}"
    poll = fetch(url)
    if (poll["season"]["year"] != year or poll["occurrence"]["number"] != week or
            poll["name"] != ("AP Top 25" if kind == 1 else "AFCA Coaches Poll")):
        raise ValueError(f"Unexpected poll for {url}: {poll['name']} {poll['occurrence']}")
    ranks = {}
    for item in poll["ranks"]:
        id_ = item["team"]["$ref"].split("?")[0].split("/")[-1]
        rank = int(item["current"])
        name = names[id_]
        if rank not in range(1, 26) or name in ranks:
            raise ValueError(f"Unexpected rank for {name} in {url}: {rank}")
        ranks[name] = rank if kind == 1 else dict(rank=rank, points=int(item["points"]))
    if len(ranks) < 25:
        raise ValueError(f"Incomplete poll: {url}")
    return ranks, poll["date"]


def normalize(event, year, week, names):
    status = event["status"]["type"]
    if status["name"] != "STATUS_FINAL":
        if status["name"] in {"STATUS_CANCELED", "STATUS_POSTPONED", "STATUS_SUSPENDED"}:
            return None
        raise ValueError(f"Unexpected status {event['id']}: {status}")
    if event["season"]["type"] != 2 or event["season"]["year"] != year or event["week"]["number"] != week:
        raise ValueError(f"Wrong season or week: {year} {week} {event['id']}")
    game = event["competitions"][0]
    sides = {team["homeAway"]: team for team in game["competitors"]}
    home, away = sides["home"], sides["away"]
    if home["id"] not in names or away["id"] not in names:
        return None
    return dict(id=event["id"], date=event["date"], home=names[home["id"]], away=names[away["id"]],
                hp=int(home["score"]), ap=int(away["score"]), neutral=game["neutralSite"])


def load_week(year, week, names):
    board = fetch(f"{SITE}/site/v2/sports/football/college-football/scoreboard"
                  f"?dates={year}&groups=80&limit=300&seasontype=2&week={week}")
    events = board["events"]
    games = [g for event in events if (g := normalize(event, year, week, names))]
    games.sort(key=lambda game: (game["date"], game["id"]))
    ap, ap_date = rankings(year, week, 1, names)
    coaches, coaches_date = rankings(year, week, 2, names)
    return dict(week=week, ap=ap, coaches=coaches, apDate=ap_date, coachesDate=coaches_date,
                games=games)


def download(year):
    teams = field(year)
    names = {team["id"]: name for name, team in teams.items()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        weeks = list(pool.map(lambda w: load_week(year, w, names), range(1, WEEKS[year] + 1)))
    return dict(year=year, teams=teams, weeks=weeks)


def validate(data):
    year = data["year"]
    weeks = data["weeks"]
    if [w["week"] for w in weeks] != list(range(1, WEEKS[year] + 1)):
        raise ValueError(f"Unexpected week sequence in {year}")
    seen = set()
    previous = None
    teams = set()
    for week in weeks:
        if not week["games"]:
            raise ValueError(f"Empty week {year} {week['week']}")
        start = datetime.fromisoformat(week["games"][0]["date"])
        if previous and start <= previous:
            raise ValueError(f"Overlapping weeks: {year} {week['week']}")
        for poll in ("ap", "coaches"):
            date = week[poll + "Date"]
            if not date or datetime.fromisoformat(date).date() >= start.date():
                raise ValueError(f"Late poll: {year} {week['week']} {poll} {date} {start}")
            if len(week[poll]) < 25 or not week[poll].keys() <= data["teams"].keys():
                raise ValueError(f"Incomplete or unmatched {poll} in {year} week {week['week']}")
        for g in week["games"]:
            kickoff = datetime.fromisoformat(g["date"])
            if kickoff.year != year or (previous and kickoff < previous):
                raise ValueError(f"Invalid kickoff order for {g['id']}")
            if g["home"] == g["away"] or min(g["hp"], g["ap"]) < 0 or g["hp"] == g["ap"]:
                raise ValueError(f"Invalid matchup or tied final for {g['id']}")
            if g["id"] in seen:
                raise ValueError(f"Duplicate game {year} {week['week']} {g['id']}")
            seen.add(g["id"])
            teams.update([g["home"], g["away"]])
            previous = kickoff
    if len(seen) != GAME_COUNTS[year] or len(data["teams"]) != TEAM_COUNTS[year]:
        raise ValueError(f"Check {year} coverage: {len(seen)} games, {len(data['teams'])} teams")
    # New Mexico State appears in 2020 standings but played only spring FCS games.
    inactive = {"New Mexico State"} if year == 2020 else set()
    if teams != set(data["teams"]) - inactive:
        raise ValueError(f"Unexpected participants: {(set(data['teams']) - inactive) ^ teams}")
    if not any({g["home"], g["away"]} == {"Army", "Navy"} for g in weeks[-2 if year == 2020 else -1]["games"]):
        raise ValueError(f"Missing Army–Navy in {year}")
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="*", type=int, metavar="YEAR")
    DATA.mkdir(parents=True, exist_ok=True)
    for y in parser.parse_args().years or TEAM_COUNTS:
        snapshot = download(y)
        size = validate(snapshot)
        (DATA / f"{y}.json").write_text(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(y, len(snapshot["teams"]), "teams", size, "games", flush=True)
