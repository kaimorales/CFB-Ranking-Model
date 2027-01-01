"""Build history.json. Compare higher-ranked teams with the next week's results.

2025 uses the first versions of the Top 25 committed to index.html. See
https://github.com/kaimorales/CFB-Ranking-Model/blob/<commit>/index.html
for each source below. 2026 is a retrospective replay with the same inputs
as season.py, truncated before the week under evaluation. No postseason.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json

import pandas as pd

from model import coaches_maps, score_season
from season import BOARD, CORE, EASTERN, ROOT, SITE, WEEKS, fetch, game_rows, load_week, poll_table, schools

# Ranking week -> first commit containing the pre-game rankings, Eastern time.
PUBLISHED = {
    5: ("18fb0a8", "2025-10-03T23:39:08-04:00"),
    6: ("6473633", "2025-10-05T19:12:07-04:00"),
    7: ("a047b18", "2025-10-13T12:09:17-04:00"),
    8: ("0389fc9", "2025-10-20T01:02:21-04:00"),
    9: ("1cd2880", "2025-10-30T12:15:37-04:00"),
}


def archived_ranks(week):
    with (ROOT / "archive" / f"2025-week{week}.csv").open() as file:
        ranks = {row["team"]: int(row["Rank"]) for row in csv.DictReader(file)}
    if week == 7:
        # The Oct 20 archive (b9cc832) revised Oct 13's published table
        # after Week 8 ended. Restore the three changed spots for scoring.
        del ranks["Texas"]
        ranks.update({"LSU": 8, "Oregon": 9, "Nebraska": 25})
    if len(ranks) != 25 or set(ranks.values()) != set(range(1, 26)):
        raise ValueError(f"Invalid 2025 Week {week} archive")
    return ranks


def fields(year):
    standings = fetch(f"{SITE}/v2/sports/football/college-football/standings?season={year}&group=80")
    if year == 2026:
        return schools(standings)
    teams = {entry["team"]["id"]: entry["team"]["location"]
             for conf in standings["children"]
             for div in conf.get("children", [conf])
             for entry in div["standings"]["entries"]}
    if len(teams) != 136 or len(set(teams.values())) != 136:
        raise ValueError("Incomplete or ambiguous 2025 FBS field")
    return teams, None


def ap_ranks(year, week, teams):
    poll = fetch(f"{CORE}/seasons/{year}/types/2/weeks/{week}/rankings/1")
    ranks = {}
    for entry in poll["ranks"]:
        team_id = entry["team"]["$ref"].split("?")[0].split("/")[-1]
        ranks[teams[team_id]] = entry["current"]
    if (poll["name"] != "AP Top 25" or poll["season"]["year"] != year
            or poll["occurrence"]["number"] != week or len(ranks) < 25
            or not all(1 <= r <= 25 for r in ranks.values())):
        raise ValueError(f"Invalid AP poll for {year} Week {week}")
    return ranks, datetime.fromisoformat(poll["date"])


def preference(home, away):
    """Unranked ties unranked. Any Top 25 team outranks an unranked team."""
    if home == away:
        return None
    return "home" if away is None or (home is not None and home < away) else "away"


def eastern_day(time):
    return time.astimezone(EASTERN).date().isoformat()


def matchup(event, teams, model, ap):
    competition = event["competitions"][0]
    sides = {}
    for side in competition["competitors"]:
        team = teams[side["id"]]
        sides[side["homeAway"]] = dict(team=team, score=int(side["score"]),
                                       model=model.get(team), ap=ap.get(team))
    home, away = sides["home"], sides["away"]
    if home["score"] == away["score"]:
        raise ValueError(f"Unexpected tied final {event['id']}")
    return dict(id=event["id"], year=event["season"]["year"], week=event["week"]["number"],
                date=eastern_day(datetime.fromisoformat(event["date"])), neutral=competition["neutralSite"],
                home=home, away=away, model=preference(home["model"], away["model"]),
                ap=preference(home["ap"], away["ap"]),
                winner="home" if home["score"] > away["score"] else "away")


def load_2025(week):
    board = BOARD.replace("dates=2026", "dates=2025")
    return None, fetch(f"{board}&seasontype=2&week={week}")["events"]


def replay(year):
    teams, conferences = fields(year)
    weeks = range(5, 11) if year == 2025 else WEEKS
    seen, rows, polls, history, summary = set(), [], {}, [], []
    previous_end = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        schedule = pool.map(load_2025 if year == 2025 else load_week, weeks)
        for week, (coaches, events) in zip(weeks, schedule, strict=True):
            games = []
            for event in sorted(events, key=lambda e: e["date"]):
                if (event["id"] in seen or event["season"]["year"] != year
                        or event["season"]["type"] != 2 or event["week"]["number"] != week
                        or event["status"]["type"]["name"] != "STATUS_FINAL"):
                    raise ValueError(f"Invalid game {event['id']} for {year} Week {week}")
                seen.add(event["id"])
                if all(t["id"] in teams for t in event["competitions"][0]["competitors"]):
                    games.append(event)
            start = datetime.fromisoformat(games[0]["date"])
            if previous_end and previous_end >= start:
                raise ValueError(f"Overlapping weeks for {year} Week {week}")

            # Score first. Append this week's results and Coaches Poll only afterward.
            if week >= 6:
                ap, ap_date = ap_ranks(year, week, teams)
                if ap_date >= start:
                    raise ValueError(f"AP poll released after kickoff in {year} Week {week}")
                if year == 2025:
                    model = archived_ranks(week - 1)
                    published = datetime.fromisoformat(PUBLISHED[week - 1][1])
                    games = [g for g in games if datetime.fromisoformat(g["date"]) > published]
                else:
                    maps = coaches_maps(polls, {name.lower() for name in conferences})
                    top = score_season(pd.DataFrame(rows), conferences, maps, {})
                    model = dict(zip(top.team, top.index, strict=True))
                if len(model) != 25 or not set(model).issubset(teams.values()):
                    raise ValueError(f"Unmatched ranking for {year} Week {week}")
                results = [matchup(game, teams, model, ap) for game in games]
                covered = [g for g in results if g["ap"] or g["model"]]
                summary.append(dict(year=year, week=week, eligible=len(games), covered=len(covered),
                                    apDate=eastern_day(ap_date), modelThrough=eastern_day(previous_end)))
                history.extend(covered)

            previous_end = datetime.fromisoformat(games[-1]["date"])
            if year == 2026:
                polls[week] = poll_table(coaches, teams)
                for game in games:
                    rows.extend(game_rows(game, teams, week))
    return history, summary


if __name__ == "__main__":
    history = {"weeks": [], "games": []}
    for year in (2025, 2026):
        games, weeks = replay(year)
        history["games"].extend(games)
        history["weeks"].extend(weeks)
        print(year, len(games), "covered of", sum(w["eligible"] for w in weeks))
    (ROOT / "history.json").write_text(json.dumps(history, ensure_ascii=False, separators=(",", ":")) + "\n")
