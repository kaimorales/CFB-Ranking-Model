"""Refresh the 2026 Top 25 from ESPN's FBS schedule and AFCA Coaches Poll."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
import json
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import pandas as pd

from model import coaches_maps, score_season

ROOT = Path(__file__).resolve().parent
SITE = "https://site.api.espn.com/apis"
CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football"
BOARD = SITE + "/site/v2/sports/football/college-football/scoreboard?dates=2026&groups=80&limit=300"
EASTERN = ZoneInfo("America/New_York")
WEEKS = range(1, 16)


def fetch(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def schools(standings):
    teams, conferences = {}, {}
    for conference in standings["children"]:
        for division in conference.get("children", [conference]):
            for entry in division["standings"]["entries"]:
                team = entry["team"]
                teams[team["id"]] = team["location"]
                conferences[team["location"]] = conference["shortName"]
    if len(teams) != 138 or len(conferences) != len(teams):
        raise ValueError("Incomplete or ambiguous 2026 FBS field")
    return teams, conferences


def load_week(week):
    stage = 1 if week == 1 else 2  # The preseason poll covers both opening weekends.
    poll = fetch(f"{CORE}/seasons/2026/types/{stage}/weeks/{week}/rankings/2")
    games = fetch(f"{BOARD}&seasontype=2&week={week}")["events"]
    if not games or any(g["week"]["number"] != week or g["season"]["year"] != 2026
                        or g["date"] < poll["date"] or not g["status"]["type"]["completed"]
                        for g in games):
        raise ValueError(f"Incomplete or mismatched schedule in week {week}")
    return poll, games


def poll_table(poll, teams):
    rows = []
    for rank in poll["ranks"]:
        team_id = rank["team"]["$ref"].split("?")[0].split("/")[-1]
        rows.append((teams[team_id], rank["current"], rank["points"]))
    if "Coaches" not in poll["name"] or len(rows) < 25 or max(r[1] for r in rows) > 25:
        raise ValueError("Expected a complete Coaches Poll, including any ties")
    return pd.DataFrame(rows, columns=["team", "rank", "points"])


def game_rows(event, teams, week):
    if not event["status"]["type"]["completed"]:
        return []
    game = event["competitions"][0]
    a, b = game["competitors"]
    if a["id"] not in teams or b["id"] not in teams:
        return []  # The model only considers FBS vs. FBS.
    rows = []
    for side, other in [(a, b), (b, a)]:
        delta = int(side["score"]) - int(other["score"])
        loc = "N" if game["neutralSite"] else side["homeAway"][0].upper()
        result = "W" if delta > 0 else "L" if delta < 0 else "T"
        rows.append(dict(week=week, team=teams[side["id"]], opp=teams[other["id"]],
                         result=result, loc=loc, margin=abs(delta)))
    return rows


def season():
    teams, conferences = schools(fetch(SITE + "/v2/sports/football/college-football/standings?season=2026&group=80"))
    rows, dates, polls, seen = [], [], {}, set()

    def add(event, week):
        if event["id"] in seen or event["season"]["year"] != 2026:
            raise ValueError(f"Duplicate or wrong season for {event['id']}")
        seen.add(event["id"])
        pair = game_rows(event, teams, week)
        if pair:
            rows.extend(pair)
            dates.append(datetime.fromisoformat(event["date"]).astimezone(EASTERN).date())

    with ThreadPoolExecutor(max_workers=4) as pool:
        for week, (poll, games) in zip(WEEKS, pool.map(load_week, WEEKS)):
            polls[week] = poll_table(poll, teams)
            for game in games:
                add(game, week)
    regular = len(dates)
    if regular != 775 or len(seen) != 902 or len({r["team"] for r in rows}) != 138:
        raise ValueError(f"Check regular-season coverage ({len(seen)} events)")
    post = fetch(BOARD + "&seasontype=3")["events"]
    if len(post) != 47:
        raise ValueError(f"Check bowl and playoff coverage ({len(post)} events)")
    for game in post:
        day = datetime.fromisoformat(game["date"]).astimezone(EASTERN).date()
        week = 16 + (day - datetime(2026, 12, 13).date()).days // 7
        polls[week] = polls[15]  # Last pre-bowl poll. Never use the final retrospective poll.
        add(game, week)
    finished = all(g["status"]["type"]["completed"] for g in post)
    completed = sum(g["status"]["type"]["completed"] for g in post)
    if len(dates) != regular + completed:
        raise ValueError("Missing postseason results")
    maps = coaches_maps(polls, {team.lower() for team in conferences})
    top = score_season(pd.DataFrame(rows), conferences, maps, {})
    print(f"{min(dates)} to {max(dates)}: {regular} regular, {len(dates)-regular} postseason")
    return top, max(dates), finished, len(dates)


def publish(top, day, finished, count):
    if len(top) != 25 or top.isna().any().any():
        raise ValueError("Invalid Top 25")
    status = "Final" if finished else "Through"
    heading = f'{status} {day.strftime("%b %-d, %Y")} · {count} FBS games'
    lines = []
    for rank, team, score, quality, ranked, unranked in top.itertuples():
        lines.append(f'          <tr><td>{rank}</td><th scope="row">{escape(team)}</th>'
                     f'<td>{score:.3f}</td><td>{quality:.3f}</td><td>{ranked}</td><td>{unranked}</td></tr>')
    path = ROOT / "index.html"
    source = path.read_text()
    for key, content in [("coverage", heading), ("standings", "\n" + "\n".join(lines) + "\n        ")]:
        start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        before, rest = source.split(start)
        _, after = rest.split(end)
        source = before + start + content + end + after
    top.to_csv(ROOT / "cfb_top25.csv", index_label="Rank", lineterminator="\n")
    path.write_text(source)


if __name__ == "__main__":
    result = season()
    print(result[0])
    publish(*result)
