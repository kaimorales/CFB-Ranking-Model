"""Refresh the final 2026 regular-season Top 25 from ESPN's FBS schedule and AFCA Coaches Poll."""
from collections import defaultdict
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
                        or g["season"]["type"] != 2 or g["date"] < poll["date"] or not g["status"]["type"]["completed"]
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
        rows.append(dict(id=event.get("id"), score=f"{side['score']}–{other['score']}",
                         week=week, team=teams[side["id"]], opp=teams[other["id"]],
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
    maps = coaches_maps(polls, {team.lower() for team in conferences})
    games = pd.DataFrame(rows)
    ledger = defaultdict(list)
    top = score_season(games, conferences, maps, {}, ledger=ledger)
    weekly = []
    for week in WEEKS:
        ranked = score_season(games[games.week <= week], conferences, maps, {})
        weekly.append({team: rank for rank, team in ranked.team.items()})
    ap = fetch(f"{CORE}/seasons/2026/types/2/weeks/15/rankings/1")
    if ap["name"] != "AP Top 25" or not ap["date"].startswith("2026-12-06"):
        raise ValueError("Check AP poll date")
    ap_ranks = {teams[r["team"]["$ref"].split("?")[0].split("/")[-1]]: r["current"]
                for r in ap["ranks"]}
    ids = {name: key for key, name in teams.items()}
    profiles = {
        name: dict(id=ids[name], conference=conferences[name], ap=ap_ranks.get(name),
                   games=ledger[name], ranks=[ranking.get(name) for ranking in weekly])
        for name in top.team
    }
    print(f"{min(dates)} to {max(dates)}: {regular} regular-season FBS matchups")
    return top, max(dates), regular, profiles


def publish(top, day, count, profiles):
    if len(top) != 25 or top.isna().any().any():
        raise ValueError("Invalid Top 25")
    heading = f'Final regular season · {day.strftime("%b %-d, %Y")} · {count} FBS games'
    lines = []
    for rank, team, score, quality, ranked, unranked in top.itertuples():
        profile = profiles[team]
        logo = f"https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/{profile['id']}.png&w=64&h=64"
        lines.append(f'          <tr><td>{rank}</td><th scope="row">'
                     f'<button data-team="{escape(team)}" aria-label="View {escape(team)} game log">'
                     f'<img width="26" height="26" alt="" src="{escape(logo)}">{escape(team)}</button></th>'
                     f'<td>{score:.3f}</td><td>{quality:.3f}</td><td>{ranked}</td><td>{unranked}</td>'
                     f'<td>{profile["ap"] or "NR"}</td></tr>')
    (ROOT / "teams.json").write_text(json.dumps(profiles, ensure_ascii=False, indent=2) + "\n")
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
