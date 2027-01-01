"""Rebuild 2011–14 prehistory. See prior_data.md for coverage and checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from io import TextIOWrapper
import json
from pathlib import Path
from urllib.request import urlopen

from v2.data import SITE, fetch, normalize

DATA = Path(__file__).resolve().parents[1] / "data" / "prior"
# FBS teams, ESPN regular weeks, completed games between two FBS teams.
EXPECTED = {2011: (120, 15, 680), 2012: (124, 15, 704),
            2013: (125, 16, 702), 2014: (128, 16, 721)}
REFERENCE = ("https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/"
             "248c72448152204dcd9d4460a11b4e1dcc88cbb2/schedules/csv/cfb_schedules_{}.csv")
# ESPN's historical standings omit the WAC. Restore these ESPN IDs from
# the season-specific schedule above, never from present-day membership.
WAC = {
    2011: {"23": "San Jose State", "62": "Hawai'i", "70": "Idaho", "166": "New Mexico State",
           "278": "Fresno State", "328": "Utah State", "2348": "Louisiana Tech", "2440": "Nevada"},
    2012: {"23": "San Jose State", "70": "Idaho", "166": "New Mexico State", "326": "Texas State",
           "328": "Utah State", "2348": "Louisiana Tech", "2636": "UT San Antonio"},
}
# Six championship games and Temple at Army are absent from the 2012 reference.
ESPN_ONLY = {"400433825", "400434781", "400434775", "400434780",
             "400434085", "400434615", "400368353"}


def field(year):
    source = fetch(f"{SITE}/v2/sports/football/college-football/standings?season={year}&group=80")
    teams = {}
    for conf in source["children"]:
        for division in conf.get("children", [conf]):
            for entry in division["standings"]["entries"]:
                team = entry["team"]
                if year == 2013 and team["id"] == "295":  # Old Dominion was transitioning.
                    continue
                teams[team["location"]] = dict(id=team["id"], conference=conf["shortName"])
    for team_id, name in WAC.get(year, {}).items():
        teams[name] = dict(id=team_id, conference="WAC")
    return dict(sorted(teams.items()))


def download(year):
    teams = field(year)
    names = {item["id"]: name for name, item in teams.items()}

    def load(week):
        board = fetch(f"{SITE}/site/v2/sports/football/college-football/scoreboard"
                      f"?dates={year}&groups=80&limit=300&seasontype=2&week={week}")
        games = []
        for event in board["events"]:
            if event == {} and (year, week) == (2014, 1):
                continue  # This feed contains an empty placeholder, verified against the reference.
            game = normalize(event, year, week, names)
            if game:
                games.append(game)
        games.sort(key=lambda g: (g["date"], g["id"]))
        return dict(week=week, games=games)

    with ThreadPoolExecutor(max_workers=5) as pool:
        weeks = list(pool.map(load, range(1, EXPECTED[year][1] + 1)))
    return dict(year=year, teams=teams, weeks=weeks)


def validate(data):
    year, teams, weeks = data["year"], data["teams"], data["weeks"]
    size, length, count = EXPECTED[year]
    if len(teams) != size or len({t["id"] for t in teams.values()}) != size:
        raise ValueError(f"Check team identities in {year}")
    if [w["week"] for w in weeks] != list(range(1, length + 1)):
        raise ValueError(f"Check week order in {year}")
    seen, played, previous = set(), set(), None
    for week in weeks:
        if not week["games"]:
            raise ValueError(f"Empty week {year}/{week['week']}")
        for g in week["games"]:
            kickoff = datetime.fromisoformat(g["date"])
            if kickoff.year != year or (previous and kickoff < previous):
                raise ValueError(f"Out of order {g['id']}")
            if g["id"] in seen or g["home"] == g["away"] or type(g["neutral"]) is not bool:
                raise ValueError(f"Invalid fixture {g['id']}")
            if g["hp"] == g["ap"] or min(g["hp"], g["ap"]) < 0:
                raise ValueError(f"Check final score {g['id']}")
            seen.add(g["id"])
            played.update([g["home"], g["away"]])
            previous = kickoff
    if len(seen) != count or played != teams.keys():
        raise ValueError(f"Unexpected {year} coverage: {len(seen)} games, {len(played)} teams")
    last = weeks[-1]["games"]
    if len(last) != 1 or {last[0]["home"], last[0]["away"]} != {"Army", "Navy"}:
        raise ValueError(f"Check final regular week in {year}")
    return count


def audit(data):
    """Compare IDs, scores and neutral fields against a second schedule extract."""
    year = data["year"]
    ids = {name: team["id"] for name, team in data["teams"].items()}
    results = {g["id"]: (ids[g["home"]], ids[g["away"]], g["hp"], g["ap"], g["neutral"])
               for week in data["weeks"] for g in week["games"]}
    reference = {}
    with urlopen(REFERENCE.format(year), timeout=35) as source:
        for row in csv.DictReader(TextIOWrapper(source), skipinitialspace=True):
            if (row["season_type"] == "regular" and row["completed"] == "TRUE"
                    and row["home_division"] == row["away_division"] == "fbs"):
                reference[row["game_id"]] = (row["home_id"], row["away_id"], int(row["home_points"]),
                                             int(row["away_points"]), row["neutral_site"] == "TRUE")
    extra = results.keys() - reference.keys()
    if extra != (ESPN_ONLY if year == 2012 else set()) or not reference.items() <= results.items():
        raise ValueError(f"{year} differs from the audited schedule")
    return len(reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="*", type=int)
    parser.add_argument("--audit", action="store_true", help="Cross-check the pinned cfbfastR schedule")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    for y in args.years or EXPECTED:
        snapshot = download(y)
        total = validate(snapshot)
        if args.audit:
            print(y, audit(snapshot), "games cross-checked")
        (DATA / f"{y}.json").write_text(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(y, total, "regular-season FBS games")
