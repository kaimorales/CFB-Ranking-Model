"""Exploratory neutral-field rating. No fitting to AP or 2026 results.

Run from the repo root: .venv/bin/python experiments/strength.py
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from argparse import ArgumentParser
import json
from urllib.request import urlopen

import numpy as np

YEARS = range(2021, 2026)
WEEKS = range(1, 15)
HOME, SCALE, PENALTY = 3.0, 28.0, 3.0
SITE = 'https://site.api.espn.com/apis'
CORE = 'https://sports.core.api.espn.com/v2/sports/football/leagues/college-football'
SCHEDULE = SITE + '/site/v2/sports/football/college-football/scoreboard'
STANDINGS = SITE + '/v2/sports/football/college-football/standings'


def fetch(url):
    with urlopen(url, timeout=40) as response:
        return json.load(response)


def load(year, week):
    games = fetch(f'{SCHEDULE}?dates={year}&groups=80&limit=300&seasontype=2&week={week}')['events']
    if not games or len(games) >= 300:
        raise ValueError((year, week, 'schedule'))
    for g in games:
        if (g['season']['year'], g['season']['type'], g['week']['number']) != (year, 2, week):
            raise ValueError((year, week, g['id']))
    ap = {}
    if week >= 6:
        poll = fetch(f'{CORE}/seasons/{year}/types/2/weeks/{week}/rankings/1')
        if poll['name'] != 'AP Top 25' or poll['season']['year'] != year or poll['occurrence']['number'] != week:
            raise ValueError((year, week, 'AP'))
        for rank in poll['ranks']:
            key = rank['team']['$ref'].split('?')[0].split('/')[-1]
            ap[key] = rank['current']
        if len(ap) < 25 or max(ap.values()) > 25:
            raise ValueError((year, week, 'AP length'))
        published = datetime.fromisoformat(poll['date'])
    rows = []
    for event in games:
        if event['status']['type']['name'] != 'STATUS_FINAL':
            continue
        kickoff = datetime.fromisoformat(event['date'])
        game = event['competitions'][0]
        teams = {team['homeAway']: team for team in game['competitors']}
        home, away = teams['home'], teams['away']
        margin = int(home['score']) - int(away['score'])
        rows.append((event['id'], kickoff, home['id'], away['id'], margin, game['neutralSite']))
    if ap and published >= min(row[1] for row in rows):
        raise ValueError((year, week, 'poll after kickoff'))
    return rows, ap


def replay(year, pool):
    standings = fetch(f'{STANDINGS}?season={year}&group=80')
    teams = sorted(entry['team']['id'] for conf in standings['children']
                   for div in conf.get('children', [conf]) for entry in div['standings']['entries'])
    if len(set(teams)) != len(teams) or len(teams) < 128:
        raise ValueError(year)
    index = {team: i for i, team in enumerate(teams)}
    # Ridge least squares: squared errors of rating differences vs softened,
    # venue-adjusted point margins, plus three times the sum of squared ratings.
    matrix = PENALTY * np.eye(len(teams))
    rhs = np.zeros(len(teams))
    seen, previous = set(), None
    for week, (events, ap) in zip(WEEKS, pool.map(lambda w: load(year, w), WEEKS)):
        rows = [e for e in events if e[2] in index and e[3] in index]
        if not set(ap).issubset(index) or (previous and previous >= min(e[1] for e in rows)):
            raise ValueError((year, week, 'field or schedule overlap'))
        previous = max(e[1] for e in rows)
        if ap:
            ratings = np.linalg.solve(matrix, rhs)
            ordered = sorted(teams, key=lambda team: -ratings[index[team]])
            ranks = {t: i for i,t in enumerate(ordered[:25], 1)}
            for gid, _, home, away, margin, neutral in rows:
                diff = ratings[index[home]] - ratings[index[away]]
                if abs(diff) < 1e-9 or not margin:
                    raise ValueError((year, gid, 'tie'))
                ap_diff = ap.get(away, 26) - ap.get(home, 26)
                yield dict(year=year, week=week, id=gid, model=diff*margin > 0,
                           ap=ap_diff*margin > 0 if ap_diff else None,
                           top=home in ranks or away in ranks,
                           both_ap=home in ap and away in ap)
        # No results from the current week enter the ratings until after scoring.
        for gid, _, home, away, margin, neutral in rows:
            if gid in seen:
                raise ValueError(gid)
            seen.add(gid)
            a, b = index[home], index[away]
            target = SCALE * np.tanh((margin - (0 if neutral else HOME))/SCALE)
            matrix[a,a] += 1
            matrix[b,b] += 1
            matrix[a,b] -= 1
            matrix[b,a] -= 1
            rhs[a] += target
            rhs[b] -= target


def report(label, games):
    n = len(games)
    model = sum(g['model'] for g in games)
    ap = sum(g['ap'] for g in games)
    plus = sum(g['model'] and not g['ap'] for g in games)
    minus = sum(g['ap'] and not g['model'] for g in games)
    print(f'{label}: {n} games | model {model} ({model/n:.1%}) | AP {ap} ({ap/n:.1%}) | disagreements {plus}–{minus}')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--earlier", action="store_true", help="Evaluate 2016–19 separately")
    args = parser.parse_args()
    all_games = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for year in (range(2016, 2020) if args.earlier else YEARS):
            games = [g for g in replay(year, pool) if g['ap'] is not None]
            all_games.extend(games)
            report(year, games)
    report('All AP decisions', all_games)
    report('Both Top 25 lists decide', [g for g in all_games if g['top']])
    report('Two AP-ranked teams', [g for g in all_games if g['both_ap']])
