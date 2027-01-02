"""Pregame V10.1 diagnostics. All stats are in points except counts and graph support."""

import json
from collections import defaultdict, deque
from statistics import mean
from typing import NamedTuple

import numpy as np

from v2.evaluate import DATA, read
from v3 import plays
from v9.model import HOME, WEIGHT
from v10.calibration import scales
from v10.model import margins, measures


class Observation(NamedTuple):
    home: str
    away: str
    margin: int
    score: float
    play: float


def observe(g, ids, boxes):
    margin = g["hp"] - g["ap"]
    venue = 0 if g["neutral"] else HOME
    values = margins(margin, measures(g, ids, boxes.get(g["id"])))
    return Observation(
        g["home"], g["away"], margin, margin - venue, values["plays"] - venue
    )


def distance(edges, start, end):
    """Shortest path through completed games. Zero denotes separate components."""
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        t, steps = queue.popleft()
        if end in edges[t]:
            return steps + 1
        for name in edges[t] - seen:
            seen.add(name)
            queue.append((name, steps + 1))
    return 0


class Field:
    """Simultaneous score, play and reset fits at a single cutoff."""

    def __init__(self, teams, prior, past, factors):
        self.idx = {t: i for i, t in enumerate(teams)}
        self.edges = defaultdict(set)
        n = len(teams)
        start = (
            np.array(
                [prior.get(info["id"], (0.0, 0.0)) for info in teams.values()],
                dtype=float,
            )
            * 3
        )
        evidence = np.zeros_like(start)
        graph = WEIGHT * np.eye(n)
        for g in past:
            i, j = self.idx[g.home], self.idx[g.away]
            self.edges[g.home].add(g.away)
            self.edges[g.away].add(g.home)
            graph[i, i] += 1
            graph[j, j] += 1
            graph[i, j] -= 1
            graph[j, i] -= 1
            evidence[i] += (g.score, g.play)
            evidence[j] -= (g.score, g.play)
        self.q = np.linalg.inv(graph)
        self.raw = self.q @ (start + evidence)
        coef = np.asarray(factors) / 2
        rating = self.raw @ coef
        season = self.q @ evidence @ coef
        anchor = start @ coef
        logs = defaultdict(list)
        for g in past:
            i, j = self.idx[g.home], self.idx[g.away]
            score, play = coef * (g.score, g.play)
            # Remove this game's influence before classifying a beaten opponent.
            # Rank-one downdate of both the graph and right-hand side.
            surprise = score + play - (rating[i] - rating[j])
            shift = surprise / (1 - self.resistance(i, j))
            away_without = rating[j] - (self.q[j, i] - self.q[j, j]) * shift
            home_without = rating[i] - (self.q[i, i] - self.q[i, j]) * shift
            logs[g.home].append(
                (rating[j], score, play, g.margin >= 28 and away_without < -1e-9)
            )
            logs[g.away].append(
                (rating[i], -score, -play, g.margin <= -28 and home_without < -1e-9)
            )

        self.parts, self.values = {}, {}
        for t, i in self.idx.items():
            games = logs[t]
            n_games = len(games)
            grades = [opp + score + play for opp, score, play, _ in games]
            self.values[t] = {
                "Conference": teams[t]["conference"],
                "Games": n_games,
                "Rating": float(rating[i]),
                "Opening": float(anchor[i] / WEIGHT),
                "Season": float(season[i]),
                "Prior": float(rating[i] - season[i]),
                "SOS": float(mean(g[0] for g in games)) if games else 0.0,
                "Blowouts": sum(int(g[3]) for g in games),
                "Trend": float(mean(grades[-3:]) - mean(grades[:-3]))
                if n_games > 3
                else 0.0,
            }
            self.parts[t] = np.array(
                [anchor[i], *(sum(g[k] for g in games) for k in range(3))]
            ) / (WEIGHT + n_games)

    def resistance(self, i, j):
        return float(self.q[i, i] + self.q[j, j] - self.q[i, j] - self.q[j, i])

    def matchup(self, h, a):
        result = {
            side + k: v
            for side, t in (("home", h), ("away", a))
            for k, v in self.values[t].items()
        }
        result.update(
            common=len(self.edges[h] & self.edges[a]),
            path=distance(self.edges, h, a),
            resistance=self.resistance(self.idx[h], self.idx[a]),
            baseGap=result["homeRating"] - result["awayRating"],
        )
        for part, value in zip(
            ("priorPart", "opponentPart", "scorePart", "playPart"),
            self.parts[h] - self.parts[a],
            strict=True,
        ):
            result[part] = float(value)
        return result


def season_context(season, boxes, prior, history):
    year, teams = season["year"], season["teams"]
    ids = {t: info["id"] for t, info in teams.items()}
    factors = scales(history, year)
    past, records, training = [], {}, []
    for block in season["weeks"]:
        if year >= 2015 and 6 <= block["week"] <= 14:
            field = Field(teams, prior, past, factors)
            for g in block["games"]:
                h, a = g["home"], g["away"]
                records[g["id"]] = field.matchup(h, a)
                # This target becomes available to calibration next season only.
                score, play = field.raw[field.idx[h]] - field.raw[field.idx[a]]
                training.append(
                    {
                        "year": year,
                        "v9": float(score),
                        "plays": float(play),
                        "homePoints": g["hp"],
                        "awayPoints": g["ap"],
                        "neutralSite": g["neutral"],
                    }
                )
        past.extend(
            observe(g, ids, boxes)
            for g in sorted(block["games"], key=lambda x: (x["date"], x["id"]))
        )
    final = Field(teams, prior, past, factors)
    carry = {
        ids[t]: final.raw[i] for t, i in final.idx.items() if final.values[t]["Games"]
    }
    return records, carry, training


def replay():
    """One flat row per ESPN game ID, 2015–26 Weeks 6–14."""
    records, prior, history = {}, {}, []
    for year in range(2011, 2027):
        season = (
            read(year)
            if year >= 2015
            else json.loads((DATA / "prior" / f"{year}.json").read_text())
        )
        current, prior, training = season_context(
            season, plays.load(year) if year >= 2015 else {}, prior, history
        )
        records.update(current)
        history.extend(training)
    if len(records) != 5660:
        raise ValueError("Unexpected schedule coverage")
    return records
