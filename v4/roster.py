"""Identify only players already observed in FBS games at each cutoff."""
from collections import Counter, defaultdict
from math import sqrt

import numpy as np

KEYS = ("attempts", "rush_attempts", "receptions")
SHARES = (.40, .30, .30)


def previous(boxes):
    """Last year's totals by athlete. Retain per-team attribution for movers."""
    index = defaultdict(dict)
    for pair in boxes.values():
        for school, athletes in pair.items():
            for athlete, stats in athletes.items():
                if any(stats[key] for key in KEYS):
                    index[athlete].setdefault(school, Counter()).update(stats)
    return dict(index)


def adjusted_yards(s):
    # Conventional adjusted passing yards, shrunk toward seven per attempt.
    return s["pass_yards"] + 20*s["pass_td"] - 45*s["interceptions"] - 7*s["attempts"]


def offense(team, games, history):
    """Ordered team appearances up to the cutoff, with no projected depth chart."""
    total = defaultdict(Counter)
    recent, early = Counter(), Counter()
    for i, lineup in enumerate(games):
        for player, stats in lineup.items():
            total[player].update(stats)
            (recent if i >= len(games)-2 else early)[player] += stats["attempts"]
    all_pass = recent + early
    # Comparing the latest two games with the earlier sample avoids treating
    # a single trick play as a QB switch.
    changed = (recent.total() >= 20 and early.total() >= 20 and
               recent.most_common(1)[0][0] != early.most_common(1)[0][0])
    share = lambda c,p: c[p] / max(c.total(),1)
    totals = [sum(s[k] for s in total.values()) for k in KEYS]
    available = sum(w for n,w in zip(totals,SHARES) if n)
    continuity = imported = experience = quality = switch = 0.
    for p, s in total.items():
        load = sum(w*s[k]/n for k,w,n in zip(KEYS,SHARES,totals) if n)/max(.01, available)
        prior = history.get(p,{})
        old = Counter()
        for box in prior.values():
            old.update(box)
        if team in prior:
            continuity += load
        elif prior:
            imported += load
        production = old["attempts"] + old["rush_attempts"] + 2*old["receptions"]
        experience += load * production/(production+70)
        last = adjusted_yards(old)/(old["attempts"]+120)
        combined = (adjusted_yards(s)+.6*adjusted_yards(old))/(s["attempts"]+.6*old["attempts"]+100)
        quality += share(all_pass,p)*last
        switch += (share(recent,p)-share(all_pass,p))*combined
    if not recent.total() or not early.total():
        switch = 0.
    return dict(returned=continuity, imported=imported, experience=experience,
                priorQB=quality, change=switch, changed=changed, observed=len(games))


def features(season, games, boxes, history):
    ids = {t:school["id"] for t,school in season["teams"].items()}
    active = defaultdict(list)
    for g in games:
        if g["id"] not in boxes:
            continue
        pair = boxes[g["id"]]
        if set(pair) != {ids[g["home"]], ids[g["away"]]}:
            raise ValueError(f"Player/team mismatch for {g['id']}")
        for team, lineup in pair.items():
            active[team].append(lineup)
    profiles = {t:offense(team,active[team],history) for t,team in ids.items()}
    keys = ["returned","imported","experience","priorQB","change"]
    observed = [p for p in profiles.values() if p["observed"]]
    center = {k:np.mean([p[k] for p in observed]) if observed else 0 for k in keys}
    # Reduce the influence of last season as more current games are observed.
    out = {}
    for t,p in profiles.items():
        n = p["observed"]
        decay = sqrt(6/(n+2)) if n else 0.
        out[t] = np.array([(p[k]-center[k])*scale*(decay if k!="change" else int(n>0))
                           for k,scale in zip(keys,[14,18,20,3,5])])
    return out, profiles
