"""Build the public rating tables and weekly archives entirely offline."""
from html import escape
from math import tanh, isclose
import csv

from .evaluate import ROOT, DATA, read, save, run
from .ratings import ratings, HOME, SCALE, PENALTY



def standings(s):
    """The per-game contributions satisfy the first-order condition for ridge."""
    snapshots = []
    log = {t: [] for t in s["teams"]}
    for w in s["weeks"]:
        for g in w["games"]:
            for home in (True, False):
                team, opp = (g["home"], g["away"]) if home else (g["away"], g["home"])
                us, them = (g["hp"], g["ap"]) if home else (g["ap"], g["hp"])
                location = "N" if g["neutral"] else "H" if home else "A"
                margin = us - them - {"N":0, "H":HOME, "A":-HOME}[location]
                log[team].append(dict(id=g["id"], week=w["week"], opponent=opp, venue=location,
                                      us=us, them=them, adjusted=SCALE*tanh(margin/SCALE)))
        scores = ratings(s, w["week"])
        ranking = {}
        for t, rating in scores.items():
            games = log[t]
            n = len(games)
            if n == 0:
                continue
            opp = sum(scores[g["opponent"]] for g in games)
            total = sum(g["adjusted"] for g in games)
            if not isclose((opp + total)/(n+PENALTY), rating, abs_tol=1e-8):
                raise ValueError(f"Contributions do not sum to rating: {t}")
            wins = sum(g["us"] > g["them"] for g in games)
            ranking[t] = dict(rank=len(ranking)+1, rating=round(rating, 5), wins=wins,
                              losses=n-wins, schedule=round(opp/n, 5), margin=round(total/n, 5))
        snapshots.append(dict(week=w["week"], count=sum(len(g) for g in log.values())//2,
                              through=max(g["date"] for g in w["games"]), table=ranking))
    for games in log.values():
        for g in games:
            g["adjusted"] = round(g["adjusted"], 5)
    return dict(year=s["year"], teams=s["teams"], weeks=snapshots, log=log)


def rows(data):
    output = []
    for team, r in data["weeks"][-1]["table"].items():
        if r["rank"] > 25:
            break
        name = escape(team)
        logo = f'https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/{data["teams"][team]["id"]}.png&amp;w=64&amp;h=64'
        output.append(f'          <tr><td>{r["rank"]}</td><th scope="row"><button data-team="{name}" '
                      f'aria-label="View {name} game log"><img width="24" height="24" alt="" src="{logo}">'
                      f'{name}</button></th><td>{r["wins"]}–{r["losses"]}</td>'
                      f'<td>{r["rating"]:.2f}</td><td>{r["schedule"]:+.2f}</td></tr>')
    return "\n".join(output)


def write_table(data):
    path = DATA / "ratings" / str(data["year"])
    save(path.with_suffix(".json"), data)
    with path.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["Week","Rank","Team","Rating","FBS wins","FBS losses","Opponent rating","Adjusted margin"])
        for week in data["weeks"]:
            for team, row in week["table"].items():
                writer.writerow([week["week"],row["rank"],team,row["rating"],row["wins"],
                                 row["losses"],row["schedule"],row["margin"]])


def write_chart(result):
    lines = []
    for year, group in result["years"].items():
        r = group["primary"]
        diff = int(r["strength"] - r["ap"])
        css = f"left:{50+min(0,diff)*5}%;width:{abs(diff)*5}%"
        cls = "negative" if diff < 0 else "positive"
        lines.append(f'        <div class="{cls}">{year}<i><b style="{css}"></b></i>'
                     f'<span>{f"{diff:+}" if diff else "0"}</span></div>')
    path = ROOT / "study.html"
    before, rest = path.read_text().split("<!-- chart -->")
    _, after = rest.split("<!-- /chart -->")
    path.write_text(before + "<!-- chart -->\n" + "\n".join(lines) + "\n        <!-- /chart -->" + after)


def build():
    result = run()
    if not result["promote"]:
        raise ValueError("Review v2 promotion criteria before updating the default")
    write_chart(result)
    (DATA / "ratings").mkdir(exist_ok=True)
    for year in range(2015, 2027):
        data = standings(read(year))
        write_table(data)
    index = ROOT / "index.html"
    start, stop = "<!-- standings -->", "<!-- /standings -->"
    before, rest = index.read_text().split(start)
    _, after = rest.split(stop)
    index.write_text(before + start + "\n" + rows(data) + "\n        " + stop + after)


if __name__ == "__main__":
    build()
