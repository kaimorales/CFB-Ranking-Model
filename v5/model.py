"""Opponent adjustment, conditional game forecasts and the neutral round robin."""
import numpy as np

from v3 import model as base
from .simulator import probability

# The first eight coefficients are additive strength. The last four are
# antisymmetric functions of *both* teams. All scales fixed before scoring V5.
TERMS = ("anchor","rush","pass","pressure","explosive","special","groundFit","airFit",
         "runMatch","passRush","bigPlay","tempo")
START = np.array([.90,.09,.10,.06,.04,.35,.12,.08, .55,.15,-.10,.25])
PENALTY = np.array([9000.,9000.,9000.,9000.,9000.,1200.,2500.,2500.,2500.,3500.,3500.,3500.])
TOTAL_START = np.array([0.,.6,.2,.2,.2,.55,.1,.1])
TOTAL_RIDGE = np.array([1000.,4000.,4000.,4000.,4000.,4000.,4000.,4000.])


def ridge(x,y,start,penalty):
    return np.linalg.solve(x.T@x + np.diag(penalty), x.T@y + penalty*start)


def fit(training, year):
    if any(t[0]>=year for t in training):
        raise ValueError("Training includes a target or later season")
    if not training:
        return START.copy(),TOTAL_START.copy()
    _,x,z,margin,total = map(np.asarray,zip(*training))
    return ridge(x,margin,START,PENALTY),ridge(z,total-54,TOTAL_START,TOTAL_RIDGE)


def unit_fit(design, outcomes, weights, size):
    # Pair each offensive observation with the specific defense that it faced.
    # Fit scoring baseline and average home effect, shrinking team units to zero.
    n = 2*size+2
    design = np.asarray(design).reshape(-1,n)
    weighted = design.T*np.asarray(weights)
    penalty = np.diag([4.]*(2*size)+[.01, 10.])
    return np.linalg.solve(weighted@design+penalty, weighted@np.asarray(outcomes))


def profiles(season,through,style,special,anchor):
    """Team profile rows ordered by name. No later games or prior-year lookahead."""
    names = sorted(season["teams"])
    ids = {t:season["teams"][t]["id"] for t in names}
    idx = {t:i for i,t in enumerate(names)}
    n = len(names)
    games = [g for w in season["weeks"] if w["week"]<=through for g in w["games"]]
    design, production, tendency, usage, possessions, scoring, totals = [], [], [], [], [], [], []
    kicks = []
    for g in games:
        home,away = g["home"],g["away"]
        if g["id"] in special:
            kicks.append(g)
        pair = style.get(g["id"])
        if pair is not None and pair.keys() != {ids[home],ids[away]}:
            raise ValueError(f"Style team mismatch {g['id']}")
        for team,opp,side,pts in ((home,away,1,g["hp"]),(away,home,-1,g["ap"])):
            row = np.zeros(2*n+2)
            row[idx[team]],row[n+idx[opp]] = 1,-1
            row[-2:] = [1,0 if g["neutral"] else side]
            scoring.append(row)
            totals.append(min(pts,63))
            if pair is None:
                continue
            s = pair[ids[team]]
            design.append(row)
            # Roughly point-scaled production if the team used this channel exclusively.
            rush = 6*(s["rush_ypp"]-4.5) + 55*(s["rush_success"]-.42)
            air = 5*(s["pass_ypp"]-5.3) + 55*(s["pass_success"]-.40)
            protection = 90*(.065-s["sack_rate"])
            big = 50*(s["rush_explosive"]+s["pass_explosive"]-.2)
            production.append([rush,air,protection,big])
            tendency.append(s["rush_rate"]-.55)
            usage.append([min(1,s[k]/28) for k in ("rushes","dropbacks","early_plays")])
            possessions.append(s["drives"]-12)
    points = unit_fit(scoring,totals,np.ones(len(totals)),n)
    units = np.zeros((2*n,4))
    rush_bias = np.zeros(n)
    pace = np.zeros(n)
    if design:
        w = np.array(usage)
        for j,k in enumerate([0,1,1,2]):
            units[:,j] = unit_fit(design,np.array(production)[:,j],w[:,k],n)[:2*n]
        rush_bias = unit_fit(design,tendency,w[:,2],n)[:n]
        # Equal pace shared by opponents. Each game carries two drive counts.
        d = np.array(design)
        tempo = d[:,:n]-d[:,n:2*n]
        pace = np.linalg.solve(tempo.T@tempo+12*np.eye(n),tempo.T@np.asarray(possessions))
    kx = base._design(kicks,names)
    kick = np.linalg.solve(kx.T@kx+6*np.eye(n),kx.T@np.array([special[g["id"]] for g in kicks]))
    out = {}
    for i,t in enumerate(names):
        o,d = units[i],units[n+i]
        out[t] = dict(anchor=anchor[t], ro=o[0],rd=d[0],po=o[1],pd=d[1],
                      block=o[2],rush=d[2],big=o[3],stop=d[3],bias=rush_bias[i],
                      pace=pace[i],scoring=points[i]-points[n+i],special=kick[i])
    return out


def vectors(teams):
    p = {key:np.array([row[key] for row in teams]) for key in teams[0]}
    x = np.column_stack([p["anchor"],p["ro"]+p["rd"],p["po"]+p["pd"],
                         p["block"]+p["rush"],p["big"]+p["stop"],p["special"],
                         p["bias"]*p["ro"],-p["bias"]*p["po"]])
    z = np.column_stack([np.full(len(teams),.5),p["scoring"],p["ro"]-p["rd"],
                         p["po"]-p["pd"],p["big"]-p["stop"],4*p["pace"],
                         -10*p["bias"],p["block"]-p["rush"]])
    return p,x,z


def interactions(p,i,j):
    def directional(a,b):
        return np.stack([p["bias"][a]*(p["pd"][b]-p["rd"][b]),
                         p["block"][a]*p["rush"][b]/5,
                         p["big"][a]*p["stop"][b]/4,
                         p["anchor"][a]*p["pace"][b]/12],axis=-1)
    return directional(i,j)-directional(j,i)


def snapshot(profiles, weights):
    """One calculation per unordered pair. Mirror the probabilities exactly."""
    teams = sorted(profiles)
    n = len(teams)
    if n < 2:
        raise ValueError("Need at least two teams")
    wm,wt = weights
    p,x,z = vectors([profiles[t] for t in teams])
    i,j = np.triu_indices(n,1)
    strength = x@wm[:8]
    attack = z@wt
    basegap = strength[i]-strength[j]
    adjustments = interactions(p,i,j)@wm[8:]
    margin = basegap+adjustments
    total = np.clip(54+attack[i]+attack[j],32,82)
    drives = np.clip(12+p["pace"][i]+p["pace"][j],8,16)
    noise = p["big"]-p["stop"]
    volatility = np.clip(1+.012*(noise[i]+noise[j]),.87,1.12)
    def grid(values,other=None):
        result = np.zeros((n,n))
        result[i,j] = values
        result[j,i] = values if other is None else other
        return result
    def odds(m):
        forward = probability(m,total,drives,volatility)
        return grid(forward,1-forward)
    matrix = odds(margin)
    mean = matrix.sum(axis=1)/(n-1)
    no_match = odds(basegap).sum(axis=1)/(n-1)
    if not np.isfinite(mean).all() or not np.isclose(mean.mean(),.5):
        raise ValueError("Round robin failed conservation of wins")
    return dict(teams=teams,mean=mean,noMatch=no_match,matrix=matrix,strength=strength,
                attack=attack,margin=grid(margin,-margin),total=grid(total),drives=grid(drives),
                volatility=grid(volatility),p=p,x=x,z=z)


def example(state,i,j):
    return np.r_[state["x"][i]-state["x"][j],interactions(state["p"],i,j)],state["z"][i]+state["z"][j]
