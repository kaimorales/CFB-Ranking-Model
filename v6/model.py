"""Weekly joint strength filter. No poll, future schedule or future results."""
from math import erfc, sqrt
import numpy as np
from v3 import model as v3

HOME = 3.


def fit(training, year):
    """Only pregame predictions and final margins from strictly older seasons."""
    if any(row["year"] >= year for row in training):
        raise ValueError("Cannot train on the target season or later")
    # Blend and common scale, shrunk toward a 50/50 starting point.
    w = np.array([1., .50])
    penalty = np.array([15000., 4200.])
    if not training:
        return dict(weights=w.tolist(), noise=210.)
    x = np.array([[r["scalar"], r["filter"]-r["scalar"]] for r in training])
    y = np.array([r["homePoints"]-r["awayPoints"] for r in training])
    h = np.array([0 if r["neutralSite"] else HOME for r in training])
    start = w.copy()
    for _ in range(30):
        m = x@w+h
        p = 1/(1+np.exp(-m/9))
        grad = x.T@(.55*(m-y)+.45*25*(p-(y>0)))+penalty*(w-start)
        curv = .55+.45*(225/81)*p*(1-p)
        step = np.linalg.solve(x.T@(x*curv[:,None])+np.diag(penalty),grad)
        w -= step
        if max(abs(step)) < 1e-9:
            break
    else:
        raise ArithmeticError("Blend failed to converge")
    w[1] = np.clip(w[1], 0, w[0])
    # Use errors of actual earlier forecasts. Do not retroactively refit them.
    errors = np.array([r["v6"] for r in training])+h-y
    unexplained = errors**2-np.array([r["stateVar"] for r in training])
    noise = (unexplained.sum()+400*210)/(len(training)+400)
    return dict(weights=w.tolist(), noise=float(np.clip(noise, 144, 324)))


def observation(g, ids, plays, context, control, luck):
    key = g["id"]
    home = 0 if g["neutral"] else HOME
    score = v3.margin(g)-luck.get(key, 0.)
    # Correlated evidence enters as ONE observation of the game.
    values, weights = [score], [.40]
    if key in plays:
        h, a = ids[g["home"]], ids[g["away"]]
        box = plays[key]
        if set(box) != {h,a}:
            raise ValueError("Unexpected play participants")
        diff = v3.observed(box[h])-v3.observed(box[a])
        values.extend(diff-home)
        weights.extend([.12,.11,.08,.04,.03])
    if key in context:
        values.append(context[key])
        weights.append(.10)
    if key in control:
        values.append(control[key]-home)
        weights.append(.12)
    # Moderate compression on blowouts. Disagreement raises observation noise.
    values = 55*np.tanh(np.asarray(values)/55)
    center = np.average(values, weights=weights)
    spread = np.average((values-center)**2, weights=weights)
    return 1.18*center, 174 + 90*(1-sum(weights)) + min(90., .4*spread)


def initialize(season, programs, talent):
    year = season["year"]
    if any(y >= year for y in programs):
        raise ValueError("Future program data")
    ids = [season["teams"][t]["id"] for t in sorted(season["teams"])]
    recent = np.array([[programs[year-k].get(i,0.) for k in (1,2,3)] for i in ids])
    older = recent[:,1:].mean(axis=1)
    mean = .69*recent[:,0]+.27*older+2.9*np.array([talent.get(i,0.) for i in ids])
    var = [68. if i in programs[year-1] else 121. for i in ids]
    return mean-mean.mean(), np.diag(var)


def path(season, through, programs, talent, plays, context, control, luck, drift=True):
    names = sorted(season["teams"])
    ids = {t:season["teams"][t]["id"] for t in names}
    mean, cov = initialize(season, programs, talent)
    trend = np.zeros(len(mean))
    for week in season["weeks"]:
        if week["week"] > through:
            break
        if drift and week["week"] > 1:
            # Two aligned surprises move the trend more than alternating misses.
            cov = cov+np.diag(2.25+5*np.minimum(trend**2, 2))
        games = week["games"]
        if games:
            x = v3._design(games, names)
            y, noise = np.array([observation(g,ids,plays,context,control,luck)
                                 for g in games]).T
            delta = y-x@mean
            cross = x@cov
            predicted = cross@x.T
            z = delta/np.sqrt(noise+np.diag(predicted))
            noise *= np.maximum(1., np.abs(z)/2)
            gain = np.linalg.solve(predicted + np.diag(noise), cross).T
            mean = mean + gain@delta
            cov = cov - gain@cross
            cov = .5*(cov+cov.T)
            seen = np.abs(x).sum(axis=0)
            changes = (x.T@np.clip(z,-2,2))/np.maximum(1,seen)
            trend = np.where(seen, .55*trend+.45*changes, .9*trend)
        yield week["week"], mean.copy(), cov.copy()


def combine(names, mean, cov, scalar, params):
    scale, mix = params["weights"]
    return {t:dict(rating=float((scale-mix)*scalar[t]+mix*mean[i]),
                   sd=sqrt(cov[i,i]), filter=float(mean[i]), scalar=float(scalar[t]))
            for i,t in enumerate(names)}


def predict(season,through,programs,talent,plays,context,control,luck,scalar,params):
    mean, cov = initialize(season, programs, talent)
    for _,mean,cov in path(season,through,programs,talent,plays,context,control,luck):
        pass
    return combine(sorted(season["teams"]),mean,cov,scalar,params)


def forecast(rows,home,away,neutral,params):
    a,b = rows[home],rows[away]
    m = a["rating"]-b["rating"]+(0 if neutral else HOME)
    # Marginal filter variances stand in for uncertainty in the blended scores.
    sd = sqrt(params["noise"]+a["sd"]**2+b["sd"]**2)
    return .5*erfc(-m/(sqrt(2)*sd)), sd
