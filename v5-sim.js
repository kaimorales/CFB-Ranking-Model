// Exact regulation score laws. The site's matchup explorer uses the same
// drive moments as v5/simulator.py, with direct convolution for the full PMF.
(() => {
  'use strict';
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  function drive(mean, volatility) {
    const high = mean * (7 - mean);
    const low = mean <= 3 ? mean * (3 - mean) : (mean - 3) * (7 - mean);
    const variance = clamp(volatility * (.85 * high + .15 * low), low, high);
    const three = (high - variance) / 12;
    const seven = Math.max(0, (mean - 3 * three) / 7);
    return [Math.max(0, 1 - three - seven), three, seven];
  }

  function advance(mass, [zero, three, seven]) {
    const next = new Float64Array(mass.length + 7);
    for (let i = 0; i < mass.length; i++) {
      next[i] += mass[i] * zero;
      next[i + 3] += mass[i] * three;
      next[i + 7] += mass[i] * seven;
    }
    return next;
  }

  function simulate(margin, total, drives, volatility, full) {
    if (![margin, total, drives, volatility].every(Number.isFinite)) {
      throw new RangeError('All simulator inputs must be finite');
    }
    const pace = clamp(drives, 6, 20);
    const min = Math.floor(pace), max = Math.ceil(pace);
    const a = drive(clamp((total * .5 + margin * .5) / pace, 0, 7), volatility);
    const b = drive(clamp((total * .5 - margin * .5) / pace, 0, 7), volatility);
    const offset = 7 * max;
    const left = full && Array(offset + 1).fill(0);
    const right = full && Array(offset + 1).fill(0);
    const difference = full && Array(2 * offset + 1).fill(0);
    let l = [1], r = [1], advantage = 0, tie = 0;
    for (let n = 1; n <= max; n++) {
      l = advance(l, a);
      r = advance(r, b);
      if (n < min) continue;
      // Mix entire matchups, so the two offenses draw a common drive count.
      const weight = 1 - Math.abs(pace - n);
      let lessL = 0, lessR = 0;
      for (let i = 0; i < l.length; i++) {
        advantage += weight * (l[i] * lessR - r[i] * lessL);
        lessL += l[i];
        lessR += r[i];
        if (!full) continue;
        left[i] += weight * l[i];
        right[i] += weight * r[i];
        tie += weight * l[i] * r[i];
        for (let j = 0; j < r.length; j++) {
          difference[offset + i - j] += weight * l[i] * r[j];
        }
      }
    }
    const win = clamp(.5 + .5 * advantage, 0, 1);
    return full ? {left, right, difference, offset, tie, win} : win;
  }

  window.v5Probability = (margin, total, drives, volatility) =>
    simulate(margin, total, drives, volatility, false);
  window.v5Distribution = (margin, total, drives, volatility) =>
    simulate(margin, total, drives, volatility, true);
})();
