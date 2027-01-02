// The page computes the same simultaneous averages as Python, by iteration.
function standings(season, through, year) {
  const field = new Map(season.teams.map(([id, name]) => {
    const prior = previous[year][id];
    return [id, {id, name, prior, rating: 0.75 * prior, wins: 0, log: []}];
  }));
  for (const week of season.weeks.slice(0, through)) {
    for (const [h, a, hp, ap, neutral] of week) {
      const home = field.get(h), away = field.get(a);
      const margin = hp - ap - (neutral ? 0 : 3);
      home.log.push({opponent: away, site: neutral ? "vs " : "", score: hp+"–"+ap, margin});
      away.log.push({opponent: home, site: neutral ? "vs " : "at ", score: ap+"–"+hp, margin: -margin});
      (hp > ap ? home : away).wins++;
    }
  }
  const teams = [...field.values()];
  // Each row gives opponents a total weight of n/(4+n), strictly below 1.
  for (let pass = 0; pass < 200; pass++) {
    let change = 0;
    for (const t of teams) {
      const total = t.log.reduce((sum, g) => sum + g.opponent.rating + g.margin, 3 * t.prior);
      const rating = total / (4 + t.log.length);
      change = Math.max(change, Math.abs(rating - t.rating));
      t.rating = rating;
    }
    if (change < 1e-12) {
      return teams.filter(t => t.log.length || through < season.weeks.length)
        .sort((a, b) => b.rating - a.rating || (a.name < b.name ? -1 : 1));
    }
  }
  throw new Error("Team ratings did not converge");
}

function gameLog(team, signed, escape) {
  const lines = team.log.map(g => `<li>${g.site}${escape(g.opponent.name)}<span>${g.score}</span>
    <span>${signed(g.opponent.rating)}</span><span>${signed(g.opponent.rating + g.margin)}</span></li>`);
  const sum = team.log.reduce((s, g) => s + g.opponent.rating + g.margin, 0);
  return `<p class="caption">${escape(team.name)} · Last season ${signed(team.prior)} · Opening rating ${signed(0.75 * team.prior)}</p>
    <ol><li>Opponent<span>Score</span><span>Opp.</span><span>Grade</span></li>${lines.join("")}</ol>
    <p>Rating ≈ (3 × ${team.prior.toFixed(2)} ${sum < 0 ? "−" : "+"} ${Math.abs(sum).toFixed(2)}) ÷ ${4 + team.log.length} = ${signed(team.rating)}</p>
    <p class="caption">Grade = opponent rating + margin, adjusted by −3 at home, +3 away and zero at a neutral site (vs). Values shown are rounded.</p>`;
}
