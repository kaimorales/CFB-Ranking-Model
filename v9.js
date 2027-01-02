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
  return averageGrades(field, through, season);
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
