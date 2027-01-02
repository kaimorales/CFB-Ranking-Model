function describeVariant(year, variant) {
  const calibrated = variant === "calibrated";
  const note = document.getElementById("conversion");
  const [a, b] = scales[year];
  note.hidden = !calibrated;
  note.textContent = `Score rating × ${a.toFixed(3)} and play rating × ${b.toFixed(3)}, averaged for ${year}.`;
  document.getElementById("download").href = calibrated ? "data/v10/calibrated.csv" : "data/v10/ratings.csv";
}

function standings(season, through, year, variant = "original") {
  const calibrated = variant === "calibrated";
  const [a, b] = calibrated ? scales[year] : [1, 1];
  const combine = (score, plays) => (a * score + b * plays) / 2;
  const field = new Map(season.teams.map(([id, name]) => {
    const lastScore = scorePrior[year][id];
    const prior = calibrated ? combine(lastScore, 2 * previous[year][id] - lastScore) : previous[year][id];
    return [id, {id, name, prior, calibrated, rating: 0.75 * prior, wins: 0, log: []}];
  }));
  for (const [w, week] of season.weeks.slice(0, through).entries()) {
    for (const [i, [h, a, hp, ap, neutral]] of week.entries()) {
      const home = field.get(h), away = field.get(a);
      const stats = efficiency[year][w][i];
      const plays = stats ? (stats[0] + stats[1]) / 2 : hp - ap;
      const venue = neutral ? 0 : 3;
      const margin = combine(hp - ap - venue, plays - venue);
      home.log.push({opponent: away, site: neutral ? "vs " : "", score: hp+"–"+ap, margin, stats});
      away.log.push({opponent: home, site: neutral ? "vs " : "at ", score: ap+"–"+hp,
                     margin: -margin, stats: stats?.map(x => -x)});
      (hp > ap ? home : away).wins++;
    }
  }
  return averageGrades(field, through, season);
}

function gameLog(team, signed, escape) {
  const lines = team.log.map(g => `<li>${g.site}${escape(g.opponent.name)}<span>${g.score}</span>
    <span>${signed(g.margin)}${g.stats ? "" : "*"}</span><span>${signed(g.opponent.rating + g.margin)}</span></li>`);
  const sum = team.log.reduce((s, g) => s + g.opponent.rating + g.margin, 0);
  const note = team.log.some(g => !g.stats) ? " *Only the score was available." : "";
  return `<p class="caption">${escape(team.name)} · ${team.calibrated ? "Adjusted prior" : "Last season"} ${signed(team.prior)} · Opening rating ${signed(0.75 * team.prior)}</p>
    <ol><li>Opponent<span>Score</span><span>Margin</span><span>Grade</span></li>${lines.join("")}</ol>
    <p>Rating ≈ (3 × ${team.prior.toFixed(2)} ${sum < 0 ? "−" : "+"} ${Math.abs(sum).toFixed(2)}) ÷ ${4 + team.log.length} = ${signed(team.rating)}</p>
    <p class="caption">Margin combines the score and play efficiency after adjusting for venue. Grade adds the opponent’s rating. Values shown are rounded.${note}</p>`;
}
