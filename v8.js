// Replay one season from opening ratings and scores. Read every game in a week
// before applying changes, even if a team has two games in the same week.
function standings(season, through) {
  const field = new Map(season.teams.map(([id, name, start]) =>
    [id, {id, name, start, rating: start, log: [], wins: 0}]));
  for (const week of season.weeks.slice(0, through)) {
    const changes = [];
    for (const [h, a, hp, ap, neutral] of week) {
      const home = field.get(h), away = field.get(a);
      const expected = home.rating - away.rating + (neutral ? 0 : 3);
      const delta = (hp - ap - expected) / 8;
      changes.push([home, neutral ? "vs " : "", away.name, hp, ap, expected, delta],
                   [away, neutral ? "vs " : "at ", home.name, ap, hp, -expected, -delta]);
    }
    for (const [team, site, opponent, points, allowed, expected, delta] of changes) {
      team.rating += delta;
      team.wins += Number(points > allowed);
      team.log.push({site, opponent, points, allowed, expected, delta});
    }
  }
  return [...field.values()].filter(t => t.log.length || through < season.weeks.length)
    .sort((a, b) => b.rating - a.rating || (a.name < b.name ? -1 : 1));
}

function gameLog(team, signed, escape) {
    const lines = team.log.map(g => `<li>${g.site}${escape(g.opponent)}<span>${g.points}–${g.allowed}</span>
      <span>${signed(g.expected)}</span><span class="${g.delta >= 0 ? "W" : "L"}">${signed(g.delta)}</span></li>`);
    return `
      <p class="caption">Opening rating ${signed(team.start)} · ${escape(team.name)}</p>
      <ol><li>Opponent<span>Score</span><span>Exp.</span><span>Change</span></li>${lines.join("")}</ol>
      <p class="caption">Expected margin includes home field. Add one eighth of the difference between actual and expected margins. Values shown are rounded.</p>`;
}
