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

if (typeof document !== "undefined") {
  const el = id => document.getElementById(id);
  const year = el("year"), week = el("week"), body = el("teams"), more = el("more");
  const signed = n => (n > 0 ? "+" : "") + n.toFixed(2);
  const escape = s => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  let teams, all = false;
  for (const y of Object.keys(seasons).reverse()) year.add(new Option(y, y));
  for (let w = 5; w <= 13; w++) week.add(new Option("Thru W" + w, w));

  function render() {
    const season = seasons[year.value];
    const through = week.value === "final" ? season.weeks.length : Number(week.value);
    teams = standings(season, through);
    body.innerHTML = teams.slice(0, all ? teams.length : 25).map((t, i) =>
      `<tr><td>${i + 1}</td><th scope="row"><button data-team="${i}" aria-expanded="false">
        <img alt="" width="24" height="24" loading="lazy" src="https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/${t.id}.png&amp;w=64&amp;h=64">${escape(t.name)}</button></th>
        <td>${t.wins}–${t.log.length - t.wins}</td><td>${signed(t.rating)}</td></tr>`).join("");
    more.textContent = all ? "Show Top 25" : "Show all teams";
    more.setAttribute("aria-expanded", String(all));
    el("scope").textContent = year.value + (week.value === "final" ? " regular season final" : " through Week " + through)
      + " · " + teams.reduce((n, t) => n + t.log.length, 0) / 2 + " FBS games. Bowls and playoffs excluded.";
  }

  body.addEventListener("click", event => {
    const row = event.target.closest("tr");
    const button = row?.querySelector("button");
    if (!button) return;
    const open = button.getAttribute("aria-expanded") === "true";
    el("log")?.remove();
    body.querySelector('[aria-expanded="true"]')?.setAttribute("aria-expanded", "false");
    if (open) return;
    const team = teams[button.dataset.team];
    button.setAttribute("aria-expanded", "true");
    const lines = team.log.map(g => `<li>${g.site}${escape(g.opponent)}<span>${g.points}–${g.allowed}</span>
      <span>${signed(g.expected)}</span><span class="${g.delta >= 0 ? "W" : "L"}">${signed(g.delta)}</span></li>`);
    row.insertAdjacentHTML("afterend", `<tr id="log"><td class="log" colspan="4">
      <p class="caption">Opening rating ${signed(team.start)} · ${escape(team.name)}</p>
      <ol><li>Opponent<span>Score</span><span>Exp.</span><span>Change</span></li>${lines.join("")}</ol>
      <p class="caption">Expected margin includes home field. Add one eighth of the difference between actual and expected margins. Values shown are rounded.</p>
      </td></tr>`);
  });
  year.onchange = week.onchange = render;
  more.onclick = () => { all = !all; render(); if (!all) el("rankings").scrollIntoView(); };
  render();
}
