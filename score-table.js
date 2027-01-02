// Shared by the rating studies. Each supplies standings and gameLog.
{
  const el = id => document.getElementById(id);
  const year = el("year"), week = el("week"), body = el("teams"), more = el("more");
  const variant = el("variant");
  const signed = n => (n > 0 ? "+" : "") + n.toFixed(2);
  const escape = s => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  let teams, all = false;
  for (const y of Object.keys(seasons).reverse()) year.add(new Option(y, y));
  for (let w = 5; w <= 13; w++) week.add(new Option("Thru W" + w, w));

  function render() {
    const season = seasons[year.value];
    const through = week.value === "final" ? season.weeks.length : Number(week.value);
    teams = standings(season, through, year.value, variant?.value);
    if (variant) describeVariant(year.value, variant.value);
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
    row.insertAdjacentHTML("afterend", `<tr id="log"><td class="log" colspan="4">
      ${gameLog(team, signed, escape)}</td></tr>`);
  });
  if (variant) variant.onchange = render;
  year.onchange = week.onchange = render;
  more.onclick = () => { all = !all; render(); if (!all) el("rankings").scrollIntoView(); };
  render();
}
