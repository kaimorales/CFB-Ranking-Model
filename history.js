(() => {
  const get = id => document.getElementById(id);
  const year = get("year"), sample = get("sample"), search = get("team-filter");
  const pageSize = 6;
  let page = 0;
  const both = g => Boolean(g.model && g.ap);
  const split = g => both(g) && g.model !== g.ap;
  const filters = {
    ranked: g => both(g) && g.home.model && g.away.model,
    single: g => both(g) && (!g.home.model || !g.away.model),
    split, both, all: () => true,
    wins: g => g.model === g.winner,
    misses: g => g.model && g.model !== g.winner
  };
  const pct = (n, total) => (100 * n / total).toFixed(1) + "%";
  function bar(name, correct, count) {
    const rate = pct(correct, count);
    return `<div class="summary-bar"><span>${name}</span>
      <span class="track"><i style="width:${rate}"></i></span><span>${correct}/${count} · ${rate}</span></div>`;
  }

  function summarize(games, eligible) {
    const compared = games.filter(both), different = compared.filter(split);
    const correct = list => list.filter(g => g.model === g.winner).length;
    const n = compared.length, m = correct(compared), d = different.length, w = correct(different);
    const ap = compared.filter(g => g.ap === g.winner).length;
    const ranked = compared.filter(filters.ranked), single = compared.filter(filters.single);
    const apWins = list => list.filter(g => g.ap === g.winner).length;
    const example = year.value === "2025"
      ? "I had USC seven spots above Notre Dame. The AP had Notre Dame seven spots higher, and the Irish won 34–24."
      : "I had Wake Forest above Miami before its 34–31 win. I also had Texas first going into the SEC title game. Georgia beat Texas 34–17.";
    get("comparison").innerHTML = `
      <div class="results">
        <div>
          <h3>Who ranked the winner higher?</h3>
          ${bar("Model", m, n)}${bar("AP", ap, n)}
          <p class="caption">Both lists favored a team in ${n} of ${eligible} eligible games. They agreed in ${n-d} and were both right in ${m-w}.</p>
        </div>
        <div class="explanation">
          <h3>Where we disagreed</h3>
          <p>In ${d} games, we had opposite rankings. <strong>My model got ${w} right. The AP got ${d-w}.</strong></p>
          <p>${example}</p>
        </div>
      </div>
      <div class="finding">
        <h3>Where the gap came from</h3>
        <p>When both teams were in my Top 25, the model had the winner higher in <strong>${correct(ranked)} of ${ranked.length}</strong> games. The AP got <strong>${apWins(ranked)} of ${ranked.length}</strong>.
        When only one team made my list, we tied at ${correct(single)} of ${single.length}.</p>
      </div>`;
  }
  function gameRow(g) {
    const correct = g.model === g.winner;
    const label = !g.model ? (g.ap === g.winner ? "AP only · right" : "AP only · miss") : !g.ap ? (correct ? "Model only · right" : "Model only · miss") :
      split(g) ? (correct ? "Model right" : "AP right") : (correct ? "Both right" : "Both missed");
    const cell = field => `<div>${["away","home"].map(side =>
      `<span class="${g.winner===side ? "victor":"loser"}">${g[side][field] ?? "NR"}</span>`).join("")}</div>`;
    const date = new Date(g.date+"T12:00:00Z").toLocaleDateString("en-US",{timeZone:"UTC",month:"short",day:"numeric",year:"numeric"});
    return `<a class="game-row" href="${boxScore(g.id)}" target="_blank" rel="noopener">
      <div>${date} · W${g.week}</div>
      ${cell("team")}${cell("score")}${cell("model")}${cell("ap")}
      <div class="${g.model ? (correct ? "hit":"miss") : ""}">${label}</div></a>`;
  }
  function render(games) {
    const query = search.value.trim().toLowerCase();
    const matching = games.filter(filters[sample.value]).filter(g =>
      [g.home.team,g.away.team].some(name => name.toLowerCase().includes(query)));
    const start = page*pageSize, rows = matching.slice(start,start+pageSize);
    get("games").innerHTML = rows.length ? `
      <div class="game-row game-labels"><div>Game</div><div>Teams</div><div>Final</div><div>Model</div><div>AP</div><div>Result</div></div>
      ${rows.map(gameRow).join("")}` : "<p>No matching games. Try a different team or group.</p>";
    get("count").textContent = rows.length ? `${start+1}–${start+rows.length} of ${matching.length} games` : "0 games";
    get("previous").disabled = !page;
    get("next").disabled = start + rows.length >= matching.length;
  }

  fetch("history.json").then(r=>r.json()).then(data=>{
    let games;
    const inSeason = g => !year.value || g.year === Number(year.value);
    function reset() {
      games = data.games.filter(inSeason).reverse();
      summarize(games, data.weeks.filter(inSeason).reduce((n,w)=>n+w.eligible,0));
      page = 0;
      render(games);
    }
    year.onchange = reset;
    sample.onchange = search.oninput = () => { page = 0; render(games); };
    get("previous").onclick = () => { page--; render(games); };
    get("next").onclick = () => { page++; render(games); };
    reset();
    get("explorer").hidden = false;
  }).catch(()=>{
    get("comparison").innerHTML = '<p>Game data could not load. Reload or <a href="history.json">open the dataset</a>.</p>';
  });
})();
