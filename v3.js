(() => {
  const el = id => document.getElementById(id);
  const signed = (n,precision=0) => (n > 0 ? "+" : "") + n.toFixed(precision);
  const safe = text => text.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll('"',"&quot;");
  const load = async (file) => {
    const r = await fetch("data/v3/" + file + ".json");
    if (!r.ok) throw Error(file);
    return r.json();
  };
  function chart(data) {
    const update = () => {
      const group = el("subset").value;
      const stats = data.groups[group==="years"?"all":"ranked"];
      el("season-chart").innerHTML = Object.entries(data[group]).map(([year, results]) => {
        const d = results.v3.higher-results.ap;
        return `<div class="${d < 0 ? 'negative' : 'positive'}" title="V3 ${results.v3.higher}, AP ${results.ap} of ${results.v3.n}">
          ${year}<i><b style="left:${50 + Math.min(d,0)*5}%;width:${Math.abs(d)*5}%"></b></i>
          <span>${signed(d)}</span></div>`;
      }).join("");
      el("chart-note").textContent = `V3 ranked the winner higher ${stats.v3.higher.toLocaleString("en-US")} times and AP did so ${stats.ap.toLocaleString("en-US")} times in ${stats.v3.n.toLocaleString("en-US")} games. Bars to the left favor AP.`;
    };
    el("subset").onchange = update;
    update();
  }
  function log(games) {
    const year = el("game-year"), filter = el("filter"), search = el("find");
    const size = 5;
    let offset = 0;
    games.reverse();
    for (const y of new Set(games.map(g=>g.year))) year.add(new Option(y,y));
    function render() {
      const term = search.value.trim().toLowerCase();
      const rows = games.filter(g=>(!year.value||g.year===Number(year.value))
        && [g.home,g.away].some(t=>t.toLowerCase().includes(term))
        && ({all:true, ranked:g.homeAP&&g.awayAP, won:!g.ap, lost:g.ap})[filter.value]);
      const current = rows.slice(offset,offset+size);
      el("log").innerHTML = !current.length ? "<p>No games match these filters.</p>" :
        '<div class="game-row game-labels"><div>Game</div><div>Teams</div><div>Final</div><div>V3</div><div>AP</div><div>Result</div></div>' +
        current.map(g=>{
          const winner = g.homePoints>g.awayPoints?"home":"away";
          const cell = key => "<div>"+["away","home"].map(side =>
            `<span class="${side===winner?"victor":"loser"}">${safe(String(g[side+key]??"NR"))}</span>`).join("")+"</div>";
          return `<a class="game-row" href="https://www.espn.com/college-football/game/_/gameId/${g.id}" target="_blank" rel="noopener">
            <div>${g.year} · W${g.week}</div>${cell("")}${cell("Points")}${cell("V3")}${cell("AP")}
            <div>${g.ap?"AP":"V3"} right</div></a>`;
        }).join("");
      el("count").textContent = current.length ? `${offset+1}–${offset+current.length} of ${rows.length}` : "0 games";
      el("prev").disabled = !offset;
      el("next").disabled = offset+size>=rows.length;
    }
    filter.onchange = year.onchange = search.oninput = () => { offset=0; render(); };
    el("prev").onclick = () => { offset-=size; render(); };
    el("next").onclick = () => { offset+=size; render(); };
    render();
  }
  function rankings(data) {
    const season = el("season"), expand = el("expand"), teams = el("teams");
    let full = false;
    for (const y of Object.keys(data).reverse()) season.add(new Option(y,y));
    function render() {
      const list = data[season.value];
      teams.innerHTML = list.slice(0,full?list.length:25).map(t=>`<tr><td>${t.rank}</td>
        <th scope="row"><button data-team="${t.rank}" aria-expanded="false" aria-controls="detail-${t.rank}">
        <img alt="" width="24" height="24" loading="lazy" src="https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/${t.id}.png&w=64&h=64">${safe(t.team)}</button></th>
        <td>${t.v2}</td><td>${t.rating.toFixed(2)}</td></tr>
        <tr id="detail-${t.rank}" class="breakdown" hidden><td colspan="4">Scores ${signed(t.score,2)} · Plays and drives ${signed(t.plays,2)} · History ${signed(t.prior,2)}
        <p class="caption">These contributions sum to the V3 rating before rounding. Play data adjust the score estimate up or down.</p></td></tr>`).join("");
      expand.textContent = full?"Back to Top 25":`Show all ${list.length} teams`;
      expand.setAttribute("aria-expanded",String(full));
    }
    teams.onclick = event => {
      const button = event.target.closest("[data-team]");
      if (!button) return;
      const details = el(button.getAttribute("aria-controls"));
      details.hidden = !details.hidden;
      button.setAttribute("aria-expanded",String(!details.hidden));
    };
    expand.onclick = () => { full=!full; render(); };
    season.onchange = () => { full=false; render(); };
    render();
  }
  load("report").then(chart).catch(()=>el("chart-note").textContent="Season chart unavailable.");
  load("splits").then(log).catch(()=>el("log").textContent="Game log unavailable. Download the game CSV below.");
  load("finals").then(rankings).catch(()=>el("expand").textContent="Standings unavailable. Download the weekly CSV.");
})();
