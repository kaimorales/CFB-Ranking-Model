const profile = document.getElementById("team-profile");
const desktop = document.getElementById("team-panel");
const modal = document.getElementById("profile-dialog");
const compact = matchMedia("(max-width: 960px)");
const buttons = Array.from(document.querySelectorAll("[data-team]"));
const boxScore = id => "https://www.espn.com/college-football/game/_/gameId/" + id;

function trend(ranks) {
  const x = i => 26 + i * 22;
  const y = r => r ? 9 + (r - 1) * 3 : 95;
  const points = ranks.map((rank, i) => [x(i), y(rank)]);
  const labels = ranks.map((r,i) => "Week " + (i+1) + " " + (r || "unranked"));
  return `<svg class="trend" role="img" viewBox="0 0 346 120" aria-label="${labels.join(", ")}">
      ${[1, 13, 25, null].map(r=>`<text x="0" y="${y(r)+3}">${r || "NR"}</text>
      <path d="M22 ${y(r)}H340" stroke="#dadbd3"/>`).join("")}
      <polyline points="${points.join(" ")}" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-width="2.2"/>
      ${points.map(([cx,cy],i)=>`<circle cx="${cx}" cy="${cy}" r="${i===14?4:2.5}" fill="${ranks[i] ? "currentColor":"#b1b8ab"}"><title>${labels[i]}</title></circle>`).join("")}
      ${[0,4,9,14].map(i=>`<text text-anchor="middle" x="${x(i)}" y="116">W${i+1}</text>`).join("")}
    </svg>`;
}

function showTeam(button, data, open) {
  for (const item of buttons) item.setAttribute("aria-pressed", String(item === button));
  const team = button.dataset.team;
  const {conference, games, ranks} = data[team];
  const wins = games.filter(g=>g.result==="W").length;
  const count = games.length;
  const rank = ranks.at(-1);
  const logo = button.querySelector("img").cloneNode();
  logo.width = logo.height = 45;
  profile.innerHTML = `
    <div class="team-head">
      <div><h3>${team}</h3><p>${conference} · ${wins}–${count-wins} vs. FBS</p></div>
      <span>#${rank}</span>
    </div>
    <h4>Weekly model rank</h4>
    ${trend(ranks)}
    <h4>Game log <span>Value</span></h4>
    <ol class="ledger">${games.map(g=>`
      <li><a href="${boxScore(g.id)}" target="_blank" rel="noopener">
        <span>W${g.week}</span>
        <span>${g.venue==="A"?"@ ":g.venue==="N"?"vs. ":""}${g.rank ? "#"+g.rank+" ":""}${g.opponent}</span>
        <span class="${g.result}">${g.result} ${g.score}</span>
        <span>${g.value>0?"+":""}${g.value.toFixed(3)}</span>
      </a></li>`).join("")}</ol>
    <p class="caption">Opponent ranks use that week’s Coaches Poll. Values come before <a href="#methodology">season adjustments</a>.</p>`;
  profile.querySelector(".team-head").prepend(logo);
  profile.querySelector(".caption a").onclick = () => modal.close();
  if (open && compact.matches) {
    modal.append(profile);
    modal.showModal();
    modal.scrollTop = 0;
  }
}
modal.addEventListener("close", () => desktop.append(profile));
compact.addEventListener("change", () => modal.close());

fetch("teams.json").then(r=>r.json()).then(data=>{
  showTeam(buttons[0], data, false);
  buttons.forEach(button => {
    button.closest("tr").onclick = () => showTeam(button, data, true);
  });
}).catch(()=>{
  document.querySelector(".ranking-grid").classList.add("no-profile");
  buttons.forEach(button=>button.disabled=true);
});
