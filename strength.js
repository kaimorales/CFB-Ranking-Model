(() => {
  const get = id => document.getElementById(id);
  const year = get("season"), week = get("week"), expand = get("expand");
  const table = document.querySelector("#rankings tbody"), modal = get("profile-dialog");
  const text = t => String(t).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll('"',"&quot;");
  const signed = n => (n > 0 ? "+" : "") + n.toFixed(2);
  const cache = new Map();
  let data, current, full = false;

  function display() {
    current = week.value === "final" ? data.weeks.at(-1) : data.weeks[Number(week.value)-1];
    const date = new Date(current.through).toLocaleDateString("en-US",
      {timeZone:"America/New_York", month:"short", day:"numeric", year:"numeric"});
    const label = week.value === "final" ? "Regular season final" : "Through Week " + current.week;
    get("coverage").textContent = label + " · " + date + " · " + current.count + " FBS games";
    get("csv").href = "data/ratings/" + data.year + ".csv";
    const entries = Object.entries(current.table).sort((a,b)=>a[1].rank-b[1].rank);
    table.innerHTML = entries.slice(0,full?entries.length:25).map(([name,r]) => {
      const src = "https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/"+data.teams[name].id+".png&w=64&h=64";
      return `<tr><td>${r.rank}</td><th scope="row"><button data-team="${text(name)}" aria-label="View ${text(name)} game log"><img loading="lazy" width="24" height="24" alt="" src="${src}">${text(name)}</button></th><td>${r.wins}–${r.losses}</td><td>${r.rating.toFixed(2)}</td><td>${signed(r.schedule)}</td></tr>`;
    }).join("");
    expand.hidden = false;
    expand.textContent = full ? "Back to Top 25" : "Show all " + entries.length + " teams";
    expand.setAttribute("aria-expanded",String(full));
    const url = new URL(location.href);
    if (data.year===2026) url.searchParams.delete("season");
    else url.searchParams.set("season",data.year);
    if (week.value==="final") url.searchParams.delete("week");
    else url.searchParams.set("week",current.week);
    history.replaceState(null,"",url);
  }

  async function load(requestedWeek = "final") {
    const requested = year.value;
    week.disabled = true;
    expand.hidden = true;
    get("coverage").textContent = "Loading the " + requested + " season…";
    try {
      if (!cache.has(requested)) {
        const response = await fetch("data/ratings/"+requested+".json");
        if (!response.ok) throw Error("Season unavailable");
        cache.set(requested, await response.json());
      }
      if (year.value !== requested) return;
      data = cache.get(requested);
      week.replaceChildren(new Option("Final","final"), ...data.weeks.slice(0,-1).reverse()
        .map(w=>new Option("Week "+w.week,w.week)));
      week.value = Array.from(week.options).some(o=>o.value===requestedWeek) ? requestedWeek : "final";
      week.disabled = false;
      full = false;
      display();
    } catch {
      if (year.value !== requested) return;
      year.value = data?.year ?? "2026";
      week.disabled = !data;
      get("coverage").textContent = "Couldn’t load " + requested + ". Showing " + year.value + ". Reload to retry.";
    }
  }

  function trend(name) {
    const ranks = data.weeks.slice(0,current.week).map(w=>w.table[name]?.rank || null);
    const max = Math.max(25,...ranks);
    const x = i => 30 + i*304/Math.max(ranks.length-1,1);
    const y = r => 10 + (r-1)*80/(max-1);
    const points = ranks.map((r,i)=>r ? [x(i),y(r)] : null);
    const label = (r,i) => "Week "+(i+1)+(r ? ", rank "+r : ", no FBS result");
    return `<svg class="trend" role="img" viewBox="0 0 346 114" aria-label="${ranks.map(label).join(". ")}">
      ${[1,Math.round(max/2),max].map(r=>`<text y="${y(r)+3}">${r}</text><path stroke="#dedfda" d="M27 ${y(r)}H340"/>`).join("")}
      <polyline points="${points.filter(Boolean).join(" ")}" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-width="2"/>
      ${points.map((p,i)=>p ? `<circle cx="${p[0]}" cy="${p[1]}" r="2.6" fill="currentColor"><title>${label(ranks[i],i)}</title></circle>`:"").join("")}
      ${ranks.map((_,i)=>i===0||i===ranks.length-1||(i%4===0&&i<ranks.length-2)?`<text text-anchor="middle" x="${x(i)}" y="110">W${i+1}</text>`:"").join("")}
    </svg>`;
  }

  function show(button) {
    const name = button.dataset.team, r = current.table[name];
    const games = data.log[name].filter(g=>g.week<=current.week);
    const profile = get("team-profile");
    profile.innerHTML = `
      <div class="team-head"><div><h3>${text(name)}</h3><p>${text(data.teams[name].conference)} · ${r.wins}–${r.losses} vs. FBS · ${data.year}</p></div><span>#${r.rank}</span></div>
      <h4>Weekly rank <span>Rating ${r.rating.toFixed(2)}</span></h4>
      ${trend(name)}
      <h4>Game log <span>Performance</span></h4>
      <ol class="ledger">${games.map(g=>{
        const opponent = current.table[g.opponent];
        const performance = g.adjusted + opponent.rating;
        return `<li><a href="https://www.espn.com/college-football/game/_/gameId/${g.id}" target="_blank" rel="noopener">
          <span>W${g.week}</span><span>${g.venue==="A"?"@ ":g.venue==="N"?"vs. ":""}${text(g.opponent)}</span>
          <span class="${g.us>g.them?"W":"L"}">${g.us>g.them?"W":"L"} ${g.us}–${g.them}</span>
          <span title="Adjusted margin ${signed(g.adjusted)}, opponent ${signed(opponent.rating)}">${signed(performance)}</span>
        </a></li>`;
      }).join("")}</ol>
      <p class="caption">Performance adds the opponent’s Week ${current.week} rating to the adjusted margin. Divide the total by ${games.length} games plus 3 to get ${r.rating.toFixed(2)}. <a href="#methodology">Formula</a></p>`;
    const logo = button.querySelector("img").cloneNode();
    logo.loading = "eager";
    logo.width = logo.height = 42;
    profile.querySelector(".team-head").prepend(logo);
    profile.querySelector(".caption a").onclick = () => modal.close();
    modal.showModal();
    modal.scrollTop = 0;
  }

  modal.onclick = e => {
    const rect = modal.getBoundingClientRect();
    if (e.target === modal && (e.clientX < rect.left || e.clientX > rect.right ||
        e.clientY < rect.top || e.clientY > rect.bottom)) modal.close();
  };
  table.onclick = e => {
    const button = e.target.closest("tr")?.querySelector("[data-team]");
    if (button && current && !week.disabled) show(button);
  };
  year.onchange = () => load();
  week.onchange = display;
  expand.onclick = () => {
    full = !full;
    display();
    if (!full) get("rankings").scrollIntoView();
  };
  const params = new URLSearchParams(location.search);
  if (Array.from(year.options).some(o=>o.value===params.get("season"))) year.value=params.get("season");
  load(params.get("week"));
})();
