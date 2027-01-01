(() => {
  const get=id=>document.getElementById(id);
  const year=get("year"), subset=get("subset"), sample=get("sample"), search=get("team-filter");
  const pct=(m,n)=>(100*m/n).toFixed(1)+"%";
  const pageSize=6;
  let page=0, data, decisions;
  const subsetFilters={
    primary:()=>true,
    mutual:g=>Math.min(g.homeRank||999,g.awayRank||999)<=25 && g.strength!==0.5,
    ranked:g=>g.homeAP && g.awayAP,
    unranked:g=>!g.homeAP || !g.awayAP,
    neutralSite:g=>g.neutralSite
  };
  const split=g=>g.strength!==0.5 && g.strength!==g.ap;
  const sampleFilters={split,won:g=>split(g)&&g.strength,lost:g=>split(g)&&g.ap,
    right:g=>g.strength===1,wrong:g=>g.strength===0,all:()=>true};
  const groups={all:()=>true,history:y=>y>=2016&&y<=2025&&y!==2020,
    development:y=>y>=2016&&y<=2022&&y!==2020,validation:y=>y>=2023&&y<=2025};
  const bar=(label,count,n)=>`<div class="summary-bar"><span>${label}</span>
    <span class="track"><i style="width:${pct(count,n)}"></i></span><span>${count}/${n} · ${pct(count,n)}</span></div>`;

  function summary() {
    const r=(data.groups[year.value] || data.years[year.value])[subset.value];
    const gap=+(r.strength-r.ap).toFixed(1);
    const outcome=gap===0?"The model and AP finished even.":`${gap>0?"Strength":"AP"} led by ${Math.abs(gap)} ${Math.abs(gap)===1?"game":"games"}.`;
    get("comparison").innerHTML=bar("Strength",r.strength,r.n)+bar("AP",r.ap,r.n)+bar("Wins-first",r.v1,r.n)+
      `<p class="caption">${outcome} In ${r.modelOnly+r.apOnly} disagreements, the strength model got ${r.modelOnly} right and the AP got ${r.apOnly}.${r.ties?" "+r.ties+" tied model ratings earned half credit each.":""}</p>`;
    reset();
  }
  function seasonTable() {
    get("season-rows").innerHTML=Object.entries(data.years).reverse().map(([y,{primary:r}])=>
      `<tr><td><button data-year="${y}">${y}</button></td><td>${r.n}</td><td>${r.strength}</td><td>${r.ap}</td><td>${r.v1}</td></tr>`
    ).join("");
    get("season-rows").onclick=e=>{
      if (!e.target.dataset.year) return;
      year.value=e.target.dataset.year;
      subset.value="primary";
      sample.value="split";
      search.value="";
      summary();
      get("by-season").open=false;
      get("matchups").open=true;
      get("history").scrollIntoView();
    };
  }
  function row(g) {
    const home=g.homePoints>g.awayPoints;
    const label=g.strength===0.5?"Tied rating":split(g)?(g.ap?"AP right":"Model right"):(g.ap?"Both right":"Both missed");
    const cell=field=>`<div>${["away","home"].map(side=>
      `<span class="${(side==="home")===home?"victor":"loser"}">${g[side+field]??"NR"}</span>`).join("")}</div>`;
    const day=new Date(g.date).toLocaleDateString("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",year:"numeric"});
    return `<a class="game-row" href="https://www.espn.com/college-football/game/_/gameId/${g.id}" target="_blank" rel="noopener">
      <div>${day} · W${g.week}</div>${cell("")}${cell("Points")}${cell("Rank")}${cell("AP")}
      <div class="${g.strength===1?"hit":g.strength===0?"miss":""}">${label}</div></a>`;
  }
  function render() {
    if (!decisions) return;
    const season=groups[year.value] || (y=>y===Number(year.value));
    const q=search.value.toLowerCase().trim();
    const matching=decisions.filter(g=>season(g.year)&&subsetFilters[subset.value](g)&&sampleFilters[sample.value](g)
      &&[g.home,g.away].some(t=>t.toLowerCase().includes(q)));
    const start=page*pageSize, games=matching.slice(start,start+pageSize);
    get("games").innerHTML=games.length?`
      <div class="game-row game-labels"><div>Game</div><div>Teams</div><div>Final</div><div>Model</div><div>AP</div><div>Result</div></div>
      ${games.map(row).join("")}`:"<p>No matches. Try another team or sample.</p>";
    get("count").textContent=games.length?`${start+1}–${start+games.length} of ${matching.length} games`:"0 games";
    get("previous").disabled=!page;
    get("next").disabled=start+games.length>=matching.length;
  }
  function reset(){page=0;render();}
  year.onchange=subset.onchange=()=>{if(data)summary();};
  sample.onchange=search.oninput=reset;
  get("previous").onclick=()=>{page--;render();};
  get("next").onclick=()=>{page++;render();};
  get("matchups").ontoggle=async()=>{
    if (!get("matchups").open || decisions) return;
    get("games").textContent="Loading games…";
    try {
      decisions=(await (await fetch("data/decisions.json")).json()).reverse();
      reset();
    } catch { get("games").textContent="Games unavailable. Close and reopen to retry."; }
  };
  fetch("data/evaluation.json").then(r=>r.json()).then(json=>{
    data=json;
    summary();
    seasonTable();
  }).catch(()=>{get("comparison").textContent="Comparison unavailable. Reload or download the game log below.";});
})();
