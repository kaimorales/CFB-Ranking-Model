(() => {
  const el=id=>document.getElementById(id),year=el("year"),week=el("week");
  const esc=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const fmt=(x,k=1)=>(x>0?"+":"")+x.toFixed(k);
  const pct=(x,n=1)=>(100*x/n).toFixed(1)+"%";
  const label=w=>+w>13?"Final":"Before W"+(+w+1);
  const logo=t=>"https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/"+t.id+".png&w=112&h=112";
  const query=new URLSearchParams(location.search),cache=new Map();
  const choose=(node,v)=>{if([...node.options].some(o=>o.value===String(v)))node.value=v;};
  async function get(file){
    if(cache.has(file))return cache.get(file);
    const r=await fetch("data/v7/"+file+".json");
    if(!r.ok)throw Error(file);
    const data=await r.json();cache.set(file,data);return data;
  }
  for(let y=2026;y>=2015;y--){
    year.add(new Option(y,y));el("gy").add(new Option(y,y));
  }
  const modes={
    rating:["rank","Past expectations, updated with performance and anchored to V6."],
    blind:["blindRank","Only earlier spreads, venue and anonymous pairings. No scores or team histories."],
    frozen:["frozenRank","Earlier spreads anchored to V6. Each spread keeps its original neutral gap."],
    prior:["v6Rank","V6 estimates changing team strength without using any spreads."]
  };
  let mode=Object.hasOwn(modes,query.get("mode"))?query.get("mode"):"rating";
  let full=false,tables,rows,token=0;
  choose(year,query.get("year"));
  const timeline=name=>Object.entries(tables).filter(([w])=>+w<=+week.value).map(([w,list])=>({w,t:list.find(r=>r.team===name)}));
  function profile(t){
    el("teamname").textContent=t.team;el("mark").src=logo(t);
    el("detail").textContent=`V7 ranks ${t.team} #${t.rank} at ${fmt(t.rating)} points. The blind model ranks it #${t.blindRank} using ${t.quotes} earlier spreads involving this team and the rest of the schedule network.`;
    el("past").innerHTML=timeline(t.team).map(({w,t})=>`<tr><th>${label(w)}</th><td>${t.rank}</td><td>${t.blindRank}</td><td>${t.frozenRank}</td><td>${t.v6Rank}</td></tr>`).join("");
    el("profile").showModal();
  }
  function line(t,key){
    const values=timeline(t.team).map(row=>row.t[key]);
    const points=values.map((v,i)=>[values.length===1?48:3+90*i/(values.length-1),3+19*(v-1)/Math.max(10,...values)]);
    const [x,y]=points.at(-1);
    return `<svg viewBox="0 0 96 25" aria-hidden="true"><polyline fill="none" stroke="currentColor" stroke-width="1.7" points="${points.join(" ")}"/><circle cx="${x}" cy="${y}" r="2.8" fill="currentColor"/></svg>`;
  }
  function render(){
    const [key,description]=modes[mode],ref=mode==="prior"?"rank":"v6Rank";
    rows=tables[week.value].slice().sort((a,b)=>a[key]-b[key]);
    el("explain").textContent=description;
    el("vs").textContent=mode==="prior"?"vs. V7":"vs. V6";
    document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",String(mode===b.dataset.mode)));
    el("teams").innerHTML=rows.slice(0,full?rows.length:25).map((t,i)=>{
      const d=t[ref]-t[key];
      return `<tr><td>${i+1}</td><th scope="row"><button data-team="${i}"><img src="${logo(t)}" width="24" height="24" alt="">${esc(t.team)}</button></th>
        <td>${fmt(t[mode])}</td><td class="${d===0?"same":d>0?"hit":"miss"}">${d?(d>0?"↑":"↓")+Math.abs(d):"–"}</td><td>${line(t,key)}</td></tr>`;
    }).join("");
    el("more").textContent=full?"Back to Top 25":"Show all "+rows.length+" teams";
    el("more").setAttribute("aria-expanded",String(full));
    el("field").querySelector("h2").textContent=full?"All teams":"Top 25";
    query.set("year",year.value);query.set("week",week.value);query.set("mode",mode);
    history.replaceState(null,"","?"+query+location.hash);
  }
  async function load(w){
    const seq=++token;
    week.disabled=el("more").disabled=true;
    el("explain").textContent="Loading the rankings…";
    try{
      const d=await get(year.value);
      if(seq!==token)return;
      tables=d;
      week.replaceChildren(...Object.keys(tables).reverse().map(k=>new Option(label(k),k)));
      choose(week,w);render();week.disabled=el("more").disabled=false;
    }catch(e){
      if(seq===token)el("explain").textContent="Couldn’t load this field. Try another year or reload.";
      console.error(e);
    }
  }
  year.onchange=()=>load(+week.value>13?null:week.value);
  week.onchange=render;
  document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>{mode=b.dataset.mode;if(!week.disabled)render();});
  el("more").onclick=()=>{full=!full;render();};
  el("teams").onclick=e=>{
    const b=e.target.closest("[data-team]");
    if(b&&!week.disabled)profile(rows[+b.dataset.team]);
  };
  function experiment(games){
    const cut=el("cut"),count=list=>list.reduce((n,g)=>n+g.site,0);
    function update(){
      const kept=games.filter(g=>100*Math.max(g.p,1-g.p)+1e-8>=+cut.value);
      const n=kept.length,correct=count(kept),skip=games.length-n;
      el("floor").textContent=cut.value+"%";
      el("trade").innerHTML=`<strong>${pct(correct,n)} correct</strong><span>${correct} / ${n} · ${pct(n,games.length)} coverage</span>`;
      el("bar").children[0].style.width=100*correct/games.length+"%";
      el("bar").children[1].style.width=100*(n-correct)/games.length+"%";
      el("excluded").textContent=skip?`${skip} games excluded. V7 got ${count(games)-correct} of those right (${pct(count(games)-correct,skip)}).`:"All 1,879 games included. No abstentions.";
    }
    cut.oninput=update;
    el("all").onclick=()=>{cut.value=50;update();};el("reset").onclick=()=>{cut.value=60;update();};update();
  }
  function games(slate){
    experiment(slate.filter(g=>g.ap!==null));
    const gy=el("gy"),gf=el("gf"),find=el("find");
    choose(gf,query.get("view"));
    let from=0;
    function filter(g){
      if(gf.value==="all")return true;
      if(g.ap===null)return false;
      if(gf.value==="miss")return !g.split&&!g.v7;
      if(gf.value==="panel")return g.split;
      if(gf.value==="change")return g.v7!==g.v6;
      if(g.ap===g.v7)return false;
      if(gf.value==="two")return g.homeAP&&g.awayAP;
      if(gf.value==="gain")return g.v7===1;
      if(gf.value==="loss")return g.v7===0;
      return true;
    }
    function show(){
      const q=find.value.toLowerCase().trim();
      const list=slate.filter(g=>(!gy.value||g.year===+gy.value)&&filter(g)&&[g.home,g.away].some(t=>t.toLowerCase().includes(q)));
      if(gf.value==="miss")list.sort((a,b)=>Math.abs(b.gap)-Math.abs(a.gap));
      const part=list.slice(from,from+6);
      el("log").innerHTML=part.map(g=>{
        const a=esc(g.away),h=esc(g.home);
        const pick=val=>val===null?"No choice":val===.5?"Tie":Boolean(val)===(g.homePoints>g.awayPoints)?h:a;
        return `<details><summary><span>${g.year} W${g.week}</span><span>${a} ${g.neutralSite?"vs.":"at"} ${h}</span><span>${g.awayPoints}–${g.homePoints}</span></summary>
        <p>V7 had #${g.awayRank} ${a} against #${g.homeRank} ${h}. On neutral ground it favored ${pick(g.v7)} by ${Math.abs(g.gap).toFixed(1)}. With venue, ${g.p>.5?h:a} had a ${pct(Math.max(g.p,1-g.p))} chance to win.</p>
        <p>AP · ${pick(g.ap)}<br>Score-blind · ${pick(g.blind)}<br>V6 · ${pick(g.v6)}<br>Lagged FPI · ${pick(g.fpi)}</p>
        <p><a href="?year=${g.year}&week=${g.week-1}#field">Pregame table</a> · <a href="https://www.espn.com/college-football/game/_/gameId/${g.id}">Box score</a></p></details>`;
      }).join("");
      el("count").textContent=part.length?`${from+1}–${from+part.length} of ${list.length}`:"No games match";
      el("prev").disabled=!from;el("next").disabled=from+6>=list.length;
    }
    gy.onchange=gf.onchange=find.oninput=()=>{from=0;show();};
    el("prev").onclick=()=>{from-=6;show();};el("next").onclick=()=>{from+=6;show();};show();
  }
  const chart=get("report").then(r=>{
    el("season-chart").innerHTML=Object.entries(r.years).map(([y,g])=>{
      const d=g.v7-g.ap;
      return `<div class="${d<0?"negative":"positive"}">${y}<i><b style="left:${50+5*Math.min(0,d)}%;width:${5*Math.abs(d)}%"></b></i><span>${fmt(d,0)}</span></div>`;
    }).join("");
  }).catch(()=>el("season-chart").textContent="Season results unavailable.");
  const log=get("played").then(data=>games(data.reverse())).catch(e=>{
    el("log").textContent="Game log unavailable. See the games CSV.";console.error(e);
  });
  Promise.all([load(query.get("week")),chart,log]).then(()=>requestAnimationFrame(()=>el(location.hash.slice(1))?.scrollIntoView()));
})();
