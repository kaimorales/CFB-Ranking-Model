(() => {
  const el=id=>document.getElementById(id);
  const year=el("year"), week=el("week"), team=el("team"), compare=el("compare");
  const query=new URLSearchParams(location.search),cache=new Map();
  const esc=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const fmt=(n,k=1)=>(n>0?"+":"")+n.toFixed(k);
  const pct=p=>(p>0&&p<.0005?"<0.1":p<1&&p>.9995?">99.9":(p*100).toFixed(1))+"%";
  const logo=t=>"https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/"+t.id+".png&w=112&h=112";
  const label=w=>+w>13?"Final":"Before W"+(+w+1);
  const choose=(node,val)=>{if([...node.options].some(o=>o.value===String(val)))node.value=val;};
  const get=file=>{
    if(!cache.has(file)) cache.set(file,fetch("data/v6/"+file+".json").then(r=>{
      if(!r.ok)throw Error(file);
      return r.json();
    }).catch(e=>{cache.delete(file);throw e;}));
    return cache.get(file);
  };
  let tables,rows,report,full=false,seq=0;
  for(let y=2026;y>=2015;y--){
    year.add(new Option(y,y));el("gy").add(new Option(y,y));
  }
  choose(year,query.get("year"));choose(compare,query.get("compare"));
  function render(){
    rows=tables[week.value];
    const prev=team.value;
    team.replaceChildren(...rows.map(t=>t.team).sort((a,b)=>a.localeCompare(b)).map(n=>new Option(n,n)));
    team.value=rows[0].team;choose(team,prev);
    el("status").textContent=rows.length+" teams · Select a team for its season";
    el("teams").innerHTML=rows.slice(0,full?rows.length:25).map(t=>
      `<tr><td>${t.rank}</td><th scope="row"><button data-team="${t.rank}"><img alt="" width="24" height="24" src="${logo(t)}">${esc(t.team)}</button></th>
        <td>${fmt(t.rating)}</td><td>${t.low}–${t.high}</td><td><i style="width:${100*t.top/report.draws}%"></i><span>${esc(pct(t.top/report.draws))}</span></td></tr>`).join("");
    el("more").setAttribute("aria-expanded",String(full));
    el("more").textContent=full?"Back to Top 25":"Show all "+rows.length+" teams";
    el("field").querySelector("h2").textContent=full?"All teams":"Top 25";
  }
  function profile(){
    const name=team.value,t=rows.find(r=>r.team===name);
    el("period").textContent=year.value+" · "+label(week.value);
    el("mark").src=logo(t);el("position").textContent="#"+t.rank;
    el("story").textContent=`${name} made the Top 25 in ${pct(t.top/report.draws)} of simulations.${t.first?" It ranked first in "+t.first.toLocaleString("en-US")+" of 4,096.":""} The middle 80% of ranks ran from #${t.low} to #${t.high}.`;
    const key=compare.value;
    const historyRows=Object.entries(tables).filter(([w])=>+w<=+week.value).map(([w,list])=>{
      const r=list.find(v=>v.team===name);
      const ref=key==="v5Rank"?r.v5Rank:1+list.filter(v=>v[key]>r[key]).length;
      return {...r,w:+w,ref};
    });
    const last=historyRows.at(-1);
    el("contrast").textContent=compare.selectedOptions[0].text+" ranks "+name+" #"+last.ref+". V6 ranks it #"+last.rank+". "+
      (last.w>13?"The final point includes the remaining regular-season games.":"Only earlier weeks are shown.");
    el("timeline").innerHTML=historyRows.map(r=>`<tr><th>${label(r.w)}</th><td>${r.rank}</td><td>${fmt(r.rating)}</td><td>${r.low}–${r.high}</td><td>${esc(pct(r.top/report.draws))}</td></tr>`).join("");
    plot(historyRows);
    const state=new URLSearchParams({year:year.value,week:week.value,team:name,compare:key});
    if(query.get("view")==="gap")state.set("view","gap");
    history.replaceState(null,"","?"+state+location.hash);
  }
  function plot(points){
    const max=Math.ceil(Math.max(10,...points.flatMap(t=>[t.high,t.ref,t.rank]))/10)*10;
    const x=i=>points.length===1?280:46+475*i/(points.length-1), y=r=>14+154*(r-1)/(max-1);
    const path=k=>points.map((t,i)=>x(i)+","+y(t[k]));
    const ticks=[1,max/2,max].map(v=>`<text text-anchor="end" x="34" y="${y(v)+4}">#${v}</text><path d="M42 ${y(v)} H530" stroke="#dcdfda"/>`).join("");
    const dates=points.map((t,i)=>`<g><title>${label(t.w)} · #${t.rank} · ${t.low}–${t.high}</title>
        <circle cx="${x(i)}" cy="${y(t.rank)}" r="4" fill="#305c4b"/>
        <circle cx="${x(i)}" cy="${y(t.ref)}" r="3" fill="#b56a4e"/>
        <text x="${x(i)}" y="191" text-anchor="middle">${t.w>13?"Final":"W"+(t.w+1)}</text></g>`).join("");
    el("trajectory").innerHTML=`<svg viewBox="0 0 548 202" role="img" aria-label="Weekly V6 ranks and comparison, with exact numbers in the estimates below">
      ${ticks}<polygon points="${path("low").concat(path("high").reverse()).join(" ")}" fill="#d8e5dc" stroke="#d8e5dc" stroke-width="4"/>
      <polyline points="${path("ref").join(" ")}" fill="none" stroke="#b56a4e" stroke-width="2" stroke-dasharray="5 4"/>
      <polyline points="${path("rank").join(" ")}" fill="none" stroke="#305c4b" stroke-width="2.5"/>${dates}</svg>`;
  }
  async function load(w,name){
    const id=++seq;
    el("status").textContent="Loading rankings…";
    for(const c of [team,week,el("more"),compare])c.disabled=true;
    try{
      const [summary,data]=await Promise.all([get("report"),get(+year.value)]);
      if(id!==seq)return;
      report=summary;tables=data.tables;
      week.replaceChildren(...Object.keys(tables).reverse().map(k=>new Option(label(k),k)));
      choose(week,w);render();choose(team,name);profile();
      for(const c of [team,week,el("more"),compare])c.disabled=false;
      el("season-chart").innerHTML=Object.entries(report.years).map(([y,g])=>{
        const d=g.v6-g.ap;
        return `<div class="${d<0?"negative":"positive"}">${y}<i><b style="left:${50+5*Math.min(0,d)}%;width:${5*Math.abs(d)}%"></b></i><span>${fmt(d,0)}</span></div>`;
      }).join("");
    }catch(e){
      if(id===seq)el("status").textContent="Couldn’t load the rankings. Reload or choose another season.";
      console.error(e);
    }
  }
  year.onchange=()=>load(+week.value>13?null:week.value,team.value);
  week.onchange=()=>{render();profile();};
  team.onchange=compare.onchange=profile;
  el("more").onclick=()=>{full=!full;render();};
  el("teams").onclick=e=>{
    const b=e.target.closest("[data-team]");
    if(!b||team.disabled)return;
    team.value=rows[+b.dataset.team-1].team;profile();
    location.hash="profile";el("profile").scrollIntoView();team.focus({preventScroll:true});
  };
  function games(slate){
    const gy=el("gy"),gf=el("gf"),find=el("find");
    choose(gf,query.get("view"));
    const outside=g=>Math.abs(g.homePoints-g.awayPoints-g.pred)>g.range;
    let from=0;
    function filter(g){
      if(gf.value==="all")return true;
      if(gf.value==="outside")return outside(g);
      if(g.ap===null)return false;
      if(gf.value==="v5")return g.pick!==g.prior;
      if(g.ap===g.pick)return false;
      if(gf.value==="two")return g.homeAP&&g.awayAP;
      if(gf.value==="gain")return g.pick===1;
      if(gf.value==="loss")return g.pick===0;
      return true;
    }
    const draw=()=>{
      const q=find.value.toLowerCase().trim();
      const list=slate.filter(g=>(!gy.value||+gy.value===g.year)&&filter(g)&&[g.home,g.away].some(n=>n.toLowerCase().includes(q)));
      if(gf.value==="gap")list.sort((a,b)=>Math.abs(b.margin)-Math.abs(a.margin));
      const visible=list.slice(from,from+6);
      el("log").innerHTML=visible.map(g=>{
        const a=esc(g.away),h=esc(g.home),pick=g.margin>0?h:a;
        const ap=g.ap===null?"No AP preference":"AP ranked "+((g.homeAP||26)<(g.awayAP||26)?h:a)+" higher";
        return `<details><summary><span>${g.year} W${g.week}</span><span>${a} ${g.neutralSite?"vs.":"at"} ${h}</span><span>${g.awayPoints}–${g.homePoints}</span></summary>
        <p>V6 rated ${pick} higher by ${Math.abs(g.margin).toFixed(1)} points. ${ap}. V5 ranked ${g.prior===g.pick?pick:(pick===h?a:h)} higher.</p>
        <p>With venue, ${g.pred>0?h:a} had a ${pct(Math.max(g.win6,1-g.win6))} chance to win. The projected margin for ${h} was ${fmt(g.pred)}, with an 80% range of ${fmt(g.pred-g.range)} to ${fmt(g.pred+g.range)} points.</p>
        <p><a href="?year=${g.year}&week=${g.week-1}&team=${encodeURIComponent(g.away)}#profile">#${g.awayRank} ${a}</a> · <a href="?year=${g.year}&week=${g.week-1}&team=${encodeURIComponent(g.home)}#profile">#${g.homeRank} ${h}</a> · <a href="https://www.espn.com/college-football/game/_/gameId/${g.id}">Box score</a></p></details>`;
      }).join("");
      el("count").textContent=visible.length?`${from+1}–${from+visible.length} of ${list.length}`:"No games match";
      el("prev").disabled=!from;el("next").disabled=from+6>=list.length;
    };
    gy.onchange=gf.onchange=find.oninput=()=>{from=0;draw();};
    el("prev").onclick=()=>{from-=6;draw();};el("next").onclick=()=>{from+=6;draw();};draw();
  }
  async function init(){
    await load(query.get("week"),query.get("team")||"Wake Forest");
    if(!report)return;
    const scroll=()=>el(location.hash.slice(1))?.scrollIntoView();
    if(location.hash)requestAnimationFrame(scroll);
    try{
      games((await get("played")).reverse());
      if(location.hash==="#methodology")scroll();
    }catch(e){el("log").textContent="Game log unavailable. Use the games CSV below.";console.error(e);}
  }
  init();
})();
