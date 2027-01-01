(() => {
  const el=id=>document.getElementById(id);
  const get=async name=>{
    const response=await fetch("data/v4/"+name+".json");
    if(!response.ok) throw Error(name);
    return response.json();
  };
  const safe=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const sign=(x,n=1)=>(x>0?"+":"")+x.toFixed(n);
  const logo=id=>"https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/"+id+".png&w=112&h=112";
  const year=el("year"),week=el("cutoff"),a=el("a"),b=el("b"),site=el("venue"),use=el("players");
  const expand=el("expand"),teams=el("teams"), cache=new Map();
  let table=[],full=false,slate=[],request=0;
  const query=new URLSearchParams(location.search);
  const choose=(select,value)=>{if(Array.from(select.options).some(o=>o.value===String(value)))select.value=value;};
  for(let y=2026;y>=2015;y--){
    year.add(new Option(y,y));el("gy").add(new Option(y,y));
  }
  choose(year,query.get("season"));
  choose(site,query.get("venue"));
  use.checked=query.get("players")!=="0";

  // Normal CDF approximation for the same 15-point scale as v3.metrics.
  function probability(m){
    const z=Math.abs(m)/15,t=1/(1+.2316419*z);
    const tail=Math.exp(-z*z/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
    return m>=0?1-tail:tail;
  }
  function compare(){
    const left=table.find(t=>t.team===a.value),right=table.find(t=>t.team===b.value);
    if(!left || !right) return;
    for(const [id,t] of [["a",left],["b",right]]){
      el(id+"Logo").src=logo(t.id);
      el(id+"Rank").textContent="#"+t.rank+" · "+sign(t.rating);
    }
    site.options[1].textContent=a.value+" home";
    site.options[2].textContent=b.value+" home";
    const key=use.checked?"rating":"without";
    const margin=left[key]-right[key]+Number(site.value);
    const p=Math.round(probability(margin)*1000)/10;
    el("prediction").textContent=Math.abs(margin)<.05?"Even matchup":(margin>0?a.value:b.value)+" by "+Math.abs(margin).toFixed(1);
    el("prob").style.width=p+"%";
    el("chance").innerHTML=`<span>${safe(a.value)} ${p.toFixed(1)}%</span><span>${safe(b.value)} ${(100-p).toFixed(1)}%</span>`;
    const entries=use.checked?[["V3 inputs with new weights",left.base-right.base],["Play context",left.context-right.context],["Recruiting",left.talent-right.talent],["Player history",left.roster-right.roster]]:[["Refitted neutral rating gap",left.without-right.without]];
    entries.push(["Home field",Number(site.value)],["Forecast margin",margin]);
    el("difference").innerHTML=entries.map(([k,v])=>`<p>${k}<span>${sign(v,2)}</span></p>`).join("");
    const game=slate.find(g=>g.year===+year.value&&g.week===+week.value+1&&[g.home,g.away].includes(a.value)&&[g.home,g.away].includes(b.value));
    const actual=el("actual");
    actual.hidden=!game;
    if(game){
      const real=game.neutralSite?0:game.home===a.value?3:-3;
      const venue=game.neutralSite?"neutral site":game.home+" home";
      actual.innerHTML=`<a href="https://www.espn.com/college-football/game/_/gameId/${game.id}" target="_blank" rel="noopener">Final · ${safe(game.away)} ${game.awayPoints}, ${safe(game.home)} ${game.homePoints}</a> · ${safe(venue)}${real!==+site.value?" (venue changed above)":""}`;
    }
    const state=new URLSearchParams({season:year.value,week:week.value,a:a.value,b:b.value,venue:site.value,players:use.checked?"1":"0"});
    history.replaceState(null,"","?"+state+location.hash);
  }
  function standings(){
    teams.innerHTML=table.slice(0,full?table.length:25).map(t=>`<tr><td>${t.rank}</td>
      <th scope="row"><button data-team="${t.rank}" aria-controls="t${t.rank}" aria-expanded="false"><img loading="lazy" width="24" height="24" src="${logo(t.id)}" alt="">${safe(t.team)}</button></th>
      <td>${t.v3}</td><td>${t.rating.toFixed(2)}</td></tr><tr class="breakdown" id="t${t.rank}" hidden><td colspan="4">
      ${t.observed?`Returning ${(100*t.returning).toFixed(1)}% · Other FBS teams ${(100*t.imported).toFixed(1)}% · Unmatched ${(100*Math.max(0,1-t.returning-t.imported)).toFixed(1)}%`:"No matching player boxes."}
      <p class="caption">${t.observed} games with player data. ${t.change?"The leading passer changed in the latest two.":""}</p>
      <p class="caption">Base ${sign(t.base,2)} · Play context ${sign(t.context,2)} · Recruiting ${sign(t.talent,2)} · Player history ${sign(t.roster,2)}</p>
      </td></tr>`).join("");
    expand.textContent=full?"Back to Top 25":"Show all "+table.length+" teams";
    expand.setAttribute("aria-expanded",String(full));
  }
  teams.onclick=e=>{
    const btn=e.target.closest("[data-team]");
    if(!btn)return;
    const row=el(btn.getAttribute("aria-controls"));
    row.hidden=!row.hidden;btn.setAttribute("aria-expanded",String(!row.hidden));
  };
  expand.onclick=()=>{full=!full;standings();};
  async function load(y,through,one,two){
    const token=++request;
    year.value=y;
    week.disabled=a.disabled=b.disabled=true;
    try {
      if(!cache.has(y))cache.set(y,await get(y));
      if(token!==request)return;
      const weeks=cache.get(y), keys=Object.keys(weeks).reverse();
      week.replaceChildren(...keys.map((w,i)=>new Option(i?"Before Week "+(+w+1):"Season final",w)));
      choose(week,through);
      table=weeks[week.value];
      el("period").textContent=y+" · "+week.selectedOptions[0].text;
      const names=table.map(t=>t.team).sort((x,y)=>x.localeCompare(y));
      for(const select of [a,b])select.replaceChildren(...names.map(n=>new Option(n,n)));
      a.value=table[0].team;choose(a,one);
      b.value=table.find(t=>t.team!==a.value).team;
      if(two!==a.value)choose(b,two);
      full=false;
      standings();compare();
    }catch(err){
      if(token===request)el("prediction").textContent="Couldn’t load this season. Reload to retry.";
    }finally{
      if(token===request)week.disabled=a.disabled=b.disabled=false;
    }
  }
  year.onchange=()=>load(year.value,null,a.value,b.value);
  week.onchange=()=>load(year.value,week.value,a.value,b.value);
  a.onchange=b.onchange=e=>{
    if(a.value===b.value)(e.target===a?b:a).value=table.find(t=>t.team!==a.value).team;
    compare();
  };
  site.onchange=use.onchange=compare;
  load(year.value,query.get("week"),query.get("a"),query.get("b"));

  function chart(report){
    const type=el("chart-type");
    const update=()=>{
      const forecast=type.value==="forecast",ap=type.value==="ap";
      const period=forecast?report.fbsYears:report.years;
      const deltas=Object.entries(period).map(([y,r])=>[y,forecast?r.v4.venue-r.v3.venue:r.v4.higher-(ap?r.ap:r.v3.higher)]);
      el("season-chart").innerHTML=deltas.map(([y,d])=>`<div class="${d<0?"negative":"positive"}">${y}<i><b style="left:${50+5*Math.min(d,0)}%;width:${5*Math.abs(d)}%"></b></i><span>${sign(d,0)}</span></div>`).join("");
      el("chart-note").textContent=(forecast?"All 5,660 games with venue.":"1,879 AP decisions on neutral rankings.")+" V4 finished ahead in "+deltas.filter(([,d])=>d>0).length+" seasons and tied in "+deltas.filter(([,d])=>!d).length+".";
    };
    type.onchange=update;update();
  }
  function games(rows){
    slate=rows.reverse();compare();
    const gy=el("gy"),gf=el("gf"),find=el("find");
    let from=0,visible=[];
    const filter=g=>{
      const h=g.neutralSite?0:3;
      switch(gf.value){
        case "ap":return g.ap!==null&&Number(g.v4*(g.homePoints-g.awayPoints)>0)!==g.ap;
        case "changed":return g.ap!==null&&g.v4*g.v3<0;
        case "forecast":return (g.v4+h)*(g.v3+h)<0;
        case "qb":return g.qbChange;
        case "imports":return g.highImport;
        default:return true;
      }
    };
    const render=()=>{
      const q=find.value.trim().toLowerCase();
      const list=rows.filter(g=>(!gy.value||g.year===+gy.value)&&filter(g)&&[g.home,g.away].some(t=>t.toLowerCase().includes(q)));
      visible=list.slice(from,from+6);
      el("log").innerHTML=visible.map((g,i)=>`<button data-game="${i}"><span>${g.year} W${g.week}</span><span>${safe(g.away)} ${g.neutralSite?"vs.":"at"} ${safe(g.home)}</span><span>${g.awayPoints}–${g.homePoints}</span></button>`).join("");
      el("count").textContent=visible.length?`${from+1}–${from+visible.length} of ${list.length}`:"No games match";
      el("prev").disabled=!from;el("next").disabled=from+6>=list.length;
    };
    el("log").onclick=async e=>{
      const btn=e.target.closest("[data-game]");
      if(!btn)return;
      const g=visible[+btn.dataset.game];
      site.value=g.neutralSite?"0":"-3";use.checked=true;
      await load(String(g.year),g.week-1,g.away,g.home);
      location.hash="compare";el("compare").scrollIntoView();week.focus({preventScroll:true});
    };
    gy.onchange=gf.onchange=find.oninput=()=>{from=0;render();};
    el("prev").onclick=()=>{from-=6;render();};el("next").onclick=()=>{from+=6;render();};render();
  }
  get("report").then(chart).catch(()=>el("chart-note").textContent="Comparison unavailable.");
  get("matchups").then(games).catch(()=>el("log").textContent="Replay unavailable. The game CSV is below.");
})();
