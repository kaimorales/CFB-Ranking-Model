"use strict";
{
  const $ = id => document.getElementById(id);
  const names = {"v10.1":"V10.1",soft:"Softer margins",network:"Connectivity",adaptive:"Adaptive",v1:"Wins-first",ap:"AP","v10.2":"V10.2",v2:"V2 · Official"};
  const label = k => names[k] || k.toUpperCase();
  const esc = x => String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const num = x => x.toLocaleString("en-US");
  const signed = (x,n=2) => x == null ? "—" : (x>0?"+":"")+x.toFixed(n).replace("-","−");
  const pct = x => (100*x).toFixed(1)+"%";
  const range = a => a.map(x=>signed(x)).join(" to ");
  const table = (headers, rows, title) => `<table class="facts" aria-label="${title}"><thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(t=>`<td>${t}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const {checks,report,fields} = auditData;
  const ref="v10.1";
  const games = gameRows.map(row=>Object.fromEntries(fields.map((key,i)=>[key,row[i]]))).reverse();
  const isAP = g => (g.homeAP||26)!==(g.awayAP||26);
  const split = g => ["v101","v7"].includes(g.type);
  const flag = {v7:"V7 only",v101:"V10.1 only",hit:"Both right",miss:"Both missed"};
  const year=$("year"),query=$("search"),group=$("group");
  for (let y=2026;y>=2015;y--) year.add(new Option(y,y));
  function selected(g) {
    const mode=group.value;
    if(year.value && g.year!==+year.value) return false;
    if(![g.home,g.away,g.homeConference,g.awayConference].some(t=>t.toLowerCase().includes(query.value.trim().toLowerCase()))) return false;
    if(mode==="all") return true;
    if(mode==="close") return g.close;
    if(!isAP(g)) return false;
    if(mode==="ap") return true;
    if(mode==="split") return split(g);
    if(mode==="rescued") return g.type==="miss" && g.actual*g.adaptive>0;
    if(mode==="lost") return g.type==="hit" && g.actual*g.adaptive<0;
    return g.type===mode;
  }

  function card(g) {
    const name=s=>esc(g[s]);
    const team=s=>`<span><img loading="lazy" src="https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/${g[s+"ID"]}.png&amp;w=48&amp;h=48" width="20" height="20" alt="">${name(s)}</span>`;
    return `<details id="g${g.id}"><summary><small>${g.year}<br>W${g.week}</small><span class="teams">${team("away")}${team("home")}</span>
      <span class="points">${g.awayPoints}<br>${g.homePoints}</span><span class="flag">${flag[g.type]}</span></summary></details>`;
  }

  function explain(g) {
    const h=esc(g.home),a=esc(g.away),venue=g.neutral?0:3;
    const advantage=x=>x===0?"Even":(x>0?h:a)+" by "+(Math.abs(x)<0.005?"&lt;0.01":Math.abs(x).toFixed(2));
    const data=(field,digits=1,min=1)=>["away","home"].map(s=>g[s+"Games"]<min?"—":g[s+field].toFixed(digits));
    const reset=g.homeSeason-g.awaySeason;
    const play=g.actualSuccess===null?"Play coverage unavailable.":`${h}’s success rate differential was ${signed(g.actualSuccess,1)} percentage points and its capped yards per play differential was ${signed(g.actualYards)}.`;
    const ap=s=>g[s+"AP"]?"#"+g[s+"AP"]:"NR";
    const f=table(["Model","Neutral order","At this venue"],["v7",ref,"adaptive","soft","network"].map(k=>[label(k),advantage(g[k]),advantage(g[k]+venue)]),"Pregame edges");
    const info=table(["Pregame evidence",a,h],[
      ["AP rank",ap("away"),ap("home")],["FBS games",g.awayGames,g.homeGames],
      ["Opponent average",...data("SOS")],["Big wins vs. weak teams",...data("Blowouts",0,0)],["Recent form",...data("Trend",1,4)]],"Prior games");
    return `<p>${g.neutral?"Neutral site":h+" at home"} · ${esc(g.awayConference)} / ${esc(g.homeConference)}</p>
      ${f}<h4>Where the V10.1 gap came from</h4>
      <p>From ${h}’s perspective, the opening ratings contributed ${signed(g.priorPart)}, the opponents ${signed(g.opponentPart)}, the scores ${signed(g.scorePart)} and play efficiency ${signed(g.playPart)}. Together they gave ${advantage(g[ref])} on a neutral field.</p>
      <p>Starting everyone at zero would have given ${advantage(reset)}. ${reset*g[ref]<0?"History reversed the pick.":""}</p>
      ${info}<p>Common opponents · ${g.common}. ${g.path?"Shortest link through previous games · "+g.path+" game"+(g.path>1?"s":"")+".":"The schedules had no prior link."}</p>
      <h4>After the game</h4><p>${g.actual>0?h:a} won by ${Math.abs(g.actual)}. ${play} These observations were unavailable at the cutoff.</p>
      <div class="notes"><a href="https://www.espn.com/college-football/game/_/gameId/${g.id}">Box score</a><a href="#g${g.id}">Link to this game</a></div>`;
  }

  let offset=0;
  const pageSize=8;
  function show(page=0,focus=false) {
    offset=page;
    const subset=games.filter(selected);
    const visible=subset.slice(offset,offset+pageSize);
    $("examples").innerHTML=visible.map(card).join("")||'<p class="empty">No games match. Try another season or team.</p>';
    for(const g of visible) {
      $("g"+g.id).addEventListener("toggle",function() {
        if(this.open&&this.children.length===1) this.insertAdjacentHTML("beforeend",explain(g));
      });
    }
    const hits=k=>num(subset.filter(g=>g[k]*g.actual>0).length);
    $("matchCount").textContent=subset.length?`${num(subset.length)} games · V7 right ${hits("v7")} · V10.1 right ${hits(ref)} · Adaptive right ${hits("adaptive")}`:"";
    $("page").textContent=subset.length?`${offset+1}–${offset+visible.length} of ${num(subset.length)}`:"";
    $("prev").disabled=!offset;
    $("next").disabled=offset+visible.length>=subset.length;
    if(focus) $("games").scrollIntoView();
  }
  for(const input of [year,query,group]) input.oninput=()=>show();
  $("prev").onclick=()=>show(offset-pageSize,true);
  $("next").onclick=()=>show(offset+pageSize,true);
  function jump(id) {
    query.value="";year.value="";
    const g=games.find(g=>g.id===id);
    if(!g) return;
    group.value=isAP(g)?(split(g)?"split":g.type):"all";
    show(Math.floor(games.filter(selected).indexOf(g)/pageSize)*pageSize);
    const el=$("g"+id);
    el.open=true;
    requestAnimationFrame(()=>el.scrollIntoView());
  }
  for(const a of document.querySelectorAll("[data-group]")) a.onclick=()=>{
    group.value=a.dataset.group;
    year.value=query.value="";
    show();
  };
  for(const g of games) g.actual=g.homePoints-g.awayPoints;
  show();
  window.addEventListener("hashchange",()=>jump(location.hash.slice(2)));
  if(/^#g[0-9]+$/.test(location.hash)) window.addEventListener("load",()=>jump(location.hash.slice(2)));
  const signalNames={schedule:"Schedule +5 pts",blowouts:"One extra blowout",trend:"Form +10 pts",prior:"History +5 pts"};
  $("signals").innerHTML=table(["Advantage","Games","Extra pts","95% interval"],
    Object.entries(checks.associations.fbs).map(([k,v])=>[signalNames[k],num(v.n),signed(v.slope),range(v.interval)]),"V10.1 forecast errors");
  $("conferences").innerHTML=table(["Conference","Games","Extra pts","95% interval"],
    Object.entries(checks.conference).sort((a,b)=>b[1].n-a[1].n).map(([k,v])=>[esc(k),v.n,signed(v.residual),range(v.interval)]),"Interconference results");
  const tested=["adaptive","soft","network"];
  function delta(k,s,m="rank") {
    const models=report[s].models;
    return signed(models[k][m]-models[ref][m],0);
  }
  $("changes").innerHTML=table(["vs. V10.1","AP picks","All FBS","Close forecasts"],
    tested.map(k=>[label(k),delta(k,"ap"),delta(k,"fbs"),delta(k,"close","venue")]),"Change in correct selections");
  const sample=$("sample"),metric=$("measure"),model=$("model");
  const defs={
    rank:"Higher-ranked team won. Future venue excluded. Ties count half.",
    venue:"Predicted winner after accounting for venue.",
    mae:"Average absolute difference between the forecast and final margin, in points. Lower is better.",
    brier:"Mean squared probability error. Lower is better.",
    logLoss:"Average penalty for assigning low probability to the winner. Lower is better.",
    ece:"Average absolute gap between forecast and observed win rates in five confidence bands, weighted by games. Lower is better.",
    seasonSD:"Standard deviation of yearly neutral ranking accuracy in percentage points. Lower means less variation."
  };
  const format=(m,x)=>m==="ece"?pct(x):x.toFixed(["brier","logLoss"].includes(m)?4:2);
  for(const k of Object.keys(report.ap.models)) if(k!=="ap"&&k!=="v1") model.add(new Option(label(k),k));
  model.value="adaptive";
  function compare(){
    const {n,models,counts}=report[sample.value],m=metric.value;
    const count=m==="rank"||m==="venue";
    $("definition").textContent=num(n)+" games · "+defs[m];
    const rows=Object.entries(models).filter(([,v])=>m in v).sort((a,b)=>(count?-1:1)*(a[1][m]-b[1][m]));
    $("scores").innerHTML=table(count?["Model","Correct","Accuracy","vs. V10.1"]:["Model",metric.selectedOptions[0].textContent,"vs. V10.1"],
      rows.map(([k,v])=>{
        const x=v[m],d=x-models[ref][m],diff=k===ref?"—":(m==="ece"?signed(d*100,2)+" pp":signed(d,count?1:m==="mae"||m==="seasonSD"?2:4).replace(/\.0$/,""));
        return count?[label(k),num(x),pct(x/n),diff]:[label(k),format(m,x),diff];
      }),"Matched benchmark");
    const selected=models[model.value];
    const order=[...new Set([model.value,ref,"v7","adaptive"])].slice(0,3);
    for (const tr of $("scores").querySelectorAll("tbody tr")) {
      tr.classList.toggle("chosen",tr.cells[0].textContent===label(model.value));
    }
    $("annual").innerHTML=table(["Season","Games",...order.map(label)],counts.flatMap((n,i)=>n?[[2015+i,n,...order.map(k=>models[k].yearly[i])]]:[]),"Neutral ranking by year")+
      '<p class="caption">Correct neutral picks each season. Season variation is '+selected.seasonSD.toFixed(2)+' percentage points for '+label(model.value)+'.</p>';
    const pairs=Object.entries(selected.paired).filter(([k])=>k!==model.value);
    $("pairs").innerHTML=table(["Against","Gained","Lost","95% interval"],
      pairs.map(([k,v])=>[label(k),num(v.gain),num(v.loss),range(v.rankPP)]),"Correct neutral picks gained and lost")+
      '<p class="caption">Picks '+label(model.value)+' gained and lost on the same games. The interval estimates the net difference in percentage points by resampling whole seasons 20,000 times.</p>';
    $("reliability").innerHTML=table(["Confidence","Games","Expected","Actual"],selected.bins.map(b=>[b.low+"–"+(b.low+10)+"%",num(b.n),pct(b.expected),pct(b.actual)]),"Forecast calibration");
  }
  sample.onchange=metric.onchange=model.onchange=compare;
  compare();
}
