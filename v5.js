(() => {
  const el=id=>document.getElementById(id);
  const get=async file=>{
    const r=await fetch("data/v5/"+file+".json");
    if(!r.ok)throw Error(file);
    return r.json();
  };
  const safe=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const logo=t=>"https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/"+t.id+".png&w=112&h=112";
  const pct=p=>(p>.9995?">99.9":p<.0005?"<0.1":(100*p).toFixed(1))+"%";
  const sign=(n,k=2)=>(n>0?"+":"")+n.toFixed(k);
  const field=el("teams"),year=el("year"),week=el("week"),a=el("a"),b=el("b"),venue=el("venue"),effects=el("effects");
  const query=new URLSearchParams(location.search), cache=new Map();
  let data,teams=[],slate=[],full=false,token=0,ready=false;
  const choose=(node,val)=>{if(Array.from(node.options).some(o=>o.value===String(val)))node.value=val;};
  const odds=(i,j)=>window.v5Odds(data,i,j);
  const hit=(i,j)=>i!==j&&(odds(i,j)-.5)*(j-i)<0;
  const color=p=>{
    const dark=p>=.5?[40,91,73]:[164,85,57],f=Math.min(1,.17+Math.abs(p-.5)*1.7);
    return "rgb("+dark.map((v,i)=>Math.round([248,245,237][i]*(1-f)+v*f)).join(",")+")";
  };
  const label=(i,j)=>i===j?teams[i].team:teams[i].team+" vs. #"+(j+1)+" "+teams[j].team+" · "+pct(odds(i,j));
  for(let y=2026;y>=2015;y--){
    year.add(new Option(y,y));el("gy").add(new Option(y,y));
  }
  choose(year,query.get("year"));choose(venue,query.get("venue"));
  effects.checked=query.get("effects")!=="0";
  function jump(){
    location.hash="duel";el("duel").scrollIntoView();a.focus({preventScroll:true});
  }
  function standings(){
    const n=teams.length;
    field.innerHTML=teams.slice(0,full?n:25).map((t,i)=>`<tr><td>${t.rank}</td><th scope="row"><button data-team="${i}"><img alt="" width="24" height="24" src="${logo(t)}">${safe(t.team)}</button></th>
      <td>${t.expected.toFixed(2)}</td><td><canvas width="${n*3}" height="18" aria-hidden="true"></canvas></td></tr>`).join("");
    field.querySelectorAll("canvas").forEach((strip,i)=>{
      const ctx=strip.getContext("2d");
      for(let j=0;j<n;j++){
        ctx.fillStyle=i===j?"#f9f8f4":color(odds(i,j));ctx.fillRect(j*3,0,3,18);
      }
      const position=e=>Math.min(n-1,Math.max(0,Math.floor(e.offsetX*n/strip.clientWidth)));
      strip.onmousemove=e=>{strip.title=label(i,position(e));};
      strip.onclick=e=>{const j=position(e);if(i!==j)pair(i,j);};
    });
    el("more").textContent=full?"Back to Top 25":"Show all "+n+" teams";
    el("more").setAttribute("aria-expanded",String(full));
    el("field").querySelector("h2").textContent=full?"All teams":"Top 25";
  }
  el("more").onclick=()=>{full=!full;standings();};
  field.onclick=e=>{
    const btn=e.target.closest("[data-team]");if(!btn)return;
    const i=+btn.dataset.team;
    pair(i,i===+b.value?(i===0?1:0):+b.value);
    el("opponents").open=true;
  };
  function pair(i,j){
    a.value=i;b.value=j;venue.value=0;effects.checked=true;compare();jump();
  }
  function matrix(){
    if(!el("opponents").open||!ready)return;
    const i=+a.value;
    el("matrix").innerHTML=teams.map((t,j)=>`<button data-i="${j}" class="${hit(i,j)?"flip ":""}${j===+b.value?"selected":""}"
       style="background:${i===j?"transparent":color(odds(i,j))};color:${Math.abs(odds(i,j)-.5)>.31?"#fff":"#151818"}" ${i===j?"disabled":""}>${j===i?"–":j+1}</button>`).join("");
    el("matrix").querySelectorAll("button").forEach((btn,j)=>{
      btn.title=label(i,j);btn.setAttribute("aria-label",btn.title);
      btn.onfocus=btn.onmouseenter=()=>el("opponent-label").textContent=btn.title;
      btn.onclick=()=>pair(i,j);
    });
    el("opponent-label").textContent=label(i,+b.value);
  }
  el("opponents").ontoggle=matrix;
  function density(dist,left,right){
    const groups=Array(19).fill(0);
    let close=0;
    dist.difference.forEach((p,i)=>{
      const d=i-dist.offset;
      if(Math.abs(d)<=8)close+=p;
      groups[Math.min(18,Math.max(0,9-Math.sign(d)*Math.ceil(Math.abs(d)/5)))]+=p;
    });
    const peak=Math.max(...groups),bars=groups.map((p,i)=>{
      const h=p/peak*91,k=Math.abs(i-9);
      const desc=!k?"Tie":safe(i<9?left:right)+" by "+(k===9?"41+":((k-1)*5+1)+"–"+(k*5));
      return `<rect x="${i*30+2}" width="26" y="${99-h}" height="${h}" fill="${i<9?"#426553":i===9?"#9f9d90":"#b1735b"}"><title>${desc} · ${pct(p)}</title></rect>`;
    }).join("");
    el("density").innerHTML=`<svg role="img" aria-label="Winning margin in five-point groups. ${safe(left)} wins on the left, ties in the middle, ${safe(right)} wins on the right." viewBox="0 0 570 127"><g class="bins">${bars}</g><text x="2" y="120">41+</text><text x="285" y="120" text-anchor="middle">Tie</text><text x="568" y="120" text-anchor="end">41+</text></svg>`;
    el("close").textContent=`${pct(close)} chance of finishing within eight points, including a ${pct(dist.tie)} chance of a tie after regulation. Green favors ${left}, rust favors ${right}. Each bar spans five points, with wider tails.`;
  }
  function compare(){
    if(!ready)return;
    const i=+a.value,j=+b.value,l=teams[i],r=teams[j],h=+venue.value;
    for(const [key,t] of [["a",l],["b",r]]){
      el(key+"Logo").src=logo(t);
      el(key+"Rank").textContent="#"+t.rank+" · "+t.expected.toFixed(2)+" wins";
    }
    venue.options[1].textContent=l.team+" home";venue.options[2].textContent=r.team+" home";
    const g=window.v5Game(l,r,data.interaction,h,effects.checked);
    const d=window.v5Distribution(g.margin,g.total,g.drives,g.volatility);
    const avg=pmf=>pmf.reduce((sum,x,n)=>sum+x*n,0);
    const margin=avg(d.left)-avg(d.right);
    el("prediction").textContent=Math.abs(margin)<.05?"Even matchup":(margin>0?l:r).team+" by "+Math.abs(margin).toFixed(1);
    el("prob").style.width=(100*d.win)+"%";
    el("chance").innerHTML=`<span>${safe(l.team)} ${pct(d.win)}</span><span>${safe(r.team)} ${pct(1-d.win)}</span>`;
    el("counter").textContent=`Projected score ${avg(d.left).toFixed(1)}–${avg(d.right).toFixed(1)} over ${g.drives.toFixed(1)} drives per team. `+(hit(i,j)?`On a neutral field, the full model favors lower-ranked ${(i>j?l:r).team}.`:"Regulation ties split evenly.");
    density(d,l.team,r.team);
    const terms=["Run preference vs. defense","Protection vs. pressure","Explosive plays","Opponent pace"];
    const entries=[["Underlying rating gap",g.gap],...terms.map((name,k)=>[name,effects.checked?g.moves[k]:0]),["Home field",h],["Projected margin",margin]];
    el("difference").innerHTML=entries.map(([k,v])=>`<p>${k}<span>${sign(v)}</span></p>`).join("");
    const played=slate.find(x=>x.year===+year.value&&x.week===+week.value+1&&[x.home,x.away].includes(l.team)&&[x.home,x.away].includes(r.team));
    const actual=el("actual");actual.hidden=!played;
    if(played){
      const real=played.neutralSite?0:played.home===l.team?3:-3;
      const pick=played.homeRank<played.awayRank?played.home:played.away;
      const ap=played.ap===null?"No AP preference":((played.homeAP||26)<(played.awayAP||26)?played.home:played.away)+" higher in AP";
      actual.innerHTML=`${safe(pick)} higher in V5 · ${safe(ap)}<br><a href="https://www.espn.com/college-football/game/_/gameId/${played.id}" target="_blank" rel="noopener">Final · ${safe(played.away)} ${played.awayPoints}, ${safe(played.home)} ${played.homePoints}</a> · ${played.neutralSite?"Neutral site":safe(played.home)+" home"}${real===h?"":" (venue changed above)"}`;
    }
    matrix();
    const state=new URLSearchParams({year:year.value,week:week.value,a:l.team,b:r.team,venue:venue.value,effects:effects.checked?"1":"0"});
    history.replaceState(null,"","?"+state+location.hash);
  }
  async function load(y,through,one,two){
    const id=++token;
    ready=false;
    year.value=y;
    const last=[2019,2020,2024,2025].includes(+y)?16:15;
    week.replaceChildren(new Option("Final",last));
    for(let w=13;w>=5;w--)week.add(new Option("Before W"+(w+1),w));
    choose(week,through);
    const key=y+"-"+week.value;
    const controls=[a,b,venue,effects,el("more")];
    controls.forEach(c=>c.disabled=true);
    el("coverage").textContent="Loading the field…";
    try{
      const result=cache.get(key)||await get(key);
      if(id!==token)return false;
      cache.set(key,result);data=result;teams=data.teams;
      const sorted=teams.map((t,i)=>[t.team,i]).sort(([x],[y])=>x.localeCompare(y));
      for(const select of [a,b])select.replaceChildren(...sorted.map(([name,i])=>new Option(name,i)));
      const index=name=>teams.findIndex(t=>t.team===name);
      a.value=Math.max(0,index(one));
      b.value=index(two)<0||index(two)===+a.value?(+a.value?0:1):index(two);
      el("period").textContent=y+" · "+week.selectedOptions[0].text;
      el("coverage").textContent=teams.length+" teams · "+data.odds.length.toLocaleString("en-US")+" neutral matchups";
      ready=true;controls.forEach(c=>c.disabled=false);
      standings();compare();window.v5Bracket(teams,odds);
      if(location.hash==="#bracket")openBracket();
      return true;
    }catch(e){
      if(id===token){
        el("coverage").textContent="Couldn’t load this field. Try a different week or reload.";
        console.error(e);
      }
      return false;
    }
  }
  function openBracket(){
    const details=el("bracket").querySelector("details");
    if(details)details.open=true;
  }
  document.querySelector('a[href="#bracket"]').onclick=openBracket;
  year.onchange=week.onchange=e=>load(year.value,e.target===year&&week.selectedIndex===0?null:week.value,
    teams[+a.value]?.team,teams[+b.value]?.team);
  a.onchange=b.onchange=e=>{
    if(a.value===b.value)(e.target===a?b:a).value=+a.value?0:1;
    compare();
  };
  venue.onchange=effects.onchange=compare;
  const initial=load(year.value,query.get("week"),query.get("a")||"Texas",query.get("b")||"Miami");
  const chart=get("report").then(report=>{
    el("season-chart").innerHTML=Object.entries(report.years).map(([y,r])=>{
      const d=r.v5-r.ap;
      return `<div class="${d<0?"negative":"positive"}">${y}<i><b style="left:${50+5*Math.min(d,0)}%;width:${5*Math.abs(d)}%"></b></i><span>${sign(d,0)}</span></div>`;
    }).join("");
  }).catch(()=>el("season-chart").textContent="Season results unavailable.");
  function games(rows){
    slate=rows.reverse();compare();
    const gy=el("gy"),gf=el("gf"),find=el("find");
    let from=0,visible=[];
    const filter=g=>{
      if(gf.value==="all")return true;
      if(gf.value==="reversal")return g.rankPick!==g.headPick;
      if(g.ap===null||g.rankPick===g.ap)return false;
      switch(gf.value){
        case "ranked":return g.homeAP&&g.awayAP;
        case "hit":return g.rankPick===1;
        case "miss":return g.rankPick===0;
        default:return true;
      }
    };
    const render=()=>{
      const q=find.value.trim().toLowerCase();
      const list=rows.filter(g=>(!gy.value||g.year===+gy.value)&&filter(g)&&[g.home,g.away].some(t=>t.toLowerCase().includes(q)));
      visible=list.slice(from,from+6);
      el("log").innerHTML=visible.map((g,i)=>`<button data-game="${i}"><span>${g.year} W${g.week}</span><span>#${g.awayRank} ${safe(g.away)} ${g.neutralSite?"vs.":"at"} #${g.homeRank} ${safe(g.home)}</span><span>${g.awayPoints}–${g.homePoints}</span></button>`).join("");
      el("count").textContent=visible.length?`${from+1}–${from+visible.length} of ${list.length}`:"No games match";
      el("prev").disabled=!from;el("next").disabled=from+6>=list.length;
    };
    el("log").onclick=async e=>{
      const btn=e.target.closest("[data-game]");
      if(!btn)return;
      const g=visible[+btn.dataset.game];
      venue.value=g.neutralSite?"0":"-3";effects.checked=true;
      if(await load(String(g.year),g.week-1,g.away,g.home))jump();
    };
    gy.onchange=gf.onchange=find.oninput=()=>{from=0;render();};
    el("prev").onclick=()=>{from-=6;render();};el("next").onclick=()=>{from+=6;render();};render();
  }
  const replay=get("played").then(games).catch(()=>el("log").textContent="Replay unavailable. See the game CSV below.");
  Promise.all([initial,chart,replay]).then(()=>requestAnimationFrame(()=>el(location.hash.slice(1))?.scrollIntoView()));
})();
