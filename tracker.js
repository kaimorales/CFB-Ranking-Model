"use strict";
{
  const weeks=window.cfb2027.weeks;
  const graded=weeks.filter(w=>w.status==="graded");
  const total=key=>graded.reduce((sum,w)=>sum+w[key],0);
  const cell=x=>x==null?"—":x.toLocaleString("en-US");
  const date=x=>new Date(x).toLocaleString("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",hour:"numeric",minute:"2-digit"});
  function link(text,url){
    const a=document.createElement("a");
    a.textContent=text;
    const target = new URL(url,document.baseURI);
    if(target.protocol==="https:" || target.origin===location.origin) a.href=target.href;
    return a.outerHTML;
  }
  if(weeks.length) document.getElementById("status").textContent=
    `${weeks.length} of 9 weeks recorded before kickoff. ${graded.length} graded so far.`;
  if(graded.length) document.getElementById("total").innerHTML=
    `<p>In ${cell(total("n"))} games, CFB Rank got ${cell(total("strength"))} right and the AP got ${cell(total("ap"))} right.</p>`;
  const rows=Array.from({length:9},(_,i)=>{
    const week=i+6,w=weeks.find(x=>x.week===week);
    if(!w) return `<tr><td>Week ${week}</td><td colspan="3">No submission</td></tr>`;
    return `<tr><td>${link("Week "+week,w.publicLock)}</td><td>${cell(w.n)}</td><td>${cell(w.strength)}</td><td>${cell(w.ap)}</td></tr>
      <tr><td colspan="4">${link("Receipt",w.receipt)} · ${date(w.received)}<br>Kickoff · ${date(w.firstKickoff)} · ${w.result?link("Results",w.publicResult):"Awaiting results"}</td></tr>`;
  });
  document.getElementById("weeks-list").innerHTML=`<table class="facts" aria-label="Correct neutral selections on AP decisions">
    <thead><tr><th>Week</th><th>Games</th><th>CFB Rank</th><th>AP</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}
