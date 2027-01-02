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
    `<p>Across ${total("n")} AP decisions, V10.1 got ${total("v101")} right, adaptive got ${total("adaptive")} and AP got ${total("ap")}. Across ${total("fbsN")} FBS games, V10.1 got ${total("fbsCorrect")} and adaptive got ${total("adaptiveFbs")}.</p>`;
  const rows=Array.from({length:9},(_,i)=>{
    const week=i+6,w=weeks.find(x=>x.week===week);
    if(!w) return `<tr><td>Week ${week}</td><td colspan="5">No submission</td></tr>`;
    return `<tr><td>${link("Week "+week,w.lock)}</td><td>${cell(w.n)}</td><td>${cell(w.v101)}</td><td>${cell(w.adaptive)}</td><td>${cell(w.ap)}</td><td>${cell(w.v7)}</td></tr>
      <tr><td colspan="6">${link("Receipt",w.receipt)} · ${date(w.received)}<br>Kickoff · ${date(w.firstKickoff)} · ${w.result?link("Results",w.result):"Awaiting results"}</td></tr>`;
  });
  document.getElementById("weeks-list").innerHTML=`<table class="facts" aria-label="Correct neutral selections on AP decisions">
    <thead><tr><th>Lock</th><th>Games</th><th>V10.1</th><th>Adaptive</th><th>AP</th><th>V7</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}
