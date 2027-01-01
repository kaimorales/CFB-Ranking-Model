// Browser counterpart of v5.model.interactions and snapshot.
(() => {
  const clip=(x,a,b)=>Math.min(b,Math.max(a,x));
  function terms(a,b) {
    return [a.bias*(b.pd-b.rd), a.block*b.rush/5, a.big*b.stop/4, a.anchor*b.pace/12];
  }
  window.v5Game=(a,b,weights,venue=0,effects=true)=>{
    const ab=terms(a,b), ba=terms(b,a);
    const moves=weights.map((w,i)=>w*(ab[i]-ba[i]));
    const gap=a.rating-b.rating;
    const margin=gap+venue+(effects?moves.reduce((s,v)=>s+v,0):0);
    const total=clip(54+a.attack+b.attack,32,82);
    const drives=clip(12+a.pace+b.pace,8,16);
    const volatility=clip(1+.012*(a.big-a.stop+b.big-b.stop),.87,1.12);
    return {margin,total,drives,volatility,moves,gap};
  };
  window.v5Odds=(data,i,j)=>{
    if(i===j)return .5;
    const n=data.teams.length,a=Math.min(i,j),b=Math.max(i,j);
    const p=data.odds[a*(2*n-a-1)/2+b-a-1]/1e6;
    return i<j?p:1-p;
  };
})();
