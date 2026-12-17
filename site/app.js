const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
// Pages serves the CSV as a file. Keep the embedded copy for offline use.
if (window.location?.hostname.endsWith('.github.io')) {
  const link=$('a[download="LQE_benchmark.csv"]');
  link.href='./LQE_benchmark.csv';
}
const {methods,samples,notes}=JSON.parse($('#payload').textContent);
const roundLabel=r=>r==='Baseline'?'Baseline':r;
const num=(x,d=3)=>x==null?'—':x.toFixed(d);
const signed=x=>x==null?'—':Math.abs(x)<.0005?'0.000':(x>0?'+':'−')+Math.abs(x).toFixed(3);
const pct=(x,d=3)=>x==null?'—':num(x,d)+'%';
const safe=v=>v&&v[2]>0&&v[3]>=0&&v[4]<1;
const color=n=>n==null||n===0?'':n>0?'pos':'neg';
function filtered(data,sample,round,term,goal,sort){
 const q=term.trim().toLowerCase();
 const list=data.filter(m=>(round==='All'||m.round===round)&&
   ([m.name,m.round,...m.why].join(' ').toLowerCase().includes(q))&&
   (!goal||safe(m.s[sample])));
 if(sort!==-1)list.sort((a,b)=>{
   const va=a.s[sample],vb=b.s[sample];
   if(!va||!vb)return Number(!va)-Number(!vb);
   return sort===4?va[sort]-vb[sort]:vb[sort]-va[sort];
 });
 return list;
}
function tableRow(m,sample){
 const v=m.s[sample]||[null,null,null,null,null,null],open=m.id===expanded;
 const cls=m.name==='DIFF'?' base':'';
 const cells=[['R@15',pct(v[0]),''],['P@15',pct(v[1]),''],['Δ R',signed(v[2]),color(v[2])],['Δ P',signed(v[3]),color(v[3])],['Worse',pct(v[4],2),v[4]>=1?'neg':'']];
 return '<tr class="boardrow'+cls+'" data-id="'+m.id+'" aria-expanded="'+open+'"><td class="method"><span class="round">'+roundLabel(m.round)+'</span><strong>'+m.name+'</strong></td><td class="why"><span>'+m.why[0]+'</span><span>'+m.why[1]+'</span></td>'+
 cells.map(([head,value,shade])=>'<td class="num '+shade+'" data-label="'+head+'">'+value+'</td>').join('')+
 '<td class="more"><button aria-label="Details for '+m.name+'" aria-expanded="'+open+'">'+(open?'−':'+')+'</button></td></tr>'+(open?detail(m,sample):'');
}
function detail(m,sample){
 const v=m.s[sample],main=m.s[0],r=m.round==='Baseline'?'01':'0'+m.round.slice(-1);
 const source='@@ROOT@@/tree/main/experiments/round-'+r;
 const end=v?('Worse vs MiniLM '+pct(v[5],2)+' · Worse vs DIFF '+pct(v[4],2)):'This follow-up ran on the three main test sets only.';
 const parts=m.s.slice(1).map((x,i)=>samples[i+1]+' '+(x?signed(x[2]):'untested'));
 return '<tr class="detail"><td colspan="8"><div class="insight"><p><b>'+samples[sample]+' · '+m.name+'</b>'+end+
 '</p><p><b>Main test · 2,029 queries vs DIFF</b>'+m.counts[0]+' wins · '+m.counts[1]+' ties · '+m.counts[2]+' losses · '+m.counts[3]+' changed sets</p>'+
 '<p><b>Main test · 95% intervals in points</b>Δ recall '+signed(m.ci[0])+' to '+signed(m.ci[1])+'<br>Δ precision '+signed(m.ci[2])+' to '+signed(m.ci[3])+'</p>'+
 '<p><b>Recall change by sample in points</b>'+parts.join(' · ')+'</p><p><b>Main test · Relative recall change</b>'+signed(100*main[2]/methods[2].s[0][0])+'%</p><p><a href="'+source+'">Inspect the method code ↗</a></p></div></td></tr>';
}
let round='All',expanded=null,page=0,showAll=false;
const size=13;
function render(){
 const sample=Number($('#sample').value);
 const found=filtered(methods,sample,round,$('#search').value,$('#safe').checked,Number($('#sort').value));
 const begin=showAll?0:page*size, slice=found.slice(begin,showAll?undefined:begin+size);
 $('#board').innerHTML=slice.map(m=>tableRow(m,sample)).join('')||'<tr><td colspan="8"><div class="empty">No matching methods. Clear filters to see the full comparison.</div></td></tr>';
 $('#count').textContent=found.length+' of 39 configurations · '+samples[sample];
 $('#roundnote').innerHTML=notes[round]+' <b>DIFF on this sample</b> '+pct(methods[2].s[sample][0])+' recall · '+pct(methods[2].s[sample][1])+' precision.';
 $('#pageinfo').textContent=found.length?(begin+1)+'–'+(begin+slice.length)+' of '+found.length:'0 results';
 $('#prev').disabled=page===0||showAll;$('#nextpage').disabled=begin+size>=found.length||showAll;
 $('#showall').textContent=showAll?'Paginate':'Show all';$('#showall').disabled=found.length<=size&&!showAll;
 $$('#tabs button').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.round===round)));
}
function refresh(){page=0;expanded=null;render()}
function flip(){expanded=null;render();$('.toolbar').scrollIntoView({block:'start'})}
$('#sample').onchange=refresh;$('#search').oninput=refresh;$('#sort').onchange=refresh;$('#safe').onchange=refresh;
$$('#tabs button').forEach(btn=>btn.onclick=()=>{round=btn.dataset.round;refresh()});
$('#prev').onclick=()=>{page--;flip()};$('#nextpage').onclick=()=>{page++;flip()};
$('#showall').onclick=()=>{showAll=!showAll;page=0;flip()};
$('#reset').onclick=()=>{round='All';showAll=false;$('#sample').value='0';$('#search').value='';$('#safe').checked=false;$('#sort').value='-1';page=0;flip()};
$('#board').onclick=e=>{
 const row=e.target.closest('tr.boardrow');if(!row)return;
 const id=Number(row.dataset.id);expanded=id===expanded?null:id;render();
 $('#board tr[data-id="'+id+'"] button').focus({preventScroll:true});
};
let before;
window.addEventListener('beforeprint',()=>{before=[page,showAll];showAll=true;page=0;render()});
window.addEventListener('afterprint',()=>{if(before){[page,showAll]=before;render()}});
render(); document.body.classList.add('ready');
