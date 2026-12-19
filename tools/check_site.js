// Offline smoke checks for static markup and site logic. No dependencies.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync('docs/vector-only.html','utf8');
const data=page.match(/<script id="payload" type="application\/json">([\s\S]+?)<\/script>/)[1];
const js=page.match(/<script>([\s\S]+?)<\/script>/)[1];
const el=()=>({innerHTML:'',value:'',textContent:'',checked:false,scrollIntoView(){},setAttribute(k,v){this[k]=v},focus(){}});
const nodes={};const tabs=Array.from(page.matchAll(/data-round="([^"]+)"/g),m=>Object.assign(el(),{dataset:{round:m[1]}}));
const querySelector=s=>nodes[s]||(nodes[s]=el());
querySelector('#payload').textContent=data;querySelector('#sample').value='0';querySelector('#sort').value='-1';
const ctx=vm.createContext({document:{querySelector,querySelectorAll:()=>tabs,body:{classList:{add(){}}}},window:{addEventListener(){}}});
vm.runInContext(js,ctx);
const board=querySelector('#board');
const count=()=>Array.from(board.innerHTML.matchAll(/data-id="(\d+)"/g),m=>Number(m[1]));
const raw=JSON.parse(data);
assert.equal(raw.methods.length,39);assert.equal(count().length,13);
assert.equal(page.match(/<tr class="boardrow">/g).length,39);
assert.deepEqual(Buffer.from(page.match(/base64,([^"]+)" download/)[1],'base64'),fs.readFileSync('docs/LQE_benchmark.csv'));
querySelector('#nextpage').onclick();assert.equal(count()[0],13);
querySelector('#prev').onclick();assert.equal(count()[0],0);
querySelector('#showall').onclick();
assert.equal(count().length,39);
for (let t=0;t<6;t++){tabs[t].onclick();assert.equal(count().length,[39,3,5,13,10,8][t])}
tabs[0].onclick();
for(let i=0;i<5;i++){
 const sample=querySelector('#sample');sample.value=String(i);sample.onchange();
 for(let key of [0,1,4]){
  const sort=querySelector('#sort');sort.value=String(key);sort.onchange();
  let values=count().map(idx=>raw.methods[idx].s[i]?.[key]).filter(v=>v!=null);
  assert.equal(values.length,i===4?38:39);
  assert.deepEqual(values,[...values].sort((a,b)=>key===4?a-b:b-a));
 }
 for(let id of count()){
    const click=()=>board.onclick({target:{closest:()=>({dataset:{id:String(id)}})}});
    click();assert.ok(board.innerHTML.includes('class="detail"'));assert.ok(!board.innerHTML.includes('undefined')&&!board.innerHTML.includes('NaN'));click()
 }
 const safe=querySelector('#safe');safe.checked=true;safe.onchange();
 if(!i) assert.equal(count().length,7);
 if(i===4) assert.equal(count().length,1);
 safe.checked=false;safe.onchange();
}
let s=querySelector('#search');s.value='fisher';s.oninput();assert.equal(count().length,1);
s.value='not an existing method';s.oninput();assert.equal(count().length,0);
querySelector('#reset').onclick();assert.equal(count().length,13);
console.log('Passed static checks, 195 detail views, sample and round filters, sorting, search, pagination and CSV equivalence.');

// Round 5 examples, selection, intervals, tested-subset behavior and offline data.
{
  const html=fs.readFileSync('docs/index.html','utf8');
  const body=html.match(/<script id="study" type="application\/json">([\s\S]+?)<\/script>/)[1];
  const program=html.match(/<script>([\s\S]+?)<\/script>/)[1];
  const study=JSON.parse(body), ui={};
  const node=id=>ui[id]||(ui[id]=el());
  node('study').textContent=body;
  node('sample').value='main';
  node('sort').value='method';
  node('example').value='0';
  node('stem-split').value='mlqa-arabic';
  vm.runInNewContext(program, {document:{getElementById:node},location:{protocol:'file:'}});
  const list=node('board');
  list.querySelector=()=>el();
  const names=()=>Array.from(list.innerHTML.matchAll(/data-name="([^"]+)"/g), m=>m[1]);
  const set=(id,v)=>{node(id).value=v;node(id).onchange()};
  const click=name=>list.onclick({target:{closest:()=>({querySelector:()=>({dataset:{name}})})}});
  assert.equal(names().length,17);
  assert.equal(Object.keys(study.samples).length,10);
  let total=0;
  for(const [k,group] of Object.entries(study.results)){
    set('sample',k);
    assert.equal(names().length, k==='transfer'?11:17);
    total+=names().length;
    for(const method of names()){
      click(method);
      assert.ok(list.innerHTML.includes('class="detail"'));
      assert.ok(!/undefined|NaN|@@/.test(list.innerHTML));
      click(method);
      assert.ok(!list.innerHTML.includes('class="detail"'));
    }
    for(const field of ['dR_pp','dP_pp','loss_pct']){
      set('sort',field);
      const v=names().map(name=>group[name][field]);
      assert.deepEqual(v,[...v].sort((a,b)=>field==='loss_pct'?a-b:b-a));
    }
    node('pass').checked=true;
    node('pass').onchange();
    assert.deepEqual(names().sort(),Object.keys(group).filter(n=>group[n].goal).sort());
    if(k==='main') assert.deepEqual(names(),['Focused']);
    node('pass').checked=false;
    node('pass').onchange();
  }
  assert.equal(total,164);
  for(const i of [0,1,2]){
    set('example',String(i));
    assert.equal(node('trace').innerHTML.includes('class="new"'),i===0);
    assert.ok(node('trace').innerHTML.includes(study.demo.runs[i].total.toFixed(3)));
  }
  assert.equal(Object.keys(study.pairs).length,8);
  assert.equal(new Set(Object.values(study.pairs).map(s=>s.language)).size,7);
  assert.equal(node('stemming').hidden,false);
  for(const [key,{on,off,effect,example}] of Object.entries(study.pairs)){
    set('stem-split', key);
    const rendered = node('stem-result').innerHTML;
    for(const number of [on.R15_pct,on.P15_pct,off.R15_pct,off.P15_pct]){
      assert.ok(rendered.includes(number.toFixed(3)+'%'));
    }
    for(const k of ['dR_pp','dP_pp','recall_low','recall_high','precision_low','precision_high']){
      const x=effect[k];
      assert.ok(rendered.includes((x<0?'−':'+') + Math.abs(x).toFixed(3)));
    }
    for(const word of example) assert.ok(node('stem-example').innerHTML.includes(word));
    assert.equal(effect.wins + effect.ties + effect.losses, effect.queries);
    assert.equal(rendered.match(/class="decline"/g)?.length || 0,
                 Number(effect.dR_pp<0)+Number(effect.dP_pp<0));
  }
  const direct=Array.from(html.matchAll(/data-csv href="data:text\/csv;charset=utf-8;base64,([^"]+)" download="([^"]+)"/g));
  assert.equal(direct.length,3);
  for(const [,encoded,name] of direct){
    assert.deepEqual(Buffer.from(encoded,'base64'),fs.readFileSync('docs/'+name));
  }
  assert.equal((html.match(/data-language="/g)||[]).length,8);
  assert.ok(!html.includes('@@'));
  console.log('Verified the 164 Round 5 comparisons, all three examples, eight paired stemmer views and three CSV files.');
}
