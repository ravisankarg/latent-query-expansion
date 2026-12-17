// Offline smoke checks for static markup and site logic. No dependencies.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync('docs/index.html','utf8');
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
