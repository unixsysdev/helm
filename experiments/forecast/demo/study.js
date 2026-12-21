'use strict';
(()=>{
 const $=s=>document.getElementById(s),data=LAB.cases,fmt=(n,i=1)=>(100*n).toFixed(i)+'%',num=x=>String(x).padStart(3,'0');
 const names={copy:'Variable copy',sum:'Arithmetic',choice:'Conditional',position:'Circular position',extrema:'Min / max',symbols:'Symbol lookup',record:'Direct lookup'};
 const cases=data.filter(r=>r.wrong[0]!==r.wrong[1]);
 let cursor=cases.findIndex(r=>r.id===51),asked=0,score=0,shown=false;
 const buttons=[$('A'),$('B')];
 function example(){
  const r=cases[cursor];shown=false;Tracer.set(r);Tracer.focus(-1);
  $('case').textContent='QWEN4 · CASE '+num(r.id);$('task').textContent=names[r.task]+' / '+(r.h+1)*2+' assignments';
  $('feedback').replaceChildren();$('reveal').hidden=false;
  buttons.forEach((b,j)=>{b.lastElementChild.textContent='print('+r.asks[j]+')';b.disabled=false;b.classList.remove('selected')})
 }
 function reveal(guess){
  if(shown)return;
  shown=true;const r=cases[cursor],bad=r.wrong.indexOf(1),pick=Number(r.score[1]>r.score[0]);
  const letter=j=>'AB'[j];
  let title='Result';
  if(guess>=0){asked++;score+=Number(guess===bad);title=guess===bad?'You found it.':'The other print failed.';$('tally').textContent=score+' / '+asked+' called'}
  buttons.forEach((b,j)=>{b.disabled=true;b.classList.toggle('selected',j===bad)});
  Tracer.focus(-1);
  $('feedback').innerHTML='<b class="'+(guess===bad?'':'mis')+'">'+title+'</b> '+letter(bad)+' returned '+r.pred[bad]+'. Python gives '+r.y[bad]+'.<p>Forecast risk · A '+fmt(r.score[0])+' &nbsp; / &nbsp; B '+fmt(r.score[1])+'. The forecast '+(pick===bad?'called the miss.':'picked the wrong side.')+'</p>';
  $('reveal').hidden=true
 }
 buttons.forEach((b,i)=>{b.onclick=()=>reveal(i);b.onmouseenter=b.onfocus=()=>Tracer.focus(i);b.onblur=b.onmouseleave=()=>Tracer.focus(-1)});
 $('next').onclick=()=>{cursor=(cursor+1)%cases.length;example()};
 $('reveal').onclick=()=>reveal(-1);example();
 function bars(target,items){
  $(target).innerHTML=items.map(([label,n,klass])=>'<div><span>'+label+'</span><div class="track"><div class="'+(klass||'')+'" style="width:'+100*n+'%"></div></div><b>'+fmt(n)+'</b></div>').join('')
 }
 const rank=key=>+LAB.contrast.find(r=>r.model==='q4'&&r.arm===key).rank;
 bars('forecastBars',[['Length',rank('L')],['Last writer',rank('R')],['Text patterns',rank('T')],['Depth alone',357/429,'hot'],['Path forecast',rank('P'),'cold'],['Confidence',rank('C'),'ok']]);
 const group=r=>r.wrong[0]===r.wrong[1]?(r.wrong[0]?'both':'clear'):(r.wrong[Number(r.score[1]>r.score[0])]?'success':'fail');
 function detail(r){
  $('example').textContent=r.code+'\n\n# Two separate questions\n'+r.asks.map(x=>'print('+x+')').join('\n');
  $('sampleId').textContent='CASE '+num(r.id)+' · '+names[r.task].toUpperCase();
  $('caseDetail').innerHTML='<table><thead><tr><th>Print</th><th>Steps</th><th>Risk</th><th>Python</th><th>Qwen4</th></tr></thead><tbody>'+r.asks.map((x,j)=>'<tr><td>'+x+'</td><td>'+r.depth[j]+'</td><td>'+fmt(r.score[j])+'</td><td>'+r.y[j]+'</td><td class="'+(r.wrong[j]?'tag':'pass')+'">'+r.pred[j]+'</td></tr>').join('')+'</tbody></table><p class="fine">'+({both:'Both answers were wrong.',clear:'Both answers were right.',success:'The forecast identified the miss.',fail:'The forecast picked the wrong question.'})[group(r)]+' Risk was recorded before running the model. Steps count active updates after the starting value.</p>';
  for(const tile of $('cells').children)tile.setAttribute('aria-pressed',+tile.dataset.id===r.id)
 }
 function atlas(){
  const f=$('family').value,paths=$('paths').value;
  const rows=data.filter(r=>(f==='all'||r.task===f)&&(paths==='all'||((r.depth[0]===r.depth[1])===(paths==='same')))).sort((a,b)=>(a.score[0]+a.score[1])-(b.score[0]+b.score[1]));
  const n=rows.filter(r=>group(r)==='success').length,m=rows.filter(r=>group(r)==='fail').length;
  $('fig').textContent=rows.length+' programs · '+n+' / '+(m+n)+' split decisions called';
  $('cells').innerHTML=rows.map(r=>'<button data-id="'+r.id+'" title="Case '+r.id+' · '+names[r.task]+'" aria-label="Inspect case '+r.id+'" class="'+group(r)+'"></button>').join('');
  detail(rows.find(r=>r.id===51)||rows[0]);
 }
 $('cells').onclick=e=>{if(e.target.dataset.id!=null)detail(data.find(r=>r.id===+e.target.dataset.id))};
 $('family').onchange=$('paths').onchange=atlas;atlas();
 if(LAB.challenge){
  const fresh=LAB.challenge.filter(r=>r.study==='stress');
  const same=fresh.find(r=>r.group==='equal');
  $('second').textContent='On the new equal-depth comparison, the path forecast scored '+fmt(same.rank)+' across '+same.discordant+' split decisions. The 95% interval was '+fmt(same.low)+' to '+fmt(same.high)+'.';
  $('ladder').innerHTML='<table><thead><tr><th>Steps</th><th>Splits</th><th>Forecast</th><th>Depth</th></tr></thead><tbody>'+fresh.filter(r=>r.group.includes('-')).map(r=>'<tr><td>'+r.group.replace('-',' vs ')+'</td><td>'+r.discordant+'</td><td class="pass">'+fmt(r.rank)+'</td><td>'+fmt(r.depth)+'</td></tr>').join('')+'</tbody></table>'
 }
 function toggle(id,att,k){for(const b of $(id).children)b.setAttribute('aria-pressed',b.dataset[att]===k)}
 function changes(){
  if(!LAB.rewrite_summary)return;
  const m=$('rewriteModel').value;
  const v=LAB.rewrite_summary.filter(r=>r.tag===m&&r.group==='primary');
  const slim=v.find(r=>r.mode==='slice'),order=v.find(r=>r.mode==='order');
  bars('rewriteBars',[['Original',slim.before],['Reordered',order.after,'cold'],['Trimmed',slim.after,'ok']]);
  $('budget').textContent=m==='q4'?'Trimming only the half at highest forecast risk reached 69.6%. Uniform selection gives an expected 65.2%. Two thirds of the net gain from trimming everything came from copying.':'Only copying qualified in the smaller model’s screen. The examples below use Qwen4.';
  $('harms').textContent='Of '+slim.n+' questions, trimming fixed '+slim.corrected+' and broke '+slim.harmed+'. Reordering fixed '+order.corrected+' and broke '+order.harmed+'.';
 }
 $('rewriteModel').onchange=changes;changes();
 let action='slice',effect='gain',index=0;
 function edit(){
  const m=action==='slice'?0:1;
  const list=[];
  for(const r of data)if(r.treated)for(let j=0;j<2;j++){
   if((r.wrong[j]===1)===(effect==='gain') && (r.treated[j][m]===r.y[j])===(effect==='gain'))list.push([r,j])
  }
  $('nextEdit').disabled=!list.length;
  if(!list.length){$('truth').textContent='No matching examples.';return}
  const [r,j]=list[index%list.length],s=Tracer.parse(r),active=s.result[j],lines=r.code.split('\n'),other=s.list.filter(u=>!active.includes(u.idx));
  const shared=new Set();for(const u of other){let i=u.p;while(i>=0){if(active.includes(i))shared.add(i);i=s.list[i].p}}
  const keep=action==='slice'?active:[...active.filter(i=>shared.has(i)),...other.map(u=>u.idx),...active.filter(i=>!shared.has(i))];
  const query='\nprint('+r.asks[j]+')';
  $('codeBefore').textContent=r.code+query;$('codeAfter').textContent=keep.map(k=>lines[k]).join('\n')+query;
  $('initial').textContent='Original · Qwen4 returned '+r.pred[j];$('final').textContent=(m?'Reordered':'Trimmed')+' · Qwen4 returned '+r.treated[j][m];
  $('truth').textContent='Qwen4 · Case '+num(r.id)+' · Python returns '+r.y[j]+' in both versions. Example '+(index%list.length+1)+' of '+list.length+'.';
 }
 $('change').onclick=e=>{if(e.target.dataset.mode){action=e.target.dataset.mode;toggle('change','mode',action);index=0;edit()}};
 $('effect').onclick=e=>{if(e.target.dataset.effect){effect=e.target.dataset.effect;toggle('effect','effect',effect);index=0;edit()}};
 $('nextEdit').onclick=()=>{index++;edit()};edit();
 let map='<span></span>'+Array.from({length:16},(_,i)=>'<span>'+i+'</span>').join('');
 for(const [i,h] of LAB.heads.entries()){
  if(+h.head===0)map+='<span>'+h.layer+'</span>';
  const strength=Math.min(1,Math.sqrt(Math.abs(h.attribution))*1.15);
  const col=(h.attribution>0?'117,221,255':'255,179,107');
  map+='<button data-id="'+i+'" title="Layer '+h.layer+' · head '+h.head+'" aria-label="Layer '+h.layer+', head '+h.head+'" class="'+h.role+'" style="background:rgba('+col+','+(.11+strength*.8)+')"></button>'
 }
 $('heat').innerHTML=map;
 function head(i){
  const h=LAB.heads[i];$('headCaption').textContent='Layer '+h.layer+' · Head '+h.head+' / '+h.role+' / effect '+Number(h.attribution).toFixed(4);
  for(const b of $('heat').querySelectorAll('button'))b.setAttribute('aria-pressed',+b.dataset.id===i)
 }
 $('heat').onclick=e=>{if(e.target.dataset.id!=null)head(+e.target.dataset.id)};head(17*16+1);
 function patch(key){
  if(!LAB[key])return;
  toggle('patchSet','group',key);const cond=k=>LAB[key].find(r=>(r.arm||r.condition)===k);
  bars('patchBars',[['Original',cond('baseline').acc],['Half swap',cond('half').acc],['Full swap',cond('swap').acc,'hot'],['Control swap',cond('control').acc,'cold']]);
  const r=cond('swap-control');
  $('headEffect').textContent='Correct answers on '+(key==='patch'?288:312)+' questions. Compared with controls, the selected swap moved the score toward the other digit by '+Number(r.move).toFixed(3)+' logits. Paired 95% interval '+Number(r.lo).toFixed(3)+' to '+Number(r.hi).toFixed(3)+'.'
 }
 $('patchSet').onclick=e=>{if(e.target.dataset.group)patch(e.target.dataset.group)};patch('patch');
 $('gate').innerHTML='<table><thead><tr><th>Task</th><th>Qwen3</th><th>Qwen3.5</th><th>Qwen4</th></tr></thead><tbody>'+Object.entries(names).map(([key,title])=>'<tr><td>'+title+'</td>'+['q3','q35','q4'].map(m=>{const r=LAB.screen.find(v=>v.model===m&&v.task===key);return '<td class="'+(+r.passed?'pass':'')+'">'+fmt(r.acc)+'</td>'}).join('')+'</tr>').join('')+'</tbody></table>'
})();
