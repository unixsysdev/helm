'use strict';
(()=>{
 const $=id=>document.getElementById(id), d=REPAIR_DATA, inp=$('quota');
 const names={copy:'Variable copy',sum:'Arithmetic',choice:'Conditional',position:'Circular position',extrema:'Min / max',reflect:'Reflection',distance:'Absolute distance'};
 const label=()=> $('trialRule').selectedOptions[0].textContent;
 const pct=(x,k=1)=>(x*100).toFixed(k)+'%', sign=x=>(x>0?'+':x<0?'−':'')+Math.abs(x*100).toFixed(2);
 const num=x=>x.toLocaleString('en-US');
 const context=id=>['reflect','distance'].includes(d.sample[id][0]);
 let m,a,b,n,base,original,group,budget,examples=[],cursor=0;
 function curve(ranking,eligible){
   const order=ranking.filter(i=>eligible.has(i)), fixes=[0],harms=[0],tokens=[original];
   const place=new Map();
   order.forEach((i,j)=>{
     place.set(i,j);
     const f=m.before[i]===d.actual[i],t=m.after[i]===d.actual[i];
     fixes.push(fixes[j]+Number(!f&&t));harms.push(harms[j]+Number(f&&!t));
     tokens.push(tokens[j]-m.original[i]+m.trim[i]);
   });
   return {order,place,fixes,harms,tokens,acc:fixes.map((v,j)=>(base+v-harms[j])/n)};
 }
 function setup(){
   group=$('trialPool').value;m=d.models[$('trialModel').value];
   const eligible=new Set();
   d.sample.forEach(([key],i)=>{
     if(group==='new'?context(i):group==='familiar'?!context(i):group==='noncopy'?!context(i)&&key!=='copy':key===group) eligible.add(i);
   });
   n=eligible.size;base=0;original=0;
   for(const i of eligible){base+=Number(m.before[i]===d.actual[i]);original+=m.original[i]}
   a=curve(m.ranks.gain,eligible);b=curve(m.ranks[$('trialRule').value],eligible);
   $('trialCompare').textContent=label();draw();
 }
 const left=43, right=13;
 function drawPlot(){
   const w=Math.max(230,$('policyPlot').clientWidth),h=w<420?229:288;
   const low=Math.floor(Math.min(...a.acc,...b.acc)*100),high=Math.ceil(Math.max(...a.acc,...b.acc)*100);
   const step=Math.max(1,Math.ceil((high-low)/4)),y0=Math.max(0,low-1),y1=Math.max(y0+4,high+1);
   const x=j=>left+(w-left-right)*j/n, y=v=>h-32-(h-64)*(100*v-y0)/(y1-y0);
   let g='<svg role="img" aria-label="Final accuracy against the share of questions trimmed, from zero to all" viewBox="0 0 '+w+' '+h+'">';
   const text=(x,y,msg,anchor='start')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+msg+'</text>';
   const line=(x1,y1,x2,y2,stroke,dash='')=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+stroke+'" stroke-dasharray="'+dash+'"/>';
   g+=text(0,13,'Accuracy');
   for(let v=Math.ceil(y0/step)*step;v<=Math.min(y1,100);v+=step){
     g+=text(left-8,y(v/100)+4,v+'%','end')+line(left,y(v/100),w-right,y(v/100),'#304860');
   }
   for(let k=0;k<=4;k++)g+=text(x(k*n/4),h-9,k*25+'%',k===4?'end':'middle');
   g+=line(x(0),y(a.acc[0]),x(n),y(a.acc[n]),'#b3c5d6','5 4');
   const colors=['#ffb36b','#75ddff'];
   for(const [i,s] of [b,a].entries()){
     let path='';
     for(let q=0;q<=100;q++){
       const j=Math.round(n*q/100);
       path+=(q?' L':'M')+x(j).toFixed(2)+' '+y(s.acc[j]).toFixed(2);
     }
     g+='<path d="'+path+'" stroke-linejoin="round" fill="none" stroke="'+colors[i]+'" stroke-width="2.4"/>';
   }
   g+=line(x(budget),24,x(budget),h-28,'#d7e5ed','2 3');
   [b,a].forEach((s,i)=>{g+='<circle cx="'+x(budget)+'" cy="'+y(s.acc[budget])+'" r="'+(i?4.5:6.5)+'" fill="'+colors[i]+'" stroke="#0a1828" stroke-width="1.5"/>'});
   $('policyPlot').innerHTML=g+'</svg>';
 }
 function inspect(){
   const i=examples[cursor], empty=examples.length===0;
   $('nextTrial').disabled=examples.length<2;
   $('trialCode').replaceChildren();$('trialScores').replaceChildren();
   $('trialResult').textContent='';
   if(empty){
     $('trialCase').textContent='SAME QUESTIONS SELECTED';
     $('trialWhy').textContent='The two rankings choose the same set here. Move the slider or switch the comparison to see a disagreement.';
     return;
   }
   const [key,ask,mask]=d.sample[i], id=Math.floor(i/2);
   const edit=a.place.get(i)<budget;
   $('trialCase').textContent='PROGRAM '+id+'  /  '+names[key]+'  ·  '+(cursor+1)+' of '+examples.length+' disagreements';
   $('trialWhy').textContent=(edit?'Net gain':label())+' trims this prompt. '+(edit?label():'Net gain')+' keeps it intact.';
   for(const [name,v] of [['Fix',m.fix[i]],['Harm',m.harm[i]],['Original risk',m.risk[i]]]){
     const span=document.createElement('span'),val=document.createElement('b');
     span.textContent=name;val.textContent=pct(v);span.append(val);$('trialScores').append(span);
   }
   const result=m.before[i]===d.actual[i]?(m.after[i]===d.actual[i]?'Both answers were correct.':'Trimming broke a correct answer.'):(m.after[i]===d.actual[i]?'Trimming fixed the error.':'Both answers were wrong.');
   $('trialResult').textContent='Python gives '+d.actual[i]+'. The model chose '+m.before[i]+' originally and '+m.after[i]+' after trimming. '+result;
   [...d.body[id].split('\n'),'print('+ask+')'].forEach((line,j,all)=>{
     const el=document.createElement('span');el.textContent=line;
     el.className=j===all.length-1?'ask':(mask&(1<<j))?'onPath':'';
     $('trialCode').append(el);
   });
 }
 function draw(){
   budget=Math.round(n*Number(inp.value)/100);
   $('quotaValue').textContent=inp.value+'%';
   $('trialN').textContent=num(budget)+' / '+num(n)+' TRIMMED';
   document.querySelectorAll('[data-q]').forEach(t=>t.setAttribute('aria-pressed',String(t.dataset.q===inp.value)));
   const diff=a.acc[budget]-b.acc[budget];
   $('trialDiff').textContent=sign(diff);
   $('trialDiff').style.color=diff>0?'var(--cool)':diff<0?'var(--warm)':'var(--txt)';
   $('trialUnits').textContent='percentage points for net gain vs '+label().toLowerCase();
   $('trialRows').replaceChildren();
   for(const [name,series,k] of [['Net gain',a,budget],[label(),b,budget],['Trim all',a,n],['No edits',a,0]]){
     const row=$('trialRows').insertRow();
     for(const v of [name,series.fixes[k],series.harms[k],pct(series.acc[k],2)])row.insertCell().textContent=v;
   }
   $('trialCost').textContent='Net gain uses '+num(a.tokens[budget])+' input tokens and '+label().toLowerCase()+' uses '+num(b.tokens[budget])+'. Trimming all uses '+num(a.tokens[n])+'.'+($('trialRule').value==='confidence'?' Confidence also needs the original pass, excluded here.':'');
   const ci=d.ci.find(v=>v.model===$('trialModel').value&&v.pool===group);
   let scope=$('trialModel').value==='q3'?'Qwen3 is a secondary check. Only copying passed its earlier screen. ':group==='familiar'?'Five original families, fresh programs. ':group==='new'?'The controller had never trained on reflection or absolute distance. ':'This is a descriptive subgroup. ';
   if(inp.value==='50'&&$('trialRule').value==='risk'&&ci)scope+='The paired 95% interval spans '+sign(+ci.lo)+' to '+sign(+ci.hi)+' points. Each resample keeps both questions about a program together.';
   else scope+='The main comparison uses Qwen4, five familiar tasks, error risk and a 50% budget. Other settings are descriptive.';
   $('trialScope').textContent=scope;
   examples=a.order.filter(i=>(a.place.get(i)<budget)!==(b.place.get(i)<budget)).sort((i,j)=>i-j);
   cursor=0;inspect();drawPlot();
 }
 $('nextTrial').onclick=()=>{cursor=(cursor+1)%examples.length;inspect()};
 for(const id of ['trialModel','trialPool','trialRule'])$(id).onchange=setup;
 inp.oninput=draw;
 document.querySelectorAll('[data-q]').forEach(t=>t.onclick=()=>{inp.value=t.dataset.q;draw()});
 $('resetTrial').onclick=()=>{for(const id of ['trialModel','trialPool','trialRule'])$(id).selectedIndex=0;inp.value=50;setup()};
 function scrub(e){
   const r=$('policyPlot').getBoundingClientRect();
   inp.value=Math.round(100*(e.clientX-r.left-left)/(r.width-left-right));draw();
 }
 $('policyPlot').onpointerdown=e=>{$('policyPlot').setPointerCapture(e.pointerId);scrub(e)};
 $('policyPlot').onpointermove=e=>{if($('policyPlot').hasPointerCapture(e.pointerId))scrub(e)};
 setup(); new ResizeObserver(drawPlot).observe($('policyPlot'));
})();

(()=>{
 const $=id=>document.getElementById(id),d=REPAIR_DATA,q=d.models.q4;
 const tasks={copy:'Variable copy',choice:'Conditional',sum:'Arithmetic',position:'Circular position',extrema:'Min / max'};
 const included=i=>Object.hasOwn(tasks,d.sample[i][0]);
 const pool={gain:q.ranks.gain.filter(included),risk:q.ranks.risk.filter(included)};
 let slots='gain',pick='risk';
 function display(){
   const bars=$('taskMix');bars.replaceChildren();
   const selected=new Set();
   for(const [t,name] of Object.entries(tasks)){
     const match=i=>d.sample[i][0]===t;
     const n=slots==='equal'?192:pool[slots].slice(0,960).filter(match).length;
     pool[pick].filter(match).slice(0,n).forEach(i=>selected.add(i));
     const bar=document.createElement('div');
     bar.innerHTML='<span>'+name+'</span><div class="track"><div class="'+(slots==='risk'?'hot':'cold')+'" style="width:'+n/384*100+'%"></div></div><b>'+n+'</b>';
     bars.append(bar);
   }
   let fixes=0,harms=0,correct=0;
   for(const i of pool.gain){
     const orig=q.before[i]===d.actual[i],hit=selected.has(i)?q.after[i]===d.actual[i]:orig;
     correct+=hit;fixes+=hit&&!orig;harms+=!hit&&orig;
   }
   $('swapStat').textContent=correct.toLocaleString('en-US')+' correct';
   $('swapNet').textContent=(100*correct/pool.gain.length).toFixed(2)+'%  ·  '+fixes+' fixed  ·  '+harms+' broken';
 }
 for(const key of ['slots','pick']){
   const buttons=$(key).querySelectorAll('button');
   buttons.forEach(b=>b.onclick=()=>{
     buttons.forEach(other=>other.setAttribute('aria-pressed',String(other===b)));
     if(key==='slots')slots=b.dataset.slots;else pick=b.dataset.pick;
     display();
   });
 }
 display();
})();
