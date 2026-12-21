'use strict';
const $=s=>document.getElementById(s),pct=x=>+(x*100).toFixed(1)+'%';
let qid=0,par=0,rev=0,mean=false,run=7;
const source=t=>typeof t==='number'?String(t):'('+source(t[1])+','+source(t[2])+')['+t[0]+']';
function show(){
 const entry=LAB.quartets[qid], id=par*2+rev, t=entry.trees[id], y=entry.answers[id], guess=entry.pred[id];
 const side=[];let z=t;
 while(Array.isArray(z)){side.push({op:z[0],tree:z[2-z[0]]});z=z[z[0]+1]}
 const n=side.length;
 $('even').setAttribute('aria-pressed',!par);$('odd').setAttribute('aria-pressed',!!par);
 $('hops').textContent=n;$('case').textContent='Tree '+entry.id+' of 256';
 $('input').textContent=z;$('answer').textContent=y;$('guess').textContent=guess;
 $('result').textContent=y===guess?'✓ Correct':'× Wrong';document.querySelector('.outcome').classList.toggle('wrong',guess!==y);
 $('truth').innerHTML=Array.from({length:n+1},()=>'<b>'+y+'</b>').join('');
 $('learned').innerHTML=Array.from({length:n+1},(_,i)=>'<b class="'+(i%2?'miss':'')+'">'+((z+i)%2)+'</b>').join('');
 $('observation').textContent=par?'Five flips leave the opposite bit at the root. The model gives '+guess+' where the program returns '+y+'.':'Four flips cancel. The model returns '+guess+' even though it flipped the bit at every step.';
 $('python').textContent='print('+source(t)+')'; window.scene.update(side,z);
}
$('even').onclick=()=>{par=0;show()};$('odd').onclick=()=>{par=1;show()};$('swap').onclick=()=>{rev=1-rev;show()};$('next').onclick=()=>{qid=(qid+1)%LAB.quartets.length;show()};
const opts=xs=>xs.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');
const seeds=LAB.cases.slice(0,8).map(x=>x[1]);
$('draw').innerHTML=opts([0,1,2,3,4,5]);$('seed').innerHTML=opts(seeds);
let board='<span></span>'+seeds.map(s=>'<span>'+s+'</span>').join('');
LAB.cases.forEach(([j,s,v,copy,flip],i)=>{
 if(i%8===0)board+='<span>D'+j+'</span>';
 const cl=copy?'copy':flip?'flip':'other';
 board+='<button class="'+cl+'" data-id="'+i+'" title="Draw '+j+' · seed '+s+' · '+cl+'" aria-label="Draw '+j+', seed '+s+', '+cl+'"></button>';
});
$('matrix').innerHTML=board;
function chart(){
 const [j,s,v,c,f]=LAB.cases[run];$('draw').value=j;$('seed').value=run%8;
 const values=mean?v.map((_,i)=>LAB.cases.reduce((a,b)=>a+b[2][i],0)/48):v;
 $('bars').innerHTML=values.map((k,i)=>'<div class="bar '+(i%2?'odd':'')+'" style="height:'+k/1.28+'%" title="'+(mean?'Mean of 48 fits':k+' / 128 correct pairs')+'"><b>'+pct(k/128)+'</b><span>'+(i+4)+'</span></div>').join('');
 $('fitlabel').textContent=(mean?'Mean of 48 fits':c?'Copy rule':f?'Flip rule':'Other rule')+' · '+pct(values.reduce((a,b)=>a+b,0)/1280)+' across depths';
 $('mean').setAttribute('aria-pressed',mean);$('mean').textContent=mean?'Show one fit':'Mean of 48';
 document.querySelectorAll('#matrix button').forEach((el,i)=>el.setAttribute('aria-pressed',!mean&&i===run));
}
$('matrix').onclick=e=>{if(e.target.dataset.id!=null){run=+e.target.dataset.id;mean=false;chart()}};
$('draw').onchange=$('seed').onchange=()=>{run=8*(+$('draw').value)+(+$('seed').value);mean=false;chart()};
$('mean').onclick=()=>{mean=!mean;chart()};
$('rules').innerHTML=LAB.rows.map(([op,a,b,target,p])=>'<tr><td>'+(op?'Right':'Left')+'</td><td>'+a+' '+b+'</td><td>'+(op?b:a)+'</td><td>'+target+'</td><td>'+(p*100).toFixed(3)+'%</td></tr>').join('');
function bound(){
 const n=+$('length').value;$('depth').textContent=n+(n===1?' hop':' hops');
 $('lower').textContent='P(flip pattern) ≥ '+(100-n*.32).toFixed(2)+'%';
 $('guarantee').textContent=n%2?'Always wrong':'Always right';
 $('guarantee').style.color=n%2?'var(--salmon)':'var(--mint)';
}
$('length').oninput=bound;
$('dose').innerHTML=LAB.fits.map((f,i)=>'<button data-id="'+i+'" aria-label="'+f.n+' three-hop pairs">'+f.n+' / 64</button>').join('');
function dose(i){
 const f=LAB.fits[i];
 [...$('dose').children].forEach((e,j)=>e.setAttribute('aria-pressed',i===j));
 $('stack').innerHTML='<div class="copy" style="width:'+100*f.true/144+'%"></div><div class="flip" style="width:'+100*f.flip/144+'%"></div>';
 $('counts').innerHTML='<span>● '+f.true+' copy</span><span>● '+f.flip+' flip</span><span>● '+(144-f.true-f.flip)+' other</span>';
 $('mixed').textContent=f.score.toFixed(2)+'% strict accuracy across depths';
}
$('dose').onclick=e=>{if(e.target.dataset.id!=null)dose(+e.target.dataset.id)};
show();chart();bound();dose(1);
let mask=0;
$('repairs').innerHTML=LAB.oracle.cells.map(([op,x,y,v,z],i)=>'<button data-err="'+i+'">'+(op?'g':'f')+'('+x+', '+y+') <span>'+v+' → '+z+'</span></button>').join('');
function repairs(){
 let count=0;
 [...$('repairs').children].forEach((el,i)=>{const a=!!(mask&(1<<i));el.setAttribute('aria-pressed',a);count+=Number(a)});
 $('fixed').textContent=count+' of 4 corrected';$('all').textContent=mask===15?'Reset ↺':'Fix all four ↗';
 $('scores').innerHTML=LAB.oracle.counts[mask].map((n,i)=>'<div><label>Depth '+[4,8,12][i]+'</label><div><div style="width:'+n/2.56+'%"></div></div><b>'+n+' / 256</b></div>').join('');
}
$('all').onclick=()=>{mask=mask===15?0:15;repairs()};
$('repairs').onclick=e=>{const el=e.target.closest('button');if(el){mask^=1<<Number(el.dataset.err);repairs()}};
repairs();
