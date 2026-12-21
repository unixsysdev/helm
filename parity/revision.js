'use strict';
(()=>{
const el=id=>document.getElementById(id);
const percent=x=>+(100*x).toFixed(2)+'%';
const models=CYCLES.models;
function sample(j){
 const m=models[j],k=m.k;
 document.querySelectorAll('.alphabet button').forEach((b,i)=>b.setAttribute('aria-pressed',j===i));
 const bars=el('pattern');
 bars.innerHTML=m.sample.map((v,i)=>'<div aria-label="'+(i+1)+' hops, '+percent(v)+' correct" class="'+(v?'hit':'miss')+'"><span>'+(i+1)+'</span></div>').join('');
 bars.style.setProperty('--chance',percent(1/k));
 el('caseAvg').textContent='Mean '+percent(1/k);
 let val=0,steps=[0];for(let i=0;i<k;i++){val=m.perm[val];steps.push(val)}
 el('sequence').textContent=steps.join(' → ');
 el('caseSummary').textContent=[
 'The original binary network flips at every fork. Even paths hide the mistake. Odd paths expose it.',
 'This network cycles backward through three symbols. Every third step cancels the error. It came from ordinary three-hop training.',
 'Only one fit followed this four-cycle. Its first 64 updates repeated four long pairs. Ordinary training produced no such fit.'
 ][j];
 el('logloss').textContent='Draw '+m.draw+' · Seed '+m.seed+'. This example loses '+m.bits.toFixed(3)+' bits per answer. Uniform guessing loses '+Number(Math.log2(k).toFixed(3))+'. Lower is better.';
 const rows=[['Selected fit',1/k,1/k],['Uniform, independent',1/k,1/(k*k)],['Two distinct guesses',1/k,1/(k*(k-1))],['Given both labels',.5,.5],['Constant per length',1/k,0]];
 el('guessRates').innerHTML=rows.map(([t,a,b])=>'<tr><td>'+t+'</td><td>'+percent(a)+'</td><td>'+percent(b)+'</td></tr>').join('');
}
document.querySelectorAll('.alphabet button').forEach((b,i)=>b.onclick=()=>sample(i));
let index=2;
const step=el('pathStep');
function showStep(){
 const m=models[index],n=Number(step.value);
 const [rule,win,...weights]=m.trace[n-1],end=n===m.length,correct=win===m.leaf;
 el('caseName').textContent=m.k+' SYMBOLS · SEED '+m.seed;
 el('caseLength').textContent='HOP '+n+' / '+m.length;
 el('caseLeaf').textContent=m.leaf;el('ideal').textContent=rule;el('real').textContent=win;
 el('real').style.color=correct?'var(--mint)':'var(--salmon)';
 el('bins').innerHTML=weights.map((v,i)=>'<div class="bin '+(i===win?'leader':'')+'"><label>'+i+'</label><div><div style="width:'+100*v+'%"></div></div><b>'+(100*v).toFixed(4)+'%</b></div>').join('');
 const sorted=[...weights].sort((a,b)=>b-a);
 el('margin').textContent='Lead '+((sorted[0]-sorted[1])*100).toFixed(4)+' pts';
 const [op,sibling]=m.choices[n-1];
 el('fork').textContent='At this fork, pick '+(op?'right':'left')+'. The other child is '+sibling+'. The program should return the original leaf, '+m.leaf+'.';
 el('breakText').textContent='Every path through '+(m.length-1)+' hops follows the learned cycle. '+(end?'At hop '+n+' this path breaks it. The cycle predicts '+rule+' and the model returns '+win+'. '+(correct?'Breaking the shortcut makes the answer correct.':'Both answers are wrong.'): 'At hop '+n+' the model follows the cycle and gives '+win+'. That answer is '+(correct?'correct.':'wrong.'));
 el('backward').disabled=n===1;el('forward').disabled=end;
 el('jump').textContent=end?'One step before':'Jump to the break';
}
function pick(i){
 index=i;step.max=models[i].length;step.value=step.max;
 [...el('milestones').children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 showStep();
}
el('milestones').innerHTML=models.map(m=>'<button><span>'+m.k+' symbols</span><strong>'+m.length+'</strong><span>first break</span></button>').join('');
[...el('milestones').children].forEach((b,i)=>b.onclick=()=>pick(i));
step.oninput=showStep;
el('backward').onclick=()=>{step.stepDown();showStep()};
el('forward').onclick=()=>{step.stepUp();showStep()};
el('jump').onclick=()=>{step.value=step.value===step.max?+step.max-1:step.max;showStep()};
function schedule(){
 const k=el('setting').value,m=Number(el('metric').value),arms=CYCLES.arms[k];
 const list=[['fixed','Original only'],['long','Long pairs first'],['both','Two and three hops'],['sparse','Sparse one-hop'],['mixed','All mixed together'],['broad','Full coverage first'],['one_edge','One edge, full tree'],['wrong','Wrong short labels']];
 el('outcomes').innerHTML=list.map(([key,title])=>{
  const v=arms[key][m];return '<div class="treatment '+key+'"><span>'+title+'</span><div><div style="width:'+v+'%"></div></div><b>'+v.toFixed(2)+'%</b></div>';
 }).join('');
}
el('setting').onchange=el('metric').onchange=schedule;
sample(0);pick(2);schedule();
})();
