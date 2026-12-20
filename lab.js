'use strict';
const $=id=>document.getElementById(id);
const {stats:S,graph:G,examples:E}=LAB, pct=(x,d=1)=>(x*100).toFixed(d)+'%';
const sets={
deep:['Deeper functions','Four or five nested functions, beyond the two or three levels used in training.'],
transfer:['Default parameters','An inner function gets its value from a default parameter instead of a local assignment.'],
moved:['Moved assignment','A second experiment moves the shadowing assignment into a helper function.'],
copy:['Direct copy','The program prints a literal, even though its body still contains nested functions.'],
fresh_copy:['Fresh direct copy','New matched controls for the moved-assignment test.'],
familiar:['Familiar depth','New programs with the same nesting depths as the training examples.']};
for(const id of ['task','cases']) for(const [key,[name]] of Object.entries(sets)) $(id).add(new Option(name,key));
let geo='lorentz',metric='agree',focus=512,version=0,pair=0;
function segment(id,value){for(const b of $(id).querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.value===value))}
function bind(id,change){const b=$(id).querySelector('button[aria-pressed=true]');segment(id,b.dataset.value);$(id).onclick=e=>{if(!e.target.dataset.value)return;segment(id,e.target.dataset.value);change(e.target.dataset.value)}}
const mint='#76efcf',orange='#ffab79',purple='#c8a9ff';
const c=$('sky'),ctx=c.getContext('2d',{alpha:true});
let points=[], view='cloud',yaw=.32,tilt=.69,zoom=1,drag=null,spin=!matchMedia('(prefers-reduced-motion: reduce)').matches,visible=true,lastTick=0;
const TAU=Math.PI*2;
const currentGraph=()=>G[geo+(view==='cloud'?'3':'')];
function disk(x,y,r,fill,stroke,width=1){ctx.beginPath();ctx.arc(x,y,r,0,TAU);if(fill){ctx.fillStyle=fill;ctx.fill()}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}}
function sprite(rgb){
 const tile=document.createElement('canvas');tile.width=tile.height=80;const g=tile.getContext('2d');
 const grad=g.createRadialGradient(40,40,0,40,40,40);
 for(const [p,a] of [[0,1],[.08,.94],[.13,.77],[.23,.26],[.45,.09],[1,0]])grad.addColorStop(p,'rgba('+rgb+','+a+')');
 g.fillStyle=grad;g.fillRect(0,0,80,80);return tile
}
const sprites=[sprite('83,255,214'),sprite('255,142,72'),sprite('179,158,255')];
function stroke3(seq,col,width=1,dash=[]){
 ctx.beginPath();for(let i=0;i<seq.length;i++){let p=seq[i];if(i)ctx.lineTo(p[0],p[1]);else ctx.moveTo(p[0],p[1])}
 ctx.strokeStyle=col;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([])
}
function map(){
 const w=c.clientWidth;if(!w||!visible)return;
 const d=Math.min(devicePixelRatio||1,2),size=Math.round(w*d);
 if(c.width!==size)c.width=c.height=size;
 ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,w);
 const ball=view==='cloud',over=view==='disk',hyp=geo==='lorentz',g=currentGraph();
 const cy=Math.cos(yaw),sy=Math.sin(yaw),ct=Math.cos(tilt),st=Math.sin(tilt);
 const scale=w*zoom*(ball?.407:over?.435:.426);
 function camera(x,y,z){
  const u=x*cy-y*sy,v=x*sy+y*cy;
  const depth=over?0:v*ct-z*st;
  const s=scale*(over?1:4.8/(4.8+depth));
  return [w/2+(over?x:u)*s,w*(over?.5:ball?.48:.51)-(over?y:v*st+z*ct)*s,depth,s/scale]
 }
 // Exact inverse stereographic map. A single hyperbolic plane has two
 // intrinsic coordinates and three Lorentz coordinates on the upper sheet.
 function project(v){
   const f=hyp?1:1/2.5,x=f*v[0],y=f*v[1],z=f*(v[2]||0);
   if(ball)return camera(x*1.52,y*1.52,z*1.52);
   if(over)return camera(x,y,0);
   if(!hyp)return camera(1.45*x,1.45*y,0);
   const v2=x*x+y*y,den=1-v2;
   return camera((2*x/den)/2.58,(2*y/den)/2.58,(2*v2/den-.85)/2.58)
 }
 const shade=ctx.createRadialGradient(w*.49,w*.48,0,w*.5,w*.48,.504*w);
 shade.addColorStop(0,'#1b4754a8');shade.addColorStop(.63,'#0c35437d');shade.addColorStop(1,'#0c203000');ctx.fillStyle=shade;ctx.fillRect(0,0,w,w);
 const ring=(r,k=0)=>Array.from({length:121},(_,i)=>{const a=i*TAU/120;return project([r*Math.cos(a),r*Math.sin(a),k])});
 const radius=(hyp?1:2.5)*(over?1:ball?.64:.684);
 if(ball){
   for(let j=-8;j<=8;j++){const h=j*.105*radius;stroke3(ring(Math.sqrt(radius*radius-h*h),h),j?'#7dbdc02e':'#8fcfdb73',.78)}
   for(let j=0;j<12;j++){const t=TAU*j/24;stroke3(Array.from({length:101},(_,i)=>{const a=i*TAU/100;return project([radius*Math.sin(a)*Math.cos(t),radius*Math.sin(a)*Math.sin(t),radius*Math.cos(a)])}),'#90d4d62a',.8)}
 }else{
   const n=over?12:46;
   for(let i=1;i<=n;i++){
     let r=radius*(hyp&&!over?Math.tanh(i/n*.838)/Math.tanh(.838):i/n),p=ring(r);
     stroke3(p,i===n?'#91ebec95':i%5===0?'#84c8e753':'#74b9ce32',i===n?1.1:.7)
   }
   for(let j=0;j<96;j++){
     let a=TAU*j/96;
     if(over&&j%3)continue;
     const seq=Array.from({length:38},(_,k)=>{let r=radius*k/37;return project([Math.cos(a)*r,Math.sin(a)*r])});
     stroke3(seq,j%4?'#7ed1df26':'#85d5e44a',.65);
     const [a1,a2]=seq[37];disk(a1,a2,j%4?.9:1.55,j%4?'#7ebac7a0':'#b8ffffe0');
   }
 }
 points=g.xy.map(project);
 // Geodesics are straight in Klein coordinates, mapped back before display.
 function path(i,j,n){
    const a=g.xy[i],b=g.xy[j];
    if(!hyp)return [points[i],points[j]];
    const norm=v=>v.reduce((k,x)=>k+x*x,0);
    const ka=2/(1+norm(a)),kb=2/(1+norm(b));
    return Array.from({length:n+1},(_,l)=>{let t=l/n,v=a.map((x,k)=>x*ka*(1-t)+b[k]*kb*t);let z=1+Math.sqrt(Math.max(0,1-norm(v)));return project(v.map(x=>x/z))})
 }
 const near=g.connections[focus],old=G.teacher[focus],both=old.filter(i=>near.includes(i));
 for(let i=512;i<768;i++){
   for(let j=0;j<3;j++){
    const b=G.teacher[i][j];stroke3([points[i],points[b]],G.digits[i]===1?'#6cfae01b':'#ffc6991d',.62)
   }
 }
 for(const i of old)stroke3(path(focus,i,20),'#cdddf4cc',1.25,[5,5]);
 for(const i of near)stroke3(path(focus,i,12),both.includes(i)?'#fff':'#c3a7ff',both.includes(i)?2.7:1.6);
 const order=points.map((_,i)=>i).sort((a,b)=>points[b][2]-points[a][2]);
 const dot=Math.max(1.4,w/242);
 ctx.globalCompositeOperation='lighter';
 for(const i of order){
  const [x,y,z,s]=points[i],sz=dot*s*(1-z*.29)*(i>=512?7:5.8);
  ctx.globalAlpha=Math.min(.76,.44-z*.18);
  ctx.drawImage(sprites[G.digits[i]-1],x-sz,y-sz,sz*2,sz*2)
 }
 ctx.globalCompositeOperation='source-over';ctx.globalAlpha=1;
 for(const i of order){
    const [x,y,z,s]=points[i],r=dot*s*Math.max(.6,1-z*.33),color=G.digits[i]===1?mint:orange;
    ctx.globalAlpha=Math.max(.4,Math.min(1,.82-z*.31));
    if(i<512)disk(x,y,.79*r,color);
    else disk(x,y,1.22*r,'#11282b',color,1.1);
    if(i<512)disk(x-.27*r,y-.25*r,.35*r,'#ffffffcd')
 }
 ctx.globalAlpha=1;
 for(const i of new Set([...old,...near])){let [x,y]=points[i];disk(x,y,dot*1.68,G.digits[i]===1?mint:orange,both.includes(i)?'white':near.includes(i)?purple:'#c7d6e4',1.7)}
 const [x,y]=points[focus];disk(x,y,17,'#ffffff13','#fff8');disk(x,y,8,'#0b202e','white',1.8);disk(x,y,3,'white');
 const title='Test '+String(focus-511).padStart(3,'0')+' · '+(g.digits[focus]===G.digits[focus]?'same answer':'changed answer');
 if($('nodeName').textContent!==title||$('local').dataset.mode!==geo+view){
 $('nodeName').textContent=title;$('local').dataset.mode=geo+view;
 $('local').textContent=both.length+' of 10 neighbors retained';
 let a=S.splits.deep.projection[geo][ball?3:2];$('agree').textContent=pct(a.agree);$('recall').textContent=pct(a.neighbors);
 $('viewNote').textContent=ball?(hyp?'3D Poincaré ball · three learned coordinates':'3D Euclidean space · three learned coordinates'):over?(hyp?'Poincaré disk · two learned coordinates':'Euclidean plane · two learned coordinates'):(hyp?'Lorentz surface · two learned coordinates':'Flat plane · two learned coordinates');
 $('projectWords').textContent=(ball?'three coordinates in a '+(hyp?'hyperbolic ball':'flat space'):'two coordinates on a '+(hyp?'hyperbolic surface':'flat plane'));
 }
}
function selectPoint(e){
 const b=c.getBoundingClientRect();let best=Infinity,at=focus;
 for(let i=512;i<points.length;i++){const [x,y]=points[i],d=Math.hypot(e.clientX-b.left-x,e.clientY-b.top-y);if(d<best){best=d;at=i}}
 if(best<45){focus=at;map()}
}
function changeSpin(active){spin=active;$('spin').textContent=spin?'Pause rotation':'Rotate';$('spin').setAttribute('aria-pressed',String(spin))}
c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,yaw,tilt};changeSpin(false)};
c.onpointermove=e=>{if(!drag||view==='disk')return;yaw=drag.yaw+(e.clientX-drag.x)*.009;tilt=Math.min(1.52,Math.max(-1.3,drag.tilt+(e.clientY-drag.y)*.009));map()};
c.onpointerup=e=>{if(drag&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<6)selectPoint(e);drag=null};c.onpointercancel=()=>{drag=null};
$('spin').onclick=()=>changeSpin(!spin);$('reset').onclick=()=>{yaw=.32;tilt=.69;zoom=1;$('zoom').value=100;map()};
$('zoom').oninput=e=>{zoom=e.target.value/100;map()};
bind('view',v=>{view=v;zoom=1;$('zoom').value=100;$('spin').disabled=v==='disk';map();showPair()});
c.onkeydown=e=>{if(['ArrowUp','ArrowDown','ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();changeSpin(false);yaw+=e.key==='ArrowRight'?.2:e.key==='ArrowLeft'?-.2:0;tilt=Math.max(-1.3,Math.min(1.52,tilt+(e.key==='ArrowUp'?.12:e.key==='ArrowDown'?-.12:0)));map()}};
new ResizeObserver(map).observe(c);new IntersectionObserver(es=>{visible=es[0].isIntersecting;map()}).observe(c);
function animate(t){if(visible&&spin&&view!=='disk'&&!drag&&t-lastTick>38){yaw+=Math.min(.1,(t-lastTick)/1000)*.145;lastTick=t;map()}requestAnimationFrame(animate)}
changeSpin(spin);requestAnimationFrame(animate);

$('sample').onclick=()=>{focus=512+(focus-511)%256;map()};
$('inspect').onclick=()=>{setCase('deep',Math.floor((focus-512)/2),focus%2);$('seed').selectedIndex=0;showPair()};
bind('geometry',g=>{geo=g;map();showPair()});
bind('measure',m=>{metric=m;chart()});
$('task').onchange=chart;
function chart(){
 const split=$('task').value,a=S.splits[split];
 $('setHint').textContent=sets[split][1]+' '+a.n+' prompts.';
 $('bars').innerHTML=[2,3,8,32].map(d=>'<div class="dim">'+d+' dimensions</div>'+['lorentz','flat'].map(m=>{
  let value=pct(a.projection[m][d][metric]);return '<div class="barRow"><span>'+(m==='flat'?'Flat':'Hyperbolic')+'</span><i><span class="'+(m==='flat'?'fl':'')+'" style="width:'+value+'"></span></i><b>'+value+'</b></div>'
 }).join('')).join('');
 $('reading').textContent=({agree:'A match can still be wrong. Qwen4 itself got '+pct(a.frozen.accuracy)+' of these examples right.',neighbors:'We compare the ten closest training examples before and after projection. A random set would keep about 2% on average.',accuracy:'We score each answer against Python. Qwen4’s score on this set was '+pct(a.frozen.accuracy)+'.'})[metric];
 $('climbText').textContent='Both models selected weight 0.1. On this test, hyperbolic retention went from '+pct(a.projection.lorentz[8].neighbors)+' to '+pct(S.search.lorentz.evaluation[split].neighbors)+'. Flat retention went from '+pct(a.projection.flat[8].neighbors)+' to '+pct(S.search.flat.evaluation[split].neighbors)+'.';
}
function hill(){
 const x=i=>64+109*i,y=v=>175-(v-.30)*1800;
 let svg='';
 for(let i=30;i<=38;i+=2){svg+='<path d="M56 '+y(i/100)+' H515" stroke="#c1d2cb"/><text x="8" y="'+(y(i/100)+5)+'">'+i+'%</text>'}
 for(const [i,t] of [0,.1,.5,2,8].entries())svg+='<text x="'+x(i)+'" y="199" text-anchor="middle">'+t+'</text>';
 for(let k of ['flat','lorentz']){
  const a=S.search[k],color=k==='flat'?'#bc501d':'#007363';
  svg+='<polyline points="'+a.validation.map((v,i)=>x(i)+','+y(v.neighbors)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="3"/>';
  a.validation.forEach((v,i)=>{const cx=x(i),cy=y(v.neighbors);svg+='<circle cx="'+cx+'" cy="'+cy+'" r="5" fill="'+color+'"><title>'+k+' · '+pct(v.neighbors,2)+'</title></circle>';if(v.local_weight===a.selected.local_weight)svg+='<circle cx="'+cx+'" cy="'+cy+'" r="9" stroke="'+color+'" stroke-width="1.5" fill="none"/>'});
 }
 $('hillChart').innerHTML='<g font-family="Plex, monospace" font-size="15" fill="#435754">'+svg+'<text x="282" y="224" text-anchor="middle">Neighborhood loss weight</text></g>';
}
const active=()=>E[$('cases').value];
function setCase(k,j=0,v=0){$('cases').value=k;pair=j;version=v;showPair()}
$('cases').onchange=()=>setCase($('cases').value);$('seed').onchange=showPair;$('switch').onchange=showPair;
$('previous').onclick=()=>{pair--;showPair()};$('next').onclick=()=>{pair++;showPair()};
$('seeCopy').onclick=()=>{$('switch').checked=true;setCase('fresh_copy');document.getElementById('scope').scrollIntoView()};
bind('version',v=>{version=+v;showPair()});
function entries(){
 const k=$('cases').value,a=active(),stats=S.splits[k],s=$('seed').selectedIndex,mode=$('switch').checked?'gated':'raw';
 return [['Qwen2.5 0.5B',a.small,stats.small_pairs],['Qwen4',a.teacher,stats.frozen.pairs],[(view==='cloud'?'3D':'2D')+' student',a.students[geo+(view==='cloud'?3:2)][s],stats.projection[geo][view==='cloud'?3:2].pairs],...['dense','flat','mixed'].map(n=>[n[0].toUpperCase()+n.slice(1)+' adapter',a.arms[n+'-'+mode][s],stats.residual[n][mode].pairs])]
}
function disagree(j,rows){return rows[4][1].slice(j*2,j*2+2)!==rows[5][1].slice(j*2,j*2+2)}
$('failure').onclick=()=>{const r=entries();let N=active().code.length;for(let i=1;i<=N;i++){const j=(i+pair)%N;if(disagree(j,r)){pair=j;showPair();break}}};
function showPair(){
 const ex=active(),N=ex.code.length;pair=(pair+N)%N;
 const [src,index,alternate,target]=ex.code[pair],labels=[target,3-target],lines=src.split('\n'),r=entries();
 $('pairNo').textContent=pair+1+' / '+N;segment('version',String(version));
 if(version)lines[index]=alternate;
 $('snippet').replaceChildren(...lines.map((l,i)=>{const span=document.createElement('span');if(i===index)span.className='change';l.split(/(\b(?:return|def|print)\b|\b\d+\b)/).forEach((t,j)=>{if(j%2){const el=document.createElement(/\d/.test(t)?'b':'i');el.textContent=t;span.append(el)}else span.append(t)});return span}));
 $('correct').textContent=labels[version];
 $('table').innerHTML=r.map(([n,s,rate])=>'<tr><td>'+n+'</td>'+labels.map((v,i)=>{const z=s[pair*2+i],hit=+z===v;return '<td class="'+(hit?'good':'bad')+(i===version?' active':'')+'">'+z+(hit?' ✓':' ×')+'</td>'}).join('')+'<td>'+pct(rate)+'</td></tr>').join('');
 $('failure').disabled=!ex.code.some((_,j)=>disagree(j,r));
 const diff=100*(r[5][2]-r[4][2]);$('verdict').textContent='Mixed versus flat on this set is '+(diff>0?'+':'')+diff.toFixed(2)+' percentage points. '+($('switch').checked?'The switch can downweight all three adapters.':'All three adapters are applied at full strength.');
}
let controlTask='late',controlGeo='lorentz';
function changes(){
 const width=$('costDim').value,{answers:a,joint:b}=S.ablation[controlTask][controlGeo][width];
 const e=b.pairs-a.pairs,n=b.neighbors-a.neighbors;
 $('shifts').innerHTML=Object.entries({neighbors:'Neighbors retained',agree:'Teacher agreement',pairs:'Pairs correct'}).map(([k,label])=>{
    let i=a[k]*100,j=b[k]*100;
    return '<div class="shift"><div class="row"><span>'+label+'</span><span class="values"><b>'+pct(a[k])+'</b><strong>'+pct(b[k])+'</strong></span></div><div class="range"><i style="left:'+Math.min(i,j)+'%;width:'+Math.abs(j-i)+'%"></i><b style="left:'+i+'%"></b><strong style="left:'+j+'%"></strong></div></div>'
 }).join('')+'<div class="row meta"><span>0%</span><span>100%</span></div>';
 $('costVerdict').textContent=(n>=0?'More':'Fewer')+' neighbors retained, '+(e>0?'more correct pairs.':e===0?'unchanged pair accuracy.':'fewer correct pairs.');
 $('costExplain').textContent=(controlTask==='late'?'A nested function reads a value assigned after its definition.':'A dictionary lookup replaces the nested calls.')+' Adding the distance objective changed neighbor retention by '+(n>0?'+':'')+(100*n).toFixed(1)+' points and pair accuracy by '+(e>0?'+':'')+(100*e).toFixed(1)+' points.';
}
bind('costTask',v=>{controlTask=v;changes()});bind('costGeo',v=>{controlGeo=v;changes()});$('costDim').onchange=changes;changes();
const fresh=S.splits.fresh_copy.residual.mixed;
$('rawCopy').textContent=pct(fresh.raw.pairs);$('gateCopy').textContent=pct(fresh.gated.pairs);
$('gain').textContent='On 128 deep code pairs, frozen Qwen4 scored '+pct(S.splits.deep.frozen.pairs)+'. With marked code positions and supervised training, the dense adapter averaged '+pct(S.splits.deep.residual.dense.raw.pairs)+'. The same adapter fell to '+pct(S.splits.transfer.residual.dense.raw.pairs)+' when assignments became default parameters.';
$('limit').textContent='The mixed adapter beat flat on deeper functions but lost on default parameters. Its deep advantage varied from −7.8 to +20.3 points across five seeds. The simpler dense adapter had the highest average on both tests.';
map();chart();hill();showPair();
let evalModel='q4', evalTask='crux';
function externalChart(){
 const s=EVALS[evalModel][evalTask];
 drawOffset();
 const data=s.means;
 $('outsideTitle').textContent=s.n+' '+(evalTask==='crux'?'matched output questions':'library functions')+' · both orders';
 $('outsideBars').innerHTML=Object.entries({teacher:'Frozen teacher',ridge:'Linear baseline',hyp_answer:'Hyperbolic · answers',hyp_joint:'Hyperbolic · joint',flat_answer:'Flat · answers',flat_joint:'Flat · joint'}).map(([k,label])=>{
  const v=data[k],both=v.pairs,one=2*(v.accuracy-both),neither=Math.max(0,1-one-both);
  return '<div class="exbar"><div class="row"><span>'+label+'</span><b>'+pct(both)+'</b></div><div class="outcome" role="img" aria-label="'+pct(both)+' both correct, '+pct(one)+' one correct, '+pct(neither)+' both wrong"><i style="width:'+100*both+'%"></i><i style="width:'+100*one+'%"></i><i style="width:'+100*neither+'%"></i></div></div>'
 }).join('');
 const effect=s.effects['hyp_joint-hyp_answer'].pairs, pp=n=>(n>0?'+':'')+(n*100).toFixed(1);
 $('outsideEffect').textContent=pp(effect[0])+' points';
 $('outsideText').textContent='The 95% resampling interval runs from '+pp(effect[1])+' to '+pp(effect[2])+' points. The joint projection changed its choice of digit on '+pct(data.hyp_joint.reversal)+' of pairs. '+(effect[2]<0?'The drop was consistent with a loss of accuracy on this test.':'This interval includes zero, so the direction is uncertain.');
}
bind('externalModel',v=>{evalModel=v;externalChart()});
bind('externalTask',v=>{evalTask=v;externalChart()});
function drawOffset(){
 const ctx=$('bias').getContext('2d'),n=+$('remove').value,state=EVALS[evalModel][evalTask],p=state.order[$('biasArm').value];
 ctx.clearRect(0,0,1000,760);
 ctx.fillStyle='#0d2027';ctx.fillRect(64,20,916,660);
 ctx.beginPath();ctx.moveTo(522,350);ctx.lineTo(980,20);ctx.lineTo(980,680);ctx.closePath();
 ctx.fillStyle='#113732';ctx.fill();ctx.strokeStyle='#397572';ctx.lineWidth=2;ctx.stroke();
 ctx.strokeStyle='#43606a';ctx.setLineDash([6,9]);ctx.beginPath();ctx.moveTo(64,350);ctx.lineTo(980,350);ctx.moveTo(522,20);ctx.lineTo(522,680);ctx.stroke();ctx.setLineDash([]);
 for (const [i,j,count] of p.bins){
   const b=j*(1-n/100);
   ctx.beginPath();ctx.arc(522+i*14,350-b*10,3.3+Math.log(count)*1.9,0,Math.PI*2);
   ctx.fillStyle=i>Math.abs(b)?'#76efcf':(i<0?'#ffab79':'#98b5cb');
   ctx.globalAlpha=Math.min(.91,.42+.14*Math.log(count));ctx.fill()
 }
 ctx.globalAlpha=1;ctx.font='25px Plex,monospace';ctx.textAlign='center';ctx.fillStyle='#c2d4d7';
 ctx.fillText('Answer signal  →',522,738);ctx.save();ctx.translate(32,350);ctx.rotate(-Math.PI/2);ctx.fillText('Digit preference',0,0);ctx.restore();
 $('removeLabel').textContent=n+'%';$('biasRate').textContent=pct(p.rates[n]);
 $('biasLabel').textContent=n===0?'of items correct in both orders, each scored separately.':n===100?'of items correct with one combined decision.':'of items correct in both orders after using the second score to adjust each answer.';
 $('bias').setAttribute('aria-label','Distribution of answer signal and digit preference. '+pct(p.rates[n])+' correct with '+n+'% of the shared offset removed.');
 const st=state.stress,box=$('scaleStory');box.hidden=!st;
 if(st){
   const a=state.scale_effects.flat_scaled;
   box.innerHTML='<b>Follow-up · Can the distance scale explain the drop?</b><p>We repeated the comparison over 25 seeds and let each training batch set its own distance multiplier. Both-orders accuracy went from '+pct(st.hyp_joint.both)+' to '+pct(st.hyp_scaled.both)+' for the hyperbolic projection and from '+pct(st.flat_joint.both)+' to '+pct(st.flat_scaled.both)+' for the flat one. The linear baseline scored '+pct(st.ridge.both)+'.</p><p>The 95% interval for the difference between the two rescaled projections spans '+a[1].toFixed(1)+' to +'+a[2].toFixed(1)+' points. We saw the five-seed results before designing this test. All 25 seeds, including the first five, count here.</p>';
 }
}
$('remove').oninput=drawOffset;$('biasArm').onchange=drawOffset;
$('allBias').onclick=()=>{$('remove').value=100;drawOffset()};$('rawBias').onclick=()=>{$('remove').value=0;drawOffset()};
externalChart();
let learned='hyp',measured='hyp';
function metricResult(){
 const row=EVALS.flip[learned+'_scaled'+(learned===measured?'':'_switch')];
 $('flipNumbers').innerHTML=Object.entries({'Both calls':pct(row.both_calls,2),'Rank correlation':row.rho.toFixed(3),'Neighbor overlap':pct(row.recall,2)}).map(([k,v])=>'<div class="row"><span>'+k+'</span><b>'+v+'</b></div>').join('');
}
bind('bitChoice',v=>{$('bitAnswer').textContent=v==='0'?'amber':'ocean'});
bind('learnMetric',v=>{learned=v;metricResult()});bind('readMetric',v=>{measured=v;metricResult()});
metricResult();
$('formatNote').textContent='We also tried asking Qwen4 for the output digit directly, after replacing the words with 1 and 2. That left 64 distinct prompts. The model got 36 right, and only three of eight templates scored above 50%. The teacher’s performance limits our ability to test the transfer of execution skills.';
function positiveView(key){
 const row=EVALS.positive[key],answer={direct:'print(f())\n# Output: 2',aligned:'1.  1\n2.  2   ← correct box',reversed:'1.  2   ← correct box\n2.  1',combined:'Use both option orders.\nChosen value should be 2.'};
 $('positivePrompt').textContent='def f():\n    return 2\n\n'+answer[key];
 $('positiveCount').textContent=Math.round(128*row.accuracy)+' / 128';
 $('positiveExplain').textContent={direct:'The model predicts the digit printed by the program.',aligned:'The digit printed by the program is also the correct option number.',reversed:'If the program prints 2, the correct option is now 1. This is where the errors appear.',combined:'Combine the margins after reversing the sign of the second score. This requires two evaluations per program.'}[key];
 $('positiveBars').innerHTML=Object.entries({literal:'Literal',name:'Variable',alias:'Alias',add:'Addition',subtract:'Subtraction',select:'Selection',index:'Indexing',last:'Overwrite'}).map(([k,name])=>{
   const n=Math.round(16*row[k]);
   return '<div class="positiveRow"><span>'+name+'</span><div aria-hidden="true">'+'<i></i>'.repeat(n)+'<i class="miss"></i>'.repeat(16-n)+'</div><b>'+n+'/16</b></div>'
 }).join('');
}
bind('controlView',positiveView);positiveView('reversed');
