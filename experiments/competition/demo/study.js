'use strict';
(()=>{
 const $=id=>document.getElementById(id), E=EXP, colors=['#68edd9','#ff9b72','#b6a2ff','#91a6b0'];
 const name=m=>m==='q4'?'Qwen4':'Qwen3', op=g=>({copy:'Copy',reflect:'Reflection',same:'Identical'})[g];
 const pct=x=>(100*Number(x)).toFixed(1)+'%', point=x=>(x>0?'+':'')+(100*x).toFixed(1);
 const interval=r=>'['+(r.lo*100).toFixed(1)+', '+(r.hi*100).toFixed(1)+']';
 const best=s=>s.indexOf(Math.max(...s));
 const result=(m,g,a,k)=>E.summary.find(r=>r.model===m&&r.group===g&&r.analysis===a&&r.metric===k);
 const logits=(m,i,key)=>E.models[m][i][E.order.indexOf(key)];
 const set=(key,v)=>document.querySelectorAll('[data-'+key+']').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[key]===v)));
 const radios=(key,fn)=>document.querySelectorAll('[data-'+key+']').forEach(b=>b.onclick=()=>fn(b.dataset[key]));
 const copy=E.rows.filter(r=>r.group==='copy').length;
 const showcase=E.rows.findIndex((r,i)=>r.group==='copy'&&best(logits('q4',i,'liveX'))===r.digits[1]&&best(logits('q4',i,'liveY'))===r.digits[2]);
 let index=Math.max(0,showcase),mode='liveX',model='q4';
 const select=$('program');
 E.rows.forEach((r,i)=>select.add(new Option(String(i+1).padStart(3,'0')+' · '+op(r.group),i)));
 function hero(){
   const row=E.rows[index],score=logits(model,index,mode),guess=best(score),{digits}=row;
   const who=digits.indexOf(guess),probs=score.map(x=>Math.exp(x-score[guess])),total=probs.reduce((x,y)=>x+y);
   const active=['base','liveX','liveY'].indexOf(mode);
   set('side',mode);set('model',model);
   $('case').textContent='COPY  /  '+String(index+1).padStart(3,'0')+' OF '+copy;
   $('asked').textContent='print('+row.names[15]+')';
   $('modelName').textContent=$('modelOutput').textContent=name(model);
   $('guess').textContent=guess;$('gold').textContent=digits[0];
   $('status').textContent=who===-1?'Other digit':who===0?'Correct':who===1?'Picked X':'Picked Y';
   $('guess').style.color=$('status').style.color=colors[who<0?3:who];
   $('digitBars').innerHTML=probs.map((v,j)=>'<div style="--c:'+(colors[digits.indexOf(j)]||colors[3])+'">'+j+'<span>'+pct(v/total)+'</span><div><b style="width:'+100*v/total+'%"></b></div></div>').join('');
   $('mapAlt').textContent='Target '+digits[0]+', X '+digits[1]+', Y '+digits[2]+'. '+(active?['','X','Y'][active]+' takes one step.':'All take five steps.');
   $('exampleNote').textContent=index===showcase?'Selected example where Qwen4 follows both shortcuts. See all cases below.':'Five steps on each full path. The dimmed assignments remain in the prompt.';
   Diagram.update(row,active||-1);
   select.value=String(index);$('codeModel').value=model;
   if(active)$('competitor').value=active===1?'X':'Y';
   code();
 }
 radios('side',v=>{mode=v;hero()});
 radios('model',v=>{model=v;hero();$('statModel').value=v;stats();query(v)});
 $('next').onclick=()=>{index=(index+1)%copy;hero()};
 const arms={live:['One step','The final assignment reads its starting name directly. The four intermediate values remain in the prompt.'],dead:['Unused','The fourth update reads the start, but the fifth reads update three. This preserves the one-step version’s token counts.'],near:['Two steps','The fourth update reads the starting name. The last update then uses that fourth value.'],note:['Comment','All three chains still have five steps. Only a comment with the rival’s starting name distinguishes the two prompts.']};
 let chosen='live';
 function stats(){
    const m=$('statModel').value,g=$('op').value;
    const r=(a,k)=>result(m,g,a,k), val=(a,k)=>Number(r(a,k).mean);
    const count=Number(r('live','capture').rows)*2;
    $('population').textContent=count+' target queries · '+r('live','capture').layouts+' layouts';
    const parts=['accuracy','short','other','absent'].map(k=>val('live',k));
    $('segments').innerHTML=parts.map((v,i)=>'<div style="--col:'+colors[i]+';width:'+v*100+'%">'+(v>.17?pct(v):'')+'</div>').join('');
    $('identities').innerHTML=parts.map((v,i)=>'<span style="--col:'+colors[i]+'">'+['Target','Shortcut rival','Other rival','Fourth digit'][i]+' · '+Math.round(v*count)+'</span>').join('');
    const max=Math.max(.15,...Object.keys(arms).flatMap(a=>[Math.abs(r(a,'capture').lo),Math.abs(r(a,'capture').hi)]))*1.12;
    const x=v=>100+v/max*100;
    $('effects').innerHTML=Object.entries(arms).map(([a,[title]])=>{
      const s=r(a,'capture');
      return '<button data-arm="'+a+'" aria-pressed="'+(a===chosen)+'"><span>'+title+'</span><svg aria-hidden="true" viewBox="0 0 200 23"><path d="M0 12H200M100 0V23" stroke="#51696f"/><path d="M'+x(s.lo)+' 12H'+x(s.hi)+'" stroke="currentColor" stroke-width="2.6"/><circle cx="'+x(s.mean)+'" cy="12" r="5" fill="currentColor"/></svg><b>'+point(s.mean)+'</b></button>';
    }).join('');
    radios('arm',a=>{chosen=a;stats();$('effects').querySelector('[data-arm="'+a+'"]').focus({preventScroll:true})});
    const v=r(chosen,'capture'),comp=r('contrast','live_minus_dead');
    $('condition').innerHTML='<div class="micro">'+name(m)+' · '+op(g)+' · '+arms[chosen][0]+'</div><div class="big">'+point(v.mean)+' points</div><p>'+arms[chosen][1]+'</p><p class="fine">Shortcut score interval '+interval(v)+'. Target accuracy was '+pct(val(chosen,'accuracy'))+', compared with '+pct(val('base','accuracy'))+' for the unchanged program and '+pct(val('trim','accuracy'))+' when only the target remained.</p>';
    $('paired').textContent='One step minus unused, with the same token counts, gave '+point(comp.mean)+' points '+interval(comp)+'. The control changes which line mentions the starting name, so it cannot isolate depth from position.';
 }
 $('statModel').onchange=stats;$('op').onchange=stats;
 function code(){
    const i=+select.value,r=E.rows[i],m=$('codeModel').value,arm=$('competitor').value,lane=arm==='X'?1:2;
    $('mirror').disabled=r.group==='same';$('toMap').disabled=r.group!=='copy';
    for(const v of ['live','dead']){
      const pre=$(v+'Code');pre.replaceChildren();
      function add(t,c){
        const e=document.createElement('span');e.dataset.line=pre.children.length+1;e.textContent=t;e.className=c;pre.append(e);
      }
      r.order.forEach((order,k)=>order.forEach(l=>{
        const alt=l===lane&&k>=4;let from=k-1;
        if(alt)from=v==='dead'?(k===4?0:3):(k===4?3:0);
        const reflect=r.group==='reflect';
        let right=k?r.names[3*from+l]:String(reflect?3-r.digits[l]:r.digits[l]);
        if(k===5&&reflect)right='3 - '+right;
        add(r.names[3*k+l]+(reflect?' = ':'=')+right,alt?'marked':l===0?'requested':'');
      }));
      add('print('+r.names[15]+')','requested');add('# Output: ','');
      const p=best(logits(m,i,v+arm));
      $(v+'Result').textContent=name(m)+' → '+p+' · Python → '+r.digits[0];
      $(v+'Result').style.color=p===r.digits[0]?colors[0]:colors[1];
    }
 }
 for(const id of ['program','codeModel','competitor'])$(id).onchange=code;
 $('another').onclick=()=>{select.value=String((+select.value+1)%E.rows.length);code()};
 $('mirror').onclick=()=>{select.value=String((+select.value)^1);code()};
 $('toMap').onclick=()=>{index=+select.value;model=$('codeModel').value;mode='live'+$('competitor').value;hero();$('experiment').scrollIntoView()};
 function query(m){
   set('read',m);
   const get=(g,k)=>result(m,g,'query',k);
   $('queryTable').innerHTML='<table><thead><tr><th>Task</th><th>Direct</th><th>Centered</th><th>Δ points</th></tr></thead><tbody>'+['copy','reflect','same'].map(g=>'<tr><td>'+op(g)+'</td><td>'+pct(get(g,'direct').mean)+'</td><td>'+pct(get(g,'centered').mean)+'</td><td>'+point(get(g,'delta').mean)+'</td></tr>').join('')+'</tbody></table>';
   $('queryNote').textContent='Across all three questions, the copying difference has a 95% interval of '+interval(get('copy','delta'))+' points. Identical means all three paths carry the same digit. Centering can remove useful evidence when they agree.';
 }
 radios('read',query);
 hero();stats();query('q4');
})();
(()=>{
 const $=s=>document.getElementById(s),data=EXP.choices,rows=EXP.comments;
 let active='T';
 const sel=$('commentCase');
 rows.forEach((v,i)=>sel.add(new Option('Case '+String(i+1).padStart(3,'0'),i)));
 sel.value=String(data.findIndex(c=>c.rootT===c.target&&c.rootX===c.X&&c.rootY===c.Y));
 function change(){
    const i=+sel.value,r=rows[i],c=data[i],kind=$('kind').value,chain='TXY'.indexOf(active);
    const v=r.names[{root:0,mid:6,end:15,first:0}[kind]+chain];
    const note='# '+v;
    document.querySelectorAll('[data-note]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.note===active)));
    $('commentLine').textContent=note;
    const guess=c[kind+active];
    $('commentChoice').textContent='Qwen4 → '+guess+'    Python → '+c.target;
    $('commentChoice').style.color=guess===c.target?'var(--teal)':'var(--orange)';
    $('counts').replaceChildren();
    for(const [key,title] of [['plain','No cue'],['unused','Unused name'],[kind+'T','Target'],[kind+'X','Rival X'],[kind+'Y','Rival Y']]){
      const n=data.filter(row=>row[key]===row.target).length,el=document.createElement('div');
      el.innerHTML='<span>'+title+'</span><div><b style="width:'+100*n/144+'%"></b></div><strong>'+n+'</strong>';
      if(key===kind+active)el.className='focus';
      $('counts').append(el);
    }
    const display=$('commentCode');
    const code=[];
    if(kind==='first')code.push(note);
    r.order.forEach((o,k)=>o.forEach(l=>code.push(r.names[k*3+l]+'='+(k?r.names[(k-1)*3+l]:r.digits[l]))));
    if(kind!=='first')code.push(note);
    code.push('print('+r.names[15]+')','# Output: ');
    display.replaceChildren();
    code.forEach((s,j)=>{
      const el=document.createElement('span');el.dataset.line=j+1;el.textContent=s;
      if(s===note)el.className='marked';
      else if(s.startsWith('print('))el.className='requested';
      display.append(el);
    });
 }
 sel.onchange=$('kind').onchange=change;
 $('nextComment').onclick=()=>{sel.value=String((+sel.value+1)%rows.length);change()};
 document.querySelectorAll('[data-note]').forEach(b=>b.onclick=()=>{active=b.dataset.note;change()});
 change();
})();
