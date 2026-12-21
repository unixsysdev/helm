'use strict';
window.Tracer=(()=>{
 const $=i=>document.getElementById(i),canvas=$('canvas'),ctx=canvas.getContext('2d'),stage=$('program');
 const ink=['#75ddff','#ffb36b'],motion=$('motion');
 let W,H,t=0,last=0,item,dots=[],lanes=[],active=-1,visible=true,dirty=true,playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
 const sin=Math.sin,cos=Math.cos,pi=Math.PI,TAU=2*pi;
 function parse(r){
  const map={},list=r.code.split('\n').map((code,i)=>{
   const [key,rhs]=code.split('=').map(x=>x.trim());
   const src=(rhs.match(/\b[a-z]\b/g)||[]).filter(k=>map[k]!=null);
   const p=src.length?map[src[0]]:-1;map[key]=i;
   return {idx:i,code,key,p,lane:-1};
  });
  const result=r.asks.map((key,j)=>{
   const path=[];let i=map[key];
   while(i>=0){path.unshift(i);list[i].lane=j;i=list[i].p}
   return path;
  });
  return {list,result};
 }
 function layout(){
  if(!item||!W)return;
  stage.replaceChildren();let {list,result}=parse(item);const n=item.h+1;
  const dy=(H-94)/(n-.45),top=32,small=W<500;
  function label(msg,x,y,cls,no){
   const el=document.createElement('span');el.className='node '+cls;el.textContent=msg;el.dataset.no=no;
   el.style.left=x+'px';el.style.top=y+'px';stage.append(el);return el
  }
  dots=list.map((u,i)=>{
   const j=Math.floor(i/2),other=list[i^1],side=u.lane>=0?u.lane:other.lane>=0?1-other.lane:i%2;
   let x=W*(.5+(side?1:-1)*(.216+.037*sin(j*1.52+.4)));
   const y=top+j*dy+(i%2?1:-1)*dy*.095;
   const node=label(u.code,x,y,(u.lane<0?'dull':(side?'b':'a')+' highlight'),String(i+1).padStart(2,'0'));
   return {x,y,side,node}
  });
  lanes=result.map((path,j)=>{
   const pts=path.map(i=>dots[i]),x=W*(j?.735:.265),y=H-24;
   const node=label('print('+item.asks[j]+')',x,y,(j?'b':'a')+' output','');
   return [...pts,{x,y,side:j,node}];
  });
  $('source').textContent=item.code+'\n\n# Two separate questions\n'+item.asks.map(n=>'print('+n+')').join('\n');
  dirty=true
 }
 function resize(){
  let b=canvas.parentElement.getBoundingClientRect();const ratio=Math.min(2,devicePixelRatio||1);
  W=b.width;H=b.height;canvas.width=W*ratio;canvas.height=H*ratio;ctx.setTransform(ratio,0,0,ratio,0,0);layout()
 }
 function glow(x,y,r,color,v){
  const g=ctx.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,color);g.addColorStop(1,color+'00');ctx.globalAlpha=v;ctx.fillStyle=g;ctx.fillRect(x-r,y-r,r*2,r*2);ctx.globalAlpha=1
 }
 function dot(x,y,r,col,a){
  ctx.fillStyle=col;ctx.globalAlpha=a;ctx.beginPath();ctx.arc(x,y,r,0,TAU);ctx.fill();ctx.globalAlpha=1
 }
 function point(j,i,u,band,phase){
  const a=lanes[j][i],b=lanes[j][i+1],f=sin(pi*u),dir=j?-1:1;
  const v=(i+u)*2.1+t*.32+phase,arc=Math.min(W*.25,Math.max(W*.14,(b.y-a.y)*.86));
  return [a.x*(1-u)+b.x*u+dir*f*(arc+.038*W*sin(v)+band*cos(phase+u*5+t*.4)), a.y*(1-u)+b.y*u+f*band*.5*sin(phase+u*7+t*.4)]
 }
 function draw(){
  ctx.clearRect(0,0,W,H);const unit=Math.min(W,H);
  glow(W*.53,H*.42,unit*.55,'#1b5485',.18);
  for(let i=0;i<1480;i++){
   const k=i*.6642,y=H*(.04+(.92*((i*.618033)%1))),phase=y/H*7+t*.17;
   const x=W*(.5+(.21+.2*sin(k*.114))*cos(k+phase));
   dot(x,y,Math.max(.4,1.05+sin(i)*.45),cos(k+phase)>0?ink[1]:ink[0],.15+.09*sin(t+k))
  }
  for(const [i,n] of dots.entries()){
   if(i%2!==0)continue;
   const y=(n.y+dots[i+1].y)/2;
   ctx.strokeStyle='#6e9fc033';ctx.lineWidth=.8;
   ctx.beginPath();ctx.ellipse(W*.5,y,W*.46,unit*.045,0,0,TAU);ctx.stroke();
   for(let q=0;q<44;q++){
    const a=TAU*q/44+t*.08;
    dot(W*.5+W*.46*cos(a),y+unit*.045*sin(a),q%4?.6:1.4,'#7bb1df',.45)
   }
  }
  for(let j=0;j<2;j++){
   const col=ink[j],pts=lanes[j],intensity=active<0||active===j?1:.22;
   for(let i=0;i<pts.length-1;i++){
    for(let b=0;b<=18;b++){
     ctx.beginPath();ctx.lineWidth=b===0?2.3:.85;ctx.strokeStyle=col;
     for(let q=0;q<=36;q++){
      const a=point(j,i,q/36,b===0?0:unit*(.013+.018*b/18),b===0?0:b*TAU/18);
      if(!q)ctx.moveTo(...a);else ctx.lineTo(...a)
     }
     ctx.globalAlpha=(b===0?.97:.17)*intensity;ctx.shadowBlur=b===0?12:0;ctx.shadowColor=col;ctx.stroke();ctx.shadowBlur=0;ctx.globalAlpha=1;
    }
    const p=point(j,i,(t*.55+i*.153+.41)%1,0,0);
    glow(...p,14,col,.95*intensity);dot(...p,2.4,'#fff',intensity);
    for(let s=0;s<19;s++){const u=(t*.15+s*.17+i*.06)%1;const a=point(j,i,u,unit*.025,s*.71);dot(...a,1.05,col,.67*intensity)}
   }
   for(const p of pts){glow(p.x,p.y,unit*.097,col,.23*intensity);p.node.style.opacity=intensity}
  }
 }
 function frame(now){
  if(visible&&!document.hidden&&!canvas.hidden&&now-last>32&&(playing||dirty)){
   if(playing)t+=Math.min(.07,(now-last)/1000);last=now;draw();dirty=false;
  }
  requestAnimationFrame(frame)
 }
 function mode(raw){
  canvas.hidden=stage.hidden=raw;$('source').hidden=!raw;
  $('picture').setAttribute('aria-pressed',!raw);$('raw').setAttribute('aria-pressed',raw);motion.disabled=raw;dirty=true
 }
 function update(){motion.textContent=playing?'Ⅱ Pause':'▷ Play'}
 motion.onclick=()=>{playing=!playing;update()};update();
 $('raw').onclick=()=>mode(true);$('picture').onclick=()=>mode(false);
 new ResizeObserver(resize).observe($('graph'));new IntersectionObserver(es=>{visible=es[0].isIntersecting;dirty=true}).observe($('graph'));resize();requestAnimationFrame(frame);
 return {parse,set(r){item=r;layout();dirty=true},focus(n){active=n;dirty=true}}
})();
