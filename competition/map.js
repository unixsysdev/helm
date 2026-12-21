'use strict';
const Diagram=(()=>{
 const cv=document.getElementById('canvas'), ctx=cv.getContext('2d'), frame=cv.parentElement;
 const colors=['#68edd9','#ff9b72','#b6a2ff'], tau=2*Math.PI;
 let width=0,height=0,scene=null,angle=0,drag=null,stopped=matchMedia('(prefers-reduced-motion: reduce)').matches,visible=true,frameId=0;
 const setAlpha=(c,a)=>c+Math.round(255*Math.max(0,Math.min(1,a))).toString(16).padStart(2,'0');
 function label(text,x,y,font,color,align='center'){
   ctx.fillStyle=color;ctx.font=font;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(text,x,y);
 }
 function mark(x,y,r,fill,edge=null,lw=1){
   ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.fillStyle=fill;ctx.fill();
   if(edge){ctx.strokeStyle=edge;ctx.lineWidth=lw;ctx.stroke()}
 }
 function glow(x,y,r,c,a){
   const f=ctx.createRadialGradient(x,y,0,x,y,r);f.addColorStop(0,setAlpha(c,a));f.addColorStop(1,setAlpha(c,0));
   mark(x,y,r,f);
 }
 function line(points,c,lw,dash=[]){
   ctx.beginPath();ctx.moveTo(points[0].x,points[0].y);
   for(const p of points.slice(1))ctx.lineTo(p.x,p.y);
   ctx.strokeStyle=c;ctx.lineWidth=lw;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
 }
 function draw(ms){
   if(!scene||!height||!width)return;
   const {row,active}=scene, {names,digits}=row;
   const w=width,h=height,cx=w/2,u=Math.min(1.16,Math.max(.69,w/600)),small=w<445;
   const pad=75*u,side=w*.298,dh=(h-2*pad)/5;
   ctx.clearRect(0,0,w,h);
   const phi=angle+(stopped?0:.048*Math.sin(ms*.00057));
   function project(x,y,z){
     const x1=x*Math.cos(phi)-z*Math.sin(phi),z1=x*Math.sin(phi)+z*Math.cos(phi);
     const f=1/(1-.041*z1);
     return {x:cx+side*x1*f,y:h/2+(y-2.5)*dh*f+z1*12*u,z:z1,f};
   }
   function point(lane,t){
     const a=[Math.PI/2,Math.PI,-.02][lane]+t/5*tau;
     return project(Math.cos(a),t,Math.sin(a));
   }
   function points(fn,count=52){return Array.from({length:count+1},(_,i)=>fn(i/count))}
   glow(cx,h*.47,w*.54,'#247875',.14);
   for(let i=0;i<142;i++){
     const x=w*(.5+.48*Math.sin(i*622.73)),y=h*(.06+.88*((i*.61803399)%1));
     mark(x,y,(i%3)*.26+.32,setAlpha('#8bd9db',.08+.23*(i%9)/9));
   }
   for(let k=0;k<=5;k++){
     const ring=points(t=>project(1.13*Math.cos(t*tau),k,1.13*Math.sin(t*tau)),110);
     line(ring,k===0||k===5?'#49758188':'#3e5a645e',1,[2,4]);
     for(let q=0;q<48;q++){
       const a=q*tau/48,p=project(1.13*Math.cos(a),k,1.13*Math.sin(a));
       mark(p.x,p.y,(q%4?.55:1)*u,'#42636db3');
     }
   }
   const edges=[],nodes=[];
   for(let i=0;i<3;i++){
     const bypass=i===active,c=colors[i];
     for(let k=0;k<=5;k++){
       const p=point(i,k);
       nodes.push({...p,k,i,c,dead:bypass&&k>0&&k<5});
       if(k===0)continue;
       if(!(bypass&&k===5))edges.push({c,dead:bypass,ps:points(t=>point(i,k-1+t)),i,k});
     }
     if(bypass){
       const dir=i===1?-1:1;
       edges.push({c,skip:true,i,k:1,ps:points(t=>project(dir*(1+.49*Math.sin(Math.PI*t)),5*t,.33*Math.sin(Math.PI*t)),112)});
     }
   }
   // Depth-sort short strokes to put the front strand over the rear strand.
   const segments=[];
   for(const e of edges){
     if(e.dead){line(e.ps,setAlpha(e.c,.24),1,[3,5]);continue}
     for(let j=1;j<e.ps.length;j++)segments.push({a:e.ps[j-1],b:e.ps[j],color:e.c,skip:e.skip});
   }
   ctx.lineCap='round';
   for(const e of edges)if(!e.dead){
     line(e.ps,setAlpha(e.c,.045),(e.skip?23:14)*u);
     line(e.ps,setAlpha(e.c,.10),(e.skip?9:6)*u);
   }
   segments.sort((a,b)=>a.a.z-b.a.z);
   for(const s of segments){
     const alpha=s.skip?1:.64+s.a.z*.28;
     line([s.a,s.b],setAlpha(s.color,alpha),(s.skip?3.5:2.1)*s.a.f*u);
   }
   for(const e of edges)if(!e.dead){
     const phase=(ms*.0007+e.i*.28+e.k*.76)%1;
     const ix=Math.floor(phase*(e.ps.length-1)),p=e.ps[ix];
     if(ix>1)line(e.ps.slice(Math.max(0,ix-4),ix+1),setAlpha('#f3ffff',.82),2.3*u);
     glow(p.x,p.y,11*u,e.c,.47);mark(p.x,p.y,2.1*u,'#efffff');
     if(e.skip){
       const v=e.ps[56];
       ctx.save();ctx.translate(v.x+(e.i===1?-12:12)*u,v.y);ctx.rotate(e.i===1?-Math.PI/2:Math.PI/2);
       label('1 STEP',0,0,(small?10:12)+'px Plex',e.c);ctx.restore();
     }
   }
   for(const p of nodes.sort((a,b)=>a.z-b.z)){
     const {x,y,k,i,c,dead}=p;
     const edge=k===0||k===5,r=(edge?19:13)*u*p.f;
     if(!dead)glow(x,y,r*2.7,c,edge?.24:.12);
     const fill=ctx.createRadialGradient(x-r*.4,y-r*.6,0,x,y,r);
     fill.addColorStop(0,setAlpha(c,dead?.12:edge?.82:.35));
     fill.addColorStop(1,'#0b1821');
     mark(x,y,r,'#0b1821');
     mark(x,y,r,fill,setAlpha(c,dead?.3:edge?.96:.62),edge?1.5:1);
     label(edge?String(digits[i]):names[k*3+i],x,y,(edge?Math.max(14,17*u):Math.max(10,12*u))+'px Plex',dead?'#91a7af':'#fff');
     if(k===0)label(['TARGET','X','Y'][i],x,y-r-15*u,Math.max(10,11*u)+'px Plex',c);
     if(k===5)label(i===0?'print('+names[15]+')':names[15+i]+' = '+digits[i],x,y+r+16*u,Math.max(11,13*u)+'px Plex',c);
   }
 }
 let last=0;
 function loop(ms){
    frameId=0;
    if(stopped||!visible)return;
    if(ms-last>31){last=ms;draw(ms)}
    frameId=requestAnimationFrame(loop);
 }
 function kick(){
   draw(stopped?0:performance.now());
   if(!frameId&&visible&&!stopped)frameId=requestAnimationFrame(loop);
 }
 function resize(){
   width=frame.clientWidth;height=frame.clientHeight;
   const d=Math.min(devicePixelRatio||1,2);
   cv.width=Math.round(width*d);cv.height=Math.round(height*d);ctx.setTransform(d,0,0,d,0,0);kick();
 }
 new ResizeObserver(resize).observe(frame);
 new IntersectionObserver(([e])=>{visible=e.isIntersecting;kick()}).observe(frame);
 cv.onpointerdown=e=>{drag=[e.clientX,angle];cv.setPointerCapture(e.pointerId)};
 cv.onpointermove=e=>{if(!drag)return;angle=Math.max(-.51,Math.min(.51,drag[1]+(e.clientX-drag[0])/width*2.6));kick()};
 cv.onlostpointercapture=()=>drag=null;
 document.getElementById('resetView').onclick=()=>{angle=0;kick()};
 const pause=document.getElementById('pause');
 function sync(){pause.textContent=stopped?'▷ Play':'Ⅱ Pause';pause.setAttribute('aria-pressed',String(stopped));kick()}
 pause.onclick=()=>{stopped=!stopped;sync()};
 sync();resize();document.fonts.ready.then(kick);
 return {update:(row,active)=>{scene={row,active};kick()}};
})();
