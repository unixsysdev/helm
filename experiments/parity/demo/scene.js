'use strict';
window.scene=(()=>{
const canvas=document.getElementById('tree'),c=canvas.getContext('2d',{alpha:true}),control=document.getElementById('motion');
let w=0,h=0,sc=1,D=1,start,rot=0,time=0,base=0,path=[],nodes=[],segments=[],cloud=[],layers=[],visible=true,dirty=true;
const tau=Math.PI*2,cos=Math.cos,sin=Math.sin,media=window.matchMedia('(prefers-reduced-motion: reduce)');
let play=!media.matches,tx=0,last=0;
const mint='#dcff86',peach='#ff977e',ice='#a8b5fe';
function rgba(hex,a){return 'rgba('+parseInt(hex.slice(1,3),16)+','+parseInt(hex.slice(3,5),16)+','+parseInt(hex.slice(5,7),16)+','+a+')'}
function project(p){
 let x=p[0]*cos(rot)-p[2]*sin(rot),z=p[2]*cos(rot)+p[0]*sin(rot),y=p[1],s=5/(5.2-.34*z);
 return [w*.5+x*sc*s,h*.439+(y*.945+z*.245)*sc*s,z,s];
}
function size(){
 const r=canvas.getBoundingClientRect();D=Math.min(2,devicePixelRatio||1);w=r.width;h=r.height;
 canvas.width=w*D;canvas.height=h*D;sc=Math.min(w/2.63,h/2.15);
 c.setTransform(D,0,0,D,0,0);dirty=true;
}
function build(side,bit){
 base=bit;path=[];nodes=[];segments=[];cloud=[];layers=[];
 let seed=80971;const rnd=()=>((seed=seed*16807%2147483647)/2147483647);
 const n=side.length;
 function star(p,v,leaf){nodes.push({p,v,leaf})}
 function fork(parent,t,a,len,depth){
  let dir=a+(rnd()-.5)*.24;
  let p=[parent[0]+len*cos(dir),parent[1]+len*(.08+rnd()*.48),parent[2]+len*sin(dir)];
  if(Math.abs(p[0])>1.17)p[0]*=.89;
  star(p,t,typeof t==='number');segments.push([parent,p]);
  if(Array.isArray(t)){
   fork(p,t[1],dir-.96,len*.72,depth+1);
   fork(p,t[2],dir+.86,len*.72,depth+1);
  }
 }
 for(let i=0;i<=n;i++){
  const a=-1.05+i*1.93,rad=(i===0?.12:.35)+i*.012;
  const p=[cos(a)*rad,-.79+1.53*i/n,sin(a)*rad];path.push(p);
  const orient=(p[0]>0?1:-1);
  if(i<n)fork(p,side[i].tree,orient<0?Math.PI+.2:(i%2?.1:-.42),.34+rnd()*.12,0);
  layers.push({p,r:.47+.36*sin(Math.PI*i/n)+rnd()*.18,y:p[1],a,op:i<n?side[i].op:-1});
 }
 for(let j=0;j<3200;j++){
  const u=rnd(),b=rnd()*tau,r=.45+.5*sin(u*Math.PI)+.3*(rnd()-.5);
  cloud.push([cos(b)*r,-.91+u*1.84+.07*sin(2*b+u*8),sin(b)*r,.5+rnd()*.7,.1+rnd()*.6]);
 }
 dirty=true;
}
function glow(x,y,r,col,a){
 let g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,rgba(col,a));g.addColorStop(.4,rgba(col,a*.39));g.addColorStop(1,rgba(col,0));c.fillStyle=g;c.fillRect(x-r,y-r,2*r,2*r);
}
function dot(x,y,r,col){c.beginPath();c.arc(x,y,r,0,tau);c.fillStyle=col;c.fill()}
function link(a,b,col,r=1){c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.lineWidth=r;c.strokeStyle=col;c.stroke()}
function ring(y,r,b,e,alpha,col,width,warp=0){
 c.beginPath();
 for(let i=0;i<=96;i++){
  let a=b+(e-b)*i/96;
  const p=project([cos(a)*r,y+warp*sin(a*3+time*.4),sin(a)*r]);i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]);
 }
 c.strokeStyle=rgba(col,alpha);c.lineWidth=width;c.stroke();
}
function trajectory(t,offset=0,f=0){
 const idx=Math.max(0,Math.min(path.length-2,Math.floor(t))),u=t-idx;
 const p=path[idx],q=path[idx+1],m=Math.sin(u*Math.PI),a=-1.05+t*1.93;
 return project([p[0]+(q[0]-p[0])*u+m*(.141*cos(a)+offset*cos(f+u*3)),p[1]+(q[1]-p[1])*u+m*offset*sin(f),p[2]+(q[2]-p[2])*u+m*(.141*sin(a)+offset*sin(f+u*3))]);
}
function draw(){
 c.clearRect(0,0,w,h);const n=path.length-1,small=w<510;
 if(n<1)return;
 const tone=n%2?peach:mint;
 glow(w*.51,h*.43,sc*1.08,'#435dd9',.2);
 for(let j=0;j<cloud.length;j++){
  const a=cloud[j],p=project(a);c.fillStyle=j%13?'#b3baff':'#f3f8ff';c.globalAlpha=a[4]*(.49+.32*sin(time*1.2+j))*(.62+.2*p[2]);c.fillRect(p[0],p[1],a[3],a[3]);
 }
 c.globalAlpha=1;
 for(const [j,l] of layers.entries()){
  ring(l.y,l.r,0,tau,.21,ice,.7);
  for(let k=0;k<8;k++)ring(l.y+(k-4)*.009,l.r+k*.006,l.a+.04*time,l.a+tau+.04*time,.06,ice,.55,.033);
  ring(l.y,l.r,l.a+time*.1,l.a+1.64+time*.1,.6,ice,1.1);
  for(let i=0;i<80;i++){
   let a=tau*i/80;
   const p=project([cos(a)*l.r,l.y,sin(a)*l.r]),q=project([cos(a)*(l.r+(i%5?.011:.032)),l.y,sin(a)*(l.r+(i%5?.011:.032))]);
   link(p,q,rgba(ice,i%5?.28:.65),.9);
  }
 }
 for(const [j,s] of segments.entries()){
  const a=project(s[0]),b=project(s[1]);link(a,b,'#798fe0',1.25);
  for(let k=0;k<3;k++){
   let u=(time*.25+k/3+j*.26)%1;dot(a[0]*u+b[0]*(1-u),a[1]*u+b[1]*(1-u),1.2,'#b1bafe');
  }
 }
 for(const ob of nodes){
  let [x,y,z,s]=project(ob.p),r=(ob.leaf?4.1:6)*s*(small?.8:1);
  glow(x,y,r*4,'#718aff',.5);dot(x,y,r+1,'#c9d6ff');dot(x,y,r,'#27346e');dot(x-r*.16,y-r*.2,r*.57,ob.leaf?'#aab8f9':'#6e8eff');
 }
 for(let i=0;i<n;i++){
  for(let j=-1;j<12;j++){
   c.beginPath();
   for(let k=0;k<=26;k++){
    const t=i+k/26,p=trajectory(t,j<0?0:.026+.013*sin(j+time),j*.65+time);
    if(k===0)c.moveTo(p[0],p[1]);else c.lineTo(p[0],p[1]);
   }
   c.strokeStyle=rgba(tone,j<0?.94:.24);c.lineWidth=j<0?2.8:.9;
   if(j===-1){c.shadowBlur=15;c.shadowColor=tone}c.stroke();c.shadowBlur=0;
  }
  let f=(time*.64+i*.13)%1,p=trajectory(i+1-f);
  glow(...p.slice(0,2),18,tone,.9);dot(p[0],p[1],2,'#fff');
 }
 for(let i=n;i>=0;i--){
  const [x,y,z,s]=project(path[i]),r=(i===0||i===n?1.18:1)*s*Math.min(22,Math.max(14,sc*.092)),mismatch=(n-i)%2,clr=mismatch?peach:mint;
  glow(x,y,r*2.7,clr,.37);
  const g=c.createRadialGradient(x-r*.4,y-r*.5,.1,x,y,r*1.16);
  g.addColorStop(0,'#ffffff');g.addColorStop(.35,clr);g.addColorStop(.75,clr);g.addColorStop(.92,'#657252');g.addColorStop(1,'#243646');
  dot(x,y,r,g);
  c.lineWidth=1;c.strokeStyle=rgba(clr,.7);c.beginPath();c.arc(x,y,r+4,0,tau);c.stroke();
  c.fillStyle='#101420';c.font='bold '+Math.round(r*1.15)+'px Plex,monospace';c.textAlign='center';c.textBaseline='middle';c.fillText(String((base+n-i)%2),x,y+1);
  if(i===1){
   const sign=x>w*.5?-1:1, begin=x+sign*(r+6),end=begin+sign*(small?13:24);
   const name=layers[i].op?'PICK RIGHT':'PICK LEFT';
   link([begin,y],[end,y],rgba(ice,.93));
   c.font=(small?'10':'12')+'px Plex,monospace';c.textAlign=sign<0?'right':'left';c.fillStyle='#eeeeff';
   c.shadowColor='#080a15';c.shadowBlur=6;c.fillText(name,end+sign*5,y);c.shadowBlur=0;
  }
  if(i===n||i===0){
   const dir=x>w*.5?-1:1, begin=x+dir*(r+6),end=begin+dir*(small?16:34);
   link([begin,y],[end,y],rgba(clr,.83));
   c.font=(small?'10':'12')+'px Plex,monospace';c.fillStyle=clr;c.textAlign=dir<0?'right':'left';c.shadowColor='#080a15';c.shadowBlur=6;c.fillText(i===0?'ROOT':'LEAF',end+dir*6,y);c.shadowBlur=0;
  }
 }
}
function tick(t){
 if(t-last>32&&visible&&!document.hidden&&(dirty||play)){
  time+=play?Math.min(.07,(t-last)/1000):0;last=t;rot=tx+.20*sin(time*.45);draw();dirty=false;
 }
 requestAnimationFrame(tick);
}
function pause(){control.textContent=play?'Ⅱ Pause':'▷ Play';control.setAttribute('aria-label',play?'Pause motion':'Play motion')}
control.onclick=()=>{play=!play;pause()};
canvas.onpointerdown=e=>{start=[e.clientX,tx];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(start){tx=start[1]+(e.clientX-start[0])*.009;dirty=true}};
canvas.onlostpointercapture=canvas.onpointerup=canvas.onpointercancel=()=>{start=null};
canvas.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){tx+=e.key==='ArrowLeft'?-.21:.21;dirty=true;e.preventDefault()}};
new ResizeObserver(size).observe(canvas);new IntersectionObserver(es=>{visible=es[0].isIntersecting;dirty=true}).observe(canvas);
document.fonts.ready.then(()=>{dirty=true});pause();size();requestAnimationFrame(tick);
return {update:build};
})();
