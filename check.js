
"use strict";

// ============================ UTIL ============================
const $=(id)=>document.getElementById(id);
const clamp=(v,a,b)=>v<a?a:(v>b?b:v);
const lerp=(a,b,t)=>a+(b-a)*t;
const smoothstep=(e0,e1,x)=>{const t=clamp((x-e0)/(e1-e0),0,1);return t*t*(3-2*t);};
const TAU=Math.PI*2;
const MOBILE=(window.matchMedia&&window.matchMedia("(pointer: coarse)").matches)||window.innerWidth<820;
const TS=MOBILE?320:512;
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);
  t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};}
const rng=mulberry32(20261129);
const rr=(a,b)=>a+(b-a)*rng();

// ============================ MATRIX ============================
const M4={
  ident(){return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);},
  mul(a,b,out){
    out=out||new Float32Array(16);
    for(let c=0;c<4;c++){
      for(let r=0;r<4;r++){
        out[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
      }
    }
    return out;
  },
  persp(fov,aspect,near,far){
    const f=1/Math.tan(fov/2), nf=1/(near-far);
    return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  },
  lookAt(eye,center,up){
    let zx=eye[0]-center[0], zy=eye[1]-center[1], zz=eye[2]-center[2];
    let zl=Math.hypot(zx,zy,zz)||1; zx/=zl; zy/=zl; zz/=zl;
    let xx=up[1]*zz-up[2]*zy, xy=up[2]*zx-up[0]*zz, xz=up[0]*zy-up[1]*zx;
    let xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xy/=xl; xz/=xl;
    const yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
    return new Float32Array([
      xx,yx,zx,0,
      xy,yy,zy,0,
      xz,yz,zz,0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
      -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
      -(zx*eye[0]+zy*eye[1]+zz*eye[2]),1]);
  },
  trs(px,py,pz,rx,ry,rz,sx,sy,sz){
    const cx=Math.cos(rx),sxx=Math.sin(rx),cy=Math.cos(ry),syy=Math.sin(ry),cz=Math.cos(rz),szz=Math.sin(rz);
    const m=new Float32Array(16);
    m[0]=cy*cz*sx; m[1]=cy*cz*sy; m[2]=-sz*sx; m[3]=0;
    m[4]=(sxx*syy*cz-cx*szz)*sx; m[5]=(sxx*syy*szz+cx*cz)*sy; m[6]=sxx*cy*sz; m[7]=0;
    m[8]=(cx*syy*cz+sxx*szz)*sx; m[9]=(cx*syy*szz-sxx*cz)*sy; m[10]=cx*cy*sz; m[11]=0;
    m[12]=px; m[13]=py; m[14]=pz; m[15]=1;
    return m;
  },
  trans(px,py,pz){return M4.trs(px,py,pz,0,0,0,1,1,1);},
  rotY(a){return M4.trs(0,0,0,0,a,0,1,1,1);},
  rotX(a){return M4.trs(0,0,0,a,0,0,1,1,1);},
  rotZ(a){return M4.trs(0,0,0,0,0,a,1,1,1);},
  scale(x,y,z){return M4.trs(0,0,0,0,0,0,x,y,z);}
};

// ============================ NOISE (CPU) ============================
function hash2(x,y){
  const s=Math.sin(x*127.1+y*311.7)*43758.5453123;
  return s-Math.floor(s);
}
function vnoise(x,y){
  const xi=Math.floor(x), yi=Math.floor(y);
  const xf=x-xi, yf=y-yi;
  const u=xf*xf*(3-2*xf), v=yf*yf*(3-2*yf);
  const a=hash2(xi,yi), b=hash2(xi+1,yi), c=hash2(xi,yi+1), d=hash2(xi+1,yi+1);
  return a+(b-a)*u+(c-a)*v+(a-b-c+d)*u*v;
}
function fbm(x,y,oct,gain,lac){
  oct=oct||5; gain=gain||0.5; lac=lac||2.0;
  let s=0,a=1,n=0,f=1;
  for(let i=0;i<oct;i++){ s+=a*vnoise(x*f,y*f); n+=a; a*=gain; f*=lac; }
  return s/n;
}
function vnoiseT(x,y,px,py){
  const xi=Math.floor(x), yi=Math.floor(y);
  const xf=x-xi, yf=y-yi;
  const u=xf*xf*(3-2*xf), v=yf*yf*(3-2*yf);
  const w=(i,n)=>((i%n)+n)%n;
  const x0=w(xi,px), x1=w(xi+1,px), y0=w(yi,py), y1=w(yi+1,py);
  const a=hash2(x0,y0), b=hash2(x1,y0), c=hash2(x0,y1), d=hash2(x1,y1);
  return a+(b-a)*u+(c-a)*v+(a-b-c+d)*u*v;
}
function tfbm(u,v,period,oct){
  let s=0,A=0.5,n=0,p=period;
  for(let i=0;i<oct;i++){ s+=A*vnoiseT(u*p,v*p,p,p); n+=A; A*=0.5; p*=2; }
  return s/n;
}

// ============================ WORLD HEIGHT ============================
const WATER_Y=-3.3;
const BEACON={x:6,z:2};
function heightAt(x,z){
  const r=Math.hypot(x,z);
  let h=(fbm(x*0.011+21.3,z*0.011-8.7,5,0.5,2.02)-0.5)*16;
  h+=(fbm(x*0.045-4.1,z*0.045+9.2,4,0.5,2.1)-0.5)*2.4;
  h+=(fbm(x*0.13+7.7,z*0.13-2.2,3,0.55,2.3)-0.5)*0.55;
  const dl=Math.hypot(x+34,z-30)/24;
  const lw=smoothstep(1.55,0.12,dl);
  h=lerp(h,-11.5,lw*0.965);
  const rim=smoothstep(76,118,r);
  const ridge=1-Math.abs(fbm(x*0.021+3.1,z*0.021+8.4,4,0.5,2.05)*2-1);
  h+=rim*(14+ridge*44)*(0.65+0.7*fbm(x*0.03,z*0.03,3,0.5,2.0));
  const ds=Math.hypot(x-6,z-2);
  h=lerp(h,4.6,Math.exp(-(ds*ds)/275));
  const dp=Math.hypot(x+72,z+58);
  h+=Math.exp(-(dp*dp)/300)*13;
  return h;
}
function terrainNormal(x,z,e){
  e=e||0.7;
  const hl=heightAt(x-e,z), hr=heightAt(x+e,z);
  const hd=heightAt(x,z-e), hu=heightAt(x,z+e);
  const nx=hl-hr, ny=2*e, nz=hd-hu;
  const l=Math.hypot(nx,ny,nz)||1;
  return [nx/l,ny/l,nz/l];
}

// ============================ PROCEDURAL TEXTURES ============================
const TEX={};
function drawWrappedBlade(ctx,x,y,len,wid,ang,col,S){
  const dx=Math.cos(ang)*len, dy=Math.sin(ang)*len;
  const cx=x+dx*0.5+Math.cos(ang+1.15)*len*0.16;
  const cy=y+dy*0.5+Math.sin(ang+1.15)*len*0.16;
  ctx.strokeStyle=col; ctx.lineWidth=wid; ctx.lineCap="round";
  const copies=[[0,0]];
  if(x<len) copies.push([S,0]);
  if(x>S-len) copies.push([-S,0]);
  if(y<len) copies.push([0,S]);
  if(y>S-len) copies.push([0,-S]);
  for(let i=0;i<copies.length;i++){
    const ox=copies[i][0], oy=copies[i][1];
    ctx.beginPath();
    ctx.moveTo(x+ox,y+oy);
    ctx.quadraticCurveTo(cx+ox,cy+oy,x+dx+ox,y+dy+oy);
    ctx.stroke();
  }
}

function makeNormalMap(src,strength){
  const S=src.width;
  const sctx=src.getContext("2d");
  const sd=sctx.getImageData(0,0,S,S).data;
  const out=document.createElement("canvas"); out.width=S; out.height=S;
  const octx=out.getContext("2d");
  const img=octx.createImageData(S,S);
  const d=img.data;
  const lum=(x,y)=>{
    x=(x+S)%S; y=(y+S)%S;
    const i=(y*S+x)*4;
    return (sd[i]*0.299+sd[i+1]*0.587+sd[i+2]*0.114)/255;
  };
  for(let y=0;y<S;y++){
    for(let x=0;x<S;x++){
      const dx=(lum(x+1,y)-lum(x-1,y))*strength;
      const dy=(lum(x,y+1)-lum(x,y-1))*strength;
      let nx=-dx, ny=-dy, nz=1;
      const l=Math.hypot(nx,ny,nz)||1;
      const i=(y*S+x)*4;
      d[i]=Math.round((nx/l*0.5+0.5)*255);
      d[i+1]=Math.round((ny/l*0.5+0.5)*255);
      d[i+2]=Math.round((nz/l*0.5+0.5)*255);
      d[i+3]=255;
    }
  }
  octx.putImageData(img,0,0);
  return out;
}

function makeGrassTexture(){
  const S=TS;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  const img=ctx.createImageData(S,S), d=img.data;
  for(let y=0;y<S;y++){
    for(let x=0;x<S;x++){
      const u=x/S, v=y/S;
      const n1=tfbm(u,v,6,5), n2=tfbm(u,v,24,3), n3=tfbm(u,v,64,2);
      const shade=0.62+n1*0.66+(n2-0.5)*0.36+(n3-0.5)*0.2;
      let r=36*shade+8, g=78*shade+16, b=42*shade+13;
      const dry=smoothstep(0.62,0.88,n2);
      r=lerp(r,152,dry*0.4); g=lerp(g,140,dry*0.34); b=lerp(b,74,dry*0.24);
      const i=(y*S+x)*4;
      d[i]=clamp(r,0,255); d[i+1]=clamp(g,0,255); d[i+2]=clamp(b,0,255); d[i+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  for(let i=0;i<3400;i++){
    const x=Math.random()*S, y=Math.random()*S;
    const len=5+Math.random()*20, wid=0.7+Math.random()*1.5;
    const ang=-Math.PI/2+(Math.random()-0.5)*1.15;
    const br=Math.random();
    const col="rgba("+Math.round(52+br*100)+","+Math.round(118+br*82)+","+Math.round(48+br*48)+","+(0.22+br*0.5)+")";
    drawWrappedBlade(ctx,x,y,len,wid,ang,col,S);
  }
  return c;
}

function makeRockTexture(){
  const S=TS;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  const img=ctx.createImageData(S,S), d=img.data;
  for(let y=0;y<S;y++){
    for(let x=0;x<S;x++){
      const u=x/S, v=y/S;
      const n1=tfbm(u,v,5,5), n2=tfbm(u,v,18,4), n3=tfbm(u,v,64,2);
      const crack=Math.pow(1-Math.abs(tfbm(u,v,9,4)*2-1),7);
      let shade=0.5+n1*0.62+(n2-0.5)*0.26+(n3-0.5)*0.14;
      shade*=1-crack*0.55;
      let r=124*shade+18, g=118*shade+17, b=110*shade+17;
      const moss=smoothstep(0.6,0.82,tfbm(u,v,12,3))*0.5;
      r=lerp(r,72,moss); g=lerp(g,92,moss); b=lerp(b,58,moss);
      const i=(y*S+x)*4;
      d[i]=clamp(r,0,255); d[i+1]=clamp(g,0,255); d[i+2]=clamp(b,0,255); d[i+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  for(let i=0;i<900;i++){
    const x=Math.random()*S, y=Math.random()*S;
    ctx.fillStyle="rgba("+Math.round(180+Math.random()*50)+","+Math.round(175+Math.random()*50)+","+Math.round(165+Math.random()*50)+","+(0.05+Math.random()*0.16)+")";
    ctx.beginPath(); ctx.arc(x,y,0.6+Math.random()*2.2,0,TAU); ctx.fill();
  }
  return c;
}

function makeSandTexture(){
  const S=TS;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  const img=ctx.createImageData(S,S), d=img.data;
  for(let y=0;y<S;y++){
    for(let x=0;x<S;x++){
      const u=x/S, v=y/S;
      const n1=tfbm(u,v,8,4), n2=tfbm(u,v,40,2);
      const ripple=0.5+0.5*Math.sin((v*46+tfbm(u,v,4,3)*7)*Math.PI);
      const shade=0.72+n1*0.38+(ripple-0.5)*0.14+(n2-0.5)*0.16;
      const i=(y*S+x)*4;
      d[i]=clamp(206*shade+12,0,255);
      d[i+1]=clamp(184*shade+14,0,255);
      d[i+2]=clamp(140*shade+16,0,255);
      d[i+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  for(let i=0;i<700;i++){
    const x=Math.random()*S, y=Math.random()*S;
    ctx.fillStyle="rgba("+Math.round(120+Math.random()*70)+","+Math.round(112+Math.random()*60)+","+Math.round(96+Math.random()*50)+","+(0.12+Math.random()*0.3)+")";
    ctx.beginPath(); ctx.arc(x,y,0.6+Math.random()*2.6,0,TAU); ctx.fill();
  }
  return c;
}

function makeBarkTexture(){
  const S=MOBILE?192:256;
  const c=document.createElement("canvas"); c.width=S; c.height=S;
  const ctx=c.getContext("2d");
  const img=ctx.createImageData(S,S), d=img.data;
  for(let y=0;y<S;y++){
    for(let x=0;x<S;x++){
      const u=x/S, v=y/S;
      const n1=tfbm(u*0.35,v*2.2,8,4);
      const n2=tfbm(u*1.4,v*5,16,3);
      const ridge=0.5+0.5*Math.sin(u*Math.PI*26+n1*7.5);
      let shade=0.42+n1*0.5+(n2-0.5)*0.22+ridge*0.16;
      const i=(y*S+x)*4;
      d[i]=clamp(96*shade+12,0,255);
      d[i+1]=clamp(76*shade+10,0,255);
      d[i+2]=clamp(54*shade+8,0,255);
      d[i+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  return c;
}

function makeBladeTexture(){
  const S=128;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  for(let i=0;i<11;i++){
    const x=12+Math.random()*104;
    const h=58+Math.random()*66;
    const w=3+Math.random()*5.5;
    const lean=(Math.random()-0.5)*38;
    const g=ctx.createLinearGradient(0,S,0,S-h);
    g.addColorStop(0,"rgba(24,44,24,1)");
    g.addColorStop(0.5,"rgba(58,104,48,1)");
    g.addColorStop(1,"rgba(150,182,104,1)");
    ctx.fillStyle=g;
    ctx.beginPath();
    ctx.moveTo(x-w*0.5,S);
    ctx.quadraticCurveTo(x+lean*0.3-w*0.5,S-h*0.55,x+lean,S-h);
    ctx.quadraticCurveTo(x+lean*0.3+w*0.5,S-h*0.55,x+w*0.5,S);
    ctx.closePath(); ctx.fill();
  }
  return c;
}

function makeGlowTexture(){
  const S=128;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  const g=ctx.createRadialGradient(S/2,S/2,0,S/2,S/2,S/2);
  g.addColorStop(0,"rgba(255,255,255,1)");
  g.addColorStop(0.18,"rgba(210,255,246,0.85)");
  g.addColorStop(0.45,"rgba(120,225,205,0.32)");
  g.addColorStop(1,"rgba(90,200,190,0)");
  ctx.fillStyle=g; ctx.fillRect(0,0,S,S);
  return c;
}

function makeClothTexture(){
  const S=MOBILE?192:256;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  const img=ctx.createImageData(S,S), d=img.data;
  for(let y=0;y<S;y++){
    for(let x=0;x<S;x++){
      const u=x/S, v=y/S;
      const weave=(Math.sin(u*Math.PI*90)*0.5+0.5)*(Math.sin(v*Math.PI*90)*0.5+0.5);
      const n=tfbm(u,v,6,4);
      const shade=0.62+n*0.36+weave*0.09;
      const i=(y*S+x)*4;
      d[i]=clamp(120*shade,0,255);
      d[i+1]=clamp(140*shade,0,255);
      d[i+2]=clamp(150*shade,0,255);
      d[i+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  return c;
}

// ============================ WEBGL SETUP ============================
const canvas=$("gl");
const gl=canvas.getContext("webgl2",{antialias:false,alpha:false,depth:true,stencil:false,powerPreference:"high-performance",preserveDrawingBuffer:false});
if(!gl){
  $("titleInner").innerHTML="<h1 style=\"font-size:34px\">WebGL2 tidak tersedia</h1><p style=\"margin-top:20px\">Buka game ini di browser modern (Chrome, Edge, Firefox) dengan akselerasi hardware aktif.</p>";
  throw new Error("WebGL2 unavailable");
}
const EXT_FLOAT=gl.getExtension("EXT_color_buffer_float");
const EXT_ANISO=gl.getExtension("EXT_texture_filter_anisotropic");
gl.enable(gl.DEPTH_TEST);
gl.depthFunc(gl.LEQUAL);
gl.disable(gl.CULL_FACE);
gl.clearColor(0.02,0.03,0.05,1);

let VIEW_W=1, VIEW_H=1, DPR=1, RENDER_SCALE=1;
function resize(){
  DPR=Math.min(window.devicePixelRatio||1,MOBILE?1.35:1.75)*RENDER_SCALE;
  VIEW_W=Math.max(2,Math.floor(window.innerWidth*DPR));
  VIEW_H=Math.max(2,Math.floor(window.innerHeight*DPR));
  canvas.width=VIEW_W; canvas.height=VIEW_H;
  canvas.style.width=window.innerWidth+"px";
  canvas.style.height=window.innerHeight+"px";
  gl.viewport(0,0,VIEW_W,VIEW_H);
  if(R && R.scene) buildTargets();
}

function makeProg(vsSrc,fsSrc,name){
  vsSrc=vsSrc.replace(/^\s+/,"");
  fsSrc=fsSrc.replace(/^\s+/,"");
  const vs=gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(vs,vsSrc); gl.compileShader(vs);
  if(!gl.getShaderParameter(vs,gl.COMPILE_STATUS)){
    console.error("VS "+name+"\n"+gl.getShaderInfoLog(vs)+"\n"+vsSrc.split("\n").map((l,i)=>(i+1)+": "+l).join("\n"));
  }
  const fs=gl.createShader(gl.FRAGMENT_SHADER);
  gl.shaderSource(fs,fsSrc); gl.compileShader(fs);
  if(!gl.getShaderParameter(fs,gl.COMPILE_STATUS)){
    console.error("FS "+name+"\n"+gl.getShaderInfoLog(fs)+"\n"+fsSrc.split("\n").map((l,i)=>(i+1)+": "+l).join("\n"));
  }
  const p=gl.createProgram();
  gl.attachShader(p,vs); gl.attachShader(p,fs); gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS)) console.error("LINK "+name+"\n"+gl.getProgramInfoLog(p));
  const cache=Object.create(null);
  return {
    p:p, name:name,
    use(){ gl.useProgram(p); return this; },
    u(n){ if(!(n in cache)) cache[n]=gl.getUniformLocation(p,n); return cache[n]; }
  };
}
function texFromCanvas(c,repeat){
  const t=gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,t);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,c);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,repeat?gl.REPEAT:gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,repeat?gl.REPEAT:gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  if(EXT_ANISO){
    const max=gl.getParameter(EXT_ANISO.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
    gl.texParameterf(gl.TEXTURE_2D,EXT_ANISO.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(8,max));
  }
  return t;
}

// ============================ TEXTURE ASSETS ============================
const grassCanvas=makeGrassTexture();
const rockCanvas=makeRockTexture();
const sandCanvas=makeSandTexture();
const barkCanvas=makeBarkTexture();
const clothCanvas=makeClothTexture();
const bladeCanvas=makeBladeTexture();
const glowCanvas=makeGlowTexture();

TEX.grass=texFromCanvas(grassCanvas,true);
TEX.grassN=texFromCanvas(makeNormalMap(grassCanvas,2.2),true);
TEX.rock=texFromCanvas(rockCanvas,true);
TEX.rockN=texFromCanvas(makeNormalMap(rockCanvas,3.0),true);
TEX.sand=texFromCanvas(sandCanvas,true);
TEX.sandN=texFromCanvas(makeNormalMap(sandCanvas,1.6),true);
TEX.bark=texFromCanvas(barkCanvas,true);
TEX.cloth=texFromCanvas(clothCanvas,true);
TEX.blade=texFromCanvas(bladeCanvas,false);
TEX.glow=texFromCanvas(glowCanvas,false);

// ============================ SHADER CHUNKS ============================
const GLSL_NOISE=`
float hash21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float noise2(vec2 p){
  vec2 i=floor(p), f=fract(p); vec2 u=f*f*(3.0-2.0*f);
  return mix(mix(hash21(i),hash21(i+vec2(1.0,0.0)),u.x),
             mix(hash21(i+vec2(0.0,1.0)),hash21(i+vec2(1.0,1.0)),u.x),u.y);
}
float fbm2(vec2 p){
  float s=0.0, a=0.5;
  for(int i=0;i<5;i++){ s+=a*noise2(p); p=p*2.03+vec2(11.3,7.7); a*=0.5; }
  return s;
}
float fbm3(vec2 p){
  float s=0.0, a=0.5;
  for(int i=0;i<3;i++){ s+=a*noise2(p); p=p*2.11+vec2(5.2,9.1); a*=0.5; }
  return s;
}
`;

const GLSL_SKY=`
uniform vec3 uSun;
vec3 skyGradient(vec3 d){
  float y=clamp(d.y,-0.10,1.0);
  vec3 zen=vec3(0.024,0.060,0.160);
  vec3 mid=vec3(0.110,0.230,0.450);
  vec3 hor=vec3(0.620,0.430,0.380);
  vec3 col=mix(hor,mid,smoothstep(-0.02,0.30,y));
  col=mix(col,zen,smoothstep(0.24,0.92,y));
  float sd=max(dot(d,uSun),0.0);
  col+=vec3(1.0,0.48,0.18)*pow(sd,7.0)*0.55;
  col+=vec3(1.0,0.76,0.40)*pow(sd,110.0)*0.75;
  col+=vec3(1.0,0.96,0.86)*smoothstep(0.9990,0.9997,sd)*7.0;
  return col;
}
vec3 fogColor(vec3 d){
  float t=clamp(d.y*1.7+0.20,0.0,1.0);
  return mix(vec3(0.760,0.630,0.530), vec3(0.300,0.430,0.620), smoothstep(0.0,0.85,t));
}
`;

// ============================ SKY PROGRAM ============================
const skyProg=makeProg(`
#version 300 es
precision highp float;
out vec2 vUV;
void main(){
  vec2 p=vec2(float((gl_VertexID<<1)&2), float(gl_VertexID&2));
  vUV=p;
  gl_Position=vec4(p*2.0-1.0, 0.999999, 1.0);
}
`,`
#version 300 es
precision highp float;
in vec2 vUV;
out vec4 outColor;
uniform vec2 uRes;
uniform vec3 uCam;
uniform vec3 uFwd;
uniform vec3 uRight;
uniform vec3 uUp;
uniform float uTanHalf;
uniform float uAspect;
uniform float uTime;
uniform float uAurora;
uniform float uLight;
${GLSL_NOISE}
${GLSL_SKY}

float cloudField(vec2 p, float t){
  float c=fbm2(p*0.85+vec2(t*0.010,t*0.004));
  float d=fbm2(p*2.4-vec2(t*0.020,t*0.006));
  c=mix(c, c*(0.55+d*1.1), 0.45);
  return clamp(c,0.0,1.0);
}

void main(){
  vec2 ndc=gl_FragCoord.xy/uRes*2.0-1.0;
  vec3 dir=normalize(uFwd + uRight*ndc.x*uAspect*uTanHalf + uUp*ndc.y*uTanHalf);
  vec3 col=skyGradient(dir);

  // stars
  float starMask=smoothstep(0.10,0.55,dir.y)*(0.35+0.65*uAurora);
  vec2 sp=dir.xz/max(dir.y,0.12);
  float star=smoothstep(0.9965,1.0,hash21(floor(sp*95.0)));
  star+=smoothstep(0.9985,1.0,hash21(floor(sp*190.0)))*1.5;
  col+=vec3(0.78,0.86,1.0)*star*starMask*0.9;

  // moon
  vec3 moonDir=normalize(vec3(-0.55,0.42,0.62));
  float md=max(dot(dir,moonDir),0.0);
  col+=vec3(0.72,0.82,1.0)*pow(md,90.0)*0.32;
  col+=vec3(1.0,1.0,0.98)*smoothstep(0.9993,0.99965,md)*2.4;

  // clouds
  if(dir.y>0.005){
    vec2 cp=dir.xz/(dir.y+0.16)*1.35;
    float c=cloudField(cp*1.1,uTime);
    float dens=smoothstep(0.50,0.82,c)*smoothstep(0.0,0.16,dir.y);
    vec3 cloudLit=vec3(0.30,0.33,0.43);
    float sd=max(dot(dir,uSun),0.0);
    cloudLit=mix(cloudLit, vec3(1.0,0.80,0.62), pow(sd,2.5)*0.95+0.10);
    cloudLit+=vec3(0.55,0.30,0.14)*pow(sd,10.0)*0.9;
    float shade=smoothstep(0.40,0.95,fbm3(cp*3.3+vec2(uTime*0.02,0.0)));
    cloudLit*=0.72+shade*0.55;
    col=mix(col,cloudLit,dens*0.88);
  }

  // aurora
  if(uAurora>0.002){
    float band=0.0;
    for(int i=0;i<3;i++){
      float fi=float(i);
      float yy=0.30+fi*0.13;
      float w=sin(dir.x*4.0+uTime*0.16+fi*1.7)*0.10+sin(dir.z*5.5-uTime*0.12+fi*2.3)*0.06;
      float b=smoothstep(0.16,0.0,abs(dir.y-yy-w*0.35));
      b*=0.55+0.45*sin(dir.x*12.0+dir.z*9.0+uTime*0.55+fi*2.0);
      band+=b*(0.55+0.45*sin(fi*2.1+uTime*0.3));
    }
    vec3 ac=vec3(0.18,1.0,0.72);
    col+=ac*band*uAurora*0.85*smoothstep(0.02,0.3,dir.y);
  }

  col*=uLight;
  col+=pow(1.0-abs(dot(dir,normalize(vec3(0.0,0.35,0.0)))),8.0)*0.02;
  outColor=vec4(col,1.0);
}
`,"sky");

// ============================ TERRAIN PROGRAM ============================
const terrainProg=makeProg(`
#version 300 es
precision highp float;
in vec3 aPos; in vec3 aNormal; in vec3 aCol; in float aAO;
uniform mat4 uVP;
out vec3 vPos; out vec3 vN; out vec3 vCol; out float vAO;
void main(){
  vPos=aPos; vN=aNormal; vCol=aCol; vAO=aAO;
  gl_Position=uVP*vec4(aPos,1.0);
}
`,`
#version 300 es
precision highp float;
in vec3 vPos; in vec3 vN; in vec3 vCol; in float vAO;
out vec4 outColor;
uniform sampler2D uGrass,uRock,uSand,uGrassN,uRockN,uSandN;
uniform vec3 uCam;
uniform float uTime;
${GLSL_NOISE}
${GLSL_SKY}

void main(){
  vec3 N=normalize(vN);
  vec3 wp=vPos;
  float slope=1.0-clamp(N.y,0.0,1.0);
  float h=wp.y;
  vec2 uvG=wp.xz*0.070;
  vec2 uvR=wp.xz*0.030;
  vec2 uvS=wp.xz*0.135;

  vec3 g1=texture(uGrass,uvG).rgb;
  vec3 g2=texture(uGrass,uvG*3.9).rgb;
  vec3 grass=g1*(0.72+g2.g*0.85);
  vec3 rock=texture(uRock,uvR).rgb;
  vec3 rock2=texture(uRock,uvR*3.3).rgb;
  rock*=0.78+rock2.g*0.55;
  vec3 sand=texture(uSand,uvS).rgb;
  sand*=0.82+texture(uSand,uvS*2.7).g*0.45;

  float wSand=smoothstep(2.4,-1.4,h)*smoothstep(0.42,0.06,slope);
  wSand*=smoothstep(-8.0,-4.0,h);
  float wRock=clamp(smoothstep(0.28,0.60,slope)+smoothstep(19.0,31.0,h)*0.85,0.0,1.0);
  float wSnow=smoothstep(30.0,40.0,h)*smoothstep(0.62,0.30,slope);
  wRock*=1.0-wSnow;
  float wGrass=max(0.0,1.0-wSand-wRock-wSnow);

  vec3 albedo=grass*wGrass+rock*wRock+sand*wSand+vec3(0.88,0.92,0.98)*wSnow;
  albedo*=vCol;

  // detail normal mapping
  vec3 dpx=dFdx(wp), dpy=dFdy(wp);
  vec3 T=normalize(dpx+vec3(0.0001,0.0,0.0));
  vec3 B=normalize(cross(N,T));
  mat3 TBN=mat3(T,B,N);
  vec3 nG=texture(uGrassN,uvG).xyz*2.0-1.0;
  vec3 nR=texture(uRockN,uvR).xyz*2.0-1.0;
  vec3 nS=texture(uSandN,uvS).xyz*2.0-1.0;
  vec3 nmix=nG*wGrass+nR*wRock+nS*wSand;
  nmix.xy*=0.85;
  vec3 Np=normalize(TBN*nmix);
  N=normalize(mix(N,Np,0.80));

  // cloud shadows
  float cl=fbm2(wp.xz*0.0026+vec2(uTime*0.0045,uTime*0.0022));
  float cloudShade=mix(0.52,1.0,smoothstep(0.34,0.72,cl));

  vec3 L=normalize(uSun);
  float ndl=max(dot(N,L),0.0);
  vec3 sunCol=vec3(1.0,0.78,0.54)*2.35;
  vec3 amb=mix(vec3(0.150,0.165,0.150), vec3(0.380,0.470,0.640), N.y*0.5+0.5);
  vec3 col=albedo*(sunCol*ndl*cloudShade*1.05+amb)*vAO;

  // mossy rim light on slopes
  float rim=pow(1.0-max(dot(N,normalize(uCam-wp)),0.0),3.0);
  col+=vec3(0.22,0.34,0.24)*rim*0.10*smoothstep(0.1,0.6,wGrass);

  // wet sand sheen
  vec3 H=normalize(L+normalize(uCam-wp));
  float spec=pow(max(dot(N,H),0.0),48.0);
  col+=sunCol*spec*wSand*0.32;

  // small flowers / light specks
  float speck=step(0.9993,hash21(floor(wp.xz*7.0)));
  col+=vec3(0.95,0.92,0.60)*speck*wGrass*0.35;

  float dist=length(wp-uCam);
  float fog=1.0-exp(-pow(dist*0.0064,2.3));
  vec3 vd=normalize(wp-uCam);
  vec3 fc=fogColor(vd);
  col=mix(col,fc,clamp(fog,0.0,0.96));
  col+=sunCol*pow(max(dot(vd,uSun),0.0),6.0)*0.03;
  outColor=vec4(col,1.0);
}
`,"terrain");

// ============================ WATER PROGRAM ============================
const waterProg=makeProg(`
#version 300 es
precision highp float;
in vec3 aPos; in vec2 aUv;
uniform mat4 uVP;
uniform float uTime;
out vec3 vPos; out vec2 vUv;
void main(){
  vec3 p=aPos;
  p.y+=sin(p.x*0.7+uTime*1.3)*0.035+sin(p.z*0.55-uTime*1.7)*0.045;
  vPos=p; vUv=aUv;
  gl_Position=uVP*vec4(p,1.0);
}
`,`
#version 300 es
precision highp float;
in vec3 vPos; in vec2 vUv;
out vec4 outColor;
uniform sampler2D uDepth;
uniform vec3 uCam;
uniform float uTime;
uniform vec2 uLakeMin;
uniform vec2 uLakeSize;
${GLSL_NOISE}
${GLSL_SKY}

float waterH(vec2 p,float t){
  return fbm2(p*0.55+vec2(t*0.06,t*0.035))*0.7+fbm3(p*2.4-vec2(t*0.13,0.0))*0.3;
}

void main(){
  vec2 p=vPos.xz;
  float e=0.28;
  float hC=waterH(p,uTime);
  float hX=waterH(p+vec2(e,0.0),uTime);
  float hZ=waterH(p+vec2(0.0,e),uTime);
  vec3 N=normalize(vec3((hC-hX)*7.5,1.0,(hC-hZ)*7.5));

  vec2 du=(p-uLakeMin)/uLakeSize;
  float depth=texture(uDepth,du).r*14.0;

  vec3 V=normalize(uCam-vPos);
  vec3 R=reflect(-V,N);
  R.y=abs(R.y)*0.75+0.04;
  vec3 skyR=skyGradient(normalize(R));
  float fres=pow(1.0-clamp(dot(N,V),0.0,1.0),4.0);

  vec3 shallow=vec3(0.16,0.42,0.36);
  vec3 deep=vec3(0.012,0.055,0.095);
  vec3 waterCol=mix(shallow,deep,smoothstep(0.6,7.0,depth));
  vec3 col=mix(waterCol,skyR,clamp(fres*0.95+0.06,0.0,1.0));

  vec3 L=normalize(uSun);
  vec3 H=normalize(L+V);
  float spec=pow(max(dot(N,H),0.0),220.0);
  col+=vec3(1.0,0.90,0.72)*spec*2.6;
  col+=vec3(1.0,0.95,0.85)*pow(max(dot(N,H),0.0),18.0)*0.10;

  float foam=smoothstep(0.75,0.02,depth);
  float fn=fbm2(p*1.9+vec2(uTime*0.25,-uTime*0.18));
  foam*=smoothstep(0.35,0.72,fn);
  col=mix(col,vec3(0.82,0.90,0.86),foam*0.55);

  float alpha=mix(0.70,0.965,smoothstep(0.2,5.0,depth));
  alpha=clamp(max(alpha,fres*0.92),0.0,1.0);
  alpha=max(alpha,foam*0.8);

  float dist=length(vPos-uCam);
  float fog=1.0-exp(-pow(dist*0.0062,2.3));
  col=mix(col,fogColor(normalize(vPos-uCam)),clamp(fog,0.0,0.92));
  outColor=vec4(col,alpha);
}
`,"water");

// ============================ PROP PROGRAM ============================
const propProg=makeProg(`
#version 300 es
precision highp float;
in vec3 aPos; in vec3 aNormal; in vec3 aColor; in vec2 aUv; in float aSway;
uniform mat4 uVP; uniform mat4 uModel; uniform float uTime;
out vec3 vPos; out vec3 vN; out vec3 vCol; out vec2 vUv; out float vSway;
void main(){
  vec4 wp=uModel*vec4(aPos,1.0);
  float s=aSway*(0.06+0.045*sin(uTime*1.6+wp.x*0.4+wp.z*0.3));
  wp.x+=s*sin(uTime*1.25+wp.z*0.45);
  wp.z+=s*cos(uTime*1.05+wp.x*0.5);
  vPos=wp.xyz;
  vN=normalize(mat3(uModel)*aNormal);
  vCol=aColor; vUv=aUv; vSway=aSway;
  gl_Position=uVP*wp;
}
`,`
#version 300 es
precision highp float;
in vec3 vPos; in vec3 vN; in vec3 vCol; in vec2 vUv; in float vSway;
out vec4 outColor;
uniform sampler2D uTex;
uniform float uUseTex;
uniform vec3 uTint;
uniform vec3 uCam;
uniform float uTime;
uniform float uEmissive;
uniform float uFogMul;
${GLSL_NOISE}
${GLSL_SKY}

void main(){
  vec3 N=normalize(vN);
  vec3 albedo=vCol*uTint;
  if(uUseTex>0.5){
    vec3 tx=texture(uTex,vUv).rgb;
    albedo*=tx*1.35;
  }
  vec3 L=normalize(uSun);
  vec3 V=normalize(uCam-vPos);
  float ndl=max(dot(N,L),0.0);
  float wrap=clamp((dot(N,L)+0.35)/1.35,0.0,1.0);
  float leaf=smoothstep(0.35,0.95,vSway);
  float diff=mix(ndl,wrap,leaf);
  vec3 sunCol=vec3(1.0,0.80,0.56)*2.0;
  vec3 amb=mix(vec3(0.10,0.11,0.09),vec3(0.24,0.33,0.48),N.y*0.5+0.5);
  vec3 col=albedo*(sunCol*diff*0.95+amb);
  float back=pow(max(dot(-V,L),0.0),3.0);
  col+=albedo*vec3(0.55,0.75,0.30)*back*leaf*0.45;
  float fres=pow(1.0-max(dot(N,V),0.0),3.0);
  col+=vec3(0.35,0.55,0.62)*fres*0.18;
  col+=albedo*uEmissive;
  float dist=length(vPos-uCam);
  float fog=1.0-exp(-pow(dist*0.0062,2.3));
  col=mix(col,fogColor(normalize(vPos-uCam)),clamp(fog*uFogMul,0.0,0.95));
  outColor=vec4(col,1.0);
}
`,"prop");

// ============================ GRASS BLADE PROGRAM ============================
const grassProg=makeProg(`
#version 300 es
precision highp float;
in vec3 aPos; in vec3 aColor; in vec2 aUv; in float aSway;
uniform mat4 uVP; uniform float uTime; uniform vec3 uCam;
out vec3 vPos; out vec3 vCol; out vec2 vUv; out float vSway;
void main(){
  vec3 p=aPos;
  float w=sin(uTime*2.1+p.x*0.55+p.z*0.43)*0.16*aSway;
  w+=sin(uTime*3.3+p.z*0.9)*0.05*aSway;
  p.x+=w*0.9;
  p.z+=w*0.6;
  p.y-=abs(w)*0.22;
  vPos=p; vCol=aColor; vUv=aUv; vSway=aSway;
  gl_Position=uVP*vec4(p,1.0);
}
`,`
#version 300 es
precision highp float;
in vec3 vPos; in vec3 vCol; in vec2 vUv; in float vSway;
out vec4 outColor;
uniform sampler2D uTex;
uniform vec3 uCam;
uniform float uTime;
${GLSL_NOISE}
${GLSL_SKY}
void main(){
  vec4 tx=texture(uTex,vUv);
  if(tx.a<0.42) discard;
  vec3 albedo=tx.rgb*vCol*1.25;
  vec3 L=normalize(uSun);
  vec3 V=normalize(uCam-vPos);
  float back=pow(max(dot(-V,L),0.0),2.0);
  vec3 amb=mix(vec3(0.10,0.12,0.10),vec3(0.26,0.36,0.46),0.7);
  vec3 col=albedo*(vec3(1.0,0.84,0.60)*0.95*(0.55+0.65*back)+amb);
  float dist=length(vPos-uCam);
  float fade=smoothstep(75.0,26.0,dist);
  float fog=1.0-exp(-pow(dist*0.0075,2.4));
  col=mix(col,fogColor(normalize(vPos-uCam)),clamp(fog,0.0,0.95));
  outColor=vec4(col,fade);
}
`,"grass");

// ============================ SHARD / ENERGY PROGRAM ============================
const shardProg=makeProg(`
#version 300 es
precision highp float;
in vec3 aPos; in vec3 aNormal;
uniform mat4 uVP; uniform mat4 uModel; uniform float uTime;
out vec3 vPos; out vec3 vN;
void main(){
  vec4 wp=uModel*vec4(aPos,1.0);
  vPos=wp.xyz;
  vN=normalize(mat3(uModel)*aNormal);
  gl_Position=uVP*wp;
}
`,`
#version 300 es
precision highp float;
in vec3 vPos; in vec3 vN;
out vec4 outColor;
uniform vec3 uCam;
uniform vec3 uColor;
uniform float uTime;
uniform float uGlow;
uniform float uAlpha;
${GLSL_NOISE}
void main(){
  vec3 N=normalize(vN);
  vec3 V=normalize(uCam-vPos);
  float fres=pow(1.0-max(dot(N,V),0.0),2.2);
  float pulse=0.78+0.22*sin(uTime*2.4);
  float facet=0.5+0.5*sin(vPos.y*22.0+vPos.x*13.0+uTime*3.0);
  vec3 col=uColor*(0.30+fres*1.5)*pulse;
  col+=vec3(1.0,1.0,1.0)*pow(fres,4.0)*1.1;
  col*=0.85+0.30*facet;
  col*=uGlow;
  outColor=vec4(col,uAlpha);
}
`,"shard");

// ============================ PARTICLES PROGRAM ============================
const particleProg=makeProg(`
#version 300 es
precision highp float;
in vec3 aPos; in vec3 aColor; in float aSeed; in float aSize; in float aKind;
uniform mat4 uVP; uniform vec3 uCam; uniform float uTime;
out vec3 vCol; out float vFade;
void main(){
  vec3 p=aPos;
  float t=uTime*0.65+aSeed*6.2831;
  if(aKind<0.5){
    p.x+=sin(t*0.9+aSeed*11.0)*1.1;
    p.y+=sin(t*0.7+aSeed*5.0)*0.55;
    p.z+=cos(t*0.8+aSeed*7.0)*1.1;
  } else {
    p.y+=mod(uTime*0.30+aSeed*7.0,1.0)*2.2;
    p.x+=sin(t*0.5+aSeed*3.0)*0.6;
    p.z+=cos(t*0.4+aSeed*9.0)*0.6;
  }
  vec4 wp=uVP*vec4(p,1.0);
  gl_Position=wp;
  float dist=max(length(p-uCam),0.8);
  gl_PointSize=clamp(aSize*(150.0/dist),1.5,26.0);
  vCol=aColor;
  vFade=smoothstep(0.4,3.0,dist)*smoothstep(90.0,40.0,dist)*(0.55+0.45*sin(t*2.0));
}
`,`
#version 300 es
precision highp float;
in vec3 vCol; in float vFade;
out vec4 outColor;
void main(){
  vec2 c=gl_PointCoord-0.5;
  float d=length(c);
  float a=smoothstep(0.5,0.02,d);
  a*=a;
  outColor=vec4(vCol,a*vFade*0.8);
}
`,"particles");

// ============================ SHADOW BLOB PROGRAM ============================
const blobProg=makeProg(`
#version 300 es
precision highp float;
in vec2 aPos; in vec2 aUv;
uniform mat4 uVP; uniform mat4 uModel;
out vec2 vUv;
void main(){
  vUv=aUv;
  gl_Position=uVP*uModel*vec4(aPos,0.0,1.0);
}
`,`
#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform float uStrength;
void main(){
  float d=length(vUv-0.5)*2.0;
  float a=smoothstep(1.0,0.15,d)*uStrength;
  outColor=vec4(0.02,0.03,0.03,a);
}
`,"blob");

// ============================ POST PROGRAMS ============================
const brightProg=makeProg(`
#version 300 es
precision highp float;
out vec2 vUv;
void main(){
  vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
  vUv=p;
  gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}
`,`
#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uTex;
uniform float uThresh;
void main(){
  vec3 c=texture(uTex,vUv).rgb;
  float l=dot(c,vec3(0.299,0.587,0.114));
  float k=max(0.0,l-uThresh)/max(l,0.0001);
  outColor=vec4(c*k,1.0);
}
`,"bright");

const blurProg=makeProg(`
#version 300 es
precision highp float;
out vec2 vUv;
void main(){
  vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
  vUv=p;
  gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}
`,`
#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uTex;
uniform vec2 uDir;
uniform vec2 uTexel;
void main(){
  vec2 o=uDir*uTexel;
  vec3 c=texture(uTex,vUv).rgb*0.2270270270;
  c+=texture(uTex,vUv+o*1.3846153846).rgb*0.3162162162;
  c+=texture(uTex,vUv-o*1.3846153846).rgb*0.3162162162;
  c+=texture(uTex,vUv+o*3.2307692308).rgb*0.0702702703;
  c+=texture(uTex,vUv-o*3.2307692308).rgb*0.0702702703;
  outColor=vec4(c,1.0);
}
`,"blur");

const compositeProg=makeProg(`
#version 300 es
precision highp float;
out vec2 vUv;
void main(){
  vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
  vUv=p;
  gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}
`,`
#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform vec2 uRes;
uniform float uTime;
uniform float uExposure;
uniform float uBloomAmt;
uniform float uVignette;
uniform float uGrain;
uniform float uChroma;
${GLSL_NOISE}
vec3 aces(vec3 x){
  return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0,1.0);
}
void main(){
  vec2 uv=vUv*0.5+0.5;
  vec2 d=uv-0.5;
  float ca=uChroma*(0.0012+dot(d,d)*0.006);
  vec3 scene;
  scene.r=texture(uScene,uv+vec2(ca,0.0)).r;
  scene.g=texture(uScene,uv).g;
  scene.b=texture(uScene,uv-vec2(ca,0.0)).b;
  vec3 bloom=texture(uBloom,uv).rgb;
  vec3 col=scene+bloom*uBloomAmt;
  col=aces(col*uExposure);
  col=pow(col,vec3(0.4545));
  float v=smoothstep(0.98,0.30,length(d)*1.35);
  col*=mix(1.0,v,uVignette);
  col+=vec3(0.010,0.014,0.020)*(1.0-v);
  float g=hash21(gl_FragCoord.xy+fract(uTime)*vec2(37.0,17.0));
  col+=(g-0.5)*uGrain;
  outColor=vec4(col,1.0);
}
`,"composite");

// ============================ RENDER TARGETS ============================
const R={};
const dummyVAO=gl.createVertexArray();

function makeFBO(w,h,depth){
  const tex=gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,tex);
  const internal=EXT_FLOAT?gl.RGBA16F:gl.RGBA8;
  const type=EXT_FLOAT?gl.HALF_FLOAT:gl.UNSIGNED_BYTE;
  gl.texImage2D(gl.TEXTURE_2D,0,internal,w,h,0,gl.RGBA,type,null);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  const fb=gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);
  let rb=null;
  if(depth){
    rb=gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER,rb);
    gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,rb);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  return {fb:fb,tex:tex,rb:rb,w:w,h:h};
}

function freeFBO(f){
  if(!f) return;
  gl.deleteTexture(f.tex);
  gl.deleteFramebuffer(f.fb);
  if(f.rb) gl.deleteRenderbuffer(f.rb);
}

function buildTargets(){
  freeFBO(R.scene); freeFBO(R.bright); freeFBO(R.bloomA); freeFBO(R.bloomB);
  R.scene=makeFBO(VIEW_W,VIEW_H,true);
  const bw=Math.max(1,Math.floor(VIEW_W/4));
  const bh=Math.max(1,Math.floor(VIEW_H/4));
  R.bright=makeFBO(bw,bh,false);
  R.bloomA=makeFBO(bw,bh,false);
  R.bloomB=makeFBO(bw,bh,false);
}

// ============================ MESH PRIMITIVES ============================
const PROP_STRIDE=12;
function pv(a,x,y,z,nx,ny,nz,r,g,b,u,v,sw){
  a.push(x,y,z,nx,ny,nz,r,g,b,u,v,sw);
}
function pushQuad(a,p0,p1,p2,p3,col,uvs,sway,ref){
  let ax=p1[0]-p0[0], ay=p1[1]-p0[1], az=p1[2]-p0[2];
  let bx=p3[0]-p0[0], by=p3[1]-p0[1], bz=p3[2]-p0[2];
  let nx=ay*bz-az*by, ny=az*bx-ax*bz, nz=ax*by-ay*bx;
  let l=Math.hypot(nx,ny,nz)||1; nx/=l; ny/=l; nz/=l;
  if(ref){
    const dx=p0[0]-ref[0], dy=p0[1]-ref[1], dz=p0[2]-ref[2];
    if(nx*dx+ny*dy+nz*dz<0){ nx=-nx; ny=-ny; nz=-nz; }
  }
  pv(a,p0[0],p0[1],p0[2],nx,ny,nz,col[0],col[1],col[2],uvs[0][0],uvs[0][1],sway);
  pv(a,p1[0],p1[1],p1[2],nx,ny,nz,col[0],col[1],col[2],uvs[1][0],uvs[1][1],sway);
  pv(a,p2[0],p2[1],p2[2],nx,ny,nz,col[0],col[1],col[2],uvs[2][0],uvs[2][1],sway);
  pv(a,p0[0],p0[1],p0[2],nx,ny,nz,col[0],col[1],col[2],uvs[0][0],uvs[0][1],sway);
  pv(a,p2[0],p2[1],p2[2],nx,ny,nz,col[0],col[1],col[2],uvs[2][0],uvs[2][1],sway);
  pv(a,p3[0],p3[1],p3[2],nx,ny,nz,col[0],col[1],col[2],uvs[3][0],uvs[3][1],sway);
}

function pushBox(a,cx,cy,cz,hx,hy,hz,col,sway,uvScale){
  const u=uvScale||1;
  const P=(x,y,z)=>[cx+x,cy+y,cz+z];
  const uvs=[[0,0],[u,0],[u,u],[0,u]];
  const ref=[cx,cy,cz];
  pushQuad(a,P(-hx,-hy,hz),P(hx,-hy,hz),P(hx,hy,hz),P(-hx,hy,hz),col,uvs,sway,ref);
  pushQuad(a,P(hx,-hy,-hz),P(-hx,-hy,-hz),P(-hx,hy,-hz),P(hx,hy,-hz),col,uvs,sway,ref);
  pushQuad(a,P(hx,-hy,hz),P(hx,-hy,-hz),P(hx,hy,-hz),P(hx,hy,hz),col,uvs,sway,ref);
  pushQuad(a,P(-hx,-hy,-hz),P(-hx,-hy,hz),P(-hx,hy,hz),P(-hx,hy,-hz),col,uvs,sway,ref);
  pushQuad(a,P(-hx,hy,hz),P(hx,hy,hz),P(hx,hy,-hz),P(-hx,hy,-hz),col,uvs,sway,ref);
  pushQuad(a,P(-hx,-hy,-hz),P(hx,-hy,-hz),P(hx,-hy,hz),P(-hx,-hy,hz),col,uvs,sway,ref);
}

function pushSphere(a,cx,cy,cz,rx,ry,rz,segs,rings,col,sway,uvRepeat,noiseAmt,seed){
  uvRepeat=uvRepeat||1;
  noiseAmt=noiseAmt||0;
  seed=seed||0;
  const ref=[cx,cy,cz];
  for(let j=0;j<rings;j++){
    const v0=j/rings, v1=(j+1)/rings;
    const p0=Math.PI*v0, p1=Math.PI*v1;
    for(let i=0;i<segs;i++){
      const u0=i/segs, u1=(i+1)/segs;
      const a0=TAU*u0, a1=TAU*u1;
      const pt=(ph,th)=>{
        const rr2=1+noiseAmt*(vnoise(Math.cos(th)*2.1+seed,Math.sin(th)*2.1+ph*3.0)-0.5);
        return [cx+Math.sin(ph)*Math.cos(th)*rx*rr2, cy+Math.cos(ph)*ry*rr2, cz+Math.sin(ph)*Math.sin(th)*rz*rr2];
      };
      const A=pt(p0,a0), B=pt(p0,a1), C=pt(p1,a1), D=pt(p1,a0);
      pushQuad(a,A,B,C,D,col,[[u0*uvRepeat,v0*uvRepeat],[u1*uvRepeat,v0*uvRepeat],[u1*uvRepeat,v1*uvRepeat],[u0*uvRepeat,v1*uvRepeat]],sway,ref);
    }
  }
}

function pushCone(a,cx,cy,cz,rBottom,rTop,h,segs,col,sway,uvRepeat){
  uvRepeat=uvRepeat||1;
  const ref=[cx,cy+h*0.5,cz];
  for(let i=0;i<segs;i++){
    const a0=TAU*i/segs, a1=TAU*(i+1)/segs;
    const c0=Math.cos(a0), s0=Math.sin(a0), c1=Math.cos(a1), s1=Math.sin(a1);
    const A=[cx+c0*rBottom,cy,cz+s0*rBottom];
    const B=[cx+c1*rBottom,cy,cz+s1*rBottom];
    const C=[cx+c1*rTop,cy+h,cz+s1*rTop];
    const D=[cx+c0*rTop,cy+h,cz+s0*rTop];
    const u0=i/segs, u1=(i+1)/segs;
    pushQuad(a,A,B,C,D,col,[[u0*uvRepeat,0],[u1*uvRepeat,0],[u1*uvRepeat,uvRepeat],[u0*uvRepeat,uvRepeat]],sway,ref);
  }
}

function pushCylinder(a,cx,cy,cz,r,h,segs,col,sway,uvRepeat){
  pushCone(a,cx,cy,cz,r,r,h,segs,col,sway,uvRepeat);
}

// ============================ LEAF TEXTURE ============================
function makeLeafTexture(){
  const S=MOBILE?192:256;
  const c=document.createElement("canvas"); c.width=c.height=S;
  const ctx=c.getContext("2d");
  ctx.fillStyle="#1d2c17"; ctx.fillRect(0,0,S,S);
  for(let i=0;i<420;i++){
    const x=Math.random()*S, y=Math.random()*S;
    const rx=3+Math.random()*11, ry=rx*(0.45+Math.random()*0.6);
    const rot=Math.random()*TAU;
    const g=0.55+Math.random()*0.55;
    ctx.fillStyle="rgba("+Math.round(36*g+16)+","+Math.round(88*g+22)+","+Math.round(30*g+12)+","+(0.6+Math.random()*0.4)+")";
    ctx.save(); ctx.translate(x,y); ctx.rotate(rot);
    ctx.beginPath(); ctx.ellipse(0,0,rx,ry,0,0,TAU); ctx.fill();
    ctx.strokeStyle="rgba("+Math.round(120*g)+","+Math.round(170*g)+","+Math.round(90*g)+",0.18)";
    ctx.lineWidth=0.7; ctx.beginPath(); ctx.moveTo(-rx,0); ctx.lineTo(rx,0); ctx.stroke();
    ctx.restore();
  }
  for(let i=0;i<160;i++){
    const x=Math.random()*S, y=Math.random()*S;
    ctx.fillStyle="rgba("+Math.round(150+Math.random()*60)+","+Math.round(190+Math.random()*50)+","+Math.round(110+Math.random()*40)+","+(0.06+Math.random()*0.16)+")";
    ctx.beginPath(); ctx.arc(x,y,1+Math.random()*3.5,0,TAU); ctx.fill();
  }
  return c;
}
const leafCanvas=makeLeafTexture();
TEX.leaf=texFromCanvas(leafCanvas,true);

// ============================ TERRAIN MESH ============================
const TERRAIN={size:240,n:MOBILE?168:220};
TERRAIN.step=TERRAIN.size/TERRAIN.n;
TERRAIN.half=TERRAIN.size/2;

function buildTerrain(){
  const N=TERRAIN.n, step=TERRAIN.step, half=TERRAIN.half;
  const VN=(N+1)*(N+1);
  const hs=new Float32Array(VN);
  for(let j=0;j<=N;j++){
    const z=-half+j*step;
    for(let i=0;i<=N;i++){
      hs[j*(N+1)+i]=heightAt(-half+i*step,z);
    }
  }
  const data=new Float32Array(VN*10);
  let k=0;
  for(let j=0;j<=N;j++){
    const z=-half+j*step;
    for(let i=0;i<=N;i++){
      const x=-half+i*step;
      const idx=j*(N+1)+i;
      const h=hs[idx];
      const hl=hs[j*(N+1)+Math.max(0,i-1)], hr=hs[j*(N+1)+Math.min(N,i+1)];
      const hd=hs[Math.max(0,j-1)*(N+1)+i], hu=hs[Math.min(N,j+1)*(N+1)+i];
      let nx=hl-hr, ny=2*step, nz=hd-hu;
      let l=Math.hypot(nx,ny,nz)||1;
      nx/=l; ny/=l; nz/=l;
      const h2=hs[j*(N+1)+Math.max(0,i-2)], h3=hs[j*(N+1)+Math.min(N,i+2)];
      const h4=hs[Math.max(0,j-2)*(N+1)+i], h5=hs[Math.min(N,j+2)*(N+1)+i];
      const avg=(h2+h3+h4+h5)*0.25;
      let ao=clamp(0.76+(h-avg)*0.10,0.5,1.0);
      const nA=fbm(x*0.021+5.3,z*0.021-3.7,4,0.5,2.0);
      const nB=fbm(x*0.09-2.2,z*0.09+6.1,3,0.5,2.1);
      let tint=0.90+nA*0.24+(nB-0.5)*0.10;
      let cr=tint*1.02, cg=tint*1.04, cb=tint*0.92;
      if(h<-1.0){ const w=smoothstep(-1.0,-5.0,h); cr=lerp(cr,0.86,w); cg=lerp(cg,0.92,w); cb=lerp(cb,0.88,w); }
      if(h>24){ const w=smoothstep(24,40,h); cr=lerp(cr,1.02,w); cg=lerp(cg,1.03,w); cb=lerp(cb,1.08,w); }
      data[k++]=x; data[k++]=h; data[k++]=z;
      data[k++]=nx; data[k++]=ny; data[k++]=nz;
      data[k++]=cr; data[k++]=cg; data[k++]=cb;
      data[k++]=ao;
    }
  }
  const idx=new Uint32Array(N*N*6);
  let q=0;
  for(let j=0;j<N;j++){
    for(let i=0;i<N;i++){
      const a0=j*(N+1)+i, a1=a0+1, a2=a0+(N+1), a3=a2+1;
      idx[q++]=a0; idx[q++]=a2; idx[q++]=a1;
      idx[q++]=a1; idx[q++]=a2; idx[q++]=a3;
    }
  }
  return {verts:data,index:idx,count:idx.length};
}

// ============================ WATER ============================
const LAKE={minX:-82,minZ:-18,size:96};

function buildWaterMesh(){
  const N=MOBILE?40:56;
  const verts=new Float32Array((N+1)*(N+1)*5);
  let k=0;
  for(let j=0;j<=N;j++){
    for(let i=0;i<=N;i++){
      const u=i/N, v=j/N;
      const x=LAKE.minX+u*LAKE.size;
      const z=LAKE.minZ+v*LAKE.size;
      verts[k++]=x; verts[k++]=WATER_Y; verts[k++]=z;
      verts[k++]=u; verts[k++]=v;
    }
  }
  const idx=new Uint32Array(N*N*6);
  let q=0;
  for(let j=0;j<N;j++){
    for(let i=0;i<N;i++){
      const a0=j*(N+1)+i, a1=a0+1, a2=a0+(N+1), a3=a2+1;
      idx[q++]=a0; idx[q++]=a2; idx[q++]=a1;
      idx[q++]=a1; idx[q++]=a2; idx[q++]=a3;
    }
  }
  return {verts:verts,index:idx,count:idx.length};
}

function buildDepthTexture(){
  const S=128;
  const data=new Uint8Array(S*S*4);
  for(let j=0;j<S;j++){
    for(let i=0;i<S;i++){
      const x=LAKE.minX+((i+0.5)/S)*LAKE.size;
      const z=LAKE.minZ+((j+0.5)/S)*LAKE.size;
      const h=heightAt(x,z);
      const d=clamp((WATER_Y-h)/14.0,0,1);
      const o=(j*S+i)*4;
      data[o]=Math.round(d*255);
      data[o+1]=Math.round(d*255);
      data[o+2]=Math.round(d*255);
      data[o+3]=255;
    }
  }
  const t=gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,S,S,0,gl.RGBA,gl.UNSIGNED_BYTE,data);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  return t;
}

// ============================ TREES / ROCKS / GRASS ============================
const WORLD={trees:[],rocks:[],grass:[]};

function pushTree(trunk,leaves,x,z,seed){
  const gy=heightAt(x,z);
  const pine=rng()<0.42;
  const th=pine?6.0+rr(0,4.4):4.6+rr(0,2.6);
  const tr=0.18+rr(0,0.16);
  const barkCol=[0.86,0.80,0.74];
  pushCone(trunk,x,gy-0.6,z,tr*1.5,tr*0.75,th+1.1,7,barkCol,0.03,3.0);
  if(pine){
    const layers=4;
    for(let k=0;k<layers;k++){
      const t=k/layers;
      const cy=gy+th*0.42+t*th*0.50;
      const rad=2.05-t*1.35+rr(-0.15,0.15);
      const hgt=2.0-t*0.55;
      const g=0.72+rr(-0.12,0.14);
      pushCone(leaves,x,cy,z,rad,0.06,hgt,9,[0.42*g,0.86*g,0.44*g],0.30+t*0.42,1.4);
    }
  } else {
    const blobs=3+Math.floor(rr(0,3));
    for(let k=0;k<blobs;k++){
      const bx=x+rr(-1.05,1.05), bz=z+rr(-1.05,1.05);
      const by=gy+th+rr(-0.2,1.0);
      const r=1.05+rr(0,0.95);
      const g=0.78+rr(-0.16,0.18);
      pushSphere(leaves,bx,by,bz,r,r*0.86,r,7,5,[0.44*g,0.88*g,0.42*g],0.35,1.1,0.25,seed+k*1.7);
    }
  }
  WORLD.trees.push({x:x,z:z,r:tr*1.6});
}

function pushRock(a,x,z,seed){
  const gy=heightAt(x,z);
  const s=0.5+rr(0,1.5);
  const g=0.72+rr(-0.14,0.18);
  pushSphere(a,x,gy+s*0.35,z,s*1.5,s*0.95,s*1.25,7,5,[0.78*g,0.77*g,0.74*g],0,1.4,0.35,seed);
  if(rng()<0.4){
    pushSphere(a,x+rr(-1.2,1.2),gy+s*0.15,z+rr(-1.2,1.2),s*0.7,s*0.5,s*0.6,6,4,[0.74*g,0.73*g,0.70*g],0,1.0,0.3,seed+3.1);
  }
}

function pushGrassPatch(a,x,z,tint){
  const gy=heightAt(x,z);
  const h=0.42+rr(0,0.55);
  const w=0.42+rr(0,0.25);
  const ang=rr(0,TAU);
  for(let k=0;k<2;k++){
    const ca=Math.cos(ang+k*Math.PI*0.5), sa=Math.sin(ang+k*Math.PI*0.5);
    const dx=ca*w*0.5, dz=sa*w*0.5;
    const lean=rr(-0.16,0.16);
    const A=[x-dx,gy,z-dz], B=[x+dx,gy,z+dz];
    const C=[x+dx+lean,h+gy,z+dz], D=[x-dx+lean,h+gy,z-dz];
    const col=[tint[0],tint[1],tint[2]];
    const q=(p,uv,sw)=>{
      a.push(p[0],p[1],p[2],col[0],col[1],col[2],uv[0],uv[1],sw);
    };
    q(A,[0,0],0); q(B,[1,0],0); q(C,[1,1],1);
    q(A,[0,0],0); q(C,[1,1],1); q(D,[0,1],1);
  }
}

// ============================ SPRITE PROGRAM ============================
const spriteProg=makeProg(`
#version 300 es
precision highp float;
in vec2 aPos; in vec2 aUv;
uniform mat4 uVP;
uniform vec3 uCenter;
uniform vec3 uRight;
uniform vec3 uUp;
uniform float uSize;
out vec2 vUv;
void main(){
  vUv=aUv;
  vec3 p=uCenter+(uRight*aPos.x+uUp*aPos.y)*uSize;
  gl_Position=uVP*vec4(p,1.0);
}
`,`
#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uTex;
uniform vec3 uColor;
uniform float uIntensity;
void main(){
  vec4 t=texture(uTex,vUv);
  outColor=vec4(uColor*t.rgb,t.a*uIntensity);
}
`,"sprite");

// ============================ MESH ASSETS ============================
function pushTri(a,p0,p1,p2,nx,ny,nz,col,uv0,uv1,uv2,sway){
  pv(a,p0[0],p0[1],p0[2],nx,ny,nz,col[0],col[1],col[2],uv0[0],uv0[1],sway);
  pv(a,p1[0],p1[1],p1[2],nx,ny,nz,col[0],col[1],col[2],uv1[0],uv1[1],sway);
  pv(a,p2[0],p2[1],p2[2],nx,ny,nz,col[0],col[1],col[2],uv2[0],uv2[1],sway);
}

function buildShardMesh(){
  const a=[];
  const top=[0,1,0], bot=[0,-1,0];
  const ring=[[1,0,0],[0,0,1],[-1,0,0],[0,0,-1]];
  const col=[0.55,0.95,0.9];
  for(let i=0;i<4;i++){
    const A=ring[i], B=ring[(i+1)%4];
    const t1=[A[0]-top[0],A[1]-top[1],A[2]-top[2]], t2=[B[0]-top[0],B[1]-top[1],B[2]-top[2]];
    let nx=t1[1]*t2[2]-t1[2]*t2[1], ny=t1[2]*t2[0]-t1[0]*t2[2], nz=t1[0]*t2[1]-t1[1]*t2[0];
    let l=Math.hypot(nx,ny,nz)||1; nx/=l; ny/=l; nz/=l;
    if(nx*top[0]+ny*top[1]+nz*top[2]<0){ nx=-nx; ny=-ny; nz=-nz; }
    pushTri(a,top,A,B,nx,ny,nz,col,[0.5,1],[0,0],[1,0],0);
    const C=ring[(i+1)%4], D=ring[i];
    const b1=[C[0]-bot[0],C[1]-bot[1],C[2]-bot[2]], b2=[D[0]-bot[0],D[1]-bot[1],D[2]-bot[2]];
    let mx=b1[1]*b2[2]-b1[2]*b2[1], my=b1[2]*b2[0]-b1[0]*b2[2], mz=b1[0]*b2[1]-b1[1]*b2[0];
    l=Math.hypot(mx,my,mz)||1; mx/=l; my/=l; mz/=l;
    if(mx*bot[0]+my*bot[1]+mz*bot[2]<0){ mx=-mx; my=-my; mz=-mz; }
    pushTri(a,bot,C,D,mx,my,mz,col,[0.5,0],[1,1],[0,1],0);
  }
  return a;
}

const SHARD_MESH=buildShardMesh();

function buildBeamMesh(){
  const a=[];
  pushCone(a,0,0,0,0.55,0.30,26,8,[0.5,1.0,0.9],0,1);
  return a;
}
const BEAM_MESH=buildBeamMesh();

function buildPropQuad(){
  const a=[];
  pv(a,-1,-1,0,0,0,1,1,1,1,0,0,0);
  pv(a,1,-1,0,0,0,1,1,1,1,1,0,0);
  pv(a,1,1,0,0,0,1,1,1,1,1,1,0);
  pv(a,-1,-1,0,0,0,1,1,1,1,0,0,0);
  pv(a,1,1,0,0,0,1,1,1,1,1,1,0);
  pv(a,-1,1,0,0,0,1,1,1,1,0,1,0);
  return a;
}

function buildSpriteQuad(){
  return new Float32Array([
    -1,-1, 0,0,
     1,-1, 1,0,
     1, 1, 1,1,
    -1,-1, 0,0,
     1, 1, 1,1,
    -1, 1, 0,1]);
}

function buildBlobQuad(){
  return new Float32Array([
    -0.5,-0.5, 0,0,
     0.5,-0.5, 1,0,
     0.5, 0.5, 1,1,
    -0.5,-0.5, 0,0,
     0.5, 0.5, 1,1,
    -0.5, 0.5, 0,1]);
}

function buildShrine(){
  const a=[];
  const bx=BEACON.x, bz=BEACON.z;
  const gy=heightAt(bx,bz);
  BEACON.y=gy;
  const stone=[0.80,0.78,0.73];
  const dark=[0.62,0.60,0.57];
  pushCylinder(a,bx,gy-0.4,bz,4.6,1.0,20,stone,0,4.0);
  pushCylinder(a,bx,gy+0.55,bz,3.5,0.5,20,dark,0,3.0);
  pushCylinder(a,bx,gy+1.0,bz,2.7,0.35,18,stone,0,3.0);
  for(let i=0;i<4;i++){
    const ang=i/4*TAU+Math.PI*0.25;
    const px=bx+Math.cos(ang)*2.15, pz=bz+Math.sin(ang)*2.15;
    pushBox(a,px,gy+2.45,pz,0.24,1.35,0.24,stone,0,2.0);
    pushBox(a,px,gy+3.82,pz,0.36,0.12,0.36,dark,0,1.0);
  }
  pushCone(a,bx,gy+1.3,bz,0.55,1.15,0.75,14,[0.70,0.68,0.63],0,2.0);
  pushCylinder(a,bx,gy+2.05,bz,0.62,0.28,14,dark,0,2.0);
  for(let i=0;i<8;i++){
    const ang=i/8*TAU;
    pushBox(a,bx+Math.cos(ang)*3.05,gy+1.28,bz+Math.sin(ang)*3.05,0.22,0.18,0.22,[0.55,0.53,0.5],0,1.0);
  }
  pushBox(a,bx,gy+0.98,bz,0.22,0.06,0.22,[0.9,0.75,0.4],0,1.0);
  return a;
}

function buildCharacterBody(){
  const a=[];
  const cloak=[0.15,0.24,0.31];
  const cloak2=[0.11,0.18,0.24];
  const trim=[0.72,0.56,0.30];
  pushCone(a,0,0.04,0,0.56,0.29,1.10,14,cloak,0.04,2.0);
  pushCone(a,0,0.02,0,0.575,0.55,0.10,14,trim,0.04,2.0);
  pushCone(a,0,1.02,0,0.30,0.26,0.48,12,[0.24,0.20,0.17],0,1.0);
  pushCylinder(a,0,1.0,0,0.315,0.085,12,trim,0,1.0);
  pushSphere(a,0,1.34,0,0.34,0.16,0.32,12,6,[0.18,0.27,0.34],0,1.0,0.05,1.0);
  pushSphere(a,0,1.60,0.02,0.255,0.27,0.25,12,8,cloak2,0,1.0,0.04,2.0);
  pushCone(a,0,1.72,0.06,0.24,0.02,0.20,10,cloak2,0,1.0);
  pushSphere(a,0,1.575,-0.135,0.155,0.17,0.12,10,6,[0.055,0.06,0.075],0,1.0,0.0,3.0);
  pushCone(a,0,1.62,-0.20,0.17,0.12,0.13,8,[0.10,0.16,0.21],0,1.0);
  pushBox(a,0,1.40,0.20,0.16,0.20,0.09,[0.30,0.24,0.18],0,1.0);
  return a;
}

function buildLeg(){
  const a=[];
  pushBox(a,0,-0.30,0,0.085,0.31,0.10,[0.16,0.15,0.14],0,1.0);
  pushBox(a,0,-0.63,0.05,0.10,0.09,0.16,[0.09,0.085,0.08],0,1.0);
  return a;
}

function buildArm(side){
  const a=[];
  pushBox(a,0,-0.24,0,0.075,0.25,0.085,[0.17,0.23,0.28],0,1.0);
  pushBox(a,0,-0.47,0.0,0.075,0.07,0.08,[0.09,0.07,0.06],0,1.0);
  return a;
}

function buildStaff(){
  const a=[];
  pushCone(a,0,-1.30,0,0.038,0.052,2.22,6,[0.42,0.30,0.19],0,3.0);
  pushCone(a,0,0.86,0,0.075,0.02,0.22,6,[0.55,0.42,0.26],0,1.0);
  return a;
}

const CHARACTER={
  body:buildCharacterBody(),
  legL:buildLeg(),
  legR:buildLeg(),
  armL:buildArm(-1),
  armR:buildArm(1),
  staff:buildStaff()
};

// ============================ GL MESH UPLOAD ============================
const LAYOUT={
  prop:[["aPos",3],["aNormal",3],["aColor",3],["aUv",2],["aSway",1]],
  grass:[["aPos",3],["aColor",3],["aUv",2],["aSway",1]],
  water:[["aPos",3],["aUv",2]],
  shard:[["aPos",3],["aNormal",3]],
  blob:[["aPos",2],["aUv",2]],
  particle:[["aPos",3],["aColor",3],["aSeed",1],["aSize",1],["aKind",1]],
  quad:[["aPos",2],["aUv",2]]
};

function uploadMesh(prog,verts,layout,index,indexType){
  const vao=gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(verts),gl.STATIC_DRAW);
  let stride=0;
  for(let i=0;i<layout.length;i++) stride+=layout[i][1];
  let off=0;
  for(let i=0;i<layout.length;i++){
    const loc=gl.getAttribLocation(prog.p,layout[i][0]);
    if(loc>=0){
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc,layout[i][1],gl.FLOAT,false,stride*4,off*4);
    }
    off+=layout[i][1];
  }
  let ibo=null;
  if(index){
    ibo=gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indexType===gl.UNSIGNED_INT?new Uint32Array(index):new Uint16Array(index),gl.STATIC_DRAW);
  }
  gl.bindVertexArray(null);
  const count=index?index.length:verts.length/stride;
  return {vao:vao,ibo:ibo,count:count,type:indexType||gl.UNSIGNED_SHORT,stride:stride};
}

// ============================ WORLD ASSEMBLY ============================
const SHARDS=[];
const MESH={};
const PARTICLES=[];

function findShore(){
  for(let a=0;a<96;a++){
    const ang=a/96*TAU;
    for(let r=18;r<48;r+=1.2){
      const x=-34+Math.cos(ang)*r;
      const z=30+Math.sin(ang)*r;
      const h=heightAt(x,z);
      const n=terrainNormal(x,z,1.0);
      if(h>0.9&&h<2.4&&n[1]>0.86) return {x:x,z:z};
    }
  }
  return {x:-34,z:62};
}

function findPeak(){
  let best={x:-72,z:-58,h:-999};
  for(let i=-10;i<=10;i+=2){
    for(let j=-10;j<=10;j+=2){
      const x=-72+i, z=-58+j, h=heightAt(x,z);
      if(h>best.h) best={x:x,z:z,h:h};
    }
  }
  return best;
}

function placeParticles(){
  const add=(x,y,z,r,g,b,size,kind)=>{
    PARTICLES.push(x,y,z,r,g,b,rng(),size,kind);
  };
  for(let i=0;i<(MOBILE?150:260);i++){
    const ang=rng()*TAU, rad=Math.sqrt(rng())*92;
    const x=Math.cos(ang)*rad, z=Math.sin(ang)*rad;
    const h=heightAt(x,z);
    if(h<WATER_Y) continue;
    add(x,h+0.4+rng()*4.5,z,1.0,0.88,0.62,1.1+rng()*1.5,1);
  }
  const clusters=[{x:BEACON.x,z:BEACON.z,n:40,r:5.5},{x:44,z:-36,n:26,r:4.5}];
  for(let s=0;s<SHARDS.length;s++) clusters.push({x:SHARDS[s].x,z:SHARDS[s].z,n:26,r:4.0});
  for(let c=0;c<clusters.length;c++){
    const cl=clusters[c];
    for(let i=0;i<cl.n;i++){
      const ang=rng()*TAU, rad=Math.sqrt(rng())*cl.r;
      const x=cl.x+Math.cos(ang)*rad, z=cl.z+Math.sin(ang)*rad;
      const h=heightAt(x,z);
      add(x,h+0.5+rng()*3.2,z,0.55,1.0,0.86,1.7+rng()*2.1,0);
    }
  }
}

function buildWorld(){
  const terrain=buildTerrain();
  const water=buildWaterMesh();
  const trunk=[], leaves=[], rocks=[], shrine=[], grass=[];

  // shard locations
  const spots=[
    {x:45,z:-38,y:0},
    (function(){const s=findShore(); return {x:s.x,z:s.z,y:0};})(),
    (function(){const p=findPeak(); return {x:p.x+1.5,z:p.z+1.5,y:0};})()
  ];
  for(let i=0;i<spots.length;i++){
    const s=spots[i];
    let gy=heightAt(s.x,s.z);
    SHARDS.push({x:s.x,z:s.z,ground:gy,y:Math.max(gy,WATER_Y+0.8)+1.55,got:false,idx:i});
  }

  // shrine cairns around shards
  for(let i=0;i<SHARDS.length;i++){
    const s=SHARDS[i];
    pushBox(shrine,s.x,s.ground+0.16,s.z,0.95,0.16,0.95,[0.85,0.83,0.79],0,1.6);
    pushBox(shrine,s.x,s.ground+0.40,s.z,0.58,0.10,0.58,[0.80,0.78,0.74],0,1.4);
    for(let k=0;k<6;k++){
      const ang=k/6*TAU+0.4;
      pushSphere(shrine,s.x+Math.cos(ang)*1.25,s.ground+0.14,s.z+Math.sin(ang)*1.25,0.22,0.26,0.22,6,4,[0.74,0.72,0.69],0,1,0.25,k);
    }
  }

  // trees
  let placed=0, guard=0;
  const N_TREES=MOBILE?95:135, N_ROCKS=MOBILE?58:85, N_GRASS=MOBILE?1600:3100;
  while(placed<N_TREES&&guard<3000){
    guard++;
    const ang=rng()*TAU, rad=Math.sqrt(rng())*97;
    const x=Math.cos(ang)*rad, z=Math.sin(ang)*rad;
    const h=heightAt(x,z);
    if(h<-1.4||h>27) continue;
    const n=terrainNormal(x,z,1.0);
    if(n[1]<0.72) continue;
    if(Math.hypot(x-BEACON.x,z-BEACON.z)<12.5) continue;
    if(Math.hypot(x-6,z-15)<12) continue;
    if(Math.hypot(x-6,z-21)<7) continue;
    let bad=false;
    for(let i=0;i<SHARDS.length;i++){
      if(Math.hypot(x-SHARDS[i].x,z-SHARDS[i].z)<7) bad=true;
    }
    for(let i=0;i<WORLD.trees.length;i++){
      if(Math.hypot(x-WORLD.trees[i].x,z-WORLD.trees[i].z)<3.2) bad=true;
    }
    if(bad) continue;
    pushTree(trunk,leaves,x,z,placed*1.7);
    placed++;
  }

  // rocks
  let rplaced=0;
  guard=0;
  while(rplaced<N_ROCKS&&guard<1600){
    guard++;
    const ang=rng()*TAU, rad=Math.sqrt(rng())*98;
    const x=Math.cos(ang)*rad, z=Math.sin(ang)*rad;
    const h=heightAt(x,z);
    if(h<-2.5) continue;
    if(Math.hypot(x-BEACON.x,z-BEACON.z)<8) continue;
    let bad=false;
    for(let i=0;i<SHARDS.length;i++){
      if(Math.hypot(x-SHARDS[i].x,z-SHARDS[i].z)<4) bad=true;
    }
    for(let i=0;i<WORLD.trees.length;i++){
      if(Math.hypot(x-WORLD.trees[i].x,z-WORLD.trees[i].z)<2.0) bad=true;
    }
    if(bad) continue;
    pushRock(rocks,x,z,rplaced*2.3);
    WORLD.rocks.push({x:x,z:z,r:1.1});
    rplaced++;
  }

  // grass
  let gplaced=0;
  guard=0;
  while(gplaced<N_GRASS&&guard<9000){
    guard++;
    const ang=rng()*TAU, rad=Math.sqrt(rng())*88;
    const x=Math.cos(ang)*rad, z=Math.sin(ang)*rad;
    const h=heightAt(x,z);
    if(h<-1.0||h>24) continue;
    const n=terrainNormal(x,z,1.0);
    if(n[1]<0.80) continue;
    if(Math.hypot(x-BEACON.x,z-BEACON.z)<2.6) continue;
    const tint=0.80+rng()*0.45;
    pushGrassPatch(grass,x,z,[0.42*tint,0.60*tint,0.34*tint]);
    gplaced++;
  }
  WORLD.grassCount=gplaced;

  // leaf sway weight from height
  for(let i=0;i<leaves.length;i+=PROP_STRIDE){
    const y=leaves[i+1];
    leaves[i+11]=clamp((y-1.0)*0.055,0.08,0.85);
  }

  MESH.terrain=uploadMesh(terrainProg,terrain.verts,[["aPos",3],["aNormal",3],["aColor",3],["aAO",1]],terrain.index,gl.UNSIGNED_INT);
  MESH.water=uploadMesh(waterProg,water.verts,LAYOUT.water,water.index,gl.UNSIGNED_INT);
  MESH.trunk=uploadMesh(propProg,trunk,LAYOUT.prop);
  MESH.leaves=uploadMesh(propProg,leaves,LAYOUT.prop);
  MESH.rocks=uploadMesh(propProg,rocks,LAYOUT.prop);
  MESH.shrine=uploadMesh(propProg,shrine,LAYOUT.prop);
  MESH.grass=uploadMesh(grassProg,grass,LAYOUT.grass);
  MESH.shard=uploadMesh(shardProg,SHARD_MESH,LAYOUT.shard);
  MESH.beam=uploadMesh(shardProg,BEAM_MESH,LAYOUT.shard);
  MESH.blob=uploadMesh(blobProg,buildBlobQuad(),LAYOUT.blob);
  MESH.glow=uploadMesh(spriteProg,buildSpriteQuad(),LAYOUT.quad);
  MESH.charBody=uploadMesh(propProg,CHARACTER.body,LAYOUT.prop);
  MESH.charLegL=uploadMesh(propProg,CHARACTER.legL,LAYOUT.prop);
  MESH.charLegR=uploadMesh(propProg,CHARACTER.legR,LAYOUT.prop);
  MESH.charArmL=uploadMesh(propProg,CHARACTER.armL,LAYOUT.prop);
  MESH.charArmR=uploadMesh(propProg,CHARACTER.armR,LAYOUT.prop);
  MESH.staff=uploadMesh(propProg,CHARACTER.staff,LAYOUT.prop);
  placeParticles();
  MESH.particles=uploadMesh(particleProg,new Float32Array(PARTICLES),LAYOUT.particle);
  TEX.depth=buildDepthTexture();
  WORLD.treeCount=WORLD.trees.length;
}

// ============================ CAMERA & RENDER LOOP ============================
const CAM={eye:[0,12,20],target:[6,6,2],fwd:[0,0,-1],right:[1,0,0],up:[0,1,0],init:false};
const IDENT=M4.ident();
const SUN=(function(){
  const v=[0.55,0.30,-0.78];
  const l=Math.hypot(v[0],v[1],v[2]);
  return [v[0]/l,v[1]/l,v[2]/l];
})();
const FOV=60*Math.PI/180;

function updateCamera(dt){
  if(GAME.state==="title"){
    const t=GAME.time*0.12;
    CAM.eye=[BEACON.x+Math.sin(t*1.7)*14.5, BEACON.y+5.2+Math.sin(t*0.9)*1.3, BEACON.z+Math.cos(t*1.7)*14.5];
    CAM.target=[BEACON.x,BEACON.y+2.5,BEACON.z];
  } else {
    const tx=player.x, ty=player.y+1.45, tz=player.z;
    const cp=Math.cos(player.camPitch), sp=Math.sin(player.camPitch);
    const ox=Math.sin(player.camYaw)*cp*player.camDist;
    const oz=Math.cos(player.camYaw)*cp*player.camDist;
    const oy=sp*player.camDist;
    let ex=tx+ox, ey=ty+oy+0.35, ez=tz+oz;
    const gh=heightAt(ex,ez)+0.7;
    if(ey<gh) ey=gh;
    if(!CAM.init){ CAM.eye=[ex,ey,ez]; CAM.init=true; }
    else {
      const k=1-Math.exp(-dt*9);
      CAM.eye[0]+=(ex-CAM.eye[0])*k;
      CAM.eye[1]+=(ey-CAM.eye[1])*k;
      CAM.eye[2]+=(ez-CAM.eye[2])*k;
    }
    CAM.target=[tx,ty,tz];
  }
  let fx=CAM.target[0]-CAM.eye[0], fy=CAM.target[1]-CAM.eye[1], fz=CAM.target[2]-CAM.eye[2];
  let fl=Math.hypot(fx,fy,fz)||1; fx/=fl; fy/=fl; fz/=fl;
  let rx=fy*0-fz*1, ry=fz*0-fx*0, rz=fx*1-fy*0;
  let rl=Math.hypot(rx,ry,rz)||1; rx/=rl; ry/=rl; rz/=rl;
  CAM.fwd=[fx,fy,fz];
  CAM.right=[rx,ry,rz];
  CAM.up=[ry*fz-rz*fy, rz*fx-rx*fz, rx*fy-ry*fx];
}

function bindTex(unit,tex){
  gl.activeTexture(gl.TEXTURE0+unit);
  gl.bindTexture(gl.TEXTURE_2D,tex);
}

function drawScene(time,dt){
  updateCamera(dt);

  gl.bindFramebuffer(gl.FRAMEBUFFER,R.scene.fb);
  gl.viewport(0,0,VIEW_W,VIEW_H);
  gl.disable(gl.BLEND);
  gl.enable(gl.DEPTH_TEST);
  gl.depthMask(true);
  gl.clearColor(0.02,0.03,0.05,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);

  const aspect=VIEW_W/VIEW_H;
  const proj=M4.persp(FOV,aspect,0.1,540);
  const view=M4.lookAt(CAM.eye,CAM.target,[0,1,0]);
  const vp=M4.mul(proj,view);

  // sky
  gl.depthMask(false);
  gl.disable(gl.DEPTH_TEST);
  skyProg.use();
  gl.uniform2f(skyProg.u("uRes"),VIEW_W,VIEW_H);
  gl.uniform3fv(skyProg.u("uCam"),CAM.eye);
  gl.uniform3fv(skyProg.u("uFwd"),CAM.fwd);
  gl.uniform3fv(skyProg.u("uRight"),CAM.right);
  gl.uniform3fv(skyProg.u("uUp"),CAM.up);
  gl.uniform1f(skyProg.u("uTanHalf"),Math.tan(FOV/2));
  gl.uniform1f(skyProg.u("uAspect"),aspect);
  gl.uniform1f(skyProg.u("uTime"),time);
  gl.uniform1f(skyProg.u("uAurora"),GAME.aurora);
  gl.uniform1f(skyProg.u("uLight"),GAME.light);
  gl.uniform3fv(skyProg.u("uSun"),SUN);
  gl.bindVertexArray(dummyVAO);
  gl.drawArrays(gl.TRIANGLES,0,3);

  gl.enable(gl.DEPTH_TEST);
  gl.depthMask(true);

  // terrain
  terrainProg.use();
  gl.uniformMatrix4fv(terrainProg.u("uVP"),false,vp);
  gl.uniform3fv(terrainProg.u("uCam"),CAM.eye);
  gl.uniform3fv(terrainProg.u("uSun"),SUN);
  gl.uniform1f(terrainProg.u("uTime"),time);
  bindTex(0,TEX.grass); gl.uniform1i(terrainProg.u("uGrass"),0);
  bindTex(1,TEX.rock); gl.uniform1i(terrainProg.u("uRock"),1);
  bindTex(2,TEX.sand); gl.uniform1i(terrainProg.u("uSand"),2);
  bindTex(3,TEX.grassN); gl.uniform1i(terrainProg.u("uGrassN"),3);
  bindTex(4,TEX.rockN); gl.uniform1i(terrainProg.u("uRockN"),4);
  bindTex(5,TEX.sandN); gl.uniform1i(terrainProg.u("uSandN"),5);
  gl.bindVertexArray(MESH.terrain.vao);
  gl.drawElements(gl.TRIANGLES,MESH.terrain.count,MESH.terrain.type,0);

  // ground shadow blob under hero
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  gl.depthMask(false);
  blobProg.use();
  gl.uniformMatrix4fv(blobProg.u("uVP"),false,vp);
  gl.uniform1f(blobProg.u("uStrength"),0.5);
  const gy=heightAt(player.x,player.z);
  const blobModel=M4.mul(M4.trans(player.x,gy+0.07,player.z),M4.mul(M4.rotX(-Math.PI/2),M4.scale(2.0,1.6,1.0)));
  gl.uniformMatrix4fv(blobProg.u("uModel"),false,blobModel);
  gl.bindVertexArray(MESH.blob.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.blob.count);
  gl.disable(gl.BLEND);
  gl.depthMask(true);

  // trees, rocks, shrine
  propProg.use();
  gl.uniformMatrix4fv(propProg.u("uVP"),false,vp);
  gl.uniform3fv(propProg.u("uCam"),CAM.eye);
  gl.uniform3fv(propProg.u("uSun"),SUN);
  gl.uniform1f(propProg.u("uTime"),time);
  gl.uniform1f(propProg.u("uFogMul"),1.0);
  gl.uniform1f(propProg.u("uEmissive"),0.0);
  gl.uniformMatrix4fv(propProg.u("uModel"),false,IDENT);
  gl.uniform1f(propProg.u("uUseTex"),1.0);

  bindTex(0,TEX.bark); gl.uniform1i(propProg.u("uTex"),0);
  gl.uniform3f(propProg.u("uTint"),1.0,1.0,1.0);
  gl.bindVertexArray(MESH.trunk.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.trunk.count);

  bindTex(0,TEX.leaf); gl.uniform1i(propProg.u("uTex"),0);
  gl.uniform3f(propProg.u("uTint"),1.0,1.05,0.95);
  gl.bindVertexArray(MESH.leaves.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.leaves.count);

  bindTex(0,TEX.rock); gl.uniform1i(propProg.u("uTex"),0);
  gl.uniform3f(propProg.u("uTint"),0.95,0.95,0.94);
  gl.bindVertexArray(MESH.rocks.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.rocks.count);

  gl.uniform3f(propProg.u("uTint"),0.92,0.90,0.86);
  gl.bindVertexArray(MESH.shrine.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.shrine.count);

  // grass blades
  grassProg.use();
  gl.uniformMatrix4fv(grassProg.u("uVP"),false,vp);
  gl.uniform3fv(grassProg.u("uCam"),CAM.eye);
  gl.uniform3fv(grassProg.u("uSun"),SUN);
  gl.uniform1f(grassProg.u("uTime"),time);
  bindTex(0,TEX.blade); gl.uniform1i(grassProg.u("uTex"),0);
  gl.bindVertexArray(MESH.grass.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.grass.count);

  // hero
  propProg.use();
  gl.uniform1f(propProg.u("uUseTex"),0.0);
  gl.uniform3f(propProg.u("uTint"),1.0,1.0,1.0);
  const walkAmt=player.walkAmt;
  const bob=Math.abs(Math.sin(player.phase))*0.055*walkAmt+Math.sin(time*1.6)*0.012;
  const root=M4.mul(M4.trans(player.x,player.y+bob,player.z),M4.rotY(player.faceYaw));
  gl.uniformMatrix4fv(propProg.u("uModel"),false,root);
  gl.bindVertexArray(MESH.charBody.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.charBody.count);

  const legSwing=Math.sin(player.phase)*0.62*walkAmt;
  const armSwing=Math.sin(player.phase)*0.5*walkAmt;
  let m=M4.mul(root,M4.mul(M4.trans(-0.13,0.74,0),M4.rotX(legSwing)));
  gl.uniformMatrix4fv(propProg.u("uModel"),false,m);
  gl.bindVertexArray(MESH.charLegL.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.charLegL.count);
  m=M4.mul(root,M4.mul(M4.trans(0.13,0.74,0),M4.rotX(-legSwing)));
  gl.uniformMatrix4fv(propProg.u("uModel"),false,m);
  gl.bindVertexArray(MESH.charLegR.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.charLegR.count);

  m=M4.mul(root,M4.mul(M4.trans(-0.34,1.42,0),M4.rotX(-armSwing*0.8)));
  gl.uniformMatrix4fv(propProg.u("uModel"),false,m);
  gl.bindVertexArray(MESH.charArmL.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.charArmL.count);
  m=M4.mul(root,M4.mul(M4.trans(0.34,1.42,0),M4.rotX(armSwing*0.55)));
  gl.uniformMatrix4fv(propProg.u("uModel"),false,m);
  gl.bindVertexArray(MESH.charArmR.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.charArmR.count);

  const staffModel=M4.mul(root,M4.mul(M4.trans(-0.36,1.18,-0.05),M4.mul(M4.rotZ(0.16),M4.rotX(-0.08))));
  gl.uniformMatrix4fv(propProg.u("uModel"),false,staffModel);
  gl.bindVertexArray(MESH.staff.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.staff.count);

  // glowing shards + beams
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE);
  gl.depthMask(false);
  shardProg.use();
  gl.uniformMatrix4fv(shardProg.u("uVP"),false,vp);
  gl.uniform3fv(shardProg.u("uCam"),CAM.eye);
  gl.uniform3fv(shardProg.u("uSun"),SUN);
  gl.uniform1f(shardProg.u("uTime"),time);
  gl.uniform1f(shardProg.u("uGlow"),1.0);
  for(let i=0;i<SHARDS.length;i++){
    const s=SHARDS[i];
    if(s.got) continue;
    const hover=s.y+Math.sin(time*1.5+i*2.1)*0.16;
    const model=M4.mul(M4.trans(s.x,hover,s.z),M4.mul(M4.rotY(time*0.9+i),M4.mul(M4.rotX(0.32),M4.scale(0.44,0.60,0.44))));
    gl.uniformMatrix4fv(shardProg.u("uModel"),false,model);
    gl.uniform3fv(shardProg.u("uColor"),SHARD_COLORS[i]);
    gl.uniform1f(shardProg.u("uAlpha"),1.0);
    gl.bindVertexArray(MESH.shard.vao);
    gl.drawArrays(gl.TRIANGLES,0,MESH.shard.count);

    const beam=M4.mul(M4.trans(s.x,s.ground-0.2,s.z),M4.scale(0.55,1.0,0.55));
    gl.uniformMatrix4fv(shardProg.u("uModel"),false,beam);
    gl.uniform3fv(shardProg.u("uColor"),SHARD_COLORS[i]);
    gl.uniform1f(shardProg.u("uAlpha"),0.10);
    gl.uniform1f(shardProg.u("uGlow"),1.4);
    gl.bindVertexArray(MESH.beam.vao);
    gl.drawArrays(gl.TRIANGLES,0,MESH.beam.count);
    gl.uniform1f(shardProg.u("uGlow"),1.0);
  }

  // staff crystal
  const crystalModel=M4.mul(staffModel,M4.mul(M4.trans(0,0.95,0),M4.scale(0.15,0.22,0.15)));
  gl.uniformMatrix4fv(shardProg.u("uModel"),false,crystalModel);
  gl.uniform3f(shardProg.u("uColor"),0.45,1.0,0.92);
  gl.uniform1f(shardProg.u("uAlpha"),1.0);
  gl.uniform1f(shardProg.u("uGlow"),1.2);
  gl.bindVertexArray(MESH.shard.vao);
  gl.drawArrays(gl.TRIANGLES,0,MESH.shard.count);

  // beacon core glow
  if(GAME.shards>=3){
    const cy=BEACON.y+2.7+Math.sin(time*1.1)*0.12;
    const orb=M4.mul(M4.trans(BEACON.x,cy,BEACON.z),M4.mul(M4.rotY(time*0.5),M4.scale(0.7,0.95,0.7)));
    gl.uniformMatrix4fv(shardProg.u("uModel"),false,orb);
    gl.uniform3f(shardProg.u("uColor"),0.72,1.0,0.96);
    gl.uniform1f(shardProg.u("uAlpha"),1.0);
    gl.uniform1f(shardProg.u("uGlow"),1.6);
    gl.bindVertexArray(MESH.shard.vao);
    gl.drawArrays(gl.TRIANGLES,0,MESH.shard.count);
  }

  // water
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  waterProg.use();
  gl.uniformMatrix4fv(waterProg.u("uVP"),false,vp);
  gl.uniform3fv(waterProg.u("uCam"),CAM.eye);
  gl.uniform3fv(waterProg.u("uSun"),SUN);
  gl.uniform1f(waterProg.u("uTime"),time);
  gl.uniform2f(waterProg.u("uLakeMin"),LAKE.minX,LAKE.minZ);
  gl.uniform2f(waterProg.u("uLakeSize"),LAKE.size,LAKE.size);
  bindTex(0,TEX.depth); gl.uniform1i(waterProg.u("uDepth"),0);
  gl.bindVertexArray(MESH.water.vao);
  gl.drawElements(gl.TRIANGLES,MESH.water.count,MESH.water.type,0);

  // particles
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE);
  particleProg.use();
  gl.uniformMatrix4fv(particleProg.u("uVP"),false,vp);
  gl.uniform3fv(particleProg.u("uCam"),CAM.eye);
  gl.uniform1f(particleProg.u("uTime"),time);
  gl.bindVertexArray(MESH.particles.vao);
  gl.drawArrays(gl.POINTS,0,PARTICLES.length/9);

  // glows
  spriteProg.use();
  gl.uniformMatrix4fv(spriteProg.u("uVP"),false,vp);
  gl.uniform3fv(spriteProg.u("uRight"),CAM.right);
  gl.uniform3fv(spriteProg.u("uUp"),CAM.up);
  bindTex(0,TEX.glow); gl.uniform1i(spriteProg.u("uTex"),0);
  gl.bindVertexArray(MESH.glow.vao);
  const drawGlow=(x,y,z,size,r,g,b,inten)=>{
    gl.uniform3f(spriteProg.u("uCenter"),x,y,z);
    gl.uniform1f(spriteProg.u("uSize"),size);
    gl.uniform3f(spriteProg.u("uColor"),r,g,b);
    gl.uniform1f(spriteProg.u("uIntensity"),inten);
    gl.drawArrays(gl.TRIANGLES,0,MESH.glow.count);
  };
  for(let i=0;i<SHARDS.length;i++){
    const s=SHARDS[i];
    if(s.got) continue;
    const pulse=0.7+0.3*Math.sin(time*2.2+i);
    const c=SHARD_COLORS[i];
    drawGlow(s.x,s.y+0.2,s.z,1.7*pulse,c[0],c[1],c[2],0.55*pulse);
    drawGlow(s.x,s.y+0.2,s.z,0.8,c[0],c[1],c[2],0.7);
  }
  if(GAME.shards>=3){
    const pulse=0.8+0.2*Math.sin(time*2.6);
    drawGlow(BEACON.x,BEACON.y+2.75,BEACON.z,4.6*pulse,0.75,1.0,0.95,0.75);
  } else {
    drawGlow(BEACON.x,BEACON.y+2.5,BEACON.z,1.5,1.0,0.72,0.42,0.22);
  }
  const cx=crystalModel[12], cy2=crystalModel[13], cz=crystalModel[14];
  drawGlow(cx,cy2,cz,0.55,0.5,1.0,0.9,0.55);

  gl.depthMask(true);
  gl.disable(gl.BLEND);

  // post
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.viewport(0,0,VIEW_W,VIEW_H);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);
  gl.bindVertexArray(dummyVAO);

  gl.bindFramebuffer(gl.FRAMEBUFFER,R.bright.fb);
  gl.viewport(0,0,R.bright.w,R.bright.h);
  brightProg.use();
  bindTex(0,R.scene.tex); gl.uniform1i(brightProg.u("uTex"),0);
  gl.uniform1f(brightProg.u("uThresh"),0.70);
  gl.drawArrays(gl.TRIANGLES,0,3);

  blurProg.use();
  let src=R.bright;
  for(let it=0;it<2;it++){
    gl.bindFramebuffer(gl.FRAMEBUFFER,R.bloomA.fb);
    gl.viewport(0,0,R.bloomA.w,R.bloomA.h);
    bindTex(0,src.tex); gl.uniform1i(blurProg.u("uTex"),0);
    gl.uniform2f(blurProg.u("uDir"),1.0,0.0);
    gl.uniform2f(blurProg.u("uTexel"),1.0/R.bloomA.w,1.0/R.bloomA.h);
    gl.drawArrays(gl.TRIANGLES,0,3);
    gl.bindFramebuffer(gl.FRAMEBUFFER,R.bloomB.fb);
    gl.viewport(0,0,R.bloomB.w,R.bloomB.h);
    bindTex(0,R.bloomA.tex); gl.uniform1i(blurProg.u("uTex"),0);
    gl.uniform2f(blurProg.u("uDir"),0.0,1.0);
    gl.uniform2f(blurProg.u("uTexel"),1.0/R.bloomB.w,1.0/R.bloomB.h);
    gl.drawArrays(gl.TRIANGLES,0,3);
    src=R.bloomB;
  }

  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.viewport(0,0,VIEW_W,VIEW_H);
  compositeProg.use();
  bindTex(0,R.scene.tex); gl.uniform1i(compositeProg.u("uScene"),0);
  bindTex(1,R.bloomB.tex); gl.uniform1i(compositeProg.u("uBloom"),1);
  gl.uniform2f(compositeProg.u("uRes"),VIEW_W,VIEW_H);
  gl.uniform1f(compositeProg.u("uTime"),time);
  gl.uniform1f(compositeProg.u("uExposure"),1.02);
  gl.uniform1f(compositeProg.u("uBloomAmt"),0.62);
  gl.uniform1f(compositeProg.u("uVignette"),0.85);
  gl.uniform1f(compositeProg.u("uGrain"),0.026);
  gl.uniform1f(compositeProg.u("uChroma"),0.55);
  gl.drawArrays(gl.TRIANGLES,0,3);
  gl.enable(gl.DEPTH_TEST);
}

// ============================ GAME STATE ============================
const GAME={
  state:"title", time:0, elapsed:0, distance:0,
  shards:0, aurora:0, auroraTarget:0, light:1, lightTarget:1,
  paused:false, endingPending:false
};
const player={
  x:6, z:15, y:0, vy:0, grounded:true,
  camYaw:0, camPitch:0.33, camDist:6.3,
  faceYaw:0, phase:0, walkAmt:0, speed:0,
};
const SHARD_COLORS=[
  [0.30,1.0,0.76],
  [0.45,0.86,1.0],
  [1.0,0.80,0.42]
];
const keys=Object.create(null);
const joy={x:0,y:0,active:false,touchId:null};
let lookTouch=null, lookLast=[0,0];
const IS_TOUCH=MOBILE;

// ============================ AUDIO ============================
let AC=null, MASTER=null, PAD=null;
function audioStart(){
  if(AC) return;
  try {
    AC=new (window.AudioContext||window.webkitAudioContext)();
  } catch(e){ return; }
  MASTER=AC.createGain(); MASTER.gain.value=0.55; MASTER.connect(AC.destination);
  PAD=AC.createGain(); PAD.gain.value=0.0; PAD.connect(MASTER);
  const filt=AC.createBiquadFilter(); filt.type="lowpass"; filt.frequency.value=760; filt.Q.value=0.9; filt.connect(PAD);
  const freqs=[110,164.81,220,329.63];
  for(let i=0;i<freqs.length;i++){
    const o=AC.createOscillator();
    o.type=i%2===0?"sine":"triangle";
    o.frequency.value=freqs[i];
    o.detune.value=(i-1.5)*6;
    const g=AC.createGain(); g.gain.value=0.09/(i*0.7+1);
    o.connect(g); g.connect(filt); o.start();
  }
  PAD.gain.linearRampToValueAtTime(0.5,AC.currentTime+7);
  const len=AC.sampleRate*2;
  const buf=AC.createBuffer(1,len,AC.sampleRate);
  const d=buf.getChannelData(0);
  for(let i=0;i<len;i++) d[i]=Math.random()*2-1;
  const src=AC.createBufferSource(); src.buffer=buf; src.loop=true;
  const bp=AC.createBiquadFilter(); bp.type="bandpass"; bp.frequency.value=520; bp.Q.value=0.55;
  const ng=AC.createGain(); ng.gain.value=0.023;
  src.connect(bp); bp.connect(ng); ng.connect(MASTER); src.start();
  const lfo=AC.createOscillator(); lfo.frequency.value=0.045;
  const lg=AC.createGain(); lg.gain.value=280;
  lfo.connect(lg); lg.connect(filt.frequency); lfo.start();
}
function chime(freq,dur,delay,vol){
  if(!AC) return;
  const t0=AC.currentTime+(delay||0);
  const o=AC.createOscillator(); o.type="sine"; o.frequency.value=freq;
  const g=AC.createGain();
  g.gain.setValueAtTime(0.0001,t0);
  g.gain.exponentialRampToValueAtTime(vol||0.18,t0+0.03);
  g.gain.exponentialRampToValueAtTime(0.0001,t0+(dur||2.0));
  o.connect(g); g.connect(MASTER);
  o.start(t0); o.stop(t0+(dur||2.0)+0.1);
}
function chordSwell(){
  if(!AC) return;
  const notes=[220,277.18,329.63,440,659.25];
  for(let i=0;i<notes.length;i++) chime(notes[i],5.5,i*0.16,0.12);
  if(PAD) PAD.gain.linearRampToValueAtTime(0.8,AC.currentTime+4);
}

// ============================ UI HELPERS ============================
const DLG={active:false,lines:[],idx:0,speaker:"",onDone:null,shown:0};
let toastTime=0;
const hudCache={shards:-1,objective:"",dist:"",prompt:""};

function showToast(msg){
  $("toast").textContent=msg;
  $("toast").classList.remove("hidden");
  toastTime=3.0;
}
function openDialogue(speaker,lines,onDone){
  DLG.active=true; DLG.speaker=speaker; DLG.lines=lines; DLG.idx=0; DLG.shown=0; DLG.onDone=onDone||null;
  GAME.state="dialogue";
  $("speaker").textContent=speaker;
  $("dlgText").textContent="";
  $("dialogue").classList.remove("hidden");
  $("prompt").classList.add("hidden");
}
function closeDialogue(){
  DLG.active=false;
  $("dialogue").classList.add("hidden");
  GAME.state="playing";
  const cb=DLG.onDone; DLG.onDone=null;
  if(cb) cb();
}
function advanceDialogue(){
  if(!DLG.active) return;
  const line=DLG.lines[DLG.idx]||"";
  if(DLG.shown<line.length){ DLG.shown=line.length; $("dlgText").textContent=line; return; }
  DLG.idx++;
  if(DLG.idx>=DLG.lines.length){ closeDialogue(); return; }
  DLG.shown=0;
  $("dlgText").textContent="";
  chime(880,0.8,0,0.05);
}
function updateDialogue(dt){
  if(!DLG.active) return;
  const line=DLG.lines[DLG.idx]||"";
  if(DLG.shown<line.length){
    DLG.shown=Math.min(line.length,DLG.shown+dt*55);
    $("dlgText").textContent=line.slice(0,Math.floor(DLG.shown));
  }
}

// ============================ COMPASS ============================
const COMPASS={labels:[]};
function setupCompass(){
  const strip=$("compassStrip");
  const dirs=[["U",0],["TL",45],["T",90],["TG",135],["S",180],["BD",225],["B",270],["BL",315]];
  for(let i=0;i<dirs.length;i++){
    const el=document.createElement("div");
    el.textContent=dirs[i][0];
    if(dirs[i][1]%90===0) el.className="major";
    strip.appendChild(el);
    COMPASS.labels.push({el:el,bearing:dirs[i][1]});
  }
  const mk=document.createElement("div");
  mk.className="mark";
  mk.textContent="\u25c6";
  strip.appendChild(mk);
  COMPASS.mark=mk;
}
function normAngle(a){
  while(a>180) a-=360;
  while(a<-180) a+=360;
  return a;
}
function currentTarget(){
  if(GAME.shards>=3) return {x:BEACON.x,z:BEACON.z,kind:"beacon"};
  let best=null, bd=1e9;
  for(let i=0;i<SHARDS.length;i++){
    const s=SHARDS[i];
    if(s.got) continue;
    const d=Math.hypot(player.x-s.x,player.z-s.z);
    if(d<bd){ bd=d; best=s; }
  }
  return best;
}
function updateCompass(){
  const heading=(-player.camYaw*180/Math.PI+360)%360;
  for(let i=0;i<COMPASS.labels.length;i++){
    const L=COMPASS.labels[i];
    const d=normAngle(L.bearing-heading);
    if(Math.abs(d)>62){ L.el.style.opacity="0"; continue; }
    L.el.style.opacity="1";
    L.el.style.left=(50+d/62*50).toFixed(2)+"%";
  }
  const tgt=currentTarget();
  if(tgt){
    const dx=tgt.x-player.x, dz=tgt.z-player.z;
    const bearing=Math.atan2(dx,-dz)*180/Math.PI;
    let d=normAngle(bearing-heading);
    const clamped=clamp(d,-62,62);
    COMPASS.mark.style.left=(50+clamped/62*50).toFixed(2)+"%";
    COMPASS.mark.style.opacity=Math.abs(d)>62?"0.35":"1";
  }
}

// ============================ HUD ============================
function updateHud(){
  if(GAME.shards!==hudCache.shards){
    hudCache.shards=GAME.shards;
    const slots=$("shardSlots").children;
    for(let i=0;i<slots.length;i++){
      if(i<GAME.shards) slots[i].classList.add("on");
      else slots[i].classList.remove("on");
    }
    $("shardCount").textContent=GAME.shards+" / 3 TERKUMPUL";
  }
  const tgt=currentTarget();
  if(!tgt) return;
  let title, hint;
  if(GAME.shards>=3){
    title="Nyalakan Mercusuar Aether";
    hint="Kembali ke Bukit Sunyi dan tekan E di altar.";
  } else {
    title="Temukan Pecahan Aether";
    hint="Ikuti penanda pada kompas. "+(3-GAME.shards)+" pecahan tersisa.";
  }
  if(hudCache.objective!==title){
    hudCache.objective=title;
    $("questTitle").textContent=title;
    $("questHint").textContent=hint;
  }
  const dist=Math.round(Math.hypot(tgt.x-player.x,tgt.z-player.z));
  const distTxt=dist+" LANGKAH";
  if(hudCache.dist!==distTxt){ hudCache.dist=distTxt; $("questDist").textContent=distTxt; }
}

function nearestShard(){
  let best=null, bd=3.6;
  for(let i=0;i<SHARDS.length;i++){
    const s=SHARDS[i];
    if(s.got) continue;
    const d=Math.hypot(player.x-s.x,player.z-s.z);
    if(d<bd){ bd=d; best=s; }
  }
  return best;
}
function nearBeacon(){
  return Math.hypot(player.x-BEACON.x,player.z-BEACON.z)<6.4;
}
function updatePrompt(){
  if(GAME.state!=="playing"||DLG.active){
    if(!$("prompt").classList.contains("hidden")) $("prompt").classList.add("hidden");
    $("actionBtn").classList.remove("on");
    hudCache.prompt="";
    return;
  }
  let msg="";
  const s=nearestShard();
  if(s) msg="Ambil Pecahan Aether";
  else if(nearBeacon()) msg=(GAME.shards>=3)?"Nyalakan Mercusuar":"Sentuh Mercusuar";
  if(msg!==hudCache.prompt){
    hudCache.prompt=msg;
    if(msg){
      $("promptText").textContent=msg;
      $("prompt").classList.remove("hidden");
      if(IS_TOUCH) $("actionBtn").classList.add("on");
    } else {
      $("prompt").classList.add("hidden");
      $("actionBtn").classList.remove("on");
    }
  }
}

// ============================ INTERACTION / STORY ============================
function collectShard(s){
  s.got=true;
  GAME.shards++;
  GAME.auroraTarget=Math.min(1.0,0.14+GAME.shards*0.16);
  GAME.lightTarget=1.0+GAME.shards*0.035;
  chime(660,2.2,0,0.16);
  chime(990,2.4,0.09,0.12);
  chime(1320,2.6,0.18,0.09);
  showToast("PECAHAN AETHER "+GAME.shards+" / 3");
  const lines=[
    ["Pecahan pertama... hangat. Aku nyaris lupa bagaimana rasanya cahaya.","Langit di atas sana mulai berdenyut. Dua lagi, Pengembara."],
    ["Pecahan kedua. Ia bernyanyi ketika kau menyentuhnya.","Mercusuar itu mendengar. Satu pecahan lagi, dan lembah ini akan bernapas."],
    ["Yang terakhir. Ketiga pecahan kini kembali ke tangan yang tepat.","Pergilah ke Bukit Sunyi. Nyalakan mercusuar, dan biarkan langit mengingat kita."]
  ][s.idx];
  setTimeout(()=>{ if(GAME.state==="playing") openDialogue("AETHERION",lines); },350);
}
function beaconInteract(){
  if(GAME.shards>=3){
    openDialogue("AETHERION",[
      "Kau membawanya pulang. Letakkan ketiga pecahan di atas altar.",
      "Sekarang... biarkan cahaya mengingat jalan pulangnya."
    ],startEnding);
  } else {
    openDialogue("AETHERION",[
      "Mercusuar ini menolak menyala. Ia menunggu tiga pecahan Aether.",
      "Kau baru membawa "+GAME.shards+" dari 3. Dengarkan bisikan lembah."
    ]);
  }
}
function interact(){
  if(DLG.active){ advanceDialogue(); return; }
  if(GAME.state!=="playing") return;
  const s=nearestShard();
  if(s){ collectShard(s); return; }
  if(nearBeacon()){ beaconInteract(); return; }
}

function startEnding(){
  GAME.state="ending";
  GAME.endingPending=false;
  GAME.auroraTarget=1.0;
  GAME.lightTarget=1.16;
  $("prompt").classList.add("hidden");
  $("hud").classList.add("hidden");
  $("fade").classList.add("slow");
  $("fade").classList.add("on");
  chordSwell();
  try{ document.exitPointerLock(); }catch(e){}
  setTimeout(()=>{
    const secs=Math.floor(GAME.elapsed);
    $("endTime").textContent=Math.floor(secs/60)+":"+String(secs%60).padStart(2,"0");
    $("endShards").textContent=String(GAME.shards);
    $("endSteps").textContent=String(Math.floor(GAME.distance));
    $("ending").classList.remove("hidden");
    $("fade").classList.remove("on");
  },2100);
}

function resetGame(){
  for(let i=0;i<SHARDS.length;i++) SHARDS[i].got=false;
  GAME.shards=0; GAME.elapsed=0; GAME.distance=0;
  GAME.aurora=0; GAME.auroraTarget=0;
  GAME.light=1; GAME.lightTarget=1;
  GAME.state="playing";
  player.x=6; player.z=15; player.y=heightAt(6,15); player.vy=0; player.grounded=true;
  player.camYaw=0; player.camPitch=0.28; player.faceYaw=0; player.phase=0; player.walkAmt=0; player.speed=0;
  player.distance=0;
  CAM.init=false;
  hudCache.shards=-1; hudCache.objective="";
  $("ending").classList.add("hidden");
  $("fade").classList.remove("slow");
  $("fade").classList.remove("on");
  $("hud").classList.remove("hidden");
  updateHud();
  showToast("LEMBAH AETHER MENUNGGUMU");
}

function startGame(){
  if(GAME.state!=="title") return;
  audioStart();
  $("titleScreen").classList.add("hidden");
  $("fade").classList.add("on");
  GAME.state="playing";
  CAM.init=false;
  player.y=heightAt(player.x,player.z);
  setTimeout(()=>{
    $("hud").classList.remove("hidden");
    $("fade").classList.remove("on");
  },60);
  setTimeout(()=>{
    openDialogue("AETHERION",[
      "Pengembara... akhirnya kau datang. Langit kita telah kehilangan cahayanya.",
      "Tiga pecahan Aether jatuh ke lembah ini. Tanpa mereka, malam akan abadi.",
      "Temukan ketiganya, lalu nyalakan Mercusuar di Bukit Sunyi. Aku menunggumu."
    ]);
  },1100);
  if(IS_TOUCH){
    try{ if(document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(()=>{}); }catch(e){}
  } else {
    try{ canvas.requestPointerLock(); }catch(e){}
  }
}

// ============================ INPUT ============================
const KEYMAP={KeyW:"w",KeyA:"a",KeyS:"s",KeyD:"d",ArrowUp:"w",ArrowLeft:"a",ArrowDown:"s",ArrowRight:"d",ShiftLeft:"shift",ShiftRight:"shift",Space:"space"};

function setupInput(){
  window.addEventListener("keydown",(e)=>{
    if(e.code==="Space") e.preventDefault();
    const k=KEYMAP[e.code];
    if(k) keys[k]=true;
    if(e.code==="KeyE") interact();
    if(e.code==="Enter"&&GAME.state==="playing"&&!DLG.active) interact();
  });
  window.addEventListener("keyup",(e)=>{
    const k=KEYMAP[e.code];
    if(k) keys[k]=false;
  });
  window.addEventListener("blur",()=>{ for(const k in keys) keys[k]=false; });

  canvas.addEventListener("click",()=>{
    if(GAME.state==="title") return;
    if(DLG.active){ advanceDialogue(); return; }
    if(IS_TOUCH) return;
    if(document.pointerLockElement!==canvas){
      try{ canvas.requestPointerLock(); }catch(e){}
    }
  });

  document.addEventListener("mousemove",(e)=>{
    if(document.pointerLockElement!==canvas) return;
    player.camYaw-=e.movementX*0.0025;
    player.camPitch+=e.movementY*0.0021;
    player.camPitch=clamp(player.camPitch,-0.18,0.95);
  });

  $("startBtn").addEventListener("click",startGame);
  $("againBtn").addEventListener("click",resetGame);
  $("actionBtn").addEventListener("click",(e)=>{ e.stopPropagation(); interact(); });
  document.addEventListener("contextmenu",(e)=>e.preventDefault());
  const resumeAudio=()=>{ if(AC&&AC.state==="suspended") AC.resume().catch(()=>{}); };
  document.addEventListener("pointerdown",resumeAudio);
  document.addEventListener("touchstart",resumeAudio,{passive:true});
  $("prompt").style.pointerEvents="auto";
  $("prompt").addEventListener("click",interact);
  $("dialogue").style.pointerEvents="auto";
  $("dialogue").addEventListener("click",advanceDialogue);

  window.addEventListener("touchstart",(e)=>{
    if(GAME.state==="title") return;
    for(let i=0;i<e.changedTouches.length;i++){
      const t=e.changedTouches[i];
      const rect=$("joyBase").getBoundingClientRect();
      if(joy.active===false&&t.clientX>=rect.left-30&&t.clientX<=rect.right+30&&t.clientY>=rect.top-30&&t.clientY<=rect.bottom+30){
        joy.active=true; joy.touchId=t.identifier;
        joy.cx=rect.left+rect.width/2; joy.cy=rect.top+rect.height/2;
      } else if(lookTouch===null){
        lookTouch=t.identifier; lookLast=[t.clientX,t.clientY];
      }
    }
  },{passive:true});
  window.addEventListener("touchmove",(e)=>{
    for(let i=0;i<e.changedTouches.length;i++){
      const t=e.changedTouches[i];
      if(joy.active&&t.identifier===joy.touchId){
        const dx=t.clientX-joy.cx, dy=t.clientY-joy.cy;
        const l=Math.hypot(dx,dy), maxd=44;
        const k=l>maxd?maxd/l:1;
        joy.x=dx*k/maxd; joy.y=dy*k/maxd;
        $("joyKnob").style.transform="translate(calc(-50% + "+(dx*k)+"px), calc(-50% + "+(dy*k)+"px))";
      } else if(lookTouch===t.identifier){
        const dx=t.clientX-lookLast[0], dy=t.clientY-lookLast[1];
        lookLast=[t.clientX,t.clientY];
        player.camYaw-=dx*0.006;
        player.camPitch=clamp(player.camPitch+dy*0.004,-0.18,0.95);
      }
    }
  },{passive:true});
  window.addEventListener("touchend",(e)=>{
    for(let i=0;i<e.changedTouches.length;i++){
      const t=e.changedTouches[i];
      if(joy.active&&t.identifier===joy.touchId){
        joy.active=false; joy.touchId=null; joy.x=0; joy.y=0;
        $("joyKnob").style.transform="translate(-50%,-50%)";
      }
      if(lookTouch===t.identifier) lookTouch=null;
    }
  },{passive:true});
  window.addEventListener("touchcancel",()=>{
    joy.active=false; joy.touchId=null; joy.x=0; joy.y=0; lookTouch=null;
    $("joyKnob").style.transform="translate(-50%,-50%)";
  },{passive:true});

  window.addEventListener("resize",()=>{ resize(); });
  if(IS_TOUCH){
    $("joystick").classList.add("on");
    $("controls").style.display="none";
  }
}

// ============================ PLAYER MOVEMENT ============================
function collideWorld(nx,nz){
  for(let i=0;i<WORLD.trees.length;i++){
    const t=WORLD.trees[i];
    const dx=nx-t.x, dz=nz-t.z;
    const d=Math.hypot(dx,dz);
    const min=t.r+0.45;
    if(d<min&&d>0.0001){ nx=t.x+dx/d*min; nz=t.z+dz/d*min; }
  }
  for(let i=0;i<WORLD.rocks.length;i++){
    const r=WORLD.rocks[i];
    const dx=nx-r.x, dz=nz-r.z;
    const d=Math.hypot(dx,dz);
    const min=r.r+0.4;
    if(d<min&&d>0.0001){ nx=r.x+dx/d*min; nz=r.z+dz/d*min; }
  }
  return [nx,nz];
}

function updatePlayer(dt){
  let ix=0, iz=0;
  if(keys.w) iz+=1;
  if(keys.s) iz-=1;
  if(keys.a) ix-=1;
  if(keys.d) ix+=1;
  ix+=joy.x; iz-=joy.y;
  let ml=Math.hypot(ix,iz);
  if(ml>1){ ix/=ml; iz/=ml; ml=1; }

  const f=[-Math.sin(player.camYaw),0,-Math.cos(player.camYaw)];
  const r=[Math.cos(player.camYaw),0,-Math.sin(player.camYaw)];
  let mx=f[0]*iz+r[0]*ix;
  let mz=f[2]*iz+r[2]*ix;
  const mlen=Math.hypot(mx,mz);
  if(mlen>0.001){ mx/=mlen; mz/=mlen; }

  const inWater=player.y<WATER_Y+0.1;
  let target=0;
  if(ml>0.05) target=(keys.shift?6.4:3.5)*(inWater?0.55:1.0)*ml;
  player.speed+=(target-player.speed)*(1-Math.exp(-dt*11));

  let nx=player.x+mx*player.speed*dt;
  let nz=player.z+mz*player.speed*dt;
  const cc=collideWorld(nx,nz);
  nx=cc[0]; nz=cc[1];

  const rad=Math.hypot(nx,nz);
  if(rad>102){ nx*=102/rad; nz*=102/rad; }

  const gNew=heightAt(nx,nz);
  if(gNew<WATER_Y-1.15){ nx=player.x; nz=player.z; }
  const curGround=heightAt(player.x,player.z);
  if(player.grounded&&gNew-curGround>0.75&&player.speed>0.2){ nx=player.x; nz=player.z; }

  const moved=Math.hypot(nx-player.x,nz-player.z);
  player.distance+=moved;
  GAME.distance=player.distance;
  player.x=nx; player.z=nz;

  const ground=heightAt(player.x,player.z);
  if(keys.space&&player.grounded){
    player.vy=7.4; player.grounded=false;
    chime(330,0.35,0,0.04);
  }
  if(player.grounded){
    player.y=ground;
    if(player.y<WATER_Y-0.55) player.y=WATER_Y-0.55;
  } else {
    player.vy-=23*dt;
    player.y+=player.vy*dt;
    if(player.y<=ground){ player.y=ground; player.vy=0; player.grounded=true; }
  }

  if(moved>0.0004){
    const ty=Math.atan2(-mx,-mz);
    const diff=normAngle((ty-player.faceYaw)*180/Math.PI);
    player.faceYaw+=diff*Math.PI/180*(1-Math.exp(-dt*14));
  }
  const targetWalk=clamp(player.speed/6.4,0,1)*(ml>0.05?1:0);
  player.walkAmt+=(targetWalk-player.walkAmt)*(1-Math.exp(-dt*8));
  player.phase+=dt*(2.6+player.speed*1.45)*player.walkAmt;
  if(player.grounded&&player.walkAmt>0.2&&Math.random()<dt*2.2) chime(120+Math.random()*40,0.16,0,0.012);
}

// ============================ MAIN LOOP ============================
let lastT=0, perfAcc=0, perfN=0;
function adaptQuality(dt){
  if(!MOBILE) return;
  perfAcc+=dt; perfN++;
  if(perfN<90) return;
  const avg=perfAcc/perfN;
  perfAcc=0; perfN=0;
  if(avg>0.031&&RENDER_SCALE>0.60){
    RENDER_SCALE=Math.max(0.60,RENDER_SCALE-0.12);
    resize();
  } else if(avg<0.019&&RENDER_SCALE<1.0){
    RENDER_SCALE=Math.min(1.0,RENDER_SCALE+0.08);
    resize();
  }
}
function frame(now){
  const t=now*0.001;
  let dt=t-lastT;
  lastT=t;
  if(dt>0.06) dt=0.06;
  if(dt<0) dt=0;
  GAME.time=t;
  if(GAME.state==="playing"){
    updatePlayer(dt);
    GAME.elapsed+=dt;
  } else {
    player.walkAmt*=0.9;
    player.speed*=0.9;
  }
  updateDialogue(dt);
  GAME.aurora+=(GAME.auroraTarget-GAME.aurora)*Math.min(1,dt*0.55);
  GAME.light+=(GAME.lightTarget-GAME.light)*Math.min(1,dt*0.55);
  if(toastTime>0){
    toastTime-=dt;
    if(toastTime<=0) $("toast").classList.add("hidden");
  }
  updatePrompt();
  updateHud();
  updateCompass();
  adaptQuality(dt);
  drawScene(t,dt);
  requestAnimationFrame(frame);
}

// ============================ INIT ============================
function init(){
  resize();
  buildTargets();
  buildWorld();
  setupCompass();
  setupInput();
  player.y=heightAt(player.x,player.z);
  updateHud();
  requestAnimationFrame((now)=>{
    lastT=now*0.001;
    requestAnimationFrame(frame);
  });
}
init();


