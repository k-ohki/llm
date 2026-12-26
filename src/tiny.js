/* ===== tiny Transformer: 2層・4ヘッド・RMSNorm・RoPE・ReLU MLP・重み共有。順伝播と逆伝播を素の JS で書いたもの ===== */
const TG=(()=>{
 const AN=['ねこは','いぬは','くまは','とりは','さるは','うさぎは'],FD=['さかな','にく','はちみつ','むし','バナナ','にんじん'];
 const VO=[...AN,...FD,'が','すき','。','を','たべた'];
 const ID=new Map(VO.map((w,i)=>[w,i])),V=VO.length,D=32,H=4,L=2,Dh=D/H,F=96,TM=48;
 const cfg={V,D,H,L,Dh,F,TM};
 const rngf=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
 const cos=new Float32Array(TM*Dh/2),sin=new Float32Array(TM*Dh/2);
 for(let t=0;t<TM;t++)for(let i=0;i<Dh/2;i++){const a=t/Math.pow(4,2*i/Dh);cos[t*Dh/2+i]=Math.cos(a);sin[t*Dh/2+i]=Math.sin(a)}
 function init(seed){const r=rngf(seed),n=()=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(6.283185*r());const P={};
  const mk=(k,sh,sd)=>{const a=new Float32Array(sh.reduce((x,y)=>x*y,1));for(let i=0;i<a.length;i++)a[i]=sd===null?1:n()*sd;a.sh=sh;P[k]=a};
  mk('embed',[V,D],.2);for(let l=0;l<L;l++){const p='layers.'+l+'.';mk(p+'norm1',[D],null);for(const q of['q','k','v'])mk(p+q,[D,D],1/Math.sqrt(D));mk(p+'o',[D,D],.5/Math.sqrt(D));mk(p+'norm2',[D],null);mk(p+'up',[F,D],1/Math.sqrt(D));mk(p+'down',[D,F],.5/Math.sqrt(F))}mk('norm',[D],null);return P}
 const mv=(W,x,xo,y,yo,n,m)=>{for(let i=0;i<n;i++){let s=0;const o=i*m;for(let j=0;j<m;j++)s+=W[o+j]*x[xo+j];y[yo+i]=s}};
 const rms=(x,g,T)=>{const y=new Float32Array(T*D),r=new Float32Array(T);for(let t=0;t<T;t++){let s=0;for(let i=0;i<D;i++)s+=x[t*D+i]**2;r[t]=1/Math.sqrt(s/D+1e-6);for(let i=0;i<D;i++)y[t*D+i]=x[t*D+i]*r[t]*g[i]}return{y,r}};
 const rot=(q,T,sg)=>{for(let t=0;t<T;t++)for(let h=0;h<H;h++)for(let i=0;i<Dh/2;i++){const o=t*D+h*Dh+2*i,c=cos[t*Dh/2+i],s=sg*sin[t*Dh/2+i],a=q[o],b=q[o+1];q[o]=a*c-b*s;q[o+1]=a*s+b*c}};
 function lens(P,x){const n=rms(x,P.norm,x.length/D),T=x.length/D,z=new Float32Array(T*V);for(let t=0;t<T;t++)mv(P.embed,n.y,t*D,z,t*V,V,D);return{z,n}}
 const soft=(z,o,n)=>{let m=-1e9;for(let i=0;i<n;i++)m=Math.max(m,z[o+i]);let s=0;const p=new Float32Array(n);for(let i=0;i<n;i++){p[i]=Math.exp(z[o+i]-m);s+=p[i]}for(let i=0;i<n;i++)p[i]/=s;return p};
 /* off: {heads:Set('l.h'), mlp:Set(l)} で部品を止められる */
 function forward(P,ids,off){const T=ids.length;let x=new Float32Array(T*D);for(let t=0;t<T;t++)for(let i=0;i<D;i++)x[t*D+i]=P.embed[ids[t]*D+i];const C={T,ids,ly:[],xs:[x]};
  for(let l=0;l<L;l++){const p='layers.'+l+'.',c={x};const n1=rms(x,P[p+'norm1'],T);c.n1=n1;c.q=new Float32Array(T*D);c.k=new Float32Array(T*D);c.v=new Float32Array(T*D);
   for(let t=0;t<T;t++){mv(P[p+'q'],n1.y,t*D,c.q,t*D,D,D);mv(P[p+'k'],n1.y,t*D,c.k,t*D,D,D);mv(P[p+'v'],n1.y,t*D,c.v,t*D,D,D)}rot(c.q,T,1);rot(c.k,T,1);
   c.a=new Float32Array(H*T*T);c.z=new Float32Array(T*D);const sc=1/Math.sqrt(Dh);
   for(let h=0;h<H;h++){const dead=off&&off.heads&&off.heads.has(l+'.'+h);for(let t=0;t<T;t++){const s=new Float32Array(t+1);for(let u=0;u<=t;u++){let d=0;for(let i=0;i<Dh;i++)d+=c.q[t*D+h*Dh+i]*c.k[u*D+h*Dh+i];s[u]=d*sc}const w=soft(s,0,t+1);for(let u=0;u<=t;u++){c.a[(h*T+t)*T+u]=w[u];if(!dead)for(let i=0;i<Dh;i++)c.z[t*D+h*Dh+i]+=w[u]*c.v[u*D+h*Dh+i]}}}
   const x1=new Float32Array(T*D),tmp=new Float32Array(D);for(let t=0;t<T;t++){mv(P[p+'o'],c.z,t*D,tmp,0,D,D);for(let i=0;i<D;i++)x1[t*D+i]=x[t*D+i]+tmp[i]}c.x1=x1;C.xs.push(x1);
   const n2=rms(x1,P[p+'norm2'],T);c.n2=n2;c.h=new Float32Array(T*F);const x2=new Float32Array(T*D),md=off&&off.mlp&&off.mlp.has(l);
   for(let t=0;t<T;t++){mv(P[p+'up'],n2.y,t*D,c.h,t*F,F,D);for(let i=0;i<F;i++)if(c.h[t*F+i]<0)c.h[t*F+i]=0;mv(P[p+'down'],c.h,t*F,tmp,0,D,F);for(let i=0;i<D;i++)x2[t*D+i]=x1[t*D+i]+(md?0:tmp[i])}
   x=x2;C.xs.push(x2);C.ly.push(c)}
  const e=lens(P,x);C.nf=e.n;C.z=e.z;C.x=x;return C}
 const grads=P=>{const G={};for(const k in P)G[k]=new Float32Array(P[k].length);return G};
 const og=(G,go,go0,x,xo,n,m)=>{for(let i=0;i<n;i++){const g=go[go0+i];if(g===0)continue;const o=i*m;for(let j=0;j<m;j++)G[o+j]+=g*x[xo+j]}};
 const tv=(W,go,go0,gx,xo,n,m)=>{for(let i=0;i<n;i++){const g=go[go0+i];if(g===0)continue;const o=i*m;for(let j=0;j<m;j++)gx[xo+j]+=g*W[o+j]}};
 const rmsB=(x,g,n,gy,Gg,gx,T)=>{for(let t=0;t<T;t++){let d=0;const r=n.r[t];for(let i=0;i<D;i++){const xi=x[t*D+i];Gg[i]+=gy[t*D+i]*xi*r;d+=gy[t*D+i]*g[i]*xi}for(let i=0;i<D;i++)gx[t*D+i]+=gy[t*D+i]*g[i]*r-x[t*D+i]*d*r*r*r/D}};
 function backward(P,G,C,sc){const{T,ids}=C;let loss=0;const gn=new Float32Array(T*D),gz=new Float32Array(V);
  for(let t=0;t<T-1;t++){const p=soft(C.z,t*V,V),y=ids[t+1];loss-=Math.log(p[y]+1e-9);for(let i=0;i<V;i++)gz[i]=(p[i]-(i===y?1:0))*sc/(T-1);og(G.embed,gz,0,C.nf.y,t*D,V,D);tv(P.embed,gz,0,gn,t*D,V,D)}
  let gx=new Float32Array(T*D);rmsB(C.x,P.norm,C.nf,gn,G.norm,gx,T);
  for(let l=L-1;l>=0;l--){const p='layers.'+l+'.',c=C.ly[l];const gy=new Float32Array(T*D),gh=new Float32Array(T*F);
   for(let t=0;t<T;t++){og(G[p+'down'],gx,t*D,c.h,t*F,D,F);tv(P[p+'down'],gx,t*D,gh,t*F,D,F);for(let i=0;i<F;i++)if(c.h[t*F+i]<=0)gh[t*F+i]=0;og(G[p+'up'],gh,t*F,c.n2.y,t*D,F,D);tv(P[p+'up'],gh,t*F,gy,t*D,F,D)}
   rmsB(c.x1,P[p+'norm2'],c.n2,gy,G[p+'norm2'],gx,T);
   const gzz=new Float32Array(T*D),gq=new Float32Array(T*D),gk=new Float32Array(T*D),gv=new Float32Array(T*D),s2=1/Math.sqrt(Dh);
   for(let t=0;t<T;t++){og(G[p+'o'],gx,t*D,c.z,t*D,D,D);tv(P[p+'o'],gx,t*D,gzz,t*D,D,D)}
   for(let h=0;h<H;h++)for(let t=0;t<T;t++){const ga=new Float32Array(t+1);let m=0;for(let u=0;u<=t;u++){const w=c.a[(h*T+t)*T+u];let d=0;for(let i=0;i<Dh;i++){const g=gzz[t*D+h*Dh+i];d+=g*c.v[u*D+h*Dh+i];gv[u*D+h*Dh+i]+=g*w}ga[u]=d;m+=d*w}
    for(let u=0;u<=t;u++){const g=c.a[(h*T+t)*T+u]*(ga[u]-m)*s2;for(let i=0;i<Dh;i++){gq[t*D+h*Dh+i]+=g*c.k[u*D+h*Dh+i];gk[u*D+h*Dh+i]+=g*c.q[t*D+h*Dh+i]}}}
   rot(gq,T,-1);rot(gk,T,-1);const g1=new Float32Array(T*D);
   for(let t=0;t<T;t++)for(const[q,g]of[['q',gq],['k',gk],['v',gv]]){og(G[p+q],g,t*D,c.n1.y,t*D,D,D);tv(P[p+q],g,t*D,g1,t*D,D,D)}
   rmsB(c.x,P[p+'norm1'],c.n1,g1,G[p+'norm1'],gx,T)}
  for(let t=0;t<T;t++)for(let i=0;i<D;i++)G.embed[ids[t]*D+i]+=gx[t*D+i];return loss/(T-1)}
 /* 学習データ:誰が何を好きかは毎回ランダム。だから答えは「文脈を見る」しかない */
 function story(r,n0,q0){const pick=(a,n)=>{a=a.slice();const o=[];while(o.length<n)o.push(a.splice(Math.floor(r()*a.length),1)[0]);return o};const n=n0||2+(r()<.5?1:0),A=pick(AN,n),X=pick(FD,n),o=[];
  A.forEach((a,i)=>o.push(a,X[i],'が','すき','。'));
  const q=q0||3+Math.floor(r()*2);for(let j=0;j<q;j++){const i=Math.floor(r()*n);o.push(A[i],X[i],'を','たべた','。')}return o.map(w=>ID.get(w))}
 function trainer(P,seed){const r=rngf(seed),m=grads(P),v=grads(P);let n=0;return{get n(){return n},step(lr,B,n0,q0){const G=grads(P);let l=0;for(let b=0;b<B;b++){const s=story(r,n0,q0);l+=backward(P,G,forward(P,s),1/B)}n++;let gn=0;for(const k in G)for(let i=0;i<G[k].length;i++)gn+=G[k][i]**2;const cl=Math.min(1,1/Math.sqrt(gn));
   const a=lr*Math.min(1,n/50),c1=1-.9**n,c2=1-.99**n;for(const k in P){const p=P[k],g=G[k],mm=m[k],vv=v[k];for(let i=0;i<p.length;i++){const q=g[i]*cl;mm[i]=.9*mm[i]+.1*q;vv[i]=.99*vv[i]+.01*q*q;p[i]-=a*mm[i]/c1/(Math.sqrt(vv[i]/c2)+1e-8)}}return l/B}}}
 /* 「A は X が すき … A は」の次に X を当てられるか */
 function recall(P,seed,N,n0,q0){const r=rngf(seed);let ok=0,tot=0;const eat=ID.get('を');for(let k=0;k<N;k++){const s=story(r,n0,q0),C=forward(P,s);for(let t=1;t<s.length;t++)if(s[t]===eat){const p=soft(C.z,(t-2)*V,V);let b=0;for(let i=1;i<V;i++)if(p[i]>p[b])b=i;ok+=b===s[t-1];tot++}}return ok/tot}
 return{VO,ID,AN,FD,cfg,init,forward,backward,grads,story,trainer,recall,soft,lens,rngf}
})();
