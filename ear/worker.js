/* Hears piano notes. Runs beside the page so nothing freezes. */
import*as ort from'./ort.mjs';
const SR=16000,HOP=256,NF=2048,MEL=256;let F,T,FB;
const unzip=async b=>new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
function bank(){const h=f=>2595*Math.log10(1+f/700),top=h(SR/2),p=[];for(let i=0;i<MEL+2;i++)p.push(700*(10**(top*i/(MEL+1)/2595)-1));const o=[];for(let m=0;m<MEL;m++){const a=p[m],b=p[m+1],c=p[m+2],n=2/(c-a),l=[];for(let k=0;k<=NF/2;k++){const f=k*SR/NF,v=Math.min((f-a)/(b-a),(c-f)/(c-b));if(v>0)l.push([k,v*n])}o.push(l)}return o}
const W=new Float32Array(NF).map((_,i)=>.5-.5*Math.cos(2*Math.PI*i/NF)),co=new Float32Array(NF/2),si=new Float32Array(NF/2),rv=new Uint16Array(NF);for(let i=0;i<NF/2;i++){co[i]=Math.cos(2*Math.PI*i/NF);si[i]=Math.sin(2*Math.PI*i/NF)}for(let i=0,b=11;i<NF;i++){let r=0;for(let j=0;j<b;j++)r|=(i>>j&1)<<(b-1-j);rv[i]=r}
const re=new Float32Array(NF),im=new Float32Array(NF),pw=new Float32Array(NF/2+1);
function frame(x,c,out,j){for(let i=0;i<NF;i++){const q=c-NF/2+i;re[rv[i]]=(q<0||q>=x.length?0:x[q])*W[i]}im.fill(0);for(let n=2;n<=NF;n*=2){const h=n/2,s=NF/n;for(let i=0;i<NF;i+=n)for(let k=0;k<h;k++){const a=co[k*s],b=-si[k*s],u=re[i+k+h],v=im[i+k+h],tr=u*a-v*b,ti=u*b+v*a;re[i+k+h]=re[i+k]-tr;im[i+k+h]=im[i+k]-ti;re[i+k]+=tr;im[i+k]+=ti}}
  for(let k=0;k<=NF/2;k++)pw[k]=re[k]*re[k]+im[k]*im[k];for(let m=0;m<MEL;m++){let s=0;for(const[k,w]of FB[m])s+=pw[k]*w;out[j*MEL+m]=Math.log(s+1e-8)}}
onmessage=async e=>{const d=e.data;try{
  if(d.boot){FB=bank();const[r,f,t]=await Promise.all(d.boot.map(unzip));ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=r.buffer;const o={executionProviders:['wasm'],graphOptimizationLevel:'all'};F=await ort.InferenceSession.create(f,o);T=await ort.InferenceSession.create(t,o);postMessage({ready:1});return}
  // one block: 128 steps of 16 ms, looking half a second either side
  const{x,b}=d,first=b*128,G=new Float32Array(192*MEL);let loud=-99;for(let j=0;j<192;j++){const c=(first+j-32)*HOP;if(c<0||c>d.len)G.fill(Math.log(1e-8),j*MEL,(j+1)*MEL);else{frame(x,c-d.at,G,j)}}
  for(let i=0;i<G.length;i++)if(G[i]>loud)loud=G[i];if(loud<-7){postMessage({b,quiet:1});return}
  const H=new Float32Array(128*88*256),Z=88*256;for(let i=0;i<128;i+=2){const s=new Float32Array(MEL*65);for(let j=0;j<65;j++)for(let m=0;m<MEL;m++)s[m*65+j]=G[(i+j)*MEL+m];const h=(await F.run({spec:new ort.Tensor('float32',s,[1,MEL,65])})).h;H.set(h.data.subarray(0,Z),i*Z);h.dispose&&h.dispose()}
  for(let i=1;i<128;i+=2){const n=i<127?i+1:i-1;for(let k=0;k<Z;k++)H[i*Z+k]=(H[(i-1)*Z+k]+H[n*Z+k])/2}
  const r=await T.run({h:new ort.Tensor('float32',H,[128,88,256])});postMessage({b,on:r.onset.data.slice(),mp:r.mpe.data.slice(),ve:Uint8Array.from(r.velocity.data)})
}catch(err){postMessage({fail:String(err&&err.message||err),b:d.b})}};
