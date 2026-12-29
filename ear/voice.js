/* Follows the pitch of a voice or a whistle. SwiftF0 by Lars Nieradzik, MIT licence. Runs beside the page so nothing freezes. */
import*as ort from'./ort.mjs';
const unzip=async b=>new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
onmessage=async e=>{try{const{run,model,x}=e.data;ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=(await unzip(run)).buffer;const s=await ort.InferenceSession.create(new Uint8Array(model),{executionProviders:['wasm']}),n=Math.max(1,Math.floor(x.length/256)),p=new Float32Array(n),c=new Float32Array(n),t=v=>new ort.Tensor('float32',Float32Array.of(v),[]);
  for(let a=0;a<n;a+=900){const z=Math.min(n,a+900),l=Math.max(0,a-64),y=x.slice(l*256,Math.min(x.length,(z+64)*256)),r=await s.run({audio:new ort.Tensor('float32',y,[1,y.length]),fmin:t(60),fmax:t(2093)});for(let k=a;k<z;k++){const h=Number(r.pitch.data[k-l]);p[k]=h>0?69+12*Math.log2(h/440):0;c[k]=r.confidence.data[k-l]||0}}
  postMessage({p,c})}catch(err){postMessage({fail:String(err&&err.message||err)})}};
