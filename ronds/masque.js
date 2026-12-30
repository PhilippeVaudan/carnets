// Masque magique : MobileSAM (licence Apache 2.0) exécuté sur l'appareil avec ONNX Runtime Web (licence MIT).
// L'image ne quitte jamais la page. Messages : {image} prépare une photo, {points} renvoie le masque.
import * as ort from './ort.mjs';
const FICHIERS=[['ort.wasm',14848852],['encodeur.onnx',14251109],['decodeur.onnx',8399271]],TOTAL=FICHIERS.reduce((a,f)=>a+f[1],0);
let recu=0,enc,dec,emb,taille;
async function lit([nom]){const r=await fetch(new URL(nom,self.location.href));if(!r.ok)throw Error(nom+' '+r.status);
  if(!r.body)return new Uint8Array(await r.arrayBuffer());
  const L=[],rd=r.body.getReader();let n=0;for(;;){const{done,value}=await rd.read();if(done)break;L.push(value);n+=value.length;recu+=value.length;postMessage({t:'charge',pc:Math.min(99,Math.round(recu/TOTAL*100))})}
  const o=new Uint8Array(n);let p=0;for(const b of L){o.set(b,p);p+=b.length}return o}
const pret=(async()=>{const[w,e,d]=await Promise.all(FICHIERS.map(lit));ort.env.wasm.wasmBinary=w;ort.env.wasm.numThreads=1;ort.env.logLevel='error';
  const o={executionProviders:['wasm'],graphOptimizationLevel:'all',enableCpuMemArena:false};postMessage({t:'prepare'});
  enc=await ort.InferenceSession.create(e,o);dec=await ort.InferenceSession.create(d,o)})();
async function image({w,h,rgb}){emb=null;const k=1024/Math.max(w,h),W=Math.round(w*k),H=Math.round(h*k),x=new Float32Array(3*1024*1024),M=[123.675,116.28,103.53],D=[58.395,57.12,57.375];
  for(let y=0;y<H;y++){const fy=Math.min(h-1,Math.max(0,(y+.5)/k-.5)),y0=fy|0,y1=Math.min(h-1,y0+1),v=fy-y0;for(let i=0;i<W;i++){const fx=Math.min(w-1,Math.max(0,(i+.5)/k-.5)),x0=fx|0,x1=Math.min(w-1,x0+1),u=fx-x0;
    for(let c=0;c<3;c++){const p=(a,b)=>rgb[(b*w+a)*3+c],z=(p(x0,y0)*(1-u)+p(x1,y0)*u)*(1-v)+(p(x0,y1)*(1-u)+p(x1,y1)*u)*v;x[c*1048576+y*1024+i]=(z-M[c])/D[c]}}}
  const r=await enc.run({x:new ort.Tensor('float32',x,[1,3,1024,1024])});emb=r.image_embeddings;taille={w,h,k}}
async function points(P){const{w,h,k}=taille,n=P.length+1,c=new Float32Array(n*2),l=new Float32Array(n);P.forEach((p,i)=>{c[2*i]=p.x*w*k;c[2*i+1]=p.y*h*k;l[i]=p.l});l[n-1]=-1;const T=(a,d)=>new ort.Tensor('float32',a,d);
  const r=await dec.run({image_embeddings:emb,point_coords:T(c,[1,n,2]),point_labels:T(l,[1,n]),mask_input:T(new Float32Array(65536),[1,1,256,256]),has_mask_input:T(new Float32Array(1),[1]),orig_im_size:T(Float32Array.of(h,w),[2])},['masks','iou_predictions']);
  const s=r.iou_predictions.data;let b=0;if(P.length===1){b=1;for(let i=2;i<4;i++)if(s[i]>s[b]-.03)b=i} // un seul toucher : à qualité égale, l'objet le plus entier
  const m=r.masks.data,o=new Uint8Array(w*h);for(let i=0;i<o.length;i++)o[i]=m[b*w*h+i]>0?1:0;return nettoie(o,w,h,P)}
// Lisse le bord, bouche les petits trous et retire les miettes éloignées des points touchés
function nettoie(o,w,h,P){const n=w*h,r=Math.max(2,Math.round(Math.max(w,h)/220));let s=Float32Array.from(o);
  for(const hor of[1,0,1,0]){const q=new Float32Array(n),L=hor?w:h,M=hor?h:w,a=hor?1:w,b=hor?w:1;for(let j=0;j<M;j++){const at=i=>s[j*b+Math.min(L-1,Math.max(0,i))*a];let t=0;for(let i=-r;i<=r;i++)t+=at(i);for(let i=0;i<L;i++){q[j*b+i*a]=t/(2*r+1);t+=at(i+r+1)-at(i-r)}}s=q}
  const m=new Uint8Array(n);let tot=0;for(let i=0;i<n;i++)tot+=m[i]=s[i]>.5?1:0;if(!tot)return o;
  const pile=new Int32Array(n),bons=new Set(P.filter(p=>p.l).map(p=>Math.min(h-1,p.y*h|0)*w+Math.min(w-1,p.x*w|0)));
  for(const v of[1,0]){const vu=new Uint8Array(n);for(let k=0;k<n;k++){if(vu[k]||m[k]!==v)continue;let a=0,b=0,garde=false,bord=false;pile[b++]=k;vu[k]=1;while(a<b){const i=pile[a++],x=i%w;if(bons.has(i))garde=true;const add=j=>{if(!vu[j]&&m[j]===v){vu[j]=1;pile[b++]=j}};if(x>0)add(i-1);else bord=true;if(x<w-1)add(i+1);else bord=true;if(i>=w)add(i-w);else bord=true;if(i<n-w)add(i+w);else bord=true}
    if(v?!garde&&b<tot*.08:!bord&&b<tot*.004)for(let i=0;i<b;i++)m[pile[i]]=1-v}}
  return m}
let file=Promise.resolve();
onmessage=e=>{const d=e.data;file=file.then(async()=>{try{await pret;if(d.image){postMessage({t:'analyse'});await image(d.image)}const m=await points(d.points);postMessage({t:'masque',id:d.id,m},[m.buffer])}catch(x){postMessage({t:'erreur',id:d.id,x:String(x?.message||x)})}})};
