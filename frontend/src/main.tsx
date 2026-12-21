import React,{useState,useRef,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import './style.css'

const api='/api/v1/', initial={name:'fixed',n:2,duration:300,demand:400,u:2,v:0,seed:92001,truck:0.1,closure:false,weight:1,demand_profile:null as string|null,start_time:"08:00",demand_scale:1}
const names={fixed:'Fixed time',pressure:'Max pressure',actuated:'Queue actuated',ppo:'PPO',dqn:'Double DQN',traffic:'Traffic-only PPO',shared_ppo:'Shared PPO (multi-agent)'}
const fmt=(v:any)=>v==null?'—':Number(v).toFixed(2)
const labels={demand:'Vehicles per hour',duration:'Simulation duration',n:'City grid size',u:'East wind',v:'North wind',truck:'Truck fraction',seed:'Seed',weight:'CO₂ score weight',name:'Controller',demand_profile:'Demand profile',start_time:'Start time',demand_scale:'Demand scale'}
const limits={demand:[0,1200,1],duration:[10,1800,10],n:[2,4,1],u:[-12,12,0],v:[-12,12,0],truck:[0,1,0],seed:[1,2147483646,1],weight:[0,3,0],demand_scale:[0,3,0]}
type Issue={field?:string,message:string}
function validate(cfg:typeof initial):Issue[]{
 return Object.entries(limits).flatMap(([field,[min,max,step]])=>{
 const value=cfg[field]; const label=labels[field]
 if(typeof value!=='number'||!Number.isFinite(value)||value<min||value>max)return [{field,message:`${label} must be between ${min} and ${max}. Entered: ${value}.`}]
 if(step&&value%step!==0)return [{field,message:`${label} must be ${step===1?'a whole number':`a multiple of ${step}`}.`}]
 return []})
}
function responseIssues(detail:any):Issue[]{
 if(Array.isArray(detail))return detail.map(x=>{const field=String(x.loc?.at(-1)??'');return {field,message:`${labels[field]||field||'Input'}: ${x.msg||'Invalid value'}${x.input===undefined?'':` (entered: ${String(x.input)})`}`}})
 return [{message:typeof detail==='string'?detail:'The server could not complete the request.'}]
}
function ErrorPopup({issues,close}:{issues:Issue[],close:()=>void}){
 const ref=useRef<HTMLDialogElement>(null)
 useEffect(()=>{const d=ref.current;if(d&&!d.open)d.showModal();return()=>{if(d?.open)d.close()}},[])
 return <dialog ref={ref} className="error-popup" aria-labelledby="error-title" onCancel={e=>{e.preventDefault();close()}}>
 <h2 id="error-title">{issues.some(x=>x.field)?'Invalid simulation inputs':'EcoTwin error'}</h2>
 <p>Please review the following:</p><ul>{issues.map((x,i)=><li key={i}>{x.message}</li>)}</ul>
 <button autoFocus className="on" onClick={close}>OK — dismiss</button></dialog>
}
function Trend({values,color='#20b787'}){
 if(!values.length)return <p>Waiting for data</p>
 const lo=Math.min(...values),hi=Math.max(...values)
 return <><svg viewBox="0 0 400 80" width="100%" aria-label={'Range '+lo+' to '+hi}><polyline fill="none" stroke={color} strokeWidth="2.5" points={values.map((x,i)=>[400*i/Math.max(1,values.length-1),76-70*(x-lo)/(hi-lo||1)].join(',')).join(' ')}/></svg><small>{fmt(lo)} – {fmt(hi)} · {values.length} samples</small></>
}
function City({data,n,heat,select}){
 const el=useRef(null),group=useRef<L.LayerGroup>(null)
 useEffect(()=>{
 const map=L.map(el.current,{crs:L.CRS.Simple,attributionControl:false,minZoom:-3,zoomSnap:.1})
 const w=(n+1)*120
 map.fitBounds([[0,0],[w,w]],{padding:[15,15]})
 for(let i=1;i<=n;i++)for(let d of [0,1]){
 const line:any=d?[[i*120,0],[i*120,w]]:[[0,i*120],[w,i*120]]
 L.polyline(line,{weight:17,color:'#415954'}).addTo(map)
 L.polyline(line,{weight:1,dashArray:'5 6',color:'#bed3cb'}).addTo(map)}
 group.current=L.layerGroup().addTo(map)
 return ()=>{map.remove()}
 },[n])
 useEffect(()=>{
 const g=group.current;g.clearLayers()
 if(heat)data.grid?.forEach((row,i)=>row.forEach((z,j)=>{
 if(z>.1)L.rectangle([[i*20,j*20],[(i+1)*20,(j+1)*20]],{stroke:false,interactive:false,fillOpacity:Math.min(.78,z/30),fillColor:z>50?'#ff6754':z>20?'#ffcb48':'#52cca8'}).addTo(g)}))
 data.cars?.forEach(([x,y])=>L.circleMarker([y,x],{radius:3,color:'#122e33',weight:1,fillColor:'#f7fcff',fillOpacity:1,interactive:false}).addTo(g))
 data.nodes?.forEach(({id,xy:[x,y],phase})=>L.marker([y,x],{icon:L.divIcon({className:'signal',html:id+' '+phase,iconSize:[68,20]})}).on('click',()=>select(id)).addTo(g))
 },[data,heat,n])
 return <div ref={el} className="city"/>
}
function App(){
 const [cfg,set]=useState(initial),[data,show]=useState<any>({}),[tab,go]=useState('Simulator'),[history,save]=useState<any[]>([]),[bench,get]=useState<any>({}),[issues,setIssues]=useState<Issue[]>([]),[invalid,setInvalid]=useState<string[]>([]),[dark,theme]=useState(false),[heat,toggle]=useState(true),[node,select]=useState('A0'),[series,plot]=useState<any[]>([]),[online,connect]=useState(false)
 const warn=(message:string)=>{if(message)setIssues([{message}]);else setIssues([])}
 function report(items:Issue[]){setIssues(items);setInvalid(items.flatMap(x=>x.field?[x.field]:[]))}
 useEffect(()=>{if(data.error)setIssues(responseIssues(data.error))},[data.error,data.id])
 async function read(url:string){const r=await fetch(api+url);if(!r.ok)throw Error(r.statusText);return r.json()}
 useEffect(()=>{
 let ws:WebSocket,timer,off=false
 function open(){
 ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+api+'ws')
 ws.onopen=()=>{connect(true);read('results').then(get).catch(e=>warn(e.message))}
 ws.onmessage=e=>{const s=JSON.parse(e.data);show(s)
 if(s.metrics)plot(old=>[...(old.at(-1)?.id===s.id?old:[]),{...s.metrics,id:s.id}].slice(-300))
 else plot([])
 if(['Complete','Stopped','Idle'].includes(s.status))read('history').then(save).catch(e=>warn(e.message))}
 ws.onclose=()=>{connect(false);if(!off)timer=setTimeout(open,1800)}}
 open();return()=>{off=true;clearTimeout(timer);ws.close()}
 },[])
 async function send(a:string){
 try{if(a==='start'){const errors=validate(cfg);if(errors.length){report(errors);return}}setIssues([]);setInvalid([]);const r=await fetch(api+(a==='start'?a:'control/'+data.id+'/'+a),{method:'POST',headers:{'Content-Type':'application/json'},body:a==='start'?JSON.stringify(cfg):undefined})
 if(!r.ok){const body=await r.json().catch(()=>null);report(responseIssues(body?.detail??`Request failed (${r.status})`))}}catch(e){warn(String(e))}}
 const busy=['Running','Paused','Stopping'].includes(data.status),m=data.metrics||{},spot=data.nodes?.find(x=>x.id===node)
 return <main className={dark?'dark':''}><header><strong>EcoTwin</strong><span>Urban traffic lab</span><button onClick={()=>theme(!dark)}>{dark?'Light':'Dark'} mode</button></header>
 <nav>{['Simulator','Benchmarks','Training','History'].map(t=><button key={t} className={tab===t?'on':''} onClick={()=>go(t)}>{t}</button>)}</nav>
 {!online&&<p role="alert">Reconnecting to local server…</p>}{issues.length>0&&<ErrorPopup issues={issues} close={()=>setIssues([])}/>}
 {tab==='Simulator'?<>
 <div className="metrics">{[['CO₂ emitted',fmt(m.kg),'kg'],['Current wait¹',fmt(m.wait),'s'],['Peak excess CO₂',fmt(m.peak),'mg/m³'],['Completed trips',m.completed??'—','vehicles']].map(([label,val,unit])=><article key={label}><small>{label}</small><h2>{val} <small>{unit}</small></h2></article>)}</div>
 <div className="columns"><article><div className="row"><b>City grid · {data.time||0} s</b><span>{data.status}</span><label><input type="checkbox" checked={heat} onChange={()=>toggle(!heat)}/> Heatmap</label></div>
 <City data={data} n={data.grid?data.grid.length/6-1:Math.max(2,Math.min(4,Math.trunc(cfg.n)||2))} heat={heat} select={select}/>
 <small>Excess CO₂ in mg/m³　🟢 0–20　🟡 20–50　🔴 above 50　⚪ vehicle</small>
 <p>{spot?spot.id+' · '+spot.phase+' · N/S and E/W queues '+spot.queues.join(' / '):'Start a run, then select a junction to inspect its queues.'}</p>
 <details><summary>Signal request and last reward</summary><p>Requested mask {data.action??'—'} · 1 selects east–west. Timing constraints can override it. Components update every 10 s.</p>{Object.entries(data.terms||{}).map(([k,v])=><span key={k}>{k} {fmt(v)}　</span>)}</details>
 </article><article><b>Scenario settings</b>
 <fieldset disabled={busy}><select aria-label="Controller" value={cfg.name} onChange={e=>set({...cfg,name:e.target.value})}>{Object.entries(names).filter(([k])=>k!=='traffic').map(([k,v])=><option key={k} value={k} disabled={(k==='shared_ppo'&&!bench.advanced?.shared_ppo)||(['ppo','dqn'].includes(k)&&(!bench.models?.includes(k)||cfg.n!==2))}>{v}</option>)}</select>
 {Object.entries({demand:'Vehicles/h per entry',duration:'Duration (s)',n:'Grid side (2–4)',u:'East wind (m/s)',v:'North wind (m/s)',truck:'Truck fraction',seed:'Seed',weight:'CO₂ score weight'}).map(([k,label])=><label key={k}>{label}<input type="number" aria-invalid={invalid.includes(k)} min={limits[k][0]} max={limits[k][1]} step={['truck','weight'].includes(k)?.1:k==='duration'?10:1} disabled={(k==='demand'&&!!cfg.demand_profile)||(k==='weight'&&cfg.name==='shared_ppo')} value={Number.isNaN(cfg[k])?'':cfg[k]} onChange={e=>{setInvalid(old=>old.filter(x=>x!==k));set({...cfg,[k]:e.target.value===''?NaN:+e.target.value,...(k==='n'&&['ppo','dqn'].includes(cfg.name)?{name:'fixed'}:{})})}}/></label>)}
 <label>Demand profile<select value={cfg.demand_profile||''} onChange={e=>set({...cfg,demand_profile:e.target.value||null})}><option value="">Constant synthetic demand</option><option value="weekday">SCATS-informed weekday</option><option value="weekend">SCATS-informed weekend</option></select></label>
 {cfg.demand_profile&&<><label>Start time<input type="time" value={cfg.start_time} onChange={e=>set({...cfg,start_time:e.target.value})}/></label><label>Demand scale<input type="number" min="0" max="3" step=".1" aria-invalid={invalid.includes('demand_scale')} value={Number.isNaN(cfg.demand_scale)?'':cfg.demand_scale} onChange={e=>{setInvalid(old=>old.filter(x=>x!=='demand_scale'));set({...cfg,demand_scale:e.target.value===''?NaN:+e.target.value})}}/></label></>}
 <label>Close west entry 0<input type="checkbox" checked={cfg.closure} onChange={e=>set({...cfg,closure:e.target.checked})}/></label></fieldset>
 {busy?<><button onClick={()=>send(data.status==='Paused'?'resume':'pause')}>{data.status==='Paused'?'Resume':'Pause'}</button><button onClick={()=>send('stop')}>Stop</button></>:<button disabled={!online} className="on" onClick={()=>send('start')}>Start simulation →</button>}
 <p>Legacy PPO/DQN require 2 × 2. Shared PPO supports 2–4 grid sides and uses its checkpoint reward configuration. Train a checkpoint before selecting it. Profile demand replaces the constant rate.</p></article></div>
 <div className="pair">{[['kg','Cumulative CO₂ (kg)'],['wait','¹ Time average of current stop duration (s)']].map(([k,label])=><article key={k}>{label}<Trend values={series.map(x=>x[k])}/></article>)}</div></>:
 tab==='Training'?<div className="pair">{Object.entries({...bench.training,...(bench.advanced?.training?.length?{shared_ppo:bench.advanced.training}:{})}).map(([k,v]:any)=><article key={k}>{names[k]} · return per episode<Trend values={v.map(x=>x.reward)}/><p>Latest episode {v.at(-1)?.episode} · learning rate {v.at(-1)?.lr}</p></article>)}</div>:
 tab==='Benchmarks'?<article><h2>Matched scenarios</h2><p>Five seeds per condition · 300 seconds each · mean values. Compare completed trips alongside emissions.</p><a href={api+'csv'}>Export raw CSV</a><table><thead><tr>{['Scenario','Controller','CO₂ kg','Wait s','Trips','Peak mg/m³'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{bench.summary?.map((r,i)=><tr key={i}><td>{r.scenario}</td><td>{names[r.model]}</td>{['kg','wait','completed','peak'].map(k=><td key={k}>{fmt(r[k])}</td>)}</tr>)}</tbody></table></article>:
 <article><h2>Local runs</h2><a href={'data:application/json,'+encodeURIComponent(JSON.stringify(history))} download="history.json">Export JSON</a>{history.map(r=><p key={r.id}>{names[r.config.name]} · {r.time}s · {r.status} · {fmt(r.metrics.kg)} kg · seed {r.config.seed} <button disabled={busy} onClick={()=>{set({...initial,...r.config});go('Simulator')}}>Use settings</button></p>)}</article>}
 <footer>SUMO simulation · Synthetic demand · Estimated concentrations above background</footer></main>
}
createRoot(document.getElementById('root')).render(<App/>)
