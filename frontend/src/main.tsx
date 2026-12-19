import React,{useState,useRef,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import './style.css'

const api='/api/v1/', initial={name:'fixed',n:2,duration:300,demand:400,u:2,v:0,seed:92001,truck:0.1,closure:false,weight:1}
const names={fixed:'Fixed time',pressure:'Max pressure',actuated:'Queue actuated',ppo:'PPO',dqn:'Double DQN',traffic:'Traffic-only PPO'}
const fmt=(v:any)=>v==null?'—':Number(v).toFixed(2)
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
 const [cfg,set]=useState(initial),[data,show]=useState<any>({}),[tab,go]=useState('Simulator'),[history,save]=useState<any[]>([]),[bench,get]=useState<any>({}),[err,warn]=useState(''),[dark,theme]=useState(false),[heat,toggle]=useState(true),[node,select]=useState('A0'),[series,plot]=useState<any[]>([]),[online,connect]=useState(false)
 async function read(url:string){const r=await fetch(api+url);if(!r.ok)throw Error(r.statusText);return r.json()}
 useEffect(()=>{
 let ws:WebSocket,timer,off=false
 function open(){
 ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+api+'ws')
 ws.onopen=()=>{connect(true);warn('');read('results').then(get).catch(e=>warn(e.message))}
 ws.onmessage=e=>{const s=JSON.parse(e.data);show(s)
 if(s.metrics)plot(old=>[...(old.at(-1)?.id===s.id?old:[]),{...s.metrics,id:s.id}].slice(-300))
 else plot([])
 if(['Complete','Stopped','Idle'].includes(s.status))read('history').then(save).catch(e=>warn(e.message))}
 ws.onclose=()=>{connect(false);if(!off)timer=setTimeout(open,1800)}}
 open();return()=>{off=true;clearTimeout(timer);ws.close()}
 },[])
 async function send(a:string){
 try{warn('');const r=await fetch(api+(a==='start'?a:'control/'+data.id+'/'+a),{method:'POST',headers:{'Content-Type':'application/json'},body:a==='start'?JSON.stringify(cfg):undefined})
 if(!r.ok)warn(JSON.stringify((await r.json()).detail))}catch(e){warn(String(e))}}
 const busy=['Running','Paused','Stopping'].includes(data.status),m=data.metrics||{},spot=data.nodes?.find(x=>x.id===node)
 return <main className={dark?'dark':''}><header><strong>EcoTwin</strong><span>Urban traffic lab</span><button onClick={()=>theme(!dark)}>{dark?'Light':'Dark'} mode</button></header>
 <nav>{['Simulator','Benchmarks','Training','History'].map(t=><button key={t} className={tab===t?'on':''} onClick={()=>go(t)}>{t}</button>)}</nav>
 {!online&&<p role="alert">Reconnecting to local server…</p>}{(err||data.error)&&<p role="alert">{err||data.error}</p>}
 {tab==='Simulator'?<>
 <div className="metrics">{[['CO₂ emitted',fmt(m.kg),'kg'],['Current wait¹',fmt(m.wait),'s'],['Peak excess CO₂',fmt(m.peak),'mg/m³'],['Completed trips',m.completed??'—','vehicles']].map(([label,val,unit])=><article key={label}><small>{label}</small><h2>{val} <small>{unit}</small></h2></article>)}</div>
 <div className="columns"><article><div className="row"><b>City grid · {data.time||0} s</b><span>{data.status}</span><label><input type="checkbox" checked={heat} onChange={()=>toggle(!heat)}/> Heatmap</label></div>
 <City data={data} n={data.grid?data.grid.length/6-1:cfg.n} heat={heat} select={select}/>
 <small>Excess CO₂ in mg/m³　🟢 0–20　🟡 20–50　🔴 above 50　⚪ vehicle</small>
 <p>{spot?spot.id+' · '+spot.phase+' · N/S and E/W queues '+spot.queues.join(' / '):'Start a run, then select a junction to inspect its queues.'}</p>
 <details><summary>Signal request and last reward</summary><p>Requested mask {data.action??'—'} · 1 selects east–west. Timing constraints can override it. Components update every 10 s.</p>{Object.entries(data.terms||{}).map(([k,v])=><span key={k}>{k} {fmt(v)}　</span>)}</details>
 </article><article><b>Scenario settings</b>
 <fieldset disabled={busy}><select aria-label="Controller" value={cfg.name} onChange={e=>set({...cfg,name:e.target.value})}>{Object.entries(names).filter(([k])=>k!=='traffic').map(([k,v])=><option key={k} value={k} disabled={['ppo','dqn'].includes(k)&&(!bench.models?.includes(k)||cfg.n!==2)}>{v}</option>)}</select>
 {Object.entries({demand:'Vehicles/h per entry',duration:'Duration (s)',n:'Grid side (2–4)',u:'East wind (m/s)',v:'North wind (m/s)',truck:'Truck fraction',seed:'Seed',weight:'CO₂ score weight'}).map(([k,label])=><label key={k}>{label}<input type="number" step={['truck','weight'].includes(k)?.1:k==='duration'?10:1} value={cfg[k]} onChange={e=>set({...cfg,[k]:+e.target.value,...(k==='n'?{name:'fixed'}:{})})}/></label>)}
 <label>Close west entry 0<input type="checkbox" checked={cfg.closure} onChange={e=>set({...cfg,closure:e.target.checked})}/></label></fieldset>
 {busy?<><button onClick={()=>send(data.status==='Paused'?'resume':'pause')}>{data.status==='Paused'?'Resume':'Pause'}</button><button onClick={()=>send('stop')}>Stop</button></>:<button disabled={!online} className="on" onClick={()=>send('start')}>Start simulation →</button>}
 <p>Weight changes scoring only. Learned policies use the 2 × 2 grid.</p></article></div>
 <div className="pair">{[['kg','Cumulative CO₂ (kg)'],['wait','¹ Time average of current stop duration (s)']].map(([k,label])=><article key={k}>{label}<Trend values={series.map(x=>x[k])}/></article>)}</div></>:
 tab==='Training'?<div className="pair">{Object.entries(bench.training||{}).map(([k,v]:any)=><article key={k}>{names[k]} · return per episode<Trend values={v.map(x=>x.reward)}/><p>Latest episode {v.at(-1)?.episode} · learning rate {v.at(-1)?.lr}</p></article>)}</div>:
 tab==='Benchmarks'?<article><h2>Matched scenarios</h2><p>Five seeds per condition · 300 seconds each · mean values. Compare completed trips alongside emissions.</p><a href={api+'csv'}>Export raw CSV</a><table><thead><tr>{['Scenario','Controller','CO₂ kg','Wait s','Trips','Peak mg/m³'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{bench.summary?.map((r,i)=><tr key={i}><td>{r.scenario}</td><td>{names[r.model]}</td>{['kg','wait','completed','peak'].map(k=><td key={k}>{fmt(r[k])}</td>)}</tr>)}</tbody></table></article>:
 <article><h2>Local runs</h2><a href={'data:application/json,'+encodeURIComponent(JSON.stringify(history))} download="history.json">Export JSON</a>{history.map(r=><p key={r.id}>{names[r.config.name]} · {r.time}s · {r.status} · {fmt(r.metrics.kg)} kg · seed {r.config.seed} <button disabled={busy} onClick={()=>{set(r.config);go('Simulator')}}>Use settings</button></p>)}</article>}
 <footer>SUMO simulation · Synthetic demand · Estimated concentrations above background</footer></main>
}
createRoot(document.getElementById('root')).render(<App/>)
