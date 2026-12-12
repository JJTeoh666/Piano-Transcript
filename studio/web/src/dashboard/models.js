// Model architectures (moved from piano_ml/web_static/models.js).
import {versionCompare,initializationLabel} from './training_core.mjs';
import {layoutSignalFlow,connectorPath} from './architecture_layout.mjs';
import { dashFetch } from './api.js';
export function mount(options = {}) {
  const cleanups = [];
  let alive = true;
const $=id=>document.getElementById(id), el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
const pretty=value=>value===null||value===undefined?'Not recorded':typeof value==='object'?JSON.stringify(value,null,2):String(value);
const count=value=>typeof value==='number'?value.toLocaleString('en-MY'):'Not recorded';
let catalog=[],selectedId='',detail=null,request=0,controller=null,zoom=1,diagramWidth=1000,diagramHeight=1000,activeStage=null;
function kv(values){const dl=el('dl',undefined,'key-values');for(const [key,value] of Object.entries(values)){dl.append(el('dt',key.replaceAll('_',' ')),el('dd',pretty(value)));}return dl;}
function selectInitial(data){const params=new URLSearchParams(location.search), fromUrl=params.get('model');let stored;try{stored=localStorage.getItem('piano-architecture');}catch{}return catalog.find(row=>row.id===fromUrl)?.id||catalog.find(row=>row.id===stored)?.id||data.default_id;}
async function loadCatalog(keep=true){
  try{const response=await dashFetch('architectures');if(!response.ok)throw Error('Cannot read architecture catalog.');const data=await response.json();catalog=data.models||[];renderSidebar();$('modelConnection').textContent=`${new Set(catalog.map(r=>r.version)).size} versions · local files`;const target=keep&&catalog.some(r=>r.id===selectedId)?selectedId:selectInitial(data);if(!detail||target!==selectedId)await choose(target);}
  catch(error){$('modelStatus').textContent=error.message+' Keep the local server running, then Refresh models.';$('modelStatus').hidden=false;$('modelConnection').textContent='Disconnected';}
}
function renderSidebar(){
  const filter=$('modelSearch').value.toLowerCase(),list=$('catalogList');list.replaceChildren();let current;
  for(const row of [...catalog].sort((a,b)=>versionCompare(b.version,a.version))){if(![row.name,row.version,row.kind,row.model_config?.architecture,row.report].join(' ').toLowerCase().includes(filter))continue;
    if(current?.dataset.version!==row.version){current=el('section',undefined,'catalog-group');current.dataset.version=row.version;current.append(el('h2','V'+row.version));list.append(current);}
    const button=el('button',row.name,'catalog-choice');button.setAttribute('aria-current',String(row.id===selectedId));button.dataset.modelid=row.id;
    button.append(el('small',row.kind==='defaults'?'Version defaults':row.kind==='benchmark'?`Frozen benchmark · ${row.report}`:'Current saved run'));
    if(row.initialization)button.append(el('small',initializationLabel(row.initialization)));
    button.onclick=()=>choose(row.id);current.append(button);
  }
  if(!list.children.length)list.append(el('p','No matching models.','hint'));
}
async function choose(id){
  const token=++request;controller?.abort();controller=new AbortController();const signal=controller.signal;selectedId=id;detail=null;activeStage=null;
  try{localStorage.setItem('piano-architecture',id);}catch{}
  renderSidebar();$('modelDetails').hidden=true;$('modelStatus').hidden=false;$('modelStatus').textContent='Preparing architecture details on the CPU… One synthetic input; no recordings or GPU work.';
  try{
    let response;for(let attempt=0;attempt<95;attempt++){
      response=await dashFetch('architectures/'+encodeURIComponent(id),{signal});if(response.status!==409)break;
      await new Promise((resolve,reject)=>{const timer=setTimeout(resolve,1000);signal.addEventListener('abort',()=>{clearTimeout(timer);reject(new DOMException('Aborted','AbortError'));},{once:true});});
    }
    const result=await response.json();if(!response.ok)throw Error(result.error||'Inspection failed.');if(token!==request)return;
    detail=result;zoom=1;renderDetails();$('modelStatus').hidden=true;$('modelDetails').hidden=false;fitDiagram();$('modelConnection').textContent=(result.cached?'Cached inspection':'CPU inspection complete')+' · '+result.layers.length+' modules';
  }catch(error){if(error.name==='AbortError'||token!==request)return;$('modelStatus').textContent=error.message+' Refresh models or choose another version.';}
}
function layerDetails(row){
  const box=el('div');box.append(kv({type:row.type,input_shape:row.input,output_shape:row.output,forward_calls:row.calls,direct_parameters:row.direct_parameters,subtree_parameters:row.subtree_parameters,...row.settings}));
  if(row.parameters.length){box.append(el('h4','Weight and bias tensors'));const pre=el('pre',JSON.stringify(row.parameters,null,2));box.append(pre);}
  if(row.buffers?.length){box.append(el('h4','Buffers (not trainable parameters)'),el('pre',JSON.stringify(row.buffers,null,2)));}
  if(row.source)box.append(el('p',row.source.file+':'+row.source.line,'hint'));return box;
}
function renderDetails(){
  const d=detail,entry=d.entry; $('modelHeading').replaceChildren(el('h1','V'+d.version+' · '+entry.name),el('p',entry.kind==='defaults'?'Version defaults — dimensions and potential trainable counts, before choosing a training policy.':entry.kind==='benchmark'?`Frozen benchmark snapshot from ${entry.report}. Current checkpoint changes do not replace these settings.`:'Current saved checkpoint configuration. Select again after a checkpoint changes.','model-source'),el('p',d.architecture,'model-source'),el('p',initializationLabel(d.initialization??d.training_config?.initialization),'model-source')); 
  const facts=[['Total parameters',count(d.total_parameters)],[entry.kind==='defaults'?'Potentially trainable':'Recorded trainable',count(entry.kind==='defaults'?d.configured_trainable_parameters:d.recorded_trainable_parameters)],['Prediction interval',d.interval_ms+' ms'],['Frames / four seconds',Object.values(d.output_shapes)[0]?.[1]]];$('modelFacts').replaceChildren(...facts.map(([label,value])=>{const box=el('div');box.append(el('strong',value),el('span',label));return box;}));
  $('preprocessingDetails').replaceChildren(...d.preprocessing.map(p=>kv(p)),kv({input:d.input_shape,sample_rate:d.sample_rate,hop_length:d.hop_length,output_shapes:d.output_shapes,...d.timing_notes}));
  const wrap=el('div',undefined,'table-scroll'),table=el('table'),head=el('tr');head.append(el('th','Component'),el('th','Unique parameters'));table.append(head);for(const row of d.components){const tr=el('tr');tr.append(el('td',row.name),el('td',count(row.parameters)));table.append(tr);}const total=el('tr');total.append(el('th','Total'),el('th',count(d.total_parameters)));table.append(total);wrap.append(table);
  $('parameterDetails').replaceChildren(kv({recognizer_parameters:d.recognizer_parameters,threshold_parameters:d.threshold_parameters,buffer_elements:d.buffer_elements,configured_trainable:d.configured_trainable_parameters,recorded_trainable:d.recorded_trainable_parameters}),wrap);
  $('policyDetails').replaceChildren(kv({note_duration:d.note_duration,event_targets:d.event_policy,threshold_policy:d.threshold_policy,stored_checkpoint_thresholds:d.thresholds,decoder:d.decoder_policy,primary_selection:d.selection_metric,AvgF_betas:d.selection_betas,secondary_selection:'Maximum decoded note F1 including offsets (when recorded)',losses:d.loss_definitions}));
  $('savedDetails').replaceChildren(kv({model_version:d.version,initialization:initializationLabel(d.initialization??d.training_config?.initialization),initialization_details:d.initialization??d.training_config?.initialization,checkpoint_format:d.format_version,saved_checkpoint_metadata:d.checkpoint_metadata,frozen_benchmark_settings:entry.benchmark_settings,source:d.source,model_config:d.config,saved_training_settings:Object.keys(d.training_config).length?d.training_config:null,inspection_device:d.inspection_device,inspection_dtype:d.inspection_dtype,source_revision:d.source_revision,benchmark_source_sha256:entry.source_sha256,checkpoint_role:entry.checkpoint_role}));
  renderLayers();drawDiagram();$('stageDetails').replaceChildren(el('p','Select any diagram stage to inspect its settings and child layers.'));
}
function renderLayers(){
  if(!detail)return;const filter=$('layerSearch').value.toLowerCase(),list=$('layerList');list.replaceChildren();
  for(const row of detail.layers){if(!JSON.stringify([row.id,row.type,row.settings]).toLowerCase().includes(filter))continue;const item=el('details',undefined,'layer-item');item.id='layer-'+row.id;const summary=el('summary',row.id+' · '+row.type);summary.append(el('span',count(row.direct_parameters)+' direct parameters'));item.append(summary);item.addEventListener('toggle',()=>{if(item.open&&item.children.length===1)item.append(layerDetails(row));});list.append(item);}
  if(!list.children.length)list.append(el('p','No matching layers.','hint'));
}
function stage(id){
  activeStage=id;const node=detail.graph.find(n=>n.id===id),box=$('stageDetails');box.replaceChildren(el('h3',node.label),kv({operation:node.operation,input_stages:node.parents,output_shape:node.shape,component_parameters:node.parameters}));
  const rows=node.module?detail.layers.filter(r=>r.id===node.module||r.id.startsWith(node.module+'.')):[];
  for(const row of rows){const item=el('details',undefined,'layer-item');item.append(el('summary',row.id+' · '+row.type));item.addEventListener('toggle',()=>{if(item.open&&item.children.length===1)item.append(layerDetails(row));});box.append(item);}
  for(const g of $('architectureDiagram').querySelectorAll('.architecture-node'))g.classList.toggle('selected',g.dataset.node===id);
  const trace=new Set([id]);
  function follow(key,direction){for(const edge of $('architectureDiagram').querySelectorAll('.edge-route')){if(edge.dataset[direction]===key){const next=edge.dataset[direction==='from'?'to':'from'];if(!trace.has(next)){trace.add(next);follow(next,direction);}}}}
  follow(id,'to');follow(id,'from');
  for(const edge of $('architectureDiagram').querySelectorAll('.edge-route')){const active=trace.has(edge.dataset.from)&&trace.has(edge.dataset.to);edge.classList.toggle('is-active',active);edge.classList.toggle('is-muted',!active);}
}
function svg(tag,attrs={}){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;}
function drawDiagram(){
  const root=$('architectureDiagram');root.replaceChildren();const layout=layoutSignalFlow(detail.graph),nodes=layout.nodes;diagramWidth=layout.width;diagramHeight=layout.height;
  root.setAttribute('viewBox',`0 0 ${diagramWidth} ${diagramHeight}`);
  const defs=svg('defs'),marker=svg('marker',{id:'flowArrow',viewBox:'0 0 8 6',markerWidth:7,markerHeight:7,refX:7.7,refY:3,orient:'auto',markerUnits:'strokeWidth'});marker.append(svg('path',{d:'M0,0 L0,6 L8,3 z',fill:'context-stroke'}));defs.append(marker);root.append(defs);
  for(const edge of layout.edges){const group=svg('g',{class:'edge-route branch-'+edge.branch+(edge.control?' control-edge':'')});group.dataset.from=edge.from;group.dataset.to=edge.to;const d=connectorPath(edge.points);group.append(svg('path',{d,class:'edge-halo'}),svg('path',{d,class:'flow-edge','marker-end':'url(#flowArrow)'}));const title=svg('title');title.textContent=detail.graph.find(n=>n.id===edge.from).label+' → '+detail.graph.find(n=>n.id===edge.to).label;group.append(title);root.append(group);}
  for(const node of nodes){const cardW=node.width,cardH=node.height,g=svg('g',{transform:`translate(${node.x},${node.y})`,class:'architecture-node branch-'+node.branch+(!node.module?' synthetic':''),tabindex:0,role:'button','aria-label':node.label});g.dataset.node=node.id;g.append(svg('rect',{width:cardW,height:cardH,rx:5}));const title=svg('title');title.textContent=node.label+' · '+pretty(node.shape)+(node.operation?' · '+node.operation:'');g.append(title);
    const words=node.label.split(' '),limit=cardW<200?22:29;let lines=[''];for(const word of words){if((lines.at(-1)+' '+word).length>limit&&lines.length<3)lines.push(word);else lines[lines.length-1]+=(lines.at(-1)?' ':'')+word;}
    lines.forEach((line,i)=>{const t=svg('text',{x:12,y:21+i*16,class:'node-label'});t.textContent=line;g.append(t);});
    const shape=svg('text',{x:12,y:cardH-10,class:'node-shape'});shape.textContent=node.shape?JSON.stringify(node.shape):'Shape shown in stage details';g.append(shape);
    const params=svg('text',{x:12,y:cardH-26,class:'node-shape'});params.textContent=node.module?count(node.parameters)+' parameters':node.operation?'Functional operation':'';g.append(params);
    if(node.operation&&node.module){const op=svg('text',{x:12,y:cardH-43,class:'node-description'});op.textContent=node.operation.includes('GELU')?node.operation.replace('Residual block: ','').replace('Plain block: ','').slice(0,37):node.operation.slice(0,37);g.append(op);}
    g.addEventListener('click',()=>stage(node.id));g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();stage(node.id);}});root.append(g);
  }
  applyZoom();
}
function applyZoom(){const diagram=$('architectureDiagram');diagram.style.width=diagramWidth*zoom+'px';diagram.style.height=diagramHeight*zoom+'px';}
function fitDiagram(){if(!detail)return;zoom=Math.min(1,Math.max(.18,($('diagramScroll').clientWidth-22)/diagramWidth));applyZoom();}
$('zoomIn').onclick=()=>{zoom=Math.min(2.5,zoom*1.25);applyZoom();};$('zoomOut').onclick=()=>{zoom=Math.max(.12,zoom/1.25);applyZoom();};$('fitDiagram').onclick=fitDiagram;$('resetDiagram').onclick=()=>{zoom=1;applyZoom();};
$('modelSearch').oninput=renderSidebar;$('layerSearch').oninput=renderLayers;$('refreshCatalog').onclick=()=>{detail=null;loadCatalog();};
$('expandAll').onclick=()=>{for(const item of $('layerList').children)item.open=true;};$('collapseAll').onclick=()=>{for(const item of $('layerList').children)item.open=false;};
$('architectureJSON').onclick=()=>{if(!detail)return;const a=el('a'),url=URL.createObjectURL(new Blob([JSON.stringify(detail,null,2)],{type:'application/json'}));a.href=url;a.download='architecture-v'+detail.version+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
loadCatalog(false);
cleanups.push(() => controller?.abort());
  return () => {
    alive = false;
    for (const cleanup of cleanups) cleanup();
  };
}
