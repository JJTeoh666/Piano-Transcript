import {barPosition,benchmarkReference,benchmarkRow,chartMaximum,sortRows,sortChartRows,defaultReport,singleModelCommand,metricDefinitions,overallMetric,exportBenchmark,benchmarkCSV} from './benchmark_core.mjs';
import {modelColor} from './chart_theme.mjs';
const el=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;};
const fmt=(value,digits=4)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(digits):'Not recorded';
function download(data,type,name){const a=el('a'),url=URL.createObjectURL(data instanceof Blob?data:new Blob([data],{type}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
export class BenchmarkView {
  constructor(container){
    this.container=container;this.reports=[];this.state={reportId:null,selection:{},sortKey:'overall',ascending:false,chartSorts:{}};
    try{Object.assign(this.state,JSON.parse(localStorage.getItem('piano-benchmarks')||'{}'));}catch{}
    if(!this.state.chartSorts||typeof this.state.chartSorts!=='object')this.state.chartSorts={};
    this.container.innerHTML=`<div class="bench-controls"><label>Benchmark report<select id="benchmarkReport"></select></label><p id="benchmarkContext" class="hint"></p></div>
      <details class="benchmark-run-help"><summary>Benchmark only a new model</summary><p>The website reads saved scores. Use this command in the project terminal to evaluate one checkpoint and add its results to the all-model benchmark.</p>
      <label for="benchmarkCheckpoint">New model checkpoint</label><input id="benchmarkCheckpoint" type="text" spellcheck="false" aria-describedby="benchmarkRunHelp">
      <p id="benchmarkRunHelp" class="hint"></p><label for="benchmarkCommand">Command to run from the project folder</label><textarea id="benchmarkCommand" readonly rows="4" spellcheck="false"></textarea>
      <button id="benchmarkCopyCommand">Copy command</button><span id="benchmarkCopyStatus" role="status"></span></details>
      <div class="bench-layout"><aside><div class="row"><h3>Models & runs</h3><button id="benchAll">All</button><button id="benchNone">None</button></div><div id="benchmarkModels"></div></aside>
      <section class="bench-content"><details id="scoreExplanation"><summary>How the overall score works</summary><p>The score emphasizes note durations: 45% held-out note F1, 15% onset F1, 30% offset accuracy and 10% pedal activity F1.</p><p>Offset quality = 1 / (1 + offset MAE / 50 ms). At 0, 50 and 100 ms it is 1, 0.5 and 0.333. Overall = 45 × note F1 + 15 × onset F1 + 30 × offset quality + 10 × pedal F1.</p><p>Each contribution is in points; the total is out of 100. Missing components have no score. Stored-threshold F1 and runtime stay separate. This display score does not select training checkpoints or change the benchmark's note-F1 winner.</p></details>
      <p id="benchmarkReferenceContext" class="hint" hidden></p><div id="benchmarkCharts"></div><div class="exports"><button id="benchmarkCSV">Export CSV</button><button id="benchmarkJSON">Export JSON</button><button id="benchmarkPNG">Export charts PNG</button></div>
      <div class="table-scroll"><table id="benchmarkTable"><caption>Visible models · overall score uses held-out recognition metrics</caption></table></div></section></div>`;
    this.get('benchmarkReport').onchange=e=>{this.state.reportId=e.target.value;this.save();this.render();};
    this.get('benchmarkCheckpoint').value=this.state.checkpointPath||'checkpoints/piano-v12.10.pt';
    this.get('benchmarkCheckpoint').oninput=e=>{this.state.checkpointPath=e.target.value;this.save();this.updateCommand();};
    this.get('benchmarkCopyCommand').onclick=async()=>{try{await navigator.clipboard.writeText(this.get('benchmarkCommand').value);this.get('benchmarkCopyStatus').textContent=' Command copied.';}catch{this.get('benchmarkCommand').focus();this.get('benchmarkCommand').select();this.get('benchmarkCopyStatus').textContent=' Select and copy the command.';}};
    for(const [id,value] of [['benchAll',true],['benchNone',false]])this.get(id).onclick=()=>{for(const row of this.rows())this.state.selection[this.selectionKey(row)]=value;this.save();this.render();};
    this.get('benchmarkJSON').onclick=()=>this.report&&download(JSON.stringify(exportBenchmark(this.report,this.visibleRows(),this.state.chartSorts),null,2),'application/json','benchmark-comparison.json');
    this.get('benchmarkCSV').onclick=()=>this.report&&download(benchmarkCSV(this.report,this.visibleRows()),'text/csv','benchmark-comparison.csv');
    this.get('benchmarkPNG').onclick=()=>this.exportPNG();
  }
  get(id){return this.container.querySelector('#'+id);}
  save(){try{localStorage.setItem('piano-benchmarks',JSON.stringify(this.state));}catch{}}
  update(reports){this.reports=reports||[];if(!this.reports.some(r=>r.report_id===this.state.reportId))this.state.reportId=defaultReport(this.reports)?.report_id;this.render();}
  selectionKey(row){return this.state.reportId+'|'+(row.selectionId||row.id);}
  rows(){return (this.report?.runs||[]).map(benchmarkRow);}
  visibleRows(){return sortRows(this.rows().filter(row=>this.state.selection[this.selectionKey(row)]!==false),this.state.sortKey,this.state.ascending);}
  updateCommand(){
    const command=singleModelCommand(this.report,this.get('benchmarkCheckpoint').value);
    this.get('benchmarkCommand').value=command;this.get('benchmarkCopyCommand').disabled=!command;
    this.get('benchmarkRunHelp').textContent='Only this checkpoint will be evaluated. Its scores are added to All models, or replace its previous scores there. Other models keep their saved results. Validation files and settings must match.';
    this.get('benchmarkCopyStatus').textContent='';
  }
  render(){
    const focus=document.activeElement?.dataset?.benchid,chartFocus=document.activeElement?.dataset?.benchsort,tableFocus=document.activeElement?.dataset?.benchtablesort;
    this.report=this.reports.find(r=>r.report_id===this.state.reportId);
    this.reference=benchmarkReference(this.report);
    const referenceContext=this.get('benchmarkReferenceContext');
    referenceContext.hidden=true;
    this.updateCommand();
    const select=this.get('benchmarkReport');select.replaceChildren();
    for(const [mode,label] of [['full_recordings','Full recordings'],['smoke','Smoke checks — development only']]){
      const group=el('optgroup');group.label=label;
      for(const report of this.reports.filter(r=>r.mode===mode)) {const option=el('option',(report.report_id==='all-models'?'All models':report.name)+' · '+(report.completed_at?'completed':'in progress'));option.value=report.report_id;group.append(option);}
      if(group.children.length)select.append(group);
    }
    select.value=this.state.reportId||'';
    this.get('benchmarkModels').replaceChildren();this.get('benchmarkCharts').replaceChildren();this.get('benchmarkTable').replaceChildren();
    if(!this.report){for(const id of ['benchmarkCSV','benchmarkJSON','benchmarkPNG'])this.get(id).disabled=true;this.get('benchmarkContext').textContent='No benchmark report yet. Run python -m piano_ml compare to create one; this page will discover it.';return;}
    const r=this.report;
    const chunkPart=typeof r.inference_config?.chunk_seconds==='number'?`${r.inference_config.chunk_seconds} s chunks · `:'';
    const minNote=r.decoding_config?.min_note_seconds;
    const minNotePart=typeof minNote==='number'?` · min note ${Math.round(minNote*1000)} ms`:'';
    this.get('benchmarkContext').textContent=(r.mode==='smoke'?'Smoke check only — do not select production models from this result. ':'Full-recording validation development results. ')+`${r.validation_files?.length??'Unknown'} recordings · ${chunkPart}${r.inference_config?.overlap_seconds??'Not recorded'} s overlap · ${r.inference_config?.overlap_blend??'Not recorded'} blending${minNotePart}. `+`Benchmark winner by held-out note F1: ${r.winner||'not available yet'}. Runtime uses recorded inference seconds; hardware is not recorded in older reports.`;
    const reused=r.runs.filter(run=>run.reused_from).length;
    if(reused)this.get('benchmarkContext').textContent+=` ${reused} saved results reused; ${(r.evaluated_checkpoints||[]).length} checkpoints selected for this benchmark.`;
    if(r.failed_updates?.length)this.get('benchmarkContext').textContent+=` Warning: ${r.failed_updates.length} benchmark updates failed; their previous successful scores are still shown. ${r.failed_updates.map(run=>run.name+(run.reason?': '+run.reason:'')).join('; ')}.`;
    for(const row of this.rows()){
      const label=el('label',undefined,'model'),check=el('input');check.type='checkbox';check.checked=this.state.selection[this.selectionKey(row)]!==false;check.dataset.benchid=row.id;
      check.onchange=()=>{this.state.selection[this.selectionKey(row)]=check.checked;this.save();this.render();};
      label.style.setProperty('--model-color',modelColor(row.version));label.append(check,el('b',row.name),el('small',row.status+' · '+row.initializationLabel+(row.reusedFrom?' · reused saved result':'')+(row.reason?' · '+row.reason:'')));this.get('benchmarkModels').append(label);
    }
    if(focus)this.get('benchmarkModels').querySelector(`[data-benchid="${CSS.escape(focus)}"]`)?.focus({preventScroll:true});
    const rows=this.visibleRows(), complete=rows.filter(row=>row.status==='complete');for(const id of ['benchmarkCSV','benchmarkJSON'])this.get(id).disabled=!rows.length;this.get('benchmarkPNG').disabled=!complete.length;
    if(!complete.length)this.get('benchmarkCharts').append(el('p','No completed models selected. Incomplete or unavailable runs remain in the table.','empty'));
    else{
      if(this.reference){
        const {name, hardware}=this.reference;
        referenceContext.textContent=`${name} ran on the same recordings with its published thresholds for every metric.`
          +(hardware?` Runtime measured on ${hardware}.`:'');
        referenceContext.hidden=false;
      }
      this.get('benchmarkCharts').append(this.chart(overallMetric,complete));
      const grid=el('div',undefined,'metric-grid');for(const metric of metricDefinitions)grid.append(this.chart(metric,complete));this.get('benchmarkCharts').append(grid);
    }
    const table=this.get('benchmarkTable');table.append(el('caption','Visible models · raw scores and weighted component points'));
    const thead=el('thead'),tr=el('tr');
    const columns=[['name','Model / architecture'],['status','Status'],['resultSource','Result source'],['overall','Overall / 100'],['stored','Stored note F1'],['note','Held-out note F1'],['onset','Onset F1'],['offset','Offset MAE, ms'],['pedal','Pedal F1'],['seconds','Inference seconds'],['contribution_note','Note points / 45'],['contribution_onset','Onset points / 15'],['contribution_offset','Offset points / 30'],['contribution_pedal','Pedal points / 10']];
    for(const [key,title] of columns){const th=el('th');if(['status','resultSource', 'contribution_note','contribution_onset','contribution_offset','contribution_pedal'].includes(key))th.textContent=title;else{const button=el('button',title);button.dataset.benchtablesort=key;button.onclick=()=>{if(this.state.sortKey===key)this.state.ascending=!this.state.ascending;else{this.state.sortKey=key;this.state.ascending=key==='name'||key==='offset'||key==='seconds';}this.save();this.render();};th.setAttribute('aria-sort',this.state.sortKey===key?(this.state.ascending?'ascending':'descending'):'none');th.append(button);}tr.append(th);}
    thead.append(tr);table.append(thead);const body=el('tbody');
    for(const row of rows){const tr=el('tr');for(const [key] of columns){const td=el('td');if(key==='name'&&row.architectureId){const a=el('a',row.name);a.href='/models?model='+encodeURIComponent(row.architectureId);a.title='Open this benchmark snapshot architecture';td.append(a,el('small',' · '+row.initializationLabel));}else if(key==='status')td.textContent=row.status+(row.reason?' · '+row.reason:'');else if(key==='resultSource'){td.textContent=row.reusedFrom?'Reused saved result':'This benchmark';td.title=row.reusedFrom?.report||'Selected checkpoint in this report';}else if(key==='name')td.textContent=row.name+' · '+row.initializationLabel;else td.textContent=fmt(key.startsWith('contribution_')?row.contributions?.[key.slice(13)]:row[key],key==='overall'||key==='offset'||key==='seconds'||key.startsWith('contribution_')?2:4);tr.append(td);}body.append(tr);}table.append(body);
    if(chartFocus)this.get('benchmarkCharts').querySelector(`[data-benchsort="${CSS.escape(chartFocus)}"]`)?.focus({preventScroll:true});
    if(tableFocus)table.querySelector(`[data-benchtablesort="${CSS.escape(tableFocus)}"]`)?.focus({preventScroll:true});
  }
  chart(metric,rows){
    rows=sortChartRows(rows,metric,this.state.chartSorts);
    const figure=el('figure',undefined,'bench-chart'),header=el('figcaption',undefined,'bench-chart-heading'),caption=el('span',metric.label,'bench-chart-title'),sort=el('button',undefined,'bench-chart-sort');
    const ascending=this.state.chartSorts[metric.key],sorted=typeof ascending==='boolean',bestFirst=sorted&&ascending===!metric.higher;
    sort.type='button';sort.dataset.benchsort=metric.key;sort.textContent=sorted?(bestFirst?'Best first':'Worst first')+(ascending?' ↑':' ↓'):'Sort by this metric';
    sort.setAttribute('aria-label',`${metric.label}: ${sorted?(bestFirst?'sorted best first':'sorted worst first')+'. Reverse sort order':'sort best first'}`);
    sort.title=sorted?'Click to reverse this chart’s order':'Rank this chart from best to worst';
    sort.onclick=()=>{this.state.chartSorts[metric.key]=sorted?!ascending:!metric.higher;this.save();this.render();};
    header.append(caption,sort);figure.append(header,el('p',`${metric.higher?'Higher':'Lower'} is better · ${metric.unit}`,'hint'));
    const referenceValue=this.reference?.values[metric.key];
    const max=chartMaximum(metric,rows,referenceValue), referenceEnd=barPosition(referenceValue,max);
    const digits=metric.max===1?4:2;
    const axis=el('div',undefined,'bar-axis');axis.append(el('span','0'),el('span',fmt(max,metric.max===1?1:0)+' '+metric.unit));figure.append(axis);
    const list=el('ol',undefined,'bar-list');
    for(const [index,row] of rows.entries()){
      const value=row[metric.key], modelEnd=barPosition(value,max);
      const item=el('li',undefined,'bar-row'), name=el('span',row.name,'bar-name');
      const track=el('span',undefined,'bar-track'), fill=el('span',undefined,'bar-fill');
      let description=`${row.name}: ${fmt(value,6)} ${metric.unit}`;
      fill.style.width=`${(modelEnd??0)*100}%`;
      fill.style.background=modelColor(row.version);
      track.append(fill);
      item.append(name,track,el('span',fmt(value,digits),'bar-value'));
      if(index===0&&referenceEnd!==null){
        if(modelEnd!==null&&modelEnd!==referenceEnd){
          const band=el('span',undefined,'bar-reference-band');
          band.style.left=`${Math.min(modelEnd,referenceEnd)*100}%`;
          band.style.width=`${Math.abs(modelEnd-referenceEnd)*100}%`;
          band.classList.toggle('over-bar',referenceEnd<modelEnd);
          track.append(band);
        }
        const marker=el('span',undefined,'bar-reference-marker');
        marker.style.left=`${referenceEnd*100}%`;
        track.append(marker);
        const referenceLabel=`${this.reference.name} ${fmt(referenceValue,digits)}`;
        item.classList.add('bar-row-with-reference');
        item.append(el('span',referenceLabel,'bar-reference-label'));
        description+=`. ${referenceLabel} ${metric.unit}`;
      }
      item.tabIndex=0;
      item.setAttribute('aria-label',description);
      item.title=description;
      list.append(item);
    }
    figure.append(list);return figure;
  }
  exportPNG(){
    if(!this.report)return;const rows=this.visibleRows().filter(r=>r.status==='complete');if(!rows.length)return;
    const metrics=[overallMetric,...metricDefinitions],canvas=document.createElement('canvas'),w=1500;
    const section=90+rows.length*31+(this.reference?20:0);
    const style=getComputedStyle(this.get('benchmarkCharts'));
    const referenceInk=style.getPropertyValue('--benchmark-reference-ink').trim();
    const referenceTint=style.getPropertyValue('--benchmark-reference-tint').trim();
    const referenceArrow=style.getPropertyValue('--benchmark-reference-arrow').trim();
    canvas.width=w;canvas.height=80+metrics.length*section;const c=canvas.getContext('2d');c.fillStyle='#fff';c.fillRect(0,0,w,canvas.height);c.fillStyle='#203348';c.font='24px Segoe UI';c.fillText(this.report.name+' · '+this.report.mode,24,32);c.font='15px Segoe UI';c.fillText('Overall: 45% note, 15% onset, 30% offset quality, 10% pedal. Offset quality = 1 / (1 + MAE / 50 ms).',24,59);
    const trackLeft=335, trackWidth=1050;
    metrics.forEach((metric,i)=>{
      let y=90+i*section;
      c.fillStyle='#203348';c.font='bold 21px Segoe UI';
      c.fillText(metric.label+' · '+metric.unit+' · '+(metric.higher?'higher':'lower')+' is better',24,y);
      const referenceValue=this.reference?.values[metric.key];
      const max=chartMaximum(metric,rows,referenceValue), refEnd=barPosition(referenceValue,max);
      const digits=metric.max===1?4:2;
      sortChartRows(rows,metric,this.state.chartSorts).forEach((row,index)=>{
        y+=31;
        const end=barPosition(row[metric.key],max);
        c.font='16px Segoe UI';c.fillStyle='#203348';c.fillText(row.name,24,y,300);
        c.fillStyle=modelColor(row.version);c.fillRect(trackLeft,y-15,trackWidth*(end??0),20);
        c.fillStyle='#203348';c.fillText(fmt(row[metric.key],digits),1390,y);
        if(index===0&&refEnd!==null){
          if(end!==null&&end!==refEnd){
            const overlap=refEnd<end;
            c.fillStyle=referenceTint;
            c.fillRect(trackLeft+trackWidth*Math.min(end,refEnd),y-(overlap?5:15),trackWidth*Math.abs(end-refEnd),overlap?10:20);
          }
          const arrowX=trackLeft+trackWidth*refEnd;
          c.strokeStyle=referenceArrow;c.lineWidth=2;c.lineCap='round';c.lineJoin='round';
          c.beginPath();c.moveTo(arrowX-4,y-22);c.lineTo(arrowX,y-18);c.lineTo(arrowX+4,y-22);c.stroke();
          c.fillStyle=referenceInk;
          c.font='14px Segoe UI';c.textAlign='right';
          c.fillText(`${this.reference.name} ${fmt(referenceValue,digits)}`,1476,y+19);
          c.textAlign='left';
          y+=20;
        }
      });
    });
    canvas.toBlob(blob=>blob&&download(blob,'image/png','benchmark-charts.png'));
  }
}
