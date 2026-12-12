import {versionCompare,initializationLabel} from './training_core.mjs';
export const scorePolicy = {id:'duration_quality_v1', weights:{note:.45,onset:.15,offset:.30,pedal:.10}, offset_reference_ms:50};
const finite = x => typeof x === 'number' && Number.isFinite(x);
const f1 = x => finite(x) && x >= 0 && x <= 1;
const nonnegative = x => finite(x) && x >= 0;
export const metricDefinitions = [
  {key:'stored',label:'Stored-threshold note F1',unit:'F1',max:1,higher:true},
  {key:'note',label:'Held-out note F1',unit:'F1',max:1,higher:true},
  {key:'onset',label:'Onset F1',unit:'F1',max:1,higher:true},
  {key:'offset',label:'Offset MAE',unit:'ms',higher:false},
  {key:'pedal',label:'Pedal activity F1',unit:'F1',max:1,higher:true},
  {key:'seconds',label:'Recorded inference time',unit:'seconds',higher:false},
];
export const overallMetric = {key:'overall',label:'Overall recognition score',unit:'points / 100',max:100,higher:true};
export function overallScore(metrics) {
  if (![metrics.note,metrics.onset,metrics.pedal].every(f1) || !nonnegative(metrics.offset)) return {overall:null,contributions:null,offsetQuality:null};
  const offsetQuality = 1 / (1 + metrics.offset / scorePolicy.offset_reference_ms);
  const contributions = {note:45*metrics.note,onset:15*metrics.onset,offset:30*offsetQuality,pedal:10*metrics.pedal};
  return {overall:Object.values(contributions).reduce((a,b)=>a+b,0),contributions,offsetQuality};
}
export function benchmarkReference(report) {
  const reference = report?.bytedance_reference;
  if (!reference?.metrics) return null;
  const {note_f1, onset_f1, offset_mae_ms, pedal_activity_f1, inference_seconds} = reference.metrics;
  const values = {
    stored: f1(note_f1) ? note_f1 : null,
    note: f1(note_f1) ? note_f1 : null,
    onset: f1(onset_f1) ? onset_f1 : null,
    offset: nonnegative(offset_mae_ms) ? offset_mae_ms : null,
    pedal: f1(pedal_activity_f1) ? pedal_activity_f1 : null,
    seconds: nonnegative(inference_seconds) ? inference_seconds : null,
  };
  if (!Object.values(values).some(finite)) return null;
  return {...reference, values: {...values, overall: overallScore(values).overall}};
}
export function chartMaximum(metric, rows, referenceValue) {
  const values = [referenceValue, ...rows.map(row => row[metric.key])].filter(finite);
  return metric.max ?? Math.max(1, ...values) * 1.05;
}
export function barPosition(value, max) {
  return finite(value) ? Math.max(0, Math.min(1, value / max)) : null;
}
export function benchmarkRow(run) {
  const m=run.calibrated||{}, complete=run.status==='complete';
  const raw={stored:run.baseline?.note_f1,note:m.note_f1,onset:m.onset_f1,offset:m.timing?.offset?.mae_ms,pedal:m.pedal_metrics?.activity?.f1,seconds:run.inference_seconds};
  const metrics=Object.fromEntries(Object.entries(raw).map(([key,value])=>[key, complete && finite(value) && value>=0 && (!['stored','note','onset','pedal'].includes(key)||value<=1) ? value : null]));
  const version=String(run.training_config?.model_version || run.model_version || /(?:^|-)v(\d+(?:\.\d+)*)/.exec(run.name)?.[1] || '');
  return {...metrics,...overallScore(metrics),name:run.name||'Unnamed run',status:run.status,reason:run.reason||'',version,
    id:run.architecture_id||run.source_sha256||run.name,selectionId:run.source||run.name,architectureId:run.architecture_id||null,backendRank:run.rank??null,
    initialization:run.training_config?.initialization||run.initialization||null,initializationLabel:initializationLabel(run.training_config?.initialization||run.initialization),
    checkpointRole:run.checkpoint_role||'Not recorded',coverage:m.timing?.matched_reference_fraction??null,
    reusedFrom:run.reused_from||run.imported_from||null};
}
export function singleModelCommand(report,checkpoint='checkpoints/piano-v12.10.pt') {
  const quote=x=>"'"+String(x).replaceAll("'","''")+"'";
  const selected=String(checkpoint).trim();
  if(!selected)return '';
  const args=['python -m piano_ml compare --data data/maestro --checkpoints',quote(selected)];
  args.push('--output-dir',quote('diagnostics/comparisons/all-models'),'--device auto');
  return args.join(' ');
}
export function sortChartRows(rows,metric,chartSorts={}) {
  const ascending=chartSorts[metric.key];
  return typeof ascending==='boolean'?sortRows(rows,metric.key,ascending):[...rows];
}
export function sortRows(rows,key='overall',ascending=false) {
  return [...rows].sort((a,b)=>{
    const x=a[key],y=b[key];
    if (key==='name') return (versionCompare(a.version,b.version)||a.name.localeCompare(b.name))*(ascending?1:-1);
    const ax=finite(x),by=finite(y);
    if (ax!==by) return ax?-1:1;
    if (ax && x!==y) return (x-y)*(ascending?1:-1);
    return (b.note??-1)-(a.note??-1)||versionCompare(a.version,b.version)||a.name.localeCompare(b.name);
  });
}
export function defaultReport(reports) {
  const newest=rows=>[...rows].sort((a,b)=>String(b.completed_at||b.created_at||'').localeCompare(String(a.completed_at||a.created_at||'')))[0];
  return reports.find(r=>r.report_id==='all-models'&&r.mode==='full_recordings'&&r.completed_at) || newest(reports.filter(r=>r.mode==='full_recordings'&&r.completed_at)) || newest(reports.filter(r=>r.mode==='full_recordings')) || newest(reports);
}
export function exportBenchmark(report,rows,chartSorts={}) {
  const reference = benchmarkReference(report);
  return {report_id:report.report_id,report_name:report.name,mode:report.mode,completed_at:report.completed_at,
    inference_config:report.inference_config,...(report.decoding_config ? {decoding_config: report.decoding_config} : {}),score_policy:scorePolicy,backend_winner:report.winner,
    ...(reference ? {bytedance_reference: reference} : {}),
    chart_sorts:Object.fromEntries(Object.entries(chartSorts).filter(([key,value])=>[overallMetric,...metricDefinitions].some(metric=>metric.key===key)&&typeof value==='boolean').map(([key,ascending])=>[key,ascending?'ascending':'descending'])),
    rows:rows.map(r=>({...r,contribution_note:r.contributions?.note??null,contribution_onset:r.contributions?.onset??null,
      contribution_offset:r.contributions?.offset??null,contribution_pedal:r.contributions?.pedal??null}))};
}
export function benchmarkCSV(report,rows) {
  const data=exportBenchmark(report,rows), keys=['name','version','status','overall','stored','note','onset','offset','pedal','seconds','contribution_note','contribution_onset','contribution_offset','contribution_pedal','checkpointRole','initializationLabel','backendRank','resultSource'];
  const escape=x=>'"'+String(x??'').replace(/^[\s]*[=+@-]/,m=>"'"+m).replaceAll('"','""')+'"';
  return [keys,...data.rows.map(row=>keys.map(k=>k==='resultSource'?(row.reusedFrom?.report||'This benchmark'):row[k]))].map(row=>row.map(escape).join(',')).join('\r\n');
}
