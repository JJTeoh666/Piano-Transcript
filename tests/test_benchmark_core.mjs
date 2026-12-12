import test from 'node:test';
import assert from 'node:assert/strict';
import {barPosition,benchmarkReference,benchmarkRow,chartMaximum,overallScore,sortRows,sortChartRows,defaultReport,singleModelCommand,exportBenchmark,benchmarkCSV,scorePolicy,metricDefinitions,overallMetric} from '../studio/web/src/dashboard/benchmark_core.mjs';
const run=(name='piano-v13.7',changes={})=>({name,status:'complete',baseline:{note_f1:.5},calibrated:{note_f1:.6,onset_f1:.8,timing:{offset:{mae_ms:50}},pedal_metrics:{activity:{f1:.9}}},inference_seconds:12,...changes});
test('duration-weighted score, exact contributions and offset conversion',()=>{
 const row=benchmarkRow(run());assert.equal(row.overall,63);assert.deepEqual(row.contributions,{note:27,onset:12,offset:15,pedal:9});
 assert.equal(overallScore({note:1,onset:1,pedal:1,offset:0}).overall,100);
 assert.equal(overallScore({note:0,onset:0,pedal:0,offset:100}).offsetQuality,1/3);
 assert.deepEqual(scorePolicy.weights,{note:.45,onset:.15,offset:.30,pedal:.10});
});
test('missing, invalid and incomplete metrics never get redistributed or zero-filled',()=>{
 for(const offset of [null,undefined,NaN,Infinity,-1]) assert.equal(overallScore({note:.5,onset:.5,pedal:.5,offset}).overall,null);
 assert.equal(overallScore({note:1.1,onset:1,pedal:1,offset:1}).overall,null);
 assert.equal(benchmarkRow(run('v13.7',{status:'evaluating'})).overall,null);
 assert.equal(benchmarkRow(run('v13.7',{calibrated:{note_f1:.8,onset_f1:.9}})).pedal,null);
 assert.equal(benchmarkRow(run('v13.7',{inference_seconds:null})).overall,63);
});
test('sorting uses raw precision, F1 tie-breaks and numeric versions',()=>{
 const a=benchmarkRow(run('piano-v13.9')),b=benchmarkRow(run('piano-v13.10'));
 assert.deepEqual(sortRows([b,a]).map(r=>r.version),['13.9','13.10']);
 assert.deepEqual(sortRows([{...a,overall:63.00001},{...b,overall:63.00002}]).map(r=>r.version),['13.10','13.9']);
 assert.equal(sortRows([{...a,overall:null},{...b,overall:0}])[0].version,'13.10');
 assert.equal(benchmarkRow(run()).overall,63); // filtering has no input to this calculation
});
test('newest completed full report wins over newer smoke or in-progress reports',()=>{
 const reports=[{report_id:'old',mode:'full_recordings',completed_at:'2026-01-01'},{report_id:'smoke',mode:'smoke',completed_at:'2026-04-01'},{report_id:'new',mode:'full_recordings',completed_at:'2026-02-01'},{report_id:'busy',mode:'full_recordings',created_at:'2026-05-01'}];
 assert.equal(defaultReport(reports).report_id,'new');assert.equal(defaultReport([]),undefined);
});
test('canonical all-model report is the default even when another completed report is newer',()=>{
 const canonical={report_id:'all-models',mode:'full_recordings',completed_at:'2026-01-01'};
 assert.equal(defaultReport([canonical,{report_id:'custom',mode:'full_recordings',completed_at:'2026-02-01'}]),canonical);
});
test('every chart sorts independently in either direction, with missing values last',()=>{
 for(const metric of [overallMetric,...metricDefinitions]){
  const rows=[{name:'middle',note:.5,[metric.key]:.5},{name:'best',note:.5,[metric.key]:metric.higher?.9:.1},{name:'worst',note:.5,[metric.key]:metric.higher?.1:.9},{name:'missing',note:.5,[metric.key]:null}];
  const sorts={[metric.key]:!metric.higher};
  assert.deepEqual(sortChartRows(rows,metric,sorts).map(row=>row.name),['best','middle','worst','missing']);
  sorts[metric.key]=metric.higher;
  assert.deepEqual(sortChartRows(rows,metric,sorts).map(row=>row.name),['worst','middle','best','missing']);
  assert.deepEqual(sortChartRows(rows,metric,{}),rows);
  assert.deepEqual(rows.map(row=>row.name),['middle','best','worst','missing']);
 }
 const rows=[{name:'a',note:.5,stored:.7,offset:100},{name:'b',note:.5,stored:.4,offset:10}];
 assert.deepEqual(sortChartRows(rows,metricDefinitions[0],{offset:true}),rows);
});
test('ByteDance uses the fixed note F1 and the shared score and chart scales',()=>{
 const report={bytedance_reference:{name:'ByteDance',metrics:{note_f1:.6,onset_f1:.8,offset_mae_ms:50,pedal_activity_f1:.9,inference_seconds:120}}};
 const reference=benchmarkReference(report);
 assert.deepEqual(reference.values,{stored:.6,note:.6,onset:.8,offset:50,pedal:.9,seconds:120,overall:63});
 const rows=[benchmarkRow(run())];
 assert.equal(chartMaximum(overallMetric,rows,reference.values.overall),100);
 const runtime=metricDefinitions.find(metric=>metric.key==='seconds');
 const max=chartMaximum(runtime,rows,reference.values.seconds);
 assert.equal(max,126);
 assert.equal(barPosition(reference.values.seconds,max),120/126);
 assert.equal(barPosition(null,max),null);
 assert.deepEqual(exportBenchmark(report,rows).bytedance_reference,reference);
 assert.equal(exportBenchmark(report,rows).rows.length,1);
 assert.equal(benchmarkReference({}),null);
});
test('exports preserve selected raw values, contributions and score policy',()=>{
 const rows=[benchmarkRow(run())], report={report_id:'full',name:'Full',mode:'full_recordings',winner:'old-backend-winner'};
 const data=exportBenchmark(report,rows);assert.equal(data.rows.length,1);assert.equal(data.rows[0].contribution_offset,15);assert.equal(data.backend_winner,'old-backend-winner');assert.equal(data.score_policy.id,'duration_quality_v1');
 const csv=benchmarkCSV(report,rows);assert.match(csv,/"63"/);assert.match(csv,/"15"/);assert.equal(csv.split('\r\n').length,2);
 assert.match(benchmarkCSV(report,[{...rows[0],name:'=danger'}]),/"'=danger"/);
});

test('single-model commands always update all-models without creating with-piano reports',()=>{
 const report={report_id:'all-models',mode:'full_recordings',completed_at:'2026-11-04'};
 const command=singleModelCommand(report,'checkpoints/piano-v12.10.pt');
 assert.match(command,/--checkpoints 'checkpoints\/piano-v12\.10\.pt'/);
 assert.match(command,/--output-dir 'diagnostics\/comparisons\/all-models'/);
 assert.doesNotMatch(command,/with-piano|--extend-report/);
 assert.doesNotMatch(singleModelCommand({...report,mode:'smoke'}),/--extend-report/);
 assert.doesNotMatch(singleModelCommand({...report,completed_at:null}),/--extend-report/);
 assert.equal(singleModelCommand(report,' '),'');
 assert.match(singleModelCommand(report,"C:\\my files\\player's model.pt"),/'C:\\my files\\player''s model.pt'/);
 assert.match(singleModelCommand({...report,report_id:'with-piano-v12.10'}),/--output-dir 'diagnostics\/comparisons\/all-models'/);
});
test('JSON records independent chart orders for reproducible exports',()=>{
 const data=exportBenchmark({},[],{stored:false,offset:true,note:null,unknown:false});
 assert.deepEqual(data.chart_sorts,{stored:'descending',offset:'ascending'});
});

test('reused results keep score and provenance in exports',()=>{
 const reused=benchmarkRow(run('piano-v13.7',{reused_from:{report:'old/comparison.json',sha256:'abc'}}));
 assert.equal(reused.overall,benchmarkRow(run()).overall);
 assert.equal(exportBenchmark({},[reused]).rows[0].reusedFrom.sha256,'abc');
 assert.match(benchmarkCSV({},[reused]),/old\/comparison.json/);
 const imported=benchmarkRow(run('piano-v13.8',{imported_from:{report:'archived/comparison.json',sha256:'frozen-original'}}));
 assert.equal(imported.reusedFrom.sha256,'frozen-original');
 assert.match(benchmarkCSV({},[imported]),/archived\/comparison.json/);
});
