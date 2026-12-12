import test from 'node:test';
import assert from 'node:assert/strict';
import {initializationLabel,segments} from '../studio/web/src/dashboard/training_core.mjs';
import {benchmarkRow,exportBenchmark,benchmarkCSV} from '../studio/web/src/dashboard/benchmark_core.mjs';

test('fresh and warm labels describe recorded initialization, not missing legacy fields',()=>{
  assert.equal(initializationLabel({mode:'random',seed:42}),'Fresh random weights');
  assert.equal(initializationLabel({mode:'v14_warm_start',source_epoch:95}),'V14 warm start · source epoch 95');
  assert.equal(initializationLabel({mode:'compatible_checkpoint',source_model_version:'14.2'}),'Initialized from V14.2 checkpoint');
  assert.equal(initializationLabel(undefined),'Initialization not recorded');
});
test('resume preserves the warm origin while restarted segments retain their own provenance',()=>{
  const warm={mode:'v14_warm_start',source_epoch:95};
  const rows=[{epoch:1,segment:1,initialization:warm},{epoch:2,segment:1,initialization:warm},{epoch:1,segment:2,initialization:{mode:'random'}}];
  const runs=segments({id:'run',name:'piano-v14.2',rows});
  assert.equal(runs.length,2);
  assert.match(initializationLabel(runs[0].rows.at(-1).initialization),/^V14 warm start/);
  assert.equal(initializationLabel(runs[1].rows.at(-1).initialization),'Fresh random weights');
});
test('benchmark provenance survives chart rows and exports without changing scores',()=>{
  const warm={mode:'v14_warm_start',source_epoch:95};
  const run={name:'piano-v14.2-warm',status:'complete',training_config:{model_version:'14.2',initialization:warm},calibrated:{note_f1:.6,onset_f1:.8,timing:{offset:{mae_ms:50}},pedal_metrics:{activity:{f1:.9}}}};
  const row=benchmarkRow(run), fresh=benchmarkRow({...run,training_config:{...run.training_config,initialization:{mode:'random'}}});
  assert.equal(row.overall,fresh.overall);
  assert.deepEqual(row.initialization,warm);
  assert.match(row.initializationLabel,/V14 warm start/);
  assert.deepEqual(exportBenchmark({name:'test'},[row]).rows[0].initialization,warm);
  assert.match(benchmarkCSV({name:'test'},[row]),/V14 warm start/);
});
