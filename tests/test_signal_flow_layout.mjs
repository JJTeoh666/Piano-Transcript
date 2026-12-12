import assert from 'node:assert/strict';
import {test} from 'node:test';
import {layoutSignalFlow} from '../studio/web/src/dashboard/architecture_layout.mjs';
import {verifyLayout} from './verify_architecture_layout.mjs';

const stage=(id,parents=[])=>({id,parents,label:id,module:id,operation:null,shape:[1,201,512],parameters:100});
function threePaths(){
  const graph=[stage('audio'),stage('short_stft',['audio']),stage('long_stft',['audio']),stage('fusion',['short_stft','long_stft'])];
  for(const name of ['frame','duration','onset'])graph.push(stage(name+'_residual',['fusion']));
  for(const name of ['frame','pedal','offset','onset']){const owner=['pedal','offset'].includes(name)?'duration':name;graph.push(stage(name+'_temporal',[owner+'_residual']),stage(name+'_norm',[name+'_temporal']),stage(name+'_cnn',[name+'_norm']));}
  for(const name of ['frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset']){const owner=name==='velocity'?'frame':name.startsWith('pedal')?'pedal':name;graph.push(stage(name+'_head',[owner+'_cnn']));}
  graph.push(stage('threshold_module'),stage('decoding',[...graph.filter(n=>n.id.endsWith('_head')).map(n=>n.id),'threshold_module']));return graph;
}

test('aligned task lanes preserve all stages, connections and details',()=>{
  const graph=threePaths();verifyLayout(graph);const layout=layoutSignalFlow(graph),get=id=>layout.nodes.find(n=>n.id===id),center=id=>get(id).x+get(id).width/2;
  for(const name of ['frame','pedal','offset','onset']){assert.equal(center(name+'_temporal'),center(name+'_norm'));assert.equal(center(name+'_norm'),center(name+'_cnn'));}
  assert.ok(center('frame_temporal')<center('pedal_temporal')&&center('pedal_temporal')<center('offset_temporal')&&center('offset_temporal')<center('onset_temporal'));
  assert.equal(get('threshold_module').y,get('decoding').y);
});
test('bypasses route around intervening cards without changing graph',()=>{
  const graph=threePaths();graph.splice(graph.findIndex(n=>n.id==='onset_cnn'),0,stage('onset_concat',['onset_norm','onset_residual']));graph.find(n=>n.id==='onset_cnn').parents=['onset_concat'];verifyLayout(graph);
  const edge=layoutSignalFlow(graph).edges.find(e=>e.from==='onset_residual'&&e.to==='onset_concat');assert.ok(edge.points.length>=4);
});
test('geometry is deterministic and independent of width metadata',()=>{
  const graph=threePaths();assert.deepEqual(layoutSignalFlow(graph),layoutSignalFlow(graph));verifyLayout(graph.map(n=>({...n,shape:[1,401,768],parameters:12345678})));
});
test('invalid graphs fail clearly instead of dropping connections',()=>{
  assert.throws(()=>layoutSignalFlow([stage('a',['missing'])]),/cycle or a missing/);
  assert.throws(()=>layoutSignalFlow([stage('a',['b']),stage('b',['a'])]),/cycle or a missing/);
  assert.throws(()=>layoutSignalFlow([stage('a'),stage('a')]),/Duplicate/);
});
