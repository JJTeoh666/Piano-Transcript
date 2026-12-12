import test from 'node:test';
import assert from 'node:assert/strict';
import {curve,segments,bestPoint,versionCompare,thin} from '../studio/web/src/dashboard/training_core.mjs';
test('numeric version ordering',()=>{assert(versionCompare('13.10','13.9')>0);assert(versionCompare('12.2','12.1')>0)});
test('EMA, filters, missing values and raw best',()=>{const rows=[{epoch:1,loss:3},{epoch:2,loss:0},{epoch:3,loss:null}];const p=curve(rows,'loss','epoch',{from:0,smooth:true});assert.equal(p.length,2);assert.equal(p[1].y,2);assert.equal(bestPoint(p,'loss').raw,0);assert.equal(curve(rows,'loss','epoch',{from:2,through:2,smooth:false}).length,1)});
test('restarts stay separate and errors favor zero bias',()=>{const runs=segments({id:'a',name:'run',rows:[{segment:1},{segment:2}]});assert.equal(runs.length,2);assert.notEqual(runs[0].id,runs[1].id);assert.equal(bestPoint([{raw:-100},{raw:5}],'timing.duration.bias_ms').raw,5)});
test('thinning preserves peaks, troughs and endpoints',()=>{const points=Array.from({length:5000},(_,i)=>({x:i,y:i===123?99:i===124?-99:0}));const result=thin(points,100);assert(result.some(p=>p.y===99));assert(result.some(p=>p.y===-99));assert.equal(result[0].x,0);assert.equal(result.at(-1).x,4999)});
