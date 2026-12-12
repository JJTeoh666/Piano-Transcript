import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {layoutSignalFlow,segmentHitsBox,connectorPath} from '../studio/web/src/dashboard/architecture_layout.mjs';

export function verifyLayout(graph){
  const layout=layoutSignalFlow(graph),byId=new Map(layout.nodes.map(n=>[n.id,n]));
  assert.equal(layout.nodes.length,graph.length);
  assert.deepEqual(new Set(layout.edges.map(e=>e.from+'>'+e.to)),new Set(graph.flatMap(n=>n.parents.map(p=>p+'>'+n.id))));
  for(const node of graph){
    const box=byId.get(node.id);
    for(const key of Object.keys(node))assert.deepEqual(box[key],node[key],node.id+': '+key+' changed');
    assert.ok(box.x>=0&&box.y>=0&&box.x+box.width<=layout.width&&box.y+box.height<=layout.height);
    for(const other of layout.nodes){if(other.id===box.id)continue;assert.ok(box.x+box.width<=other.x||other.x+other.width<=box.x||box.y+box.height<=other.y||other.y+other.height<=box.y,'Cards overlap: '+box.id+' / '+other.id);}
  }
  for(const edge of layout.edges){
    assert.ok(connectorPath(edge.points).startsWith('M'));
    for(const [i,p] of edge.points.entries()){
      assert.ok(Number.isFinite(p.x)&&Number.isFinite(p.y)&&p.x>=0&&p.y>=0&&p.x<=layout.width&&p.y<=layout.height);
      if(!i)continue;const a=edge.points[i-1];
      assert.ok(a.x===p.x||a.y===p.y,'Non-orthogonal edge: '+edge.from+' > '+edge.to);
      for(const box of layout.nodes){if(box.id===edge.from||box.id===edge.to)continue;assert.equal(segmentHitsBox(a,p,box,8),false,'Connector intersects '+box.id+': '+edge.from+' > '+edge.to);}
    }
  }
  if(byId.has('threshold_module')&&byId.has('decoding'))assert.equal(byId.get('threshold_module').y,byId.get('decoding').y);
  return {nodes:layout.nodes.length,edges:layout.edges.length,width:layout.width,height:layout.height};
}

if(process.argv[1]?.replaceAll('\\','/').endsWith('/verify_architecture_layout.mjs')){
  const graphs=JSON.parse(readFileSync(0,'utf8')),result={};
  for(const [name,graph] of Object.entries(graphs))result[name]=verifyLayout(graph);
  console.log(JSON.stringify(result));
}
