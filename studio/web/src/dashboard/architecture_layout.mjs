// Diagram geometry only. The inspector remains the source of every node and edge.
const HEADS=['frame_head','velocity_head','pedal_head','pedal_onset_head','pedal_offset_head','offset_head','onset_head'];
const CARD_WIDTH=240, HEAD_WIDTH=188, CARD_HEIGHT=110, COLUMN=222, ROW=218, CLEARANCE=14;
const same=(a,b)=>Math.abs(a-b)<.001;
const compact=points=>points.filter((p,i)=>!i||!same(p.x,points[i-1].x)||!same(p.y,points[i-1].y)).filter((p,i,a)=>!i||i===a.length-1||!((same(a[i-1].x,p.x)&&same(p.x,a[i+1].x))||(same(a[i-1].y,p.y)&&same(p.y,a[i+1].y))));
const segments=points=>points.slice(1).map((p,i)=>[points[i],p]);
const length=points=>segments(points).reduce((sum,[a,b])=>sum+Math.abs(a.x-b.x)+Math.abs(a.y-b.y),0);

function topological(graph){
  const byId=new Map(graph.map(n=>[n.id,n])),pending=new Set(byId.keys()),ordered=[];
  if(byId.size!==graph.length)throw Error('Duplicate signal-flow stage.');
  while(pending.size){
    const ready=[...pending].filter(id=>byId.get(id).parents.every(p=>byId.has(p)&&!pending.has(p)));
    if(!ready.length)throw Error('Signal flow contains a cycle or a missing stage.');
    for(const id of ready){ordered.push(byId.get(id));pending.delete(id);}
  }
  return ordered;
}

export function segmentHitsBox(a,b,box,padding=CLEARANCE){
  const left=box.x-padding,right=box.x+box.width+padding,top=box.y-padding,bottom=box.y+box.height+padding;
  if(same(a.x,b.x))return a.x>left&&a.x<right&&Math.max(a.y,b.y)>top&&Math.min(a.y,b.y)<bottom;
  if(same(a.y,b.y))return a.y>top&&a.y<bottom&&Math.max(a.x,b.x)>left&&Math.min(a.x,b.x)<right;
  throw Error('Signal-flow connector must be orthogonal.');
}

function overlaps(a,b,c,d){
  const av=same(a.x,b.x),cv=same(c.x,d.x);
  if(av===cv){
    if(!same(av?a.x:a.y,cv?c.x:c.y))return 0;
    return Math.max(0,Math.min(av?Math.max(a.y,b.y):Math.max(a.x,b.x),cv?Math.max(c.y,d.y):Math.max(c.x,d.x))-Math.max(av?Math.min(a.y,b.y):Math.min(a.x,b.x),cv?Math.min(c.y,d.y):Math.min(c.x,d.x)));
  }
  const [v1,v2,h1,h2]=av?[a,b,c,d]:[c,d,a,b];
  return v1.x>Math.min(h1.x,h2.x)&&v1.x<Math.max(h1.x,h2.x)&&h1.y>Math.min(v1.y,v2.y)&&h1.y<Math.max(v1.y,v2.y)?80:0;
}

export function layoutSignalFlow(graph){
  const onsetParent=graph.find(n=>n.id==='onset_head')?.parents?.[0];
  const velocityFromOnset=Boolean(onsetParent&&graph.find(n=>n.id==='velocity_head')?.parents?.[0]===onsetParent);
  const heads=velocityFromOnset
    ?['frame_head','pedal_head','pedal_onset_head','pedal_offset_head','offset_head','onset_head','velocity_head']
    :HEADS;
  const ordered=topological(graph),children=new Map(ordered.map(n=>[n.id,[]])),ranks=new Map(),targets=new Map();
  for(const node of ordered){for(const p of node.parents)children.get(p).push(node.id);ranks.set(node.id,node.parents.length?1+Math.max(...node.parents.map(p=>ranks.get(p))):0);}
  for(const node of [...ordered].reverse()){
    const own=heads.indexOf(node.id);
    targets.set(node.id,own>=0?new Set([own]):new Set(children.get(node.id).flatMap(id=>[...targets.get(id)])));
  }
  const headRank=Math.max(0,...heads.filter(id=>ranks.has(id)).map(id=>ranks.get(id)));
  for(const id of heads)if(ranks.has(id))ranks.set(id,headRank);
  // Correction stages can consume the raw heads, so keep their descendants
  // below the aligned head row instead of moving decoding above corrections.
  for(const node of ordered)if(!heads.includes(node.id)&&node.parents.length)
    ranks.set(node.id,Math.max(ranks.get(node.id),1+Math.max(...node.parents.map(p=>ranks.get(p)))));
  if(ranks.has('decoding'))ranks.set('decoding',Math.max(ranks.get('decoding'),headRank+1));
  if(ranks.has('threshold_module'))ranks.set('threshold_module',ranks.get('decoding')??headRank+1);
  const preferred=node=>{
    if(node.id==='threshold_module')return 3*COLUMN+CARD_WIDTH+100;
    const indices=[...targets.get(node.id)];
    return (indices.length?indices.reduce((a,b)=>a+b,0)/indices.length:3)*COLUMN;
  };
  const rows=new Map(),boxes=new Map();
  for(const node of ordered){const rank=ranks.get(node.id);if(!rows.has(rank))rows.set(rank,[]);rows.get(rank).push(node);}
  for(const [rank,nodes] of rows){
    nodes.sort((a,b)=>preferred(a)-preferred(b)||ordered.indexOf(a)-ordered.indexOf(b));
    let right=-Infinity;const row=[];
    for(const node of nodes){const width=heads.includes(node.id)?HEAD_WIDTH:CARD_WIDTH,x=Math.max(preferred(node)-width/2,right+52);row.push({id:node.id,x,y:rank*ROW,width,height:CARD_HEIGHT,rank,preferred:preferred(node)});right=x+width;}
    // Center a crowded row around its intended lanes without changing its order.
    const delta=row.reduce((sum,b)=>sum+b.preferred-(b.x+b.width/2),0)/row.length;
    for(const box of row){box.x+=delta;boxes.set(box.id,box);}
  }
  const edges=[];
  for(const node of ordered)for(const parent of node.parents)edges.push({from:parent,to:node.id});
  edges.sort((a,b)=>(ranks.get(a.to)-ranks.get(a.from))-(ranks.get(b.to)-ranks.get(b.from))||boxes.get(a.from).x-boxes.get(b.from).x);
  const routed=[];
  for(const edge of edges){
    const from=boxes.get(edge.from),to=boxes.get(edge.to);
    if(edge.from==='threshold_module'&&edge.to==='decoding'){
      edge.points=[{x:from.x,y:from.y+from.height/2},{x:to.x+to.width,y:to.y+to.height/2}];edge.control=true;routed.push(edge);continue;
    }
    const siblings=children.get(edge.from).map(id=>boxes.get(id)).sort((a,b)=>a.x-b.x);
    const parents=ordered.find(n=>n.id===edge.to).parents.map(id=>boxes.get(id)).sort((a,b)=>a.x-b.x);
    // Fan-outs and fan-ins share one clearly joined bus; independent paths keep separate tracks.
    const start={x:from.x+from.width/2,y:from.y+from.height},end={x:to.x+to.width/2,y:to.y};
    const yOut=start.y+32,yIn=end.y-32;
    const obstacles=[...boxes.values()].filter(b=>b.id!==edge.from&&b.id!==edge.to);
    const candidates=[];
    if(same(start.x,end.x))candidates.push([start,end]);
    const busY=siblings.length>1?yOut:parents.length>1?yIn:(start.y+end.y)/2;
    candidates.push([start,{x:start.x,y:busY},{x:end.x,y:busY},end]);
    candidates.push([start,{x:start.x,y:yOut},{x:end.x,y:yOut},end],[start,{x:start.x,y:yIn},{x:end.x,y:yIn},end]);
    const allBoxes=[...boxes.values()],left=Math.min(...allBoxes.map(b=>b.x)),right=Math.max(...allBoxes.map(b=>b.x+b.width));
    const corridors=new Set([start.x,end.x,left-40-routed.length*10,right+40+routed.length*10]);
    for(const b of obstacles)if(b.y+b.height>start.y&&b.y<end.y){for(const margin of [24,40,56]){corridors.add(b.x-margin);corridors.add(b.x+b.width+margin);}}
    for(const x of corridors)candidates.push([start,{x:start.x,y:yOut},{x,y:yOut},{x,y:yIn},{x:end.x,y:yIn},end]);
    let best=null,bestScore=Infinity;
    for(const candidate of candidates){
      const points=compact(candidate),parts=segments(points);
      if(parts.some(([a,b])=>obstacles.some(box=>segmentHitsBox(a,b,box))))continue;
      let penalty=0;
      for(const other of routed){if(other.from===edge.from||other.to===edge.to)continue;for(const [a,b] of parts)for(const [c,d] of segments(other.points))penalty+=overlaps(a,b,c,d)*2;}
      const score=length(points)+(points.length-2)*28+penalty;
      if(score<bestScore){best=points;bestScore=score;}
    }
    if(!best)throw Error('Cannot route signal-flow connector: '+edge.from+' → '+edge.to);
    edge.points=best;routed.push(edge);
  }
  const minX=Math.min(...[...boxes.values()].map(b=>b.x),...routed.flatMap(e=>e.points.map(p=>p.x)));
  const shiftX=40-minX,shiftY=36;
  for(const box of boxes.values()){box.x+=shiftX;box.y+=shiftY;}
  for(const edge of routed)for(const p of edge.points){p.x+=shiftX;p.y+=shiftY;}
  const branch=id=>{const t=[...targets.get(id)];return velocityFromOnset
    ?(t.length&&t.every(v=>v===0)?'frame':t.length&&t.every(v=>v>=1&&v<4)?'pedal':t.length&&t.every(v=>v===4)?'offset':t.length&&t.every(v=>v>=5)?'onset':'shared')
    :(t.length&&t.every(v=>v<2)?'frame':t.length&&t.every(v=>v>=2&&v<5)?'pedal':t.length&&t.every(v=>v===5)?'offset':t.length&&t.every(v=>v===6)?'onset':'shared');};
  return {nodes:ordered.map(n=>({...n,...boxes.get(n.id),branch:branch(n.id)})),edges:routed.map(e=>({...e,branch:e.control?'shared':branch(e.to)==='shared'?branch(e.from):branch(e.to)})),
    width:40+Math.max(...[...boxes.values()].map(b=>b.x+b.width),...routed.flatMap(e=>e.points.map(p=>p.x))),height:72+Math.max(...[...boxes.values()].map(b=>b.y+b.height))};
}

export function connectorPath(points,radius=7){
  let d=`M${points[0].x},${points[0].y}`;
  for(let i=1;i<points.length-1;i++){
    const a=points[i-1],b=points[i],c=points[i+1],r=Math.min(radius,(Math.abs(b.x-a.x)+Math.abs(b.y-a.y))/2,(Math.abs(c.x-b.x)+Math.abs(c.y-b.y))/2);
    const before={x:b.x-Math.sign(b.x-a.x)*r,y:b.y-Math.sign(b.y-a.y)*r},after={x:b.x+Math.sign(c.x-b.x)*r,y:b.y+Math.sign(c.y-b.y)*r};
    d+=` L${before.x},${before.y} Q${b.x},${b.y} ${after.x},${after.y}`;
  }
  const last=points.at(-1);return d+` L${last.x},${last.y}`;
}
