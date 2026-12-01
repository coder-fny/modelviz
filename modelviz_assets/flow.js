function projectionWidths(graph,id){
  const declared=graph.projections?.[id];
  if(declared)return declared;
  const label=graph.nodes[id][0];
  if(!/投影|\blinear\b|\w_proj\b|升维|降维/i.test(label)||/缓存|拆分|拼接|分头|→/.test(label))return;
  // Infer only from a single unambiguous input/output layout with identical token axes.
  function layout(rows){
    const shapes=new Set(rows.map(e=>e[2].trim()));
    if(shapes.size!==1)return;
    const match=/^\[([^\[\]]+)\]$/.exec([...shapes][0]);
    if(!match)return;
    const axes=match[1].split(',').map(v=>v.trim()),width=Number(axes.pop());
    if(Number.isSafeInteger(width)&&width>0)return {axes:axes.join(','),width};
  }
  const input=layout(graph.edges.filter(e=>e[1]===id)),output=layout(graph.edges.filter(e=>e[0]===id));
  if(input&&output&&input.axes===output.axes)return [input.width,output.width];
}
function flowDot(nodes, edges) {
  const outgoing=nodes.map(()=>[]), incoming=nodes.map(()=>0);
  edges.forEach(([a,b],i)=>{outgoing[a].push(i);incoming[b]++});
  const queue=[], length=nodes.map(()=>0), previous=nodes.map(()=>null);
  incoming.forEach((n,i)=>{if(n===0)queue.push(i)});
  for(let i=0;i<queue.length;i++){
    const a=queue[i];
    for(const k of outgoing[a]){
      const b=edges[k][1];
      if(length[b]<length[a]+1){length[b]=length[a]+1;previous[b]=k}
      if(--incoming[b]===0)queue.push(b)
    }
  }
  const spine=new Set(), central=new Set();
  if(queue.length===nodes.length&&nodes.length){
    let end=length.indexOf(Math.max(...length));
    central.add(end);
    while(previous[end]!==null){
      const k=previous[end];spine.add(k);end=edges[k][0];central.add(end)
    }
  }
  const lines=['digraph {graph [rankdir=BT,splines=ortho,bgcolor="transparent",pad=0.18,ranksep=0.82,nodesep=0.95,forcelabels=true];',
    'node [shape=box,style="rounded,filled",color="#443c32",fontname="Arial",fontsize=14,margin="0.16,0.08"];',
    'edge [color="#534c42",arrowsize=0.66];'];
  nodes.forEach(([title,child],i)=>{
    lines.push('n'+i+' [label='+JSON.stringify(title)+',fillcolor="'+(child==null?'#faf8f4':'#ffdc9d')+'"'+(central.has(i)?',group="spine"':'')+'];')
  });
  edges.forEach(([a,b,shape],i)=>{
    lines.push('n'+a+' -> n'+b+' [id="tensor'+i+'",class="tensor-label",xlabel='+JSON.stringify(shape)+',fontname="Consolas",fontsize=11,fontcolor="#794917",weight='+(spine.has(i)?64:1)+'];');
  });
  lines.push('}');return lines.join('\n')
}
// A straight spine with side rails also works for long chains and graphs that
// exceed the bundled orthogonal router's limits. Rail intervals never share a lane.
function railFlowSvg(nodes, edges) {
  const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg');
  function add(tag,attrs,parent=svg){
    const n=document.createElementNS(ns,tag);
    for(const [key,value] of Object.entries(attrs))n.setAttribute(key,value);
    parent.append(n);return n
  }
  const measure=document.createElement('canvas').getContext('2d');
  measure.font='14px Arial';
  const boxWidth=Math.max(120,...nodes.map(([s])=>measure.measureText(s).width+28));
  measure.font='12px Consolas';
  const pitch=Math.max(72,...edges.map(([, ,s])=>measure.measureText(s).width+36));
  const degree=nodes.map(()=>0), adjacent=nodes.map(()=>[]);
  for(const [a,b] of edges){degree[b]++;adjacent[a].push(b)}
  const order=degree.map((n,i)=>n===0?i:-1).filter(i=>i>=0);
  for(let i=0;i<order.length;i++)for(const b of adjacent[order[i]])if(--degree[b]===0)order.push(b);
  const visited=new Set(order);
  nodes.forEach((_,i)=>{if(!visited.has(i))order.push(i)});
  const rank=[];order.forEach((n,i)=>rank[n]=i);
  const direct=new Set(), laneEnds=[],margin=25,axis=margin+boxWidth/2;
  const y=id=>margin+(nodes.length-1-rank[id])*pitch;
  const runs=edges.map(([a,b,shape],i)=>({a,b,shape,i,low:Math.min(rank[a],rank[b]),high:Math.max(rank[a],rank[b])}));
  runs.sort((p,q)=>p.low-q.low||p.high-q.high);
  const marker=add('marker',{id:'rail-arrow',viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:6,markerHeight:6,orient:'auto'},add('defs',{}));
  add('path',{d:'M0 0L8 4L0 8Z',fill:'#534c42'},marker);
  let right=axis+boxWidth/2;
  const labels=[];
  for(const {a,b,shape,i,low,high} of runs){
    const start=y(a),end=y(b);
    let d,x,cy,rotate=false;
    if(rank[b]===rank[a]+1&&!direct.has(a)){
      direct.add(a);d='M'+axis+' '+(start-17)+' V'+(end+17);
      x=axis+6;cy=(start+end)/2;
    }else{
      let lane=laneEnds.findIndex(last=>last<low);
      if(lane<0)lane=laneEnds.length;
      laneEnds[lane]=high;
      x=axis+boxWidth/2+38+lane*24;
      const forward=end<start, startRail=start+(forward?-24:24),endRail=end+(forward?24:-24);
      d='M'+axis+' '+(start+(forward?-17:17))+' V'+startRail+' H'+x+' V'+endRail+' H'+axis+' V'+(end+(forward?17:-17));
      cy=(startRail+endRail)/2;rotate=true;right=Math.max(right,x+12)
    }
    const group=add('g',{class:'edge'});
    add('title',{},group).textContent=nodes[a][0]+' → '+nodes[b][0];
    add('path',{d,fill:'none',stroke:'#534c42','stroke-width':1.4,'marker-end':'url(#rail-arrow)'},group);
    labels.push({x,cy,shape,i,rotate});
    if(!rotate)right=Math.max(right,x+measure.measureText(shape).width)
  }
  for(const {x,cy,shape,i,rotate} of labels){
    const g=add('g',{class:'tensor-label'});
    add('title',{},g).textContent='t'+i;
    add('text',{x,y:rotate?cy-4:cy+4,'text-anchor':rotate?'middle':'start','font-family':'Consolas,monospace','font-size':12,
      fill:'#794917',
      transform:rotate?'rotate(-90 '+x+' '+cy+')':''},g).textContent=shape
  }
  nodes.forEach(([label,child],i)=>{
    const g=add('g',{class:'node'});add('title',{},g).textContent='n'+i;
    add('rect',{x:margin,y:y(i)-17,width:boxWidth,height:34,rx:8,fill:child==null?'#faf8f4':'#ffdc9d',stroke:'#443c32'},g);
    add('text',{x:axis,y:y(i)+5,'text-anchor':'middle','font-family':'Arial','font-size':14},g).textContent=label
  });
  const width=Math.ceil(Math.max(right+margin,axis+pitch/2+margin)),height=margin*2+(nodes.length-1)*pitch;
  svg.setAttribute('viewBox','0 0 '+width+' '+height);svg.setAttribute('width',width);svg.setAttribute('height',height);
  return svg
}
// Place captions beside a continuous wire. Use the actual text bounds (including
// multiline K/V shapes) and avoid other wires, captions and operator boxes.
function positionFlowLabels(svg) {
  const diagram=svg.querySelector('.graph');
  if(!diagram)return;
  const ns=svg.namespaceURI, boxes=[...diagram.querySelectorAll('.node')].map(n=>n.getBBox());
  const wires=[],labels=[];
  for(const edge of diagram.querySelectorAll('.edge')){
    const path=edge.querySelector('path'), texts=edge.querySelectorAll('text');
    if(!path||!texts.length)continue;
    let caption=edge.querySelector('.shape-caption');
    if(!caption){
      caption=document.createElementNS(ns,'g');caption.setAttribute('class','shape-caption');
      edge.append(caption);for(const t of texts)caption.append(t)
    }
    caption.removeAttribute('transform');
    // Graphviz serializes orthogonal polylines as axis-aligned cubic segments.
    const v=path.getAttribute('d').match(/-?[\d.]+/g).map(Number),segments=[];
    let x=v[0],y=v[1];
    for(let j=2;j<v.length;j+=2){
      const xx=v[j],yy=v[j+1];
      if(x===xx&&y===yy)continue;
      const last=segments.at(-1),vertical=x===xx;
      if(last&&last.vertical===vertical){last.x2=xx;last.y2=yy}
      else segments.push({x1:x,y1:y,x2:xx,y2:yy,vertical});
      x=xx;y=yy;
    }
    for(const seg of segments){
      wires.push({x:Math.min(seg.x1,seg.x2)-1,y:Math.min(seg.y1,seg.y2)-1,
        width:Math.abs(seg.x2-seg.x1)+2,height:Math.abs(seg.y2-seg.y1)+2})
    }
    labels.push({caption,segments,box:caption.getBBox()});
  }
  const overlap=(a,b)=>Math.max(0,Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x))*
    Math.max(0,Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y));
  for(const {caption,segments,box} of labels.sort((a,b)=>b.box.width-a.box.width)){
    let best=null,score=Infinity;
    for(const s of segments){
      for(const t of [.5,.25,.75,.1,.9])for(const side of [1,-1]){
        const x=s.x1+(s.x2-s.x1)*t,y=s.y1+(s.y2-s.y1)*t;
        const candidate={width:box.width,height:box.height,
          x:s.vertical?x+(side===1?5:-5-box.width):x-box.width/2,
          y:s.vertical?y-box.height/2:y+(side===1?-4-box.height:4)};
        const penalty=boxes.reduce((n,b)=>n+overlap(candidate,b)*100,0)
          +wires.reduce((n,b)=>n+overlap(candidate,b)*4,0)+Math.abs(t-.5);
        if(penalty<score){score=penalty;best=candidate}
      }
    }
    if(best){
      caption.setAttribute('transform','translate('+(best.x-box.x)+' '+(best.y-box.y)+')');
      boxes.push(best)
    }
  }
  const b=diagram.getBBox(), m=diagram.transform.baseVal.consolidate().matrix;
  const v=svg.viewBox.baseVal, scale=svg.width.baseVal.value/v.width;
  const x=Math.min(v.x,b.x+m.e-6), y=Math.min(v.y,b.y+m.f-6);
  const w=Math.max(v.x+v.width,b.x+b.width+m.e+6)-x,h=Math.max(v.y+v.height,b.y+b.height+m.f+6)-y;
  svg.setAttribute('viewBox',[x,y,w,h].join(' '));
  svg.setAttribute('width',w*scale);svg.setAttribute('height',h*scale)
}
