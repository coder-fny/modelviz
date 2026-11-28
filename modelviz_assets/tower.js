// A fixed two-column plate; all operator names, targets and edge shapes come from the report.
function renderTower(cover, tower, layerIndex, kinds) {
  const selected = tower.layers[layerIndex], block = model.graphs[selected.graph], root = model.graphs[tower.root];
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('class','tower');
  svg.setAttribute('role','group');
  svg.setAttribute('aria-label',model.name+' 架构总览');
  function add(tag, attrs, parent=svg) {
    const n=document.createElementNS(svg.namespaceURI,tag);
    for(const [key,value] of Object.entries(attrs))n.setAttribute(key,value);
    parent.append(n);return n;
  }
  function text(x,y,value,size,attrs={},parent=svg) {
    const n=add('text',{x,y,'font-size':size,'text-anchor':'middle',...attrs},parent);
    n.textContent=value;return n;
  }
  function interactive(group,label,action) {
    group.setAttribute('role','button');group.setAttribute('tabindex',0);group.setAttribute('aria-label',label);
    group.onclick=action;
    group.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();action()}};
    add('title',{},group).textContent=label;
  }
  const defs=add('defs',{});
  const marker=add('marker',{id:'flowTip',viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:6,markerHeight:6,orient:'auto'},defs);
  add('path',{d:'M0 0L8 4L0 8Z',fill:'#272522'},marker);
  function line(d,attrs={}) {
    return add('path',{d,fill:'none',stroke:'#272522','stroke-width':1.7,'marker-end':'url(#flowTip)',...attrs});
  }
  function shape(x,y,value,bg) {
    return text(x,y,value,13,{'class':'shape',stroke:bg,'text-anchor':'start'});
  }
  function railShape(x,y,value,bg) {
    text(x,y,value,12,{class:'shape',stroke:bg,transform:'rotate(-90 '+x+' '+y+')'});
  }
  function node(g,id,x,y,w,fill='#fff',ink='#20201e',circle=false,label=g.nodes[id][0]) {
    const group=add('g',{'class':'operator'});
    interactive(group,label,()=>go(destination(g,id)));
    if(circle){
      // Hit area spans the caption, the gap, and the small residual junction.
      add('path',{d:`M${x-76} ${y-18}h94v36h-94Z`,fill:'transparent','pointer-events':'all'},group);
      add('circle',{cx:x,cy:y,r:12,fill,stroke:'#354f44','stroke-width':1.7},group);
      text(x,y+6,'+',21,{fill:ink},group);
      const caption=text(x-19,y+4,label,12,{'text-anchor':'end',fill:'#53422c'},group);
      caption.style.pointerEvents='bounding-box';
      return;
    }
    add('rect',{x:x-w/2,y:y-15,width:w,height:30,rx:8,fill,stroke:'#354f44','stroke-width':1.6},group);
    const title=text(x,y+5,label,15,{fill:ink},group);
    if(title.getComputedTextLength()>w-16){
      title.setAttribute('textLength',w-16);title.setAttribute('lengthAdjust','spacingAndGlyphs');
    }
  }
  function frame(x,y,w,h,fill,stroke,dashed=false) {
    return add('rect',{x,y,width:w,height:h,rx:17,fill,stroke,'stroke-width':1.7,'stroke-dasharray':dashed?'3 5':'none'});
  }
  // The longest real path follows the transformation through both sublayers; shorter
  // residual edges and the HC coefficient outputs stay available in the detail graph.
  function chain(g,start,end) {
    const memo=new Map();
    function visit(id){
      if(id===end)return [id];
      if(memo.has(id))return memo.get(id);
      let best=[];
      for(const [a,b] of g.edges)if(a===id){
        const tail=visit(b);
        if(tail.length&&tail.length+1>best.length)best=[id,...tail];
      }
      memo.set(id,best);return best;
    }
    return visit(start);
  }
  function edge(g,a,b){return g.edges.find(e=>e[0]===a&&e[1]===b)[2]}
  const rootEnd=root.nodes.findIndex(([label])=>label.toLowerCase()==='logits');
  const rootPath=chain(root,0,rootEnd), layerPath=chain(block,selected.entry,selected.exit);
  const rows=[];
  for(let i=0;i<rootPath.length;i++){
    const id=rootPath[i], next=rootPath[i+1], outgoing=next===undefined?'':edge(root,id,next);
    if(id===tower.stack){
      for(let k=1;k<layerPath.length-1;k++)
        rows.push({g:block,id:layerPath[k],shape:edge(block,layerPath[k],layerPath[k+1])});
    }else if(root.nodes[id][1]===byPath.get('output')){
      const head=model.graphs[root.nodes[id][1]], path=chain(head,0,head.nodes.length-1);
      for(let k=1;k<path.length-1;k++)rows.push({g:head,id:path[k],shape:edge(head,path[k],path[k+1])});
    }else rows.push({g:root,id,shape:outgoing});
  }
  const title='语言主干';
  const pitch=54, top=99, axis=209, rail=411, amber='#ffdfa6', gray='#e9f0eb';
  rows.forEach((r,i)=>{r.y=top+(rows.length-1-i)*pitch});
  const layerRows=rows.filter(r=>r.g===block), bottom=rows[0].y+40;
  const blockTop=layerRows.at(-1).y-37, blockBottom=layerRows[0].y+24;
  svg.setAttribute('viewBox','0 0 1010 '+(Math.max(bottom,825)+39));
  cover.replaceChildren(svg);
  text(axis,38,title,34,{fill:'#21624f','font-weight':750});
  text(axis,58,'共 '+tower.layers.length+' 个解码层 · 层号从 0 开始',14,{fill:'#59554e'});
  text(500,42,(root.source_derived?'源码推导图':model.mode)+'   ·   B 批大小    S 序列长度',15,{'text-anchor':'start',fill:'#59554e'});
  frame(14,64,447,bottom-64,gray,'#354f44');
  frame(49,blockTop,385,blockBottom-blockTop,amber,'#354f44');
  const badge=add('g',{});
  interactive(badge,block.title+' · 展开解码层',()=>go(selected.graph));
  add('rect',{x:56,y:blockTop+2,width:60,height:21,rx:6,fill:'#ffe4b9',stroke:'#ab742c'},badge);
  text(86,blockTop+18,'层 '+layerIndex,15,{'font-weight':700},badge);
  let ffY;
  for(const [i,r] of rows.entries()){
    const inside=r.g===block, pair=r.g.nodes[r.id], child=model.graphs[pair[1]];
    const att=child?.path===block.path+'.attention', ff=pair[1]===selected.panels.at(-1);
    if(ff)ffY=r.y;
    const bypass=inside&&block.edges.find(([a,b,s])=>b===r.id&&a!==layerPath[layerPath.indexOf(b)-1]&&s[0]==='[');
    if(bypass){
      const previous=layerRows.find(item=>item.id===bypass[0]);
      const startY=previous?previous.y-17:blockBottom+2;
      line('M'+axis+' '+startY+' H'+rail+' V'+r.y+' H'+(axis+13));
      railShape(rail-5,(startY+r.y)/2,bypass[2],amber);
    }
    if(i+1<rows.length){
      const start=r.y-15, end=rows[i+1].y+15, mid=(start+end)/2;
      line('M'+axis+' '+start+' V'+end);
      shape(axis+8,mid+4,r.shape,mid>=blockTop&&mid<=blockBottom?amber:gray);
    }
    const kind=att?kinds[layerIndex]:null;
    const label=kind&&!pair[0].includes(kind)?pair[0]+' · '+kind:pair[0];
    node(r.g,r.id,axis,r.y,att?245:214,att?'#255645':ff?'#e0eae2':'#fff',att?'white':'#20201e',Boolean(bypass),label);
  }
  const left=501,width=492,cx=left+width/2;
  function panel(g,y,h,isExpert){
    const background=isExpert?'#ebf1ec':'#fff', p=g.path, n=g.nodes.length;
    const heading=add('g',{});
    interactive(heading,g.title,()=>go(byPath.get(p)));
    add('rect',{x:left,y:y-27,width,height:27,fill:'transparent'},heading);
    text(cx,y-8,g.title,21,{'font-weight':700},heading);
    frame(left,y,width,h,background,isExpert?'#393735':'#df931d',true);
    // Keep the shared MLP in series on its own lane, with distinct bottom
    // and top ports. Routing indices and weights belong to the other lane.
    const shared=g.nodes.findIndex(([label])=>label==='共享专家');
    if(shared!==-1){
      const sink=n-1, path=chain(g,0,sink), pos=new Map();
      const routedX=left+181, sharedX=left+398, gap=(h-60)/(path.length-1);
      path.forEach((id,i)=>pos.set(id,{x:routedX,y:y+h-30-i*gap,w:176}));
      const expert=path.find(id=>g.nodes[id][1]===byPath.get('expert'));
      pos.set(shared,{x:sharedX,y:pos.get(expert).y,w:156});
      // The hash router also takes token IDs, separately from the hidden state.
      if(p==='hash_moe')pos.set(1,{x:left+49,y:pos.get(0).y,w:75});
      for(const [a,b,s] of g.edges){
        const u=pos.get(a),v=pos.get(b);
        const mid=(u.y+v.y)/2;
        let wire;
        if(b===shared){
          wire=line('M'+(u.x+u.w/2)+' '+u.y+' H'+v.x+' V'+(v.y+15));
          railShape(v.x-6,mid,s,background);
        }else if(a===shared){
          wire=line('M'+u.x+' '+(u.y-15)+' V'+v.y+' H'+(v.x+v.w/2));
          railShape(u.x-6,mid,s,background);
        }else if(u.x!==v.x){
          wire=line('M'+u.x+' '+(u.y-15)+' V'+v.y+' H'+(v.x-v.w/2));
          shape(u.x+3,v.y-4,s,background);
        }else if(path.indexOf(b)===path.indexOf(a)+1){
          wire=line('M'+u.x+' '+(u.y-15)+' V'+(v.y+15));
          shape(u.x+5,mid+4,s,background);
        }else{
          const input=a===0, lane=input?left+18:left+302;
          const start=input?'M'+u.x+' '+(u.y-15)+' V'+(u.y-25):'M'+(u.x+u.w/2)+' '+u.y;
          wire=line(start+' H'+lane+' V'+v.y+' H'+(v.x+(input?-1:1)*v.w/2));
          railShape(lane+(input?14:-6),mid,s,background);
        }
        wire.dataset.edge=g.path+':'+a+'-'+b;
      }
      const cfg=model.config.text_config||model.config;
      for(const [id,v] of pos){
        let label=g.nodes[id][0];
        if(id===shared)label+=' × '+cfg.n_shared_experts;
        if(id===expert)label='路由专家 · '+(cfg.n_routed_experts??cfg.num_local_experts)+' 选 '+cfg.num_experts_per_tok;
        node(g,id,v.x,v.y,v.w,'#fff','#20201e',false,label);
      }
      return;
    }
    // Coordinates describe only the drawing. Each wire below must exist in g.edges.
    let levels, links;
    if(p==='expert'||p==='dense'){
      levels=n===7?[[0],[1],[2,3],[4],[5],[6]]:[[0],[1,2],[3],[4],[5]];
      links=g.edges;
    }else {
      const path=chain(g,0,n-1);
      levels=path.map(id=>[id]);
      links=path.slice(1).map((id,j)=>[path[j],id,edge(g,path[j],id)]);
    }
    const pos=new Map(), gap=(h-54)/(levels.length-1);
    levels.forEach((ids,i)=>ids.forEach((id,j)=>{
      const split=ids.length>1, x=split?cx+(j===0?-110:110):cx;
      pos.set(id,{x,y:y+h-27-i*gap,w:split?192:226});
    }));
    for(const [a,b,s] of links){
      const u=pos.get(a),v=pos.get(b);
      if(!u||!v)continue;
      const mid=(u.y+v.y)/2;
      if(v.y<u.y-gap*1.5){
        const outer=v.x>=cx?left+width-12:left+12;
        line('M'+(u.x+u.w/2)+' '+u.y+' H'+outer+' V'+v.y+' H'+(v.x+v.w/2));
        railShape(outer-5,(u.y+v.y)/2,s,background);
        continue;
      }
      if(u.x===v.x)line('M'+u.x+' '+(u.y-15)+' V'+(v.y+15));
      else line('M'+u.x+' '+(u.y-15)+' V'+mid+' H'+v.x+' V'+(v.y+15));
      const labelX=u.x===v.x?u.x+6:Math.min(u.x,v.x)+3;
      shape(labelX,mid-3,s,background);
    }
    for(const [id,v] of pos)node(g,id,v.x,v.y,v.w);
  }
  const panels=selected.panels;
  const first=model.graphs[panels[0]];
  const h1=first.nodes.length===7?340:294;
  const secondY=102+h1+63;
  const focusY=panels.length>1?secondY+85:180;
  line('M'+(axis+108)+' '+ffY+' L'+left+' '+focusY,{stroke:'#b77924','stroke-dasharray':'3 5','marker-end':'none'});
  panel(first,102,h1,true);
  if(panels.length>1)panel(model.graphs[panels[1]],secondY,Math.max(342,bottom-secondY),false);
}
