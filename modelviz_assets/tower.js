// A fixed two-column plate; all operator names, targets and edge shapes come from the report.
function renderTower(cover, tower, layerIndex, kinds) {
  const selected = tower.layers[layerIndex], block = model.graphs[selected.graph], root = model.graphs[tower.root];
  const plate = model.config.model_type === 'glm5_next';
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
  function node(g,id,x,y,w,fill='#fff',ink='#20201e',circle=false,label=g.nodes[id][0],onOpen) {
    const group=add('g',{'class':'operator'});
    interactive(group,label,onOpen||(()=>go(destination(g,id))));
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
    projectionPolygon(group,{x:x-w/2,y:y-15,width:w,height:30},projectionWidths(g,id));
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
  const schedule=plate?model.config.text_config.layer_types.map(k=>k==='linear_attention'?'KDA':'DSA'):kinds;
  const bands=schedule.length===tower.layers.length?decoderBands(schedule,layerIndex):[];
  const jump=i=>document.querySelectorAll('#attentionMap .attention-strip button')[i].click();
  function selectAndOpen(i,target){
    if(i!==layerIndex)jump(i);
    go(target);
  }
  const rows=[];
  for(let i=0;i<rootPath.length;i++){
    const id=rootPath[i], next=rootPath[i+1], outgoing=next===undefined?'':edge(root,id,next);
    if(id===tower.stack&&bands.length){
      for(const band of bands){
        const layer=tower.layers[band.index],g=model.graphs[layer.graph],path=chain(g,layer.entry,layer.exit);
        if(band.compact)rows.push({band,g:root,id,shape:outgoing});
        else for(let k=1;k<path.length-1;k++)rows.push({band,g,id:path[k],path,shape:edge(g,path[k],path[k+1])});
      }
    }else if(id===tower.stack){
      for(let k=1;k<layerPath.length-1;k++)
        rows.push({g:block,id:layerPath[k],shape:edge(block,layerPath[k],layerPath[k+1])});
    }else if(root.nodes[id][1]===byPath.get('output')){
      const head=model.graphs[root.nodes[id][1]], path=chain(head,0,head.nodes.length-1);
      for(let k=1;k<path.length-1;k++)rows.push({g:head,id:path[k],shape:edge(head,path[k],path[k+1])});
    }else rows.push({g:root,id,shape:outgoing});
  }
  const title=plate?model.name.split('/').pop():'语言主干';
  const pitch=plate?65:54, top=99, axis=209, rail=411, amber=plate?'#ffffff':'#ffdfa6', gray=plate?'#ffffff':'#e9f0eb';
  if(bands.length)layoutDecoderRows(rows,top,pitch);
  else rows.forEach((r,i)=>{r.y=top+(rows.length-1-i)*pitch});
  const layerRows=rows.filter(r=>r.g===block), bottom=rows[0].y+40;
  const blockTop=layerRows.at(-1).y-37, blockBottom=layerRows[0].y+24;
  svg.setAttribute('viewBox','0 0 '+(plate?1520:1010)+' '+(Math.max(bottom,825)+39));
  if(plate)svg.classList.add('architecture-plate');
  cover.replaceChildren(svg);
  text(axis,38,title,34,{fill:plate?'#233252':'#21624f','font-weight':750});
  text(axis,58,'共 '+tower.layers.length+' 个解码层 · 层号从 0 开始',14,{fill:'#59554e'});
  text(500,42,plate?'文本解码主干   ·   Transformers 逻辑 shape   ·   B 批大小    S 序列长度    N 专家收到的 token 数':(root.source_derived?'源码推导图':model.mode)+'   ·   B 批大小    S 序列长度',15,{'text-anchor':'start',fill:'#59554e'});
  if(!plate)frame(14,64,447,bottom-64,gray,'#354f44');
  if(bands.length)drawDecoderBands(svg,bands,0,451,jump,i=>selectAndOpen(i,tower.layers[i].graph));
  else {
    frame(49,blockTop,385,blockBottom-blockTop,amber,'#354f44');
    const badge=add('g',{});
    interactive(badge,block.title+' · 展开解码层',()=>go(selected.graph));
    add('rect',{x:56,y:blockTop+2,width:60,height:21,rx:6,fill:'#ffe4b9',stroke:'#ab742c'},badge);
    text(86,blockTop+18,'层 '+layerIndex,15,{'font-weight':700},badge);
  }
  let ffY,attY;
  for(const [i,r] of rows.entries()){
    const inside=r.band?!r.band.compact:r.g===block, pair=r.g.nodes[r.id], child=model.graphs[pair[1]];
    const idx=r.band?.index??layerIndex, path=r.path||layerPath;
    const att=inside&&(child?.path===r.g.path+'.attention'||child?.path===r.g.path+'.self_attn'), ff=inside&&pair[1]===tower.layers[idx].panels.at(-1);
    if(ff&&idx===layerIndex)ffY=r.y;
    if(att&&idx===layerIndex)attY=r.y;
    const bypass=inside&&(!tower.traceLayers||pair[0]==='aten.add.Tensor')&&r.g.edges.find(([a,b,s])=>b===r.id&&a!==path[path.indexOf(b)-1]&&s[0]==='[');
    if(bypass){
      const previous=rows.find(item=>item.g===r.g&&item.band===r.band&&item.id===bypass[0]);
      const startY=previous?previous.y-17:(r.band?r.band.bottom+26:blockBottom+2);
      line('M'+axis+' '+startY+' H'+rail+' V'+r.y+' H'+(axis+13));
      railShape(rail-5,(startY+r.y)/2,bypass[2],amber);
    }
    if(i+1<rows.length){
      const start=r.y-15, end=rows[i+1].y+15, mid=(start+end)/2;
      line('M'+axis+' '+start+' V'+end);
      shape(axis+8,mid+4,r.shape,mid>=blockTop&&mid<=blockBottom?amber:gray);
    }
    const kind=att?kinds[idx]:null;
    const label=r.band?.compact?'层 '+idx+' · '+r.band.run.kind:kind&&!pair[0].includes(kind)?pair[0]+' · '+kind:pair[0];
    const fill=plate?(att?'#ffbc63':ff?'#bedaff':'#e2e6ff'):(att?'#255645':ff?'#e0eae2':'#fff');
    const onOpen=r.band?(r.band.compact?()=>jump(idx):()=>selectAndOpen(idx,destination(r.g,r.id))):null;
    node(r.g,r.id,axis,r.y,att?245:214,fill,!plate&&att?'white':'#20201e',Boolean(bypass),label,onOpen);
  }
  const left=501,width=492,cx=left+width/2;
  function panel(g,y,h,isExpert,left=501){
    const cx=left+width/2;
    const background=plate?'#fff':isExpert?'#ebf1ec':'#fff', p=g.path, n=g.nodes.length;
    const heading=add('g',{});
    interactive(heading,g.title,()=>go(byPath.get(p)));
    add('rect',{x:left,y:y-27,width,height:27,fill:'transparent'},heading);
    text(cx,y-8,g.title,21,{'font-weight':700},heading);
    frame(left,y,width,h,background,plate?(isExpert?'#70a640':'#527bd4'):isExpert?'#393735':'#df931d',true);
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
        if(id===shared&&cfg.n_shared_experts!=null)label='共享专家 × '+cfg.n_shared_experts;
        if(plate&&id===0)label='输入 token 表示';
        if(plate&&g.nodes[id][0]==='Router')label='Router · 计算专家权重';
        if(plate&&g.nodes[id][0]==='分发 token')label='按专家编号分发 token';
        if(id===expert)label='路由专家 · '+(cfg.n_routed_experts??cfg.num_local_experts)+' 选 '+cfg.num_experts_per_tok;
        node(g,id,v.x,v.y,v.w,plate?(id===expert||id===shared?'#c9eba4':'#cee3ff'):'#fff','#20201e',false,label);
      }
      return;
    }
    // Coordinates describe only the drawing. Each wire below must exist in g.edges.
    let levels, links;
    if(p==='expert'||p==='dense'){
      levels=n===8?[[0],[1,2],[3,4],[5],[6],[7]]:n===7?[[0],[1],[2,3],[4],[5],[6]]:[[0],[1,2],[3],[4],[5]];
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
    for(const [id,v] of pos)node(g,id,v.x,v.y,v.w,plate?'#d1ecae':'#fff');
  }
  const panels=selected.panels;
  if(!plate && window.modelvizBranchPanels){
    svg.setAttribute('viewBox','0 0 475 '+(bottom+39));
    cover.classList.add('branch-layout');
    const host=document.createElement('div');
    cover.append(host);
    window.modelvizBranchPanels(host,layerIndex,(key)=>{
      const target=key==='dense'||key==='moe'?panels.at(-1):
        byPath.get(block.path+'.self_attn')??byPath.get(block.path+'.attention');
      go(target??selected.graph);
    });
    return;
  }
  if(tower.traceLayers){
    const path=block.path+'.self_attn';
    const sections=[[model.graphs[panels.at(-1)],86,470],[model.graphs[byPath.get(path)],630,850]];
    svg.setAttribute('viewBox','0 0 1010 '+Math.max(bottom+24,1510));
    for(const [g,y,h] of sections){
      const title=text(cx,y-9,g.path,17,{'font-weight':700});
      title.style.pointerEvents='auto';interactive(title,g.path,()=>go(byPath.get(g.path)));
      frame(left,y,width,h,'white','#8baba4',true);
      engine.then(viz=>{
        if(!svg.isConnected)return;
        let detail;
        try{detail=viz.renderSVGElement(flowDot(g.nodes,g.edges))}catch{detail=railFlowSvg(g.nodes,g.edges)}
        svg.append(detail);positionFlowLabels(detail);
        decorateProjections(detail,key=>projectionWidths(g,Number(key.slice(1))));
        for(const [k,v] of Object.entries({x:left+4,y:y+5,width:width-8,height:h-10}))detail.setAttribute(k,v);
        for(const n of detail.querySelectorAll('g.node')){
          const id=Number(n.querySelector('title').textContent.slice(1));
          interactive(n,g.nodes[id][0],()=>go(destination(g,id)));
        }
      });
    }
    return;
  }
  if(plate){
    const ff=model.graphs[panels.at(-1)], logical=model.graphs[byPath.get(block.path+'.attention')];
    const canSwitch=logical.title.includes('DSA')&&byPath.has('ascend.dsa');
    const useAscend=canSwitch&&cover.dataset.attentionBackend!=='transformers';
    const attention=useAscend?model.graphs[byPath.get('ascend.dsa')]:logical;
    const dash=(x,y,dx,dy,color)=>line(`M${x} ${y} L${dx} ${dy}`,{stroke:color,'stroke-dasharray':'8 6','marker-end':'none'});
    dash(axis+108,ffY,501,260,'#527bd4');
    dash(axis+123,attY,501,660,'#d78a2e');
    panel(ff,102,390,ff.path==='dense');
    if(panels.length>1){
      // The green panel expands the routed expert on the blue MoE branch.
      panel(model.graphs[panels[0]],102,390,true,1010);
    }else{
      text(1220,260,'稠密前馈层',25,{fill:'#476a35','font-weight':700});
      text(1220,292,'中间维度 '+model.config.text_config.intermediate_size,18);
    }
    const y=551,h=useAscend?1090:900;
    svg.setAttribute('viewBox','0 0 1520 '+Math.max(bottom+12,y+h+16));
    const heading=add('g',{});
    interactive(heading,attention.title,()=>go(byPath.get(attention.path)));
    add('rect',{x:501,y:y-40,width:960,height:35,fill:'transparent'},heading);
    text(514,y-15,attention.title,23,{'text-anchor':'start','font-weight':700,fill:'#984f0f'},heading);
    if(canSwitch){
      const label=useAscend?'切换到 Transformers':'切换到 vLLM-Ascend';
      const switcher=add('g',{});
      interactive(switcher,label,()=>{
        cover.dataset.attentionBackend=useAscend?'transformers':'ascend';
        renderTower(cover,tower,layerIndex,kinds);
      });
      add('rect',{x:1250,y:y-39,width:215,height:32,rx:8,fill:'#fff5e6',stroke:'#bd8445'},switcher);
      text(1357,y-18,label,15,{},switcher);
    }
    frame(501,y,965,h,'#fff','#d78a2e',true);
    if(useAscend)text(518,y+24,'T 打包 token 数   ·   Hᵣ 本 rank 查询头   ·   C 缓存长度   ·   K 候选位置宽度',15,{'text-anchor':'start',fill:'#684523'});
    if(useAscend){
      const cfg=model.config.text_config;
      // The left lane transforms the query, the middle lane stores KV, the right lane selects positions.
      const pos=[[830,1028],[830,950],[830,870],[674,724],[674,583],[674,439],[951,752],[951,492],
        [1280,853],[1280,752],[1280,650],[1105,597],[1280,518],[1280,438],[951,325],[951,242],[951,165],[951,85]];
      const w=198, rx=w/2;
      const at=(id,dx=0,dy=0)=>[pos[id][0]+dx,y+pos[id][1]+dy];
      function wire(a,b,points,lx,ly){
        const caption=edge(attention,a,b);
        line(points.map(([x,py],i)=>(i?'L':'M')+x+' '+py).join(' '));
        return shape(lx,y+ly,caption,'#fff');
      }
      function vertical(a,b){
        const [x,ay]=pos[a],by=pos[b][1];
        wire(a,b,[at(a,0,-15),at(b,0,15)],x+7,(ay+by)/2+3);
      }
      function split(a,b){
        const direction=Math.sign(pos[b][0]-pos[a][0]);
        wire(a,b,[at(a,direction*rx),[pos[b][0],at(a)[1]],at(b,0,15)],
          pos[b][0]+7,(pos[a][1]+pos[b][1])/2);
      }
      function join(a,b){
        const direction=Math.sign(pos[b][0]-pos[a][0]);
        wire(a,b,[at(a,0,-15),[pos[a][0],at(b)[1]],at(b,-direction*rx)],
          pos[a][0]+7,(pos[a][1]+pos[b][1])/2);
      }
      for(const [a,b] of [[0,1],[1,2],[3,4],[4,5],[6,7],[8,9],[9,10],[10,12],[12,13],[7,14],[14,15],[15,16],[16,17]])vertical(a,b);
      split(2,3);split(2,6);split(0,8);
      wire(3,11,[at(3,0,-15),at(3,0,-49),[pos[11][0],y+675],at(11,0,15)],781,668);
      join(11,12);
      const weightLabel=wire(8,12,[at(8,rx),[1460,y+853],[1460,y+518],at(12,rx)],1454,688);
      // Keep the side-rail label on its own segment.
      weightLabel.setAttribute('x',1454);weightLabel.setAttribute('y',y+688);
      weightLabel.setAttribute('text-anchor','middle');
      weightLabel.setAttribute('transform','rotate(-90 1454 '+(y+688)+')');
      join(5,14);join(13,14);
      const cacheIds=[7,9,10],indexIds=[8,11,12,13];
      attention.nodes.forEach((_,id)=>{
        const [x,py]=at(id);
        node(attention,id,x,py,w,cacheIds.includes(id)?'#ffd6cb':indexIds.includes(id)?'#cfe4ff':'#ffd799');
      });
      const headingAt=(x,py,label,color)=>text(x,y+py,label,19,{'font-weight':700,fill:color});
      headingAt(684,101,'Query 与历史 KV','#9b5818');
      text(684,y+134,'Q 低秩投影 '+cfg.q_lora_rank+' 维',16);
      text(684,y+161,'主查询 '+cfg.num_attention_heads+' 头 · 每头 '+cfg.qk_nope_head_dim+' 维',16);
      text(684,y+188,'KV 潜向量 '+cfg.kv_lora_rank+' 维 · NoPE',16);
      headingAt(1280,101,'Indexer · 选择历史位置','#285d9b');
      text(1280,y+134,'索引查询 '+cfg.index_n_heads+' 头 · 每头 '+cfg.index_head_dim+' 维',16);
      text(1280,y+161,'每池 '+cfg.index_kpool+' 个 token · Top-k '+cfg.index_topk,16);
      text(1280,y+188,'P = 完整池数',16);
      const poolGraph=byPath.get('ascend.keypool');
      const figure=model.graphs[poolGraph]?.illustrations?.[0];
      if(figure){
        const preview=add('g',{class:'keypool-preview'});
        interactive(preview,'查看 KeyPool 原理图解',()=>go(poolGraph));
        add('rect',{x:1136,y:y+202,width:288,height:206,rx:8,fill:'#fff',stroke:'#a1bab1'},preview);
        add('image',{href:figure.src,x:1142,y:y+205,width:276,height:174},preview);
        text(1280,y+398,'展开图解 · 池化与 KV 读取 ↗',15,{fill:'#245d51'},preview);
      }
      return;
    }
    engine.then(viz=>{
      if(!svg.isConnected)return;
      let detail;
      try{detail=viz.renderSVGElement(flowDot(attention.nodes,attention.edges))}
      catch{detail=railFlowSvg(attention.nodes,attention.edges)}
      svg.append(detail);positionFlowLabels(detail);
      decorateProjections(detail,key=>projectionWidths(attention,Number(key.slice(1))));
      const inset=useAscend?36:7;
      for(const [key,value] of Object.entries({x:509,y:y+inset,width:949,height:h-inset-7}))detail.setAttribute(key,value);
      for(const group of detail.querySelectorAll('.node')){
        const id=Number(group.querySelector('title').textContent.slice(1));
        group.querySelector('path,polygon,rect')?.setAttribute('fill','#ffda9e');
        interactive(group,attention.nodes[id][0],()=>go(destination(attention,id)));
      }
    });
    return;
  }
  const first=model.graphs[panels[0]];
  const h1=first.nodes.length===7?340:294;
  const secondY=102+h1+63;
  const focusY=panels.length>1?secondY+85:180;
  line('M'+(axis+108)+' '+ffY+' L'+left+' '+focusY,{stroke:'#b77924','stroke-dasharray':'3 5','marker-end':'none'});
  panel(first,102,h1,true);
  if(panels.length>1)panel(model.graphs[panels[1]],secondY,Math.min(570,Math.max(342,bottom-secondY)),false);
}
