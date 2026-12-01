// Factor exact tandem repeats. Prefer the run covering the most layers, then its shortest period.
function attentionCycles(kinds) {
  const n=kinds.length, parts=[];
  function segment(start,end){
    let best=null;
    for(let period=1;period*2<=end-start;period++){
      let equal=0;
      for(let i=end-period-1;i>=start;i--){
        equal=kinds[i]===kinds[i+period]?equal+1:0;
        const repeat=1+Math.floor(equal/period), span=repeat*period;
        if(repeat>=2&&(!best||span>best.span||span===best.span&&
          (period<best.period||period===best.period&&i<best.start)))best={start:i,period,repeat,span};
      }
    }
    if(!best){if(start<end)parts.push({start,period:end-start,repeat:1,span:end-start});return}
    segment(start,best.start);parts.push(best);segment(best.start+best.span,end);
  }
  segment(0,n);return parts;
}
function cycleSteps(kinds,part){
  const runs=[];
  for(let i=part.start;i<part.start+part.period;i++){
    if(runs.at(-1)?.kind===kinds[i])runs.at(-1).count++;
    else runs.push({kind:kinds[i],index:i,count:1});
  }
  return runs;
}
function projectionPolygon(group,box,widths){
  if(!widths||!widths.every(v=>Number.isFinite(v)&&v>0)||widths[0]===widths[1])return;
  const old=group.querySelector('rect,path,polygon');
  if(!old)return;
  const {x,y,width:w,height:h}=box;
  const delta=Math.min(14,w*.085), inset=widths[1]<widths[0]?delta:-delta;
  const p=document.createElementNS('http://www.w3.org/2000/svg','polygon');
  for(const attr of ['fill','stroke','stroke-width','class'])if(old.hasAttribute(attr))p.setAttribute(attr,old.getAttribute(attr));
  p.setAttribute('points',[[x+inset,y],[x+w-inset,y],[x+w+inset,y+h],[x-inset,y+h]].map(a=>a.join(',')).join(' '));
  p.dataset.inputWidth=widths[0];p.dataset.outputWidth=widths[1];old.replaceWith(p);
}
function decorateProjections(svg,widthFor){
  for(const node of svg.querySelectorAll('g.node')){
    const shape=node.querySelector('rect,path,polygon'),key=node.querySelector('title')?.textContent;
    if(shape&&key)projectionPolygon(node,shape.getBBox(),widthFor(key));
  }
}

// Group consecutive attention types in one period. Each band points back to a real layer.
function decoderBands(kinds,selected){
  return attentionCycles(kinds).flatMap(part=>cycleSteps(kinds,part).map(run=>{
    const offset=selected-part.start, slot=offset%part.period, start=run.index-part.start;
    const inPart=offset>=0&&offset<part.span;
    const active=inPart&&slot>=start&&slot<start+run.count;
    const index=active?selected:run.index+(inPart?Math.floor(offset/part.period)*part.period:0);
    return {part,run,index,active,compact:part.repeat===1&&run.count===1&&!active};
  }));
}

// Leave room between sublayers for a run title and between cycles for the outer multiplier.
function layoutDecoderRows(rows,top,pitch){
  let y=top;
  for(let i=rows.length-1;i>=0;i--){
    const band=rows[i].band, previous=rows[i+1]?.band;
    if(i<rows.length-1)y+=band===previous?pitch:band&&previous&&band.part===previous.part?102:140;
    rows[i].y=y;
    if(band){band.bottom=y;band.top??=y}
  }
}

function drawDecoderBands(svg,bands,first,right,select,open){
  function add(tag,attrs,parent,content=''){
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    el.textContent=content;parent.append(el);return el;
  }
  function label(g,x,y,value,size,color){
    return add('text',{x,y,fill:color,'font-size':size,'font-weight':700,'font-family':'Arial,sans-serif'},g,value);
  }
  function frame(g,x,y,w,h,color){
    add('rect',{x,y,width:w,height:h,rx:7,fill:'transparent',stroke:color,'stroke-width':1.5,'stroke-dasharray':'8 5'},g);
  }
  function button(g,title,callback){
    g.setAttribute('role','button');g.setAttribute('tabindex','0');g.setAttribute('aria-label',title);
    g.onclick=callback;g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();callback()}};
  }
  for(const part of new Set(bands.map(b=>b.part))){
    const members=bands.filter(b=>b.part===part);
    if(part.repeat>1){
      const g=add('g',{class:'cycle-frame','data-repeat':part.repeat},svg);
      const top=members.at(-1).top-67,bottom=members[0].bottom+36;
      frame(g,9,top,right-9,bottom-top,'#8356aa');
      label(g,12,top-6,part.repeat+' ×',22,'#75429e');
      label(g,24,top+18,'Block',14,'#75429e');
    }
    for(const band of members){
      const {run,index,active,compact}=band;
      if(compact)continue; // The singleton is drawn as an operator directly on the main axis.
      const top=band.top-41,g=add('g',{class:'cycle-run','data-count':run.count,'data-layer':index+first},svg);
      button(g,'切换到层 '+(index+first)+' · '+run.kind,()=>select(index));
      frame(g,67,top,right-75,band.bottom+24-top,active?'#25715c':'#647181');
      if(part.repeat>1)label(g,21,top+19,run.count+' ×',18,'#242f3e');
      label(g,76,top+19,run.kind,15,'#253e50');
      const badge=add('g',{class:'layer-detail'},svg);
      button(badge,'展开层 '+(index+first)+' · '+run.kind,()=>open(index,badge));
      add('rect',{x:right-98,y:top+3,width:81,height:20,rx:4,fill:active?'#d5ecdd':'#fff',stroke:'#8ca79a'},badge);
      label(badge,right-92,top+18,'层 '+(index+first)+' ↗',13,'#285842');
    }
  }
}

function drawMechanismCards(svg,cards,cols=3){
  const ns=svg.namespaceURI;
  function add(tag,attrs,parent=svg,content=''){
    const node=document.createElementNS(ns,tag);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    node.textContent=content;parent.append(node);return node;
  }
  function label(parent,x,y,value,size=16,color='#263750',weight=450){
    return add('text',{x,y,fill:color,'font-family':'Arial, sans-serif','font-size':size,'font-weight':weight},parent,value);
  }
  function action(g,title,fn){
    if(!fn)return;
    g.setAttribute('role','button');g.setAttribute('tabindex','0');g.setAttribute('aria-label',title);
    g.onclick=fn;g.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();fn()}};
  }
  const ch=147,height=52+Math.ceil(cards.length/cols)*ch;
  svg.setAttribute('viewBox','0 0 '+(cols*312+6)+' '+height);
  label(svg,8,30,'各分支如何计算',23,'#233252',700);
  cards.forEach(([name,lines,fn,steps],i)=>{
    const x=8+(i%cols)*312, y=43+Math.floor(i/cols)*ch,g=add('g',{});
    action(g,name,fn);
    add('rect',{x,y,width:294,height:ch-6,rx:10,fill:i%2?'#f5f8fc':'#f4f8f2',stroke:'#b7c6c4'},g);
    label(g,x+14,y+27,name,17,'#23463c',700);
    if(steps){
      steps.forEach((step,j)=>{
        const sx=x+12+j*93;
        add('rect',{x:sx,y:y+41,width:80,height:27,rx:5,fill:'#fff',stroke:'#94b5bc'},g);
        label(g,sx+6,y+60,step,13);
        if(j<steps.length-1)label(g,sx+80,y+60,'→',13);
      });
    }
    lines.forEach((v,j)=>label(g,x+14,y+(steps?91:55)+j*23,v,14));
  });
  return height;
}
function attentionCounts(kinds) {
  const counts=new Map();
  for(const kind of kinds)counts.set(kind,(counts.get(kind)||0)+1);
  return counts;
}

function attentionMap(host, kinds, firstLayer, initial, onSelect, engramLayers=[]) {
  const counts=attentionCounts(kinds);
  if(!kinds.length)return;
  const root=document.createElement('section');
  root.className='attention-map';
  const header=document.createElement('div'),title=document.createElement('strong'),status=document.createElement('span');
  title.textContent=counts.size>1?'混合注意力 · 逐层分布':'解码层 · 逐层分布';status.setAttribute('aria-live','polite');header.append(title,status);
  const legend=document.createElement('div'),strip=document.createElement('div');
  legend.className='attention-legend';strip.className='attention-strip';
  const palette=['#216c71','#cf8529','#5d568d','#a3525c','#59713b'];
  const colors=new Map();
  for(const [kind,count] of counts){
    const color=palette[colors.size%palette.length];colors.set(kind,color);
    const item=document.createElement('span'),swatch=document.createElement('i');
    swatch.style.background=color;item.append(swatch,kind+' · '+count+' 层');legend.append(item)
  }
  if(engramLayers.length){
    const item=document.createElement('span');
    item.textContent='★ Engram · 层号 '+engramLayers.map(i=>i+firstLayer).join('、')+'（共 '+engramLayers.length+' 层）';
    legend.append(item)
  }
  const buttons=kinds.map((kind,i)=>{
    const button=document.createElement('button');
    button.type='button';button.textContent=i+firstLayer;
    button.title='层 '+(i+firstLayer)+(kind?' · '+kind:'');
    if(engramLayers.includes(i)){button.textContent+='★';button.title+=' · Engram'}
    button.setAttribute('aria-label',button.title);button.style.borderBottomColor=colors.get(kind);
    button.onclick=()=>{select(i);onSelect?.(i)};
    strip.append(button);return button
  });
  function select(i){
    buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i)));
    status.textContent=buttons[i].title
  }
  root.append(header);if(counts.size>1||engramLayers.length)root.append(legend);
  if(counts.size>1){
    const cycles=document.createElement('p');cycles.className='cycle-pattern';
    cycles.textContent=attentionCycles(kinds).map(p=>{
      const unit=cycleSteps(kinds,p).map(r=>r.kind+(r.count>1?' × '+r.count:'')).join(' → ');
      return p.repeat>1?'〔'+unit+'〕× '+p.repeat:unit;
    }).join(' → ');
    root.append(cycles);
  }
  root.append(strip);host.replaceChildren(root);select(initial);return select
}

function reportAttention(model) {
  const c=model.config,t=c.text_config||c,n=t.num_hidden_layers;
  if(!Number.isInteger(n)||n<=0)return [];
  if(model.overview?.traceLayers&&c.model_type==='glm_moe_dsa')
    return t.indexer_types.map(v=>v==='full'?'DSA · 计算索引':'DSA · 复用索引');
  if(model.overview&&c.model_type==='deepseek_v4'&&t.compress_ratios?.length>=n)
    return t.compress_ratios.slice(0,n).map(r=>r===0?'仅滑窗':r===4?'滑窗 + CSA（4:1）':r===128?'滑窗 + HCA（128:1）':'窗口 + 压缩 '+r+':1');
  if(model.overview&&c.model_type==='deepseek_v41'&&t.compress_ratios?.length>=n)
    return t.compress_ratios.slice(0,n).map(r=>r?'窗口 + 压缩 KV（'+r+'×）':'仅窗口 KV');
  if(model.overview&&c.model_type==='minimax_m2')return Array(n).fill('分组查询注意力');
  if(c.model_type==='step3p5'&&Array.isArray(t.layer_types)&&
      [n,n+(t.num_nextn_predict_layers||0)].includes(t.layer_types.length)){
    const decoder=t.layer_types.slice(0,n),other=t.attention_other_setting||{};
    if(decoder.every(v=>v==='sliding_attention'||v==='full_attention'))
      return decoder.map(kind=>{
        const heads=kind===other.attention_type?other.num_attention_heads:t.num_attention_heads;
        return (kind==='sliding_attention'?'滑窗注意力':'全注意力')+(Number.isInteger(heads)?' · '+heads+' 头':'')
      })
  }
  if(c.model_type==='minimax_m3_vl'){
    const sparse=t.sparse_attention_config?.sparse_attention_freq;
    if(!t.layer_types&&Array.isArray(sparse)&&sparse.length===n&&sparse.every(v=>v===0||v===1))
      return sparse.map(v=>v?'MSA 块稀疏注意力':'全注意力');
    if(Array.isArray(t.layer_types)&&t.layer_types.length===n&&t.layer_types.every(v=>['full_attention','minimax_m3_sparse'].includes(v)))
      return t.layer_types.map(v=>v==='minimax_m3_sparse'?'MSA 块稀疏注意力':'全注意力')
  }
  if(c.model_type==='kimi_linear'){
    const linear=new Set(t.linear_attn_config?.kda_layers),full=new Set(t.linear_attn_config?.full_attn_layers);
    const kinds=Array.from({length:n},(_,i)=>linear.has(i+1)!==full.has(i+1)?(linear.has(i+1)?'KDA 线性注意力':'全注意力'):'');
    if(kinds.every(Boolean))return kinds
  }
  if(!model.overview){
    // Inspect each instantiated decoder layer. Parameter-only checkpoints lack these class names.
    const paths=decoderPaths(model,n);
    const kinds=paths.map((p,i)=>{
      const cls=model.modules[p+'.self_attn'], linear=model.modules[p+'.linear_attn'];
      if(cls==='DeepseekV32Attention'&&model.modules[p+'.self_attn.indexer']==='DeepseekV32Indexer')return 'MLA + DSA 稀疏索引';
      if(cls==='GlmMoeDsaAttention')return 'MLA + DSA 稀疏索引';
      if(cls==='DeepseekV3Attention')return 'MLA 全注意力';
      if(['Qwen3_5GatedDeltaNet','Qwen3_5MoeGatedDeltaNet'].includes(linear))return 'Gated DeltaNet';
      if(['Qwen3_5Attention','Qwen3_5MoeAttention'].includes(cls)&&t.layer_types?.[i]==='full_attention')return '门控全注意力';
      if(['Qwen3VLTextAttention','Qwen3VLMoeTextAttention'].includes(cls)&&t.num_key_value_heads<t.num_attention_heads&&
          (!t.layer_types||t.layer_types[i]==='full_attention'))return '全注意力 · GQA';
      return ''
    });
    if(kinds.length&&kinds.every(Boolean))return kinds
  }
  if(!Array.isArray(t.layer_types)||t.layer_types.length!==n||
      !t.layer_types.every(v=>typeof v==='string'&&/att(ention|n)/i.test(v)))return [];
  if(model.overview&&c.model_type==='glm5_next'){
    return model.overview.layers.map(({graph})=>{
      const g=model.graphs[graph];
      const [label]=g.nodes.find(([,child])=>model.graphs[child]?.path===g.path+'.attention');
      return label.replace(/^self_attn · /,'')
    });
  }
  const names={full_attention:'全注意力',sliding_attention:'滑动窗口注意力',linear_attention:'线性注意力',deepseek_sparse_attention:'DSA 稀疏注意力'};
  return t.layer_types.map(v=>names[v]||v)
}

function decoderPaths(model, n){
  if(!Number.isInteger(n)||n<1)return [];
  const candidates=Object.keys(model.modules).filter(path=>/(^|\.)(layers|h|blocks)\.0$/.test(path)&&!/(vision|visual|encoder|audio)/i.test(path));
  const matches=candidates.map(path=>Array.from({length:n},(_,i)=>path.slice(0,-1)+i))
    .filter(paths=>paths.every(path=>Object.hasOwn(model.modules,path)));
  return matches.length===1?matches[0]:[]
}
