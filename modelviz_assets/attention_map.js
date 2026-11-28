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
  root.append(strip);host.replaceChildren(root);select(initial);return select
}

function reportAttention(model) {
  const c=model.config,t=c.text_config||c,n=t.num_hidden_layers;
  if(!Number.isInteger(n)||n<=0)return [];
  if(model.overview&&['deepseek_v4','deepseek_v41'].includes(c.model_type)&&t.compress_ratios?.length>=n)
    return t.compress_ratios.slice(0,n).map(r=>r?'窗口 + 压缩 KV（'+r+'×）':'仅窗口 KV');
  if(model.overview&&c.model_type==='minimax_m2')return Array(n).fill('分组查询注意力');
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
