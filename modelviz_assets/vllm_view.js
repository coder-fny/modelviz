const id=s=>document.getElementById(s);
const root=id('runtime-view'), tabs=id('runtime-tabs'), original=document.querySelector('body > main');
if (!original) return;
original.before(tabs,root);
function showRuntime(on){
  document.body.classList.toggle('runtime-open',on);
  root.hidden=!on;
  id('rv-tab').setAttribute('aria-pressed',String(on));
  id('rv-reference').setAttribute('aria-pressed',String(!on));
}
id('rv-tab').onclick=()=>showRuntime(true);
id('rv-reference').onclick=()=>{
  showRuntime(false);
  original.querySelector('.attention-strip button[aria-pressed="true"]')?.click();
};
function tag(name,txt='',parent){
  const node=document.createElement(name);node.textContent=txt;
  if(parent)parent.append(node);
  return node;
}
const base='https://github.com/vllm-project/vllm/blob/'+data.pin+'/';
function link(parent,text,url){
  const a=tag('a',text,parent);a.href=url;a.target='_blank';a.rel='noopener';return a;
}
const cfg=data.config, h=cfg.hidden_size, shape='[T, '+h+']', vocab=cfg.vocab_size;
const kimi=data.arch.startsWith('Kimi'), glm=data.arch.startsWith('Glm5Next');
const v41=data.arch.startsWith('DeepseekV41'), v4=data.arch.startsWith('DeepseekV4')&&!v41;
const m3=data.arch.startsWith('MiniMaxM3'), oldglm=data.arch==='GlmMoeDsaForCausalLM';
const names={model:'整模 forward',input:'Embedding',head:'词表投影',layer:'解码层与残差',attn:'注意力',kda:'KDA',sparse:'块稀疏注意力',moe:'路由专家',dense:'稠密 FFN',expert:'专家 MLP',latent:'潜空间专家',vision:'视觉编码',kernel:'FlashMLA 分支',index:'索引器',pool:'池化 Top-k',cache:'缓存规格',tail:'尾部缓存',compress:'压缩缓存',engram:'Engram',share:'KV 生产层',moe41:'延迟汇合'};
let layer=0, role='', method='';
function attention(i){return data.kinds[i]==='KDA'?'kda':data.kinds[i]==='块稀疏'?'sparse':'attn'}
function isEngram(i){return (cfg.engram_layer_ids||[]).includes(i)}
function rolesFor(i){
  const a=attention(i), f=data.ffn[i], ratio=cfg.compress_ratios?.[i];
  const keys=['layer',a,f];
  if(f==='moe')keys.push('expert','latent','moe41');
  if(isEngram(i))keys.push('engram');
  if(a!=='kda' && (!m3 || a==='sparse')){
    if(!v4&&!v41 || ratio>0)keys.push('cache');
    if(!v4&&!v41 || v4&&ratio===4 || v41&&ratio>0)keys.push('index');
    keys.push('dispatch','pool','tail','kernel');
    if(ratio>0)keys.push('compress');
    if(cfg.kv_source_layer_ids?.includes(i))keys.push('share');
  }
  keys.push('input','model','head','vision');
  return [...new Set(keys.filter(k=>data.roles[k]))];
}
function story(i){
  if(glm)return i===0?'首层把嵌入扩为多路残差。注意力之后，hc_post 与 FFN 的 hc_pre 和归一化合并。':
    i===data.kinds.length-1?'末层显式执行 hc_post，再用 hc_contract 收回多路残差。':'这一层接收上层暂存的 post / comb。上层 FFN 的 hc_post 与本层注意力的 hc_pre 可以在同一次调用中完成。';
  if(v41)return (isEngram(i)?'此层先通过 Engram 查询并更新残差。':'')+
    '注意力接收上一子层留下的 pre_mix。'+(cfg.kv_source_layer_ids.includes(i)?'当前是 KV 来源层。':'')+
    (cfg.index_source_layer_ids.includes(i)?'当前是索引来源层。':'');
  if(v4)return '注意力和 FFN 之间用 fused_post_pre 汇合、混合并归一化。FFN 连同残差和混合权重传给后续主干。';
  if(kimi)return '层间同时传递 hidden_states、prefix_sum 和 residual。注意力前后的归一化函数负责读取和更新对应的状态。';
  if(oldglm)return 'DSA 使用压缩 KV。'+(cfg.indexer_types[i]==='shared'?'本层复用索引结果。':'本层产生新的索引结果。')+' 注意力输出的规约可与下一次 RMSNorm 合并。';
  if(m3)return '注意力返回后进入 post_attention_layernorm。FFN 按层选择稠密投影或路由专家，部分后端可把专家结果的最终合并延迟到下一层。';
  return 'Q、K、V 通过一次投影生成。Q/K 归一化并施加旋转位置编码后进入 Attention，输出投影回到残差宽度。';
}
id('rv-title').textContent=data.name.split('/').pop();
const meta=id('rv-meta');meta.append('NVIDIA 路径 · 源码推导 · ');
link(meta,'vLLM '+data.pin.slice(0,8),base+'vllm/model_executor/models/registry.py#L'+data.registry);
meta.append(' · ');link(meta,'模型配置 '+data.revision.slice(0,8),'https://huggingface.co/'+data.name+'/blob/'+data.revision+'/config.json');
const sp=cfg.sparse_attention_config||{};
names.dispatch='DSA 包装层';
for(const [title,value] of [['解码层',data.kinds.length],['隐藏宽度',h],['注意力头',cfg.num_attention_heads],['路由专家',cfg.n_routed_experts??cfg.num_local_experts??cfg.num_experts],['每 token 选专家',cfg.num_experts_per_tok??cfg.num_experts_per_token],['索引 Top-k',cfg.index_topk??sp.sparse_topk_blocks],['上下文',cfg.max_position_embeddings]]){
  if(value!=null){const cell=tag('span','',id('rv-params'));tag('b',Number(value).toLocaleString(),cell);cell.append(title+(title==='索引 Top-k'&&sp.sparse_topk_blocks?'（块）':''))}
}
if(glm){const cell=tag('span','',id('rv-params'));tag('b','512 × 4',cell);cell.append('索引池数 × 每池位置')}
function select(i,key){
  layer=i;selectStrip(i);const keys=rolesFor(i);
  role=keys.includes(key)?key:attention(i);method=data.roles[role].entry;
  id('rv-selected').textContent='层 '+i+' · '+data.kinds[i]+' · '+(data.ffn[i]==='dense'?'Dense FFN':'MoE');
  id('rv-story').textContent=story(i);
  const menu=id('runtime-roles');menu.replaceChildren();
  for(const k of keys){
    const b=tag('button',names[k],menu);b.dataset.role=k;b.setAttribute('aria-pressed',String(k===role));
    b.onclick=()=>select(i,k);
  }
  tower();detail();
  branchPanels(id('rv-panels'),i,k=>{
    select(i,k);id('rv-trace').scrollIntoView({block:'start'});
  });
}
const selectStrip=attentionMap(id('rv-layers'),data.kinds,0,0,i=>select(i),cfg.engram_layer_ids||[]);
function tower(){
  const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg');
  const add=(tag,attrs,parent=svg,text='')=>{
    const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));n.textContent=text;parent.append(n);return n;
  };
  const defs=add('defs',{}),marker=add('marker',{id:'rv-arrow',viewBox:'0 0 8 8',markerWidth:6,markerHeight:6,refX:7,refY:4,orient:'auto'},defs);
  add('path',{d:'M0 0 L8 4 L0 8Z',fill:'#355b53'},marker);
  const bands=decoderBands(data.kinds,layer),rows=[];
  function node(key,title,i,band,out=shape){rows.push({key,title,i,band,out})}
  node('input','Token IDs',layer,null,'[T]');node('input','Embedding',layer);
  for(const b of bands){
    const i=b.index,k=attention(i);
    if(b.compact){node('layer','层 '+i+' · '+data.kinds[i],i,b,'');continue}
    if(isEngram(i))node('engram','Engram · N-gram 查表',i,b,'');
    node('layer',glm||v4||v41?'多路残差 → 注意力输入':kimi?'残差汇聚与归一化':'输入归一化',i,b);
    node(k,data.kinds[i],i,b);
    node('layer',glm||v4||v41?'残差混合 → FFN 输入':'残差与归一化',i,b);
    node(data.ffn[i],data.ffn[i]==='moe'?'MoE · 路由专家':'Dense FFN',i,b,'');
  }
  node('model','末层汇合与归一化',layer);
  node('head','选取输出位置 → 词表投影',layer,null,'[P, '+vocab+']');
  node('head','Logits',layer);
  layoutDecoderRows(rows,35,66);
  svg.setAttribute('viewBox','0 0 525 '+(rows[0].y+45));
  svg.setAttribute('aria-label','自下而上的语言主干');svg.setAttribute('role','group');
  drawDecoderBands(svg,bands,0,513,i=>select(i),i=>select(i,'layer'));
  const x=279,w=250;
  rows.forEach((r,j)=>{
    if(j+1>=rows.length)return;const end=rows[j+1].y+17;
    add('line',{x1:x,y1:r.y-17,x2:x,y2:end,stroke:'#355b53','stroke-width':1.5,'marker-end':'url(#rv-arrow)'});
    if(r.out) add('text',{x:x+6,y:(r.y+rows[j+1].y)/2+4,fill:'#855217','font-size':12,'font-family':'Consolas,monospace'},svg,r.out);
  });
  rows.forEach(r=>{
    const current=r.key===role&&r.i===layer,g=add('g',{role:'button',tabindex:'0','aria-label':r.title});
    const fn=()=>{select(r.i,r.key);if(matchMedia('(max-width:850px)').matches)id('rv-detail').scrollIntoView()};
    g.onclick=fn;g.onkeydown=e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();fn()}};
    add('rect',{x:x-w/2,y:r.y-16,width:w,height:32,rx:5,fill:current?'#176b60':r.band?'#e9f3ef':'#f1f3f9',stroke:'#52766c'},g);
    if(r.key==='head'&&r.title!=='Logits')projectionPolygon(g,{x:x-w/2,y:r.y-16,width:w,height:32},[h,vocab]);
    add('text',{x,y:r.y+5,'text-anchor':'middle','font-size':15,fill:current?'#fff':'#203e37'},g,r.title);
  });
  id('rv-tower').replaceChildren(svg);
}
function detail(){
  const host=id('rv-trace'),r=data.roles[role],m=r.methods[method];host.replaceChildren();
  tag('h2',names[role],host);
  const src=base+r.file;
  link(host,r.cls+'.'+method,src+'#L'+m.lines[0]+'-L'+m.lines[1]);
  if(Object.keys(r.methods).length>1){
    const line=tag('p','',host),choice=tag('select','',line);choice.setAttribute('aria-label','实现函数');
    for(const n of Object.keys(r.methods)){const o=tag('option',n,choice);o.value=n}
    choice.value=method;choice.onchange=()=>{method=choice.value;detail()};
  }
  if(data.images[role]){
    const fig=tag('details','',host),caps={moe:'例示两个已选专家的加权和，实际激活数见页首。',kda:'连续两个 token 依次更新同一个固定尺寸的递归状态。',engram:'示例只画一个 N-gram 和一个哈希头的查表过程。',pool:'池索引如何展开为历史位置',tail:'未成池位置的环形缓冲区'};
    tag('summary','查看原理图',fig);const im=tag('img','',fig);im.src=data.images[role];im.alt=caps[role];tag('p',caps[role],fig);
  }
  if(['pool','head'].includes(role)&&method===r.entry)drawBranch(host,layer,role);
  if(role==='pool'){
    const p=tag('p','每 4 个位置共享一个索引键。最多选 512 个完整池，展开为 2,048 个历史位置，再追加 0–3 个尾部位置。展开缓冲区宽度为 2,051，有效位置数随可见历史变化。 ',host);
    link(p,'CUDA 展开实现',base+'vllm/models/glm5next/nvidia/ops/kpool_compress.py#L907');
  }
  const calls=m.calls,priority=calls.filter(c=>/^(self\.|torch\.ops\.)|attn|norm|gather|scatter|kpool|mhc|cache|quant|moe|gemm|rope/i.test(c[1]));
  const visible=priority.length?priority:calls;
  const list=(parent,items)=>{
    const ol=tag('ol','',parent);
    for(const [line,callee,args,out,guards] of items){
      const li=tag('li','',ol);link(li,callee,src+'#L'+line);
      if(args.length||out)tag('code',(args.length?'传入 '+args.join(', '):'')+(out?' → '+out:''),li);
      if(guards.length)tag('small','条件 · '+guards.join(' / '),li);
      const child=callee.replace(/^self\./,'');
      if(child!==method && r.methods[child]){
        const b=tag('button','展开 '+child,li);b.onclick=()=>{method=child;detail()};
      }
    }
  };
  tag('p','T 为本轮打包 token 数，P 为送入输出头的位置数。以下按源码列出调用点，条件由设备、并行设置或推理阶段决定。',host);
  list(host,visible);
  if(visible.length<calls.length){
    const rest=tag('details','',host);tag('summary','查看其余张量与辅助调用',rest);list(rest,calls.filter(c=>!visible.includes(c)));
  }
}
const layouts=new Map();
const diagramEngine=Viz.instance();
function drawBranch(host,index,key){
  const {nodes,edges,widths}=operatorSpec(index,key);
  const box=tag('div','',host);box.className='branch-diagram';
  const dot=flowDot(nodes,edges),signature=dot;
  if(!layouts.has(signature))layouts.set(signature,diagramEngine.then(v=>v.renderSVGElement(dot)).catch(()=>railFlowSvg(nodes,edges)));
  layouts.get(signature).then(template=>{
    if(!box.isConnected)return;
    const svg=template.cloneNode(true);box.append(svg);
    positionFlowLabels(svg);
    for(const g of svg.querySelectorAll('g.node')){
      const n=Number(g.querySelector('title').textContent.slice(1));
      const s=g.querySelector('path,polygon,rect');s.setAttribute('fill',key==='dense'?'#d1ecae':key==='moe'?'#cee3ff':'#ffda9e');
      if(widths.has(n))projectionPolygon(g,s.getBBox(),widths.get(n));
    }
    const vb=svg.viewBox.baseVal;
    svg.style.width=vb.width+'px';svg.style.minWidth=(vb.width*.9)+'px';svg.style.height='auto';
  });
}
function branchPanels(host,index,open){
  host.replaceChildren();host.classList.add('branch-panels');
  for(const key of [data.ffn[index],attention(index)]){
    const card=tag('section','',host);card.className='branch-panel '+(key==='moe'?'experts':key==='dense'?'dense':'attention');
    const title=key==='dense'?'Dense FFN':key==='moe'?'MoE · 路由专家':data.kinds[index];
    const btn=tag('button',title+' ↗',card);btn.onclick=()=>open(key);
    tag('small','vLLM · 层 '+index+' · TP = 1',card);drawBranch(card,index,key);
    card.addEventListener('click',e=>{if(e.target.closest('g.node'))open(key)});
  }
}
window.modelvizBranchPanels=branchPanels;
select(0);showRuntime(true);
