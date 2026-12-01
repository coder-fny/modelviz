// The activation layouts in this view are logical, with tensor parallelism set to one.
function operatorDiagram(host) {
  if(method!==data.roles[role].entry || !['attn','sparse','kda','pool','head','moe','dense'].includes(role))return;
  const nodes=[], edges=[], widths=new Map();
  function op(label,w){const n=nodes.push([label,null])-1;if(w)widths.set(n,w);return n}
  const connect=(a,b,axes)=>edges.push([a,b,axes]);
  const hidden=op('输入隐藏状态'), heads=cfg.num_attention_heads, dim=cfg.head_dim||cfg.v_head_dim;
  const H=(...axes)=>'['+['T',...axes].join(', ')+']';
  const output=()=>op('输出隐藏状态');
  if(role==='head'){
    nodes[0][0]='选取的隐藏状态';
    const proj=op('LM head',[h,vocab]), out=op('Logits');
    connect(hidden,proj,'[P, '+h+']');connect(proj,out,'[P, '+vocab+']');
  }else if(role==='pool'){
    nodes[0][0]='量化查询与索引键';
    const score=op('按完整池评分'),top=op('选择得分最高的池'),tail=op('当前可见尾部'),merge=op('展开池并追加尾部');
    connect(hidden,score,'Q / K');connect(score,top,'池分数');connect(top,merge,'最多 '+Math.floor(cfg.index_topk/4)+' 个池');connect(tail,merge,'0–3 个位置');
  }else if(role==='dense'){
    const size=cfg.intermediate_size,up=op('Gate / Up 投影',[h,2*size]),act=op('门控激活与逐元素乘'),down=op('Down 投影',[size,h]);
    connect(hidden,up,shape);connect(up,act,'2 × '+H(size));connect(act,down,H(size));connect(down,output(),shape);
  }else if(role==='moe'){
    const k=cfg.num_experts_per_tok??cfg.num_experts_per_token,route=op('路由 · 计算专家选择'),experts=op('被选专家计算'),sum=op('路由分支加权汇合');
    connect(hidden,route,shape);connect(hidden,experts,kimi?'经潜空间投影':shape);
    connect(route,experts,'专家 ID / 权重 [T, '+k+']');
    connect(experts,sum,'每 token 的专家贡献');
    if(kimi||cfg.n_shared_experts>0||cfg.num_shared_experts>0){
      const shared=op('共享专家'),join=op('合并两路结果');
      connect(hidden,shared,shape);connect(sum,join,kimi?'归一化与升维':shape);connect(shared,join,shape);connect(join,output(),shape);
    }else connect(sum,output(),shape);
  }else if(role==='kda'){
    const n=cfg.linear_attn_config.num_heads,d=cfg.linear_attn_config.head_dim,proj=op('融合投影与拆分'),core=op('短卷积与 KDA 状态更新'),gate=op('门控归一化'),down=op('输出投影',[n*d,h]);
    connect(hidden,proj,shape);connect(proj,core,'Q/K/V、衰减门、β');connect(proj,gate,'输出门 '+H(n,d));connect(core,gate,H(n,d));
    connect(gate,down,H(n*d));connect(down,output(),shape);
  }else if(v4||v41){
    const project=op('并行输入投影'),split=op('拆分低秩 Q 与 KV 并归一化'),prep=op('展开 Q · RoPE · 写入窗口 KV'),attention=op('窗口与可见历史注意力'),down=op('分组输出投影');
    connect(hidden,project,shape);connect(project,split,'qr_kv');connect(split,prep,'Q rank '+cfg.q_lora_rank+' / KV '+dim);
    connect(prep,attention,'Q '+H(heads,dim));
    if(cfg.compress_ratios[layer]>0){
      const cache=op(v41&&!cfg.kv_source_layer_ids.includes(layer)?'读取历史压缩 KV':'历史压缩 KV');
      connect(cache,attention,'历史 KV · 比例 '+cfg.compress_ratios[layer]);
    }
    connect(attention,down,H(heads,dim));connect(down,output(),shape);
  }else if(kimi||glm||oldglm){
    const qr=cfg.q_lora_rank,kv=cfg.kv_lora_rank,rope=cfg.qk_rope_head_dim;
    const p=op('融合低秩投影与拆分'),q=op('Q 归一化与升维',[qr,heads*(cfg.qk_nope_head_dim+rope)]),cache=op('KV 归一化与缓存'),a=op(kimi?'NoPE MLA':'稀疏 MLA'),down=op('输出投影',[heads*cfg.v_head_dim,h]);
    connect(hidden,p,shape);connect(p,q,H(qr));connect(p,cache,H(kv+rope));
    connect(q,a,'Q '+H(heads,cfg.qk_nope_head_dim+rope));connect(cache,a,'历史 KV');
    if(!kimi){
      const shared=cfg.indexer_types?.[layer]==='shared',idx=op(shared?'复用前层索引':'索引器选择位置');
      if(!shared){connect(hidden,idx,shape);connect(p,idx,'低秩 Q '+H(qr))}
      connect(idx,a,'位置索引');
    }
    if(kimi){const gated=op('Sigmoid 输出门');connect(hidden,gated,'门投影');connect(a,gated,H(heads,cfg.v_head_dim));connect(gated,down,H(heads*cfg.v_head_dim))}
    else connect(a,down,H(heads,cfg.v_head_dim));
    connect(down,output(),shape);
  }else{
    const kv=cfg.num_key_value_heads,size=(heads+2*kv)*dim, sparse=role==='sparse';
    const p=op(sparse?'融合 QKV 与索引投影':'QKV 融合投影',sparse?null:[h,size]),qk=op('Q/K 归一化与局部 RoPE'),a=op(sparse?'按块读取 KV':'分组查询注意力'),down=op('输出投影',[heads*dim,h]);
    connect(hidden,p,shape);connect(p,qk,'Q / K');connect(qk,a,'Q '+H(heads,dim));connect(p,a,'V '+H(kv,dim));
    if(sparse){const idx=op('稀疏块索引器');connect(p,idx,'index Q / K');connect(idx,a,'选中块 ID')}
    connect(a,down,H(heads*dim));connect(down,output(),shape);
  }
  const box=tag('div','',host);box.className='rv-operator-diagram';
  const diagram=railFlowSvg(nodes,edges);box.append(diagram);
  diagram.querySelector('marker').id='rv-operator-arrow';
  for(const e of diagram.querySelectorAll('[marker-end]'))e.setAttribute('marker-end','url(#rv-operator-arrow)');
  for(const [i,pair] of widths){
    const g=diagram.querySelectorAll('g.node')[i],rect=g.querySelector('rect');
    projectionPolygon(g,rect.getBBox(),pair);
  }
}
