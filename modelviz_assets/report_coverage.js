function reportCoverage(){
  const rows=[],layers=new Set(),source='源码推导',sample='meta 样例已追踪';
  const evidence=i=>model.graphs[i].source_derived||model.mode==='源码推导图'?source:sample;
  const add=(group,label,evidence,target)=>rows.push({group,label,evidence,target});
  const depth=config.num_hidden_layers||config.n_layer||config.num_layers;
  // A hybrid report contains synthetic "layers.N" graphs as well as actual module paths.
  const traceModules=Object.fromEntries(entries.filter(([path])=>!model.graphs[byPath.get(path)]?.source_derived));
  const paths=decoderPaths({modules:traceModules},depth);
  const listedPaths=new Set();
  const tower=model.overview?.layers;
  const count=tower?.length||paths.length||(isDecoder&&Number.isInteger(depth)?depth:0);
  for(let i=0;i<count;i++){
    const idx=tower?.[i].graph??byPath.get(paths[i]);
    const path=paths[i], label='层 '+i+(kinds[i]?' · '+kinds[i]:'');
    if(path)listedPaths.add(path);
    if(idx!==undefined){
      layers.add(idx);
      const trace=byPath.get(path);
      const both=trace!==undefined&&evidence(trace)===sample&&evidence(idx)===source;
      add('逐层记录',label,both?'源码推导 · 有样例记录':evidence(idx),idx)
    }else add('逐层记录',label,path?'仅注册模块':'仅配置层号',path??null)
  }
  for(const [path,title] of entries){
    if(listedPaths.has(path)||!/(?:^|\.)(?:layers?|blocks?|h|resblocks)\.\d+$/.test(path))continue;
    const i=byPath.get(path);
    if(layers.has(i))continue;
    add('逐层记录',path+' · '+title,i!==undefined?evidence(i):'无本层前向记录',i??path);
    if(i!==undefined)layers.add(i)
  }
  model.graphs.forEach((g,i)=>{
    const label=(g.path||'整模')+' · '+g.title;
    if(!layers.has(i))add('分支与模块图',label,evidence(i),i);
    g.nodes.forEach(([name,child],id)=>{
      if(child==null&&!/^(输入|输出|input|output)( \d+)?$/i.test(name))
        add('图内未细分节点',label+' / '+name,'仅显示本级连线',{owner:i,id})
    })
  });
  for(const [path,title] of entries){
    if(byPath.has(path))continue;
    const detail=model.semantics?.notes?.[path]?.detail;
    if(detail&&byPath.has(detail))continue;
    const container=['ModuleList','ModuleDict','ParameterList','ParameterDict'].includes(title);
    add(container?'模块容器':'未展开模块',(path||'整模')+' · '+title,
        container?'查看成员':model.mode==='权重索引结构'?'仅权重路径':'无内部计算图',path)
  }
  if(!rows.length)add('解析范围','模型配置','无模块记录',null);
  return rows
}
mountCoverage(reportCoverage,target=>{
  if(target===view){el('heading').scrollIntoView({block:'start'});return}
  if(target!==null){go(target);return}
  const info=document.querySelector('details.info');info.open=true;info.scrollIntoView()
},(model.mode==='示例数据流'?'本次 meta 样例使用 B='+model.batch+'、S='+model.seq+'，记录实际经过的模块。':
    model.mode==='源码推导图'?'本报告依据已匹配的配置与实现推导，尚无样例前向记录。':
    '当前依据为'+model.mode+'，尚无完整的样例前向记录。')+' 清单统计当前报告识别到的层、模块与图内节点。');
