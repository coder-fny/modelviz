"""DeepSeek V4 and V4.1 logical tensor flows, from the official inference implementations.

Reference revisions and file hashes are recorded in references.py.
Dimensions describe unsharded inference. P/M are per-image patch/merged counts,
N is a routed expert's token count. Cache and selection lengths remain symbolic.
"""
from .semantics import gated_mlp_note


def build(config):
    v4 = config["model_type"] == "deepseek_v4"
    t = config if v4 else config["text_config"]
    h, streams = t["hidden_size"], t["hc_mult"]
    shape = lambda *dims: "[" + ", ".join(map(str, dims)) + "]"
    def bs(*tail):
        return shape("B", "S", *tail)
    hidden, residual = bs(h), bs(streams, h)
    graphs = {}
    def graph(path, title, nodes, edges):
        # A pair (label, path) links a node to a more detailed graph.
        graphs[path] = dict(path=path, title=title, nodes=nodes, edges=edges)
    gate, matrix = bs(streams), bs(streams, streams)
    post_edge, comb_edge = "post " + gate, "comb " + matrix
    layers = t["num_hidden_layers"]
    if v4:
        graph("", "整模", ["Token IDs", ("Embedding 与 HC 扩展","embedding"),
              (f"解码器 × {layers}","layers"), ("输出头","output"), "Logits"],
              [(0,1,bs()),(1,2,residual),(2,3,residual),(3,4,shape("B",t["vocab_size"]))])
    else:
        targets = t["dspark_target_layer_ids"]
        draft_hidden = bs(h * len(targets))
        graph("", "整模", ["Token IDs", "Embedding", ("视觉分支（有图像时）","vision"),
              "合并图像位置并扩展至 4 路", ("解码器 × 40","layers"), ("hc_pre → RMSNorm","hc.pre_norm"),
              "取最后位置 → 词表投影", "Logits", ("DSpark（可选推测解码）","draft")],
              [(0,1,bs()),(1,3,hidden),(2,3,shape("M",h)),(3,4,residual),(4,5,residual),
               (4,5,"pre_mix "+gate),(5,6,hidden),(6,7,shape("B",t["vocab_size"])),(4,8,draft_hidden)])
    graph("layers",f"{layers} 层语言主干",[(f"层 {i}"+(" · Engram" if i in t.get("engram_layer_ids", []) else ""),f"layers.{i}") for i in range(layers)],
          [(i,i+1,residual) for i in range(layers-1)])
    for i in range(layers):
        path = f"layers.{i}"
        ratio = t["compress_ratios"][i]
        attention = path+".attention"
        nodes = ["输入", ("hc_pre + RMSNorm","hc.pre_norm"), ("稀疏注意力",attention), ("hc_post","hc.post"),
                 ("hc_pre + RMSNorm","hc.pre_norm"), ("MoE","moe"), ("hc_post","hc.post"), "输出"]
        if v4 and i < t["num_hash_layers"]:
            nodes[5] = ("MoE · 哈希路由","hash_moe")
        source = 0
        edges = []
        if i in t.get("engram_layer_ids", []):
            source = len(nodes)
            nodes.append(("Engram","engram"))
            edges.append((0,source,residual))
        edges += [(source,1,residual),(1,2,hidden),(2,3,hidden),(source,3,residual),
                  (3,4,residual),(4,5,hidden),(5,6,hidden),(3,6,residual),(6,7,residual)]
        if v4:
            edges += [(1,3,post_edge),(1,3,comb_edge),(4,6,post_edge),(4,6,comb_edge)]
        else:
            am, fm = len(nodes), len(nodes)+1
            nodes.extend([("注意力 hc_mixes","hc.mixes"),("前馈 hc_mixes","hc.mixes")])
            edges += [(0,1,("初始 one-hot" if i==0 else "上层 ffn_pre")+" "+gate),
                      (source,am,residual),(am,3,post_edge),(am,3,comb_edge),(am,4,"attn_pre "+gate),
                      (3,fm,residual),(fm,6,post_edge),(fm,6,comb_edge),(fm,7,"pre_mix "+gate)]
        graph(path,f"解码层 {i}",nodes,edges)
        nodes = ["输入","wq_a → RMSNorm","wq_b → 分头 + RoPE","窗口 KV + 索引",
                 "Sparse attention","逆旋转 → 分组输出投影","wo_b","输出"]
        if v4:
            nodes[2] = "wq_b → 逐头 RMS 归一化 → 部分 RoPE"
            nodes[3] = "共享 KV 投影 → RMSNorm → 部分 RoPE → 非旋转维 FP8"
            nodes[4] = "按索引取 KV · 含注意力 sink"
        heads, dim = t["num_attention_heads"], t["head_dim"]
        edges = [(0,1,hidden),(1,2,bs(t["q_lora_rank"])),(2,4,bs(heads,dim)),(0,3,hidden),
                 (3,4,shape("B","W",dim)+" + "+bs("Kwin")),(4,5,bs(heads,dim)),
                 (5,6,bs(t["o_groups"]*t["o_lora_rank"])),(6,7,hidden)]
        if ratio:
            if v4:
                nodes += [(f"压缩 KV · {ratio}:1", f"compressor.{ratio}"),
                          ("CSA · 学习式 Indexer","csa.indexer") if ratio == 4 else "HCA · 枚举因果可见压缩位置"]
                edges.append((0,8,hidden))
                if ratio == 4:
                    edges.extend([(0,9,hidden),(1,9,bs(t["q_lora_rank"]))])
            else:
                make_kv = i in t["kv_source_layer_ids"]
                make_idx = i in t["index_source_layer_ids"]
                nodes += [f"本层压缩 KV · 比率 {ratio}" if make_kv else "复用跨层压缩 KV",
                          "本层计算压缩位置索引" if make_idx else "复用跨层位置索引"]
                if make_kv:
                    edges.append((0,8,hidden))
                if make_idx:
                    edges.extend([(0,9,hidden),(1,9,bs(t["q_lora_rank"]))])
            edges.extend([(8,4,shape("B","C",dim)),(9,4,bs("Kcmp"))])
        if v4:
            # Show the prefill path. Each query can see at most a window of the S keys.
            edges[4] = (3,4,bs(dim))
            nodes.append("按查询位置生成因果滑窗索引")
            edges.append((len(nodes)-1,4,bs("Kwin")))
        graph(attention,f"层 {i} · 稀疏注意力",nodes,edges)
        if v4:
            graphs[attention]["note"] = "展示 prefill。S 为当前序列长度，Kwin 为窗口索引数，C 为完整压缩组数。"
    if v4:
        def compressor(path, ratio, width, index_keys=False):
            overlap = ratio == 4
            projected = (2 if overlap else 1) * width
            grouped = shape("B","C",(2 if overlap else 1)*ratio,width)
            graph(path,f"{ratio}:1 压缩器"+(" · 索引键" if index_keys else " · 注意力 KV"),
                  ["隐藏状态","wkv 投影","wgate 投影 + 学习的位置偏置",
                   "组合相邻两组 KV" if overlap else "按组排列 KV",
                   "组内沿位置轴 softmax","按权重求和 → RMSNorm","部分 RoPE",
                   "旋转与 FP4 模拟量化 → 索引键缓存" if index_keys else "非旋转维 FP8 模拟量化 → 压缩 KV 缓存"],
                  [(0,1,hidden),(0,2,hidden),(1,3,bs(projected)),(2,4,bs(projected)),
                   (3,5,grouped),(4,5,grouped),(5,6,shape("B","C",width)),(6,7,shape("B","C",width))])
            graphs[path]["note"] = f"展示 prefill 的逻辑维度，C 为完整的 {ratio} token 组数。" + (
                "两组各取一半通道，形成重叠窗口；首组的缺失部分被屏蔽。" if overlap else "")
        decoder_ratios = set(t["compress_ratios"][:layers])
        for ratio in sorted(decoder_ratios - {0}):
            compressor(f"compressor.{ratio}", ratio, t["head_dim"])
        if 4 in decoder_ratios:
            ih, dim = t["index_n_heads"], t["index_head_dim"]
            compressor("csa.index_keys",4,dim,True)
            graph("csa.indexer","CSA · 压缩位置索引器",
                  ["隐藏状态","已归一化的低秩 Query","wq_b → 部分 RoPE → 旋转与 FP4 模拟量化",
                   ("独立的索引键压缩器","csa.index_keys"),"Query 与索引键点积","weights_proj → 缩放",
                   "ReLU → 乘头权重 → 跨头求和","按因果可见性选 Top-k","压缩位置索引"],
                  [(1,2,bs(t["q_lora_rank"])),(0,3,hidden),(2,4,bs(ih,dim)),(3,4,shape("B","C",dim)),
                   (0,5,hidden),(4,6,bs(ih,"C")),(5,6,bs(ih)),(6,7,bs("C")),(7,8,bs("Kcmp"))])
            graphs["csa.indexer"]["note"] = f"C 为已压缩的位置数；Kcmp = min(C, {t['index_topk']})。不可见的位置以 -1 标记。"
    n = "B×S"
    top = t["num_experts_per_tok"]
    expert = shape("N",h)
    mid = shape("N",t["moe_intermediate_size"])
    graph("moe","路由与共享专家",["输入", "展平 → 路由打分", "偏置选 Top-k / 原分数决定权重",
          "分发 token", (f"路由专家 × {t['n_routed_experts']}","expert"), "汇总", "共享专家", "相加并恢复序列维"],
          [(0,1,hidden),(1,2,shape(n,t["n_routed_experts"])),(2,3,shape(n,top)+" indices"),
           (0,3,hidden),(3,4,expert),(2,4,shape("N",1)+" weights after dispatch"),
           (4,5,expert),(5,7,shape(n,h)),(0,6,hidden),(6,7,shape(n,h))])
    graph("expert","单个路由专家",["输入","w1 → clamp → SiLU","w3 → clamp","相乘并乘路由权重","w2","输出"],
          [(0,1,expert),(0,2,expert),(1,3,mid),(2,3,mid),(3,4,mid),(4,5,expert)])
    if v4:
        graph("embedding","嵌入与 HC 扩展",["Token IDs","Embedding","复制至 HC 轴","主干输入"],
              [(0,1,bs()),(1,2,hidden),(2,3,residual)])
        if t.get("num_nextn_predict_layers", 0):
            graph("draft","MTP · 独立预测模块",["Token IDs","Embedding → RMSNorm → e_proj","主干隐藏状态",
                  "RMSNorm → h_proj","广播相加","MTP Block","HC head → 最后位置 logits"],
                  [(0,1,bs()),(1,4,bs(1,h)),(2,3,residual),(3,4,residual),(4,5,residual),
                   (5,6,residual)])
        graph("hash_router","Token ID 哈希路由",["Token IDs","tid2eid 查表","隐藏状态",
              "线性打分 → sqrt(softplus)","取已选专家分数 → 归一化与缩放","分发"],
              [(0,1,shape(n)),(1,4,shape(n,top)),(2,3,shape(n,h)),(3,4,shape(n,t["n_routed_experts"])),
               (1,5,shape(n,top)+" ids"),(4,5,shape(n,top)+" weights")])
        graph("hash_moe","哈希 MoE",["隐藏状态","Token IDs",("查表选专家并计算权重","hash_router"),
              "按索引分发",("路由专家","expert"),"汇总","共享专家","相加并恢复序列维"],
              [(0,2,hidden),(1,2,bs()),(2,3,shape(n,top)+" indices"),(0,3,hidden),
               (3,4,expert),(2,4,shape("N",1)+" weights after dispatch"),(4,5,expert),
               (5,7,shape(n,h)),(0,6,hidden),(6,7,shape(n,h))])
    else:
        cols=(t["engram_max_ngram_size"]-1)*t["engram_n_heads"]
        graph("engram","Engram",["N-gram 哈希","查表并拼接","wkv → 拆分","输入残差流","归一化点积门","加权写回"],
              [(0,1,bs(cols)),(1,2,bs(cols*t["engram_head_dim"])),(2,4,residual),(3,4,residual),
               (4,5,bs(streams)),(2,5,hidden),(3,5,residual)])
        v = config["vision_config"]
        d = v["hidden_size"]
        graph("vision","视觉编码与对齐",["单图 patches","Patch embedding","ViT × 32 · 双向注意力","RMSNorm → 补边 → 3×3 重排",
              "Linear + GELU → Linear","图像位置嵌入"],
              [(0,1,shape("P",3*v["patch_size"]**2)),(1,2,shape("P",d)),(2,3,shape("P",d)),
               (3,4,shape("M",d*v["downsample_ratio"]**2)),(4,5,shape("M",h))])
        k=t["dspark_block_size"]
        graph("draft","DSpark · 解码阶段",["目标层注意力输入 · 拼接","main_proj + norm","草稿输入：首 token 与噪声",
              "Embedding → 4 路","DSparkBlock × 3",("hc_pre + norm","hc.pre_norm"),"词表投影","Markov 修正与采样"],
              [(0,1,draft_hidden),(1,4,hidden),(2,3,shape("B",k)),(3,4,shape("B",k,streams,h)),
               (4,5,shape("B",k,streams,h)),(4,5,"pre_mix "+shape("B",k,streams)),
               (5,6,shape("B",k,h)),(6,7,shape("B",k,t["vocab_size"]))])
        graph("embedding","词嵌入与 HC 扩展",["Token IDs","Embedding","合并图像位置（可选）","复制至 HC 轴","解码层输入"],
              [(0,1,bs()),(1,2,hidden),(2,3,hidden),(3,4,residual)])
    graph("output","最后位置输出头",[f"{streams} 路残差流","HC head 门控聚合" if v4 else ("按 pre_mix 聚合","hc.read"),"RMSNorm","选最后位置","词表投影","Logits"],
          [(0,1,residual),(1,2,hidden),(2,3,hidden),(3,4,shape("B",h)),(4,5,shape("B",t["vocab_size"]))])
    graph("router","MoE Router",["展平输入","线性打分 + sqrt(softplus)","加选择偏置" if v4 else "按 token 类型加选择偏置",f"选择 Top {top}",
          "从原分数提取权重","归一化与缩放","分发"],
          [(0,1,shape(n,h)),(1,2,shape(n,t["n_routed_experts"])),(2,3,shape(n,t["n_routed_experts"])),(1,4,shape(n,t["n_routed_experts"])),
           (3,4,shape(n,top)),(4,5,shape(n,top)),(5,6,shape(n,top)+" weights"),(3,6,shape(n,top)+" ids")])
    graphs["expert"]["note"] = gated_mlp_note("w1", "w3", "w2", "乘上该 token 的路由权重，")
    mix_width = streams * (2 + streams)
    graph("hc.mixes", "HC 混合系数 · 投影与 Sinkhorn",
          ["多路残差输入", "展平残差路与隐藏维，转 FP32", "逐 token 计算 RMS 倒数",
           "线性投影 hc_fn", "以 RMS 倒数缩放投影", "分三段，各自乘 scale 并加 base",
           "sigmoid + ε", "2 × sigmoid", "重排为方阵，Sinkhorn 行列归一化", "pre", "post", "comb"],
          [(0,1,residual),(1,2,bs(streams*h)),(1,3,bs(streams*h)),(2,4,bs(1)),(3,4,bs(mix_width)),
           (4,5,bs(mix_width)),(5,6,gate),(5,7,gate),(5,8,bs(streams*streams)),
           (6,9,gate),(7,10,gate),(8,11,matrix)])
    graph("hc.post", "hc_post · 写回多路残差",
          ["子层输出", "post 写入权重", "广播相乘，分发到各输出路", "子层前的多路残差",
           "comb 混合矩阵", "按 comb 加权，对输入路求和", "逐路相加，转回子层输出精度", "更新后的多路残差"],
          [(0,2,hidden),(1,2,gate),(3,5,residual),(4,5,matrix),(2,6,residual),(5,6,residual),(6,7,residual)])
    graphs["hc.post"]["note"] = "对每条输出路 j，先用 post[j] 缩放子层输出，再加上所有输入残差路 i 按 comb[i,j] 加权的和。"
    if v4:
        graph("hc.pre_norm", "hc_pre 与子层 RMSNorm",
              ["多路残差输入", ("投影并拆分 pre、post、comb", "hc.mixes"), "pre 广播乘残差，沿残差路求和",
               "转回输入精度", "子层 RMSNorm", "送入注意力或 MoE", "传给 hc_post"],
              [(0,1,residual),(0,2,residual),(1,2,"pre "+gate),(2,3,hidden),(3,4,hidden),(4,5,hidden),
               (1,6,post_edge),(1,6,comb_edge)])
    else:
        def pre_read(path, title, output_norm):
            nodes = ["多路残差输入", "传入的 pre_mix", "残差转 FP32，按 pre_mix 广播相乘",
                     "沿残差路求和，转回输入精度"]
            edges = [(0,2,residual),(1,2,gate),(2,3,residual)]
            if output_norm:
                nodes.append("RMSNorm")
                edges.append((3,4,hidden))
            nodes.append("单路隐藏状态")
            edges.append((len(nodes)-2,len(nodes)-1,hidden))
            graph(path,title,nodes,edges)
        pre_read("hc.read","hc_pre · 按传入权重读取残差",False)
        pre_read("hc.pre_norm","hc_pre 与 RMSNorm",True)
    indices={path:i for i,path in enumerate(graphs)}
    for g in graphs.values():
        g["nodes"]=[[node[0],indices[node[1]]] if isinstance(node,tuple) else [node,None] for node in g["nodes"]]
    return {path:g["title"] for path,g in graphs.items()},list(graphs.values())
