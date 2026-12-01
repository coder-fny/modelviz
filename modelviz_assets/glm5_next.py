"""Uncached GLM-5.3 Flash inference, based on transformers 5.24.1 modeling_glm5_next."""
import ast
import base64
from importlib.metadata import distribution
from pathlib import Path
from .kda import kda_graphs


def implementation():
    return Path(distribution("transformers").locate_file(
        "transformers/models/glm5_next/modeling_glm5_next.py"))


def validate_decoder(graphs):
    """Compare the displayed decoder calls and their dependencies to local forward."""
    source = ast.parse(implementation().read_text("utf8"))
    decoder = next(cls for cls in source.body if isinstance(cls, ast.ClassDef)
                   and cls.name == "Glm5NextTextDecoderLayer")
    forward = next(f for f in decoder.body if isinstance(f, ast.FunctionDef) and f.name == "forward")
    calls = sorted((n for n in ast.walk(forward) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == "self"), key=lambda n: (n.lineno, n.col_offset))
    # Both attention branches call the same module.
    expected = list(dict.fromkeys(n.func.attr for n in calls))
    for g in graphs:
        if not g["path"].removeprefix("layers.").isdigit():
            continue
        named = [(label.partition(" · ")[0], i) for i, (label, _) in enumerate(g["nodes"])
                 if label.isascii() or " · " in label]
        ids = dict(named)
        if len(named) != len(expected) or set(ids) != set(expected):
            raise ValueError(f"{g['path']} 的模块名称与 DecoderLayer.forward 不一致")
        successors = [[] for _ in g["nodes"]]
        for a, b, _ in g["edges"]:
            successors[a].append(b)
        for first, second in zip(expected, expected[1:]):
            pending, visited = [ids[first]], set()
            while pending:
                node = pending.pop()
                if node not in visited:
                    visited.add(node)
                    pending.extend(successors[node])
            if ids[second] not in visited:
                raise ValueError(f"{g['path']} 缺少从 {first} 到 {second} 的数据流")


def supports(c):
    t = c.get("text_config", {})
    layers = t.get("layer_types", [])
    return (c.get("architectures") == ["Glm5NextForConditionalGeneration"]
            and t.get("mhc") and t.get("qk_rope_head_dim") == 0
            and len(layers) == len(t.get("mlp_layer_types", [])) == t.get("num_hidden_layers")
            and set(layers) <= {"linear_attention", "deepseek_sparse_attention"}
            and set(t["mlp_layer_types"]) <= {"dense", "sparse"}
            and all(mode == "full" for mode in t.get("indexer_types", [])))


def build(c):
    t,v=c["text_config"],c["vision_config"]
    h,hc=t["hidden_size"],t["hc_mult"]
    def dims(*xs):
        return "["+", ".join(map(str,xs))+"]"
    def bs(*xs):
        return dims("B","S",*xs)
    H,R=bs(h),bs(hc,h)
    layers=t["layer_types"]
    graphs={}
    def add(path,title,nodes,edges):
        graphs[path]=dict(path=path,title=title,nodes=nodes,edges=edges)
    add("","整模",["Token IDs",("Embedding","embedding"),("视觉编码","vision"),"替换图像占位位置并扩展 HC",("语言主干","layers"),("HC head → RMSNorm → LM head","output"),"Logits"],
        [(0,1,bs()),(1,3,H),(2,3,dims("M",h)),(3,4,R),(4,5,R),(5,6,bs(t["vocab_size"]))])
    add("embedding","Token embedding",["Token IDs","查词表","隐藏状态"],[(0,1,bs()),(1,2,H)])
    add("output","输出头",["多路隐藏状态","hc_head · 四路等权均值","RMSNorm","语言输出投影","整段 logits"],[(0,1,R),(1,2,H),(2,3,H),(3,4,bs(t["vocab_size"]))])
    add("layers","语言主干",[(f"层 {i}",f"layers.{i}") for i in range(len(layers))],[(i,i+1,R) for i in range(len(layers)-1)])
    linear_cfg=t["linear_attn_config"]
    bound=linear_cfg.get("gate_lower_bound",t.get("linear_lower_bound",-5.0))
    if bound is None and linear_cfg.get("safe_gate",True):
        bound=-5.0
    details=kda_graphs(h,linear_cfg["num_heads"],linear_cfg["head_dim"],
                       linear_cfg.get("short_conv_kernel_size"),bound,t.get("hidden_act","silu"))
    attention=details.pop("attention")
    for i,kind in enumerate(layers):
        path=f"layers.{i}"
        attn=path+".attention"
        dense=t["mlp_layer_types"][i]=="dense"
        linear=kind=="linear_attention"
        title="KDA 线性注意力" if linear else "DSA 稀疏注意力"
        add(path,f"解码层 {i}",["输入",("attn_hc","hc.attention"),("self_attn · "+title,attn),"注意力输出与残差混合",("ffn_hc","hc.ffn"),("mlp · 稠密 FFN","dense") if dense else ("mlp · 混合专家","moe"),"前馈输出与残差混合","输出","input_layernorm","post_attention_layernorm"],
            [(0,1,R),(1,8,H),(8,2,H),(2,3,H),(0,3,R),(1,3,"post "+bs(hc)),(1,3,"comb "+bs(hc,hc)),
             (3,4,R),(4,9,H),(9,5,H),(5,6,H),(3,6,R),(4,6,"post "+bs(hc)),(4,6,"comb "+bs(hc,hc)),(6,7,R)])
        if linear:
            graphs[attn]=dict(attention,path=attn,title=title)
            heads=linear_cfg["num_heads"];width=heads*linear_cfg["head_dim"]
            graphs[attn]["projections"]={1:(h,3*width),4:(h,heads),9:(width,h)}
        else:
            n=t["num_attention_heads"];d=t["qk_head_dim"]
            add(attn,title,["隐藏状态","Query 降维 + RMSNorm","展开 Query","KV 压缩","RMSNorm + 展开 K/V","稀疏位置索引器","按索引构造注意力掩码","注意力","合并头 → 输出投影","输出"],
                [(0,1,H),(1,2,bs(t["q_lora_rank"])),(0,3,H),(3,4,bs(t["kv_lora_rank"])),(0,5,H),(1,5,bs(t["q_lora_rank"])),(5,6,bs("K")),(6,7,"causal / top-k mask"),(2,7,dims("B",n,"S",d)),(4,7,"K "+dims("B",n,"S",d)+" / V "+dims("B",n,"S",t["v_head_dim"])),(7,8,bs(n,t["v_head_dim"])),(8,9,H)])
            graphs[attn]["projections"]={1:(h,t["q_lora_rank"]),2:(t["q_lora_rank"],n*d),3:(h,t["kv_lora_rank"]),8:(n*t["v_head_dim"],h)}
    for path,title in [("hc.attention","attn_hc"),("hc.ffn","ffn_hc")]:
        add(path,title,["四路输入","展平 → RMSNorm → 线性投影","pre 系数 · sigmoid + ε","加权求和（流维度）",
                        "collapsed → 外部 layernorm","post 系数 · 2 × sigmoid","comb 系数 · Sinkhorn","返回给残差混合"],
            [(0,1,R),(1,2,bs(hc)),(0,3,R),(2,3,bs(hc)),(3,4,H),(1,5,bs(hc)),(1,6,bs(hc,hc)),
             (5,7,bs(hc)),(6,7,bs(hc,hc))])
    graphs.update(details)
    top=t["num_experts_per_tok"];ne=t["n_routed_experts"];E=dims("N",h);W=dims("B×S",top)
    add("moe","MoE",["输入",("Router","router"),"分发 token",(f"路由专家 × {ne}","expert"),"乘权重 → 按 token 汇总",("共享专家","shared"),"两路相加"],
        [(0,1,H),(0,2,H),(1,2,W+" indices"),(2,3,E),(3,4,E),(1,4,W+" weights"),(4,6,H),(0,5,H),(5,6,H)])
    add("router","专家路由",["输入","展平 → FP32 线性层","Sigmoid","校正偏置与分组选择",f"Top {top}","取原分数、归一化并缩放","输出权重和索引"],
        [(0,1,H),(1,2,dims("B×S",ne)),(2,3,dims("B×S",ne)),(3,4,dims("B×S",ne)),(4,5,W),(2,5,dims("B×S",ne)),(5,6,W),(4,6,W)])
    for key,name,width in [("expert","路由专家",t["moe_intermediate_size"]),("dense","稠密 FFN",t["intermediate_size"]),("shared","共享专家",t["moe_intermediate_size"]*t["n_shared_experts"])]:
        inp=E if key=="expert" else H
        mid=dims("N",width) if key=="expert" else bs(width)
        add(key,name,["输入","Gate 投影","Up 投影","裁剪 → SiLU","裁剪 Up","逐元素乘积","Down 投影","输出"],[(0,1,inp),(0,2,inp),(1,3,mid),(2,4,mid),(3,5,mid),(4,5,mid),(5,6,mid),(6,7,inp)])
        graphs[key]["projections"]={1:(h,width),2:(h,width),6:(width,h)}
    d=v["hidden_size"];r=v["spatial_merge_size"]
    add("vision","视觉编码器",["展平时空 patches","Patch embedding","image_grid_thw","视觉位置与变长注意力边界",(f"视觉编码层 × {v['depth']}","vit"),"归一化并按空间分组","下采样卷积","门控投影","图像 token"],
        [(0,1,dims("P",v["in_channels"]*v["temporal_patch_size"]*v["patch_size"]**2)),(1,4,dims("P",d)),(2,3,dims("I",3)),(3,4,"2D RoPE / cu_seqlens"),(4,5,dims("P",d)),(5,6,dims("M",d,r,r)),(6,7,dims("M",v["out_hidden_size"])),(7,8,dims("M",h))])
    add("vit","视觉编码层",["视觉 token","Norm → Q/K/V","视觉自注意力 → 输出投影","残差相加","Norm → 门控 MLP","残差相加","输出"],
        [(0,1,dims("P",d)),(1,2,"3 × "+dims("P",v["num_heads"],d//v["num_heads"])),(0,3,dims("P",d)),(2,3,dims("P",d)),(3,4,dims("P",d)),(3,5,dims("P",d)),(4,5,dims("P",d)),(5,6,dims("P",d))])
    if t.get("index_kpool") and t.get("qk_rope_head_dim")==0:
        rank,latent=t["q_lora_rank"],t["kv_lora_rank"]
        hd=t["index_head_dim"];pool=t["index_kpool"];top=t["index_topk"]
        add("ascend.dsa","vLLM-Ascend · NoPE 稀疏 MLA",
            ["隐藏状态","融合 Q/KV 降维投影","拆出 Q 与 KV","Q RMSNorm","Q 升维 · 按头拆分",
             "Q × W_UKᵀ","KV RMSNorm","写入历史 KV 缓存",
             ("生成索引键、池化门和头权重","ascend.keypool"),("尾部 K / gate 环形缓存","ascend.keypool"),
             (f"每 {pool} 个位置压成一个索引键","ascend.keypool"),("索引 Query 投影","ascend.keypool"),
             ("对完整池评分并选 Top-k","ascend.keypool"),("展开池编号，追加可见尾部","ascend.keypool"),
             "稀疏注意力 · 按位置读取 KV","读出值 × W_UV","输出投影 · 行并行","输出"],
            [(0,1,dims("T",h)),(1,2,dims("T",rank+latent)),(2,3,dims("T",rank)),(3,4,dims("T",rank)),
             (4,5,dims("T","Hᵣ",t["qk_nope_head_dim"])),(2,6,dims("T",latent)),(6,7,dims("T",latent)),
             (0,8,dims("T",h)),(8,9,"K / gate 各 "+dims("T",hd)),(9,10,f"{pool} 个位置 / 池"),
             (3,11,dims("T",rank)),(11,12,dims("T",t["index_n_heads"],hd)),(8,12,"头权重 "+dims("T",t["index_n_heads"])),
             (10,12,"历史池键 "+dims("P",hd)),(12,13,f"至多 {top//pool} 个池编号"),
             (5,14,"Q "+dims("T","Hᵣ",latent)),(7,14,"K / V 共用 "+dims("C",latent)),
             (13,14,"位置 "+dims("T","K")),(14,15,dims("T","Hᵣ",latent)),
             (15,16,dims("T","Hᵣ",t["v_head_dim"])),(16,17,dims("T",h))])
        add("ascend.keypool","vLLM-Ascend · KeyPool（BF16 索引键）",
            ["隐藏状态","K、池化门与头权重投影","FP32 尾部环形缓冲",f"每 {pool} 个位置池化",
             "已完成的池 · BF16 索引键","归一化后的 Q 低秩表示","索引查询投影","按池评分与 Top-k","展开为 token 位置"],
            [(0,1,dims("T",h)),(1,2,"K / gate 各 "+dims("T",hd)),(2,3,"每组 "+dims(pool,hd)),
             (3,4,dims("P",hd)),(4,7,dims("P",hd)),(5,6,dims("T",rank)),
             (6,7,dims("T",t["index_n_heads"],hd)),(1,7,"头权重 "+dims("T",t["index_n_heads"])),
             (7,8,f"至多 {top//pool} 个完整池"),(2,8,"可见尾部位置")])
        legend="T 为当前调度步打包的 token 数，Hᵣ 为当前 rank 的查询头数，C 为缓存位置数，P 为完整池数，K 为候选位置宽度。源码级逻辑张量，实际分页布局及内核融合取决于部署。"
        graphs["ascend.dsa"]["note"]=legend
        graphs["ascend.keypool"]["note"]=legend
        if pool==4:
            folder=Path(__file__).with_name("illustrations")
            figures=[
                ("keypool-buffer","四个位置怎样形成一个索引键",
                 f"位置 0–3 各自生成 {hd} 维的索引 K 和池化门。门控制这四个 K 的加权汇总，得到一个 {hd} 维池键。"
                 "位置 4、5 的 K 和门值暂存在可复用的环形缓冲区，等位置 6、7 到齐就形成下一个池。"),
                ("keypool-selection","选中一个池后，注意力实际读取什么",
                 "图中把选池预算缩成 1 来演示。若选中池 A，就展开到位置 0–3，再追加当前可见的尾部 8、9。"
                 f"注意力从主 KV 缓存读取这六个位置。模型配置允许选取至多 {top//pool} 个完整池。"),
            ]
            graphs["ascend.keypool"]["illustrations"]=[
                {"title":title,"caption":caption,"src":"data:image/webp;base64,"+
                 base64.b64encode((folder/(asset+".webp")).read_bytes()).decode("ascii")}
                for asset,title,caption in figures]
        # Parallel linears use whole-layer feature widths. Absorbed products act independently per head.
        graphs["ascend.dsa"]["projections"]={1:(h,rank+latent),4:(rank,t["num_attention_heads"]*t["qk_head_dim"]),
            5:(t["qk_nope_head_dim"],latent),11:(rank,t["index_n_heads"]*hd),15:(latent,t["v_head_dim"]),
            16:(t["num_attention_heads"]*t["v_head_dim"],h)}
    graphs["output"]["projections"]={3:(h,t["vocab_size"])}
    graphs["router"]["projections"]={1:(h,ne)}
    if t.get("num_nextn_predict_layers",0)>0:
        add("mtp","vLLM · MTP 草稿预测",["当前 token 嵌入","上一隐藏状态","嵌入 RMSNorm","隐藏状态 RMSNorm","沿通道拼接","eh_proj","草稿解码层 · DSA + MoE","共享头归一化","词表投影","草稿 logits"],
            [(0,2,dims("T",h)),(1,3,dims("T",h)),(2,4,dims("T",h)),(3,4,dims("T",h)),(4,5,dims("T",2*h)),(5,6,dims("T",h)),(6,7,dims("T",h)),(7,8,dims("T",h)),(8,9,dims("T",t["vocab_size"]))])
        graphs["mtp"]["projections"]={5:(2*h,h),8:(h,t["vocab_size"])}
        graphs["mtp"]["note"]="可选的推测解码路径，单独于主干层数。按 vLLM glm5next/common/mtp.py（08c86d2）绘制。"
    kd=linear_cfg["head_dim"]; kw=kd*linear_cfg["num_heads"]
    graphs["kda.qkv"]["projections"]={i:(h,kw) for i in (1,2,3)}
    for key in ("kda.forget","kda.output_gate"):
        graphs[key]["projections"]={1:(h,kd),2:(kd,kw)}
    ids={k:i for i,k in enumerate(graphs)}
    for g in graphs.values():
        g["nodes"]=[[n[0],ids[n[1]]] if isinstance(n,tuple) else [n,None] for n in g["nodes"]]
    return {k:g["title"] for k,g in graphs.items()},list(graphs.values())
